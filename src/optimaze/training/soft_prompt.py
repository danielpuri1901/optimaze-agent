"""PEFT soft-prompt module: a learnable prefix prepended to input embeddings.

Implements the prefix-tuning variant of Lester et al. (2021): a small bank of
learnable vectors that lives in the base model's embedding space and is
concatenated to the prompt's input embeddings at runtime. The base model's
weights remain frozen; only the prefix is trained.

The serialized artifact format intentionally matches what
``optimaze.agents.llm_client.QwenLocalClient._load_prefix`` consumes: a 2-D
tensor of shape ``(n_prefix_tokens, hidden_dim)`` saved via ``torch.save``.
A sibling ``.meta.json`` is written alongside for introspection but is not
required for inference.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


class SoftPromptModule(torch.nn.Module):
    """Learnable prefix embeddings prepended to the base model's input embeddings.

    Shape: ``(n_prefix_tokens, hidden_dim)``. Approximately 20 prefix tokens times
    3584 hidden (Qwen2.5-7B) gives ~70k learnable parameters.

    Initialization (per Lester et al. 2021):
      - Sample ``n_prefix_tokens`` random token IDs from the base model's vocab.
      - Use ``embedding(token_id)`` for each prefix slot.
    """

    def __init__(
        self,
        n_prefix_tokens: int,
        hidden_dim: int,
        init_embeddings: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if n_prefix_tokens <= 0:
            raise ValueError(f"n_prefix_tokens must be > 0, got {n_prefix_tokens}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}")

        self.n_prefix_tokens = int(n_prefix_tokens)
        self.hidden_dim = int(hidden_dim)

        if init_embeddings is not None:
            if init_embeddings.shape != (self.n_prefix_tokens, self.hidden_dim):
                raise ValueError(
                    f"init_embeddings shape mismatch: expected "
                    f"({self.n_prefix_tokens}, {self.hidden_dim}), "
                    f"got {tuple(init_embeddings.shape)}"
                )
            init = init_embeddings.detach().clone().to(dtype=torch.float32)
        else:
            init = torch.randn(self.n_prefix_tokens, self.hidden_dim) * 0.02

        self.prefix = torch.nn.Parameter(init, requires_grad=True)

    @classmethod
    def from_base_model(
        cls,
        base_model: torch.nn.Module,
        n_prefix_tokens: int = 20,
        seed: int = 42,
    ) -> SoftPromptModule:
        """Initialize prefix by sampling rows of the base model's embedding table."""
        get_embeds = getattr(base_model, "get_input_embeddings", None)
        if get_embeds is None or not callable(get_embeds):
            raise ValueError(
                "base_model must expose get_input_embeddings() returning an nn.Embedding"
            )
        embed_layer = get_embeds()
        weight = embed_layer.weight
        vocab_size, hidden_dim = int(weight.shape[0]), int(weight.shape[1])

        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        token_ids = torch.randint(
            low=0,
            high=vocab_size,
            size=(n_prefix_tokens,),
            generator=generator,
            device="cpu",
        )
        with torch.no_grad():
            sampled = weight[token_ids.to(weight.device)].detach().to("cpu", dtype=torch.float32)
        return cls(
            n_prefix_tokens=n_prefix_tokens,
            hidden_dim=hidden_dim,
            init_embeddings=sampled,
        )

    def forward(self, batch_size: int) -> torch.Tensor:
        """Return the prefix expanded to ``(batch_size, n_prefix_tokens, hidden_dim)``."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        return self.prefix.unsqueeze(0).expand(batch_size, -1, -1)

    @property
    def n_params(self) -> int:
        return int(self.n_prefix_tokens * self.hidden_dim)

    def save(self, path: Path) -> None:
        """Save the raw prefix tensor (2-D) + metadata sidecar JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tensor = self.prefix.detach().to("cpu")
        torch.save(tensor, path)
        meta = {
            "n_prefix_tokens": self.n_prefix_tokens,
            "hidden_dim": self.hidden_dim,
        }
        path.with_suffix(path.suffix + ".meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: Path) -> SoftPromptModule:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Soft prompt artifact not found: {path}")
        tensor = torch.load(path, map_location="cpu")
        if not isinstance(tensor, torch.Tensor) or tensor.dim() != 2:
            raise ValueError(
                f"Expected a 2-D tensor at {path}, got "
                f"{type(tensor).__name__} with shape "
                f"{tuple(tensor.shape) if isinstance(tensor, torch.Tensor) else 'n/a'}"
            )
        n_prefix, hidden = int(tensor.shape[0]), int(tensor.shape[1])
        return cls(n_prefix_tokens=n_prefix, hidden_dim=hidden, init_embeddings=tensor)


def prepend_soft_prompt(
    input_embeds: torch.Tensor,
    soft_prompt: SoftPromptModule,
    attention_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Prepend the soft prefix to ``input_embeds`` and extend ``attention_mask``.

    Returns ``(new_input_embeds, new_attention_mask)``. The prefix portion of the
    attention mask is all 1s. Dtype and device of the prefix are coerced to match
    ``input_embeds``.
    """
    if input_embeds.dim() != 3:
        raise ValueError(
            f"input_embeds must be 3-D (batch, seq, hidden); got shape "
            f"{tuple(input_embeds.shape)}"
        )
    batch_size = input_embeds.shape[0]
    hidden_dim = input_embeds.shape[2]
    if hidden_dim != soft_prompt.hidden_dim:
        raise ValueError(
            f"hidden_dim mismatch: input_embeds has {hidden_dim}, "
            f"soft_prompt has {soft_prompt.hidden_dim}"
        )

    prefix = soft_prompt(batch_size).to(device=input_embeds.device, dtype=input_embeds.dtype)
    new_embeds = torch.cat([prefix, input_embeds], dim=1)

    new_mask: torch.Tensor | None = None
    if attention_mask is not None:
        prefix_mask = torch.ones(
            (attention_mask.shape[0], soft_prompt.n_prefix_tokens),
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        new_mask = torch.cat([prefix_mask, attention_mask], dim=1)

    return new_embeds, new_mask


def _is_module(obj: Any) -> bool:  # pragma: no cover - helper for typing
    return isinstance(obj, torch.nn.Module)


__all__ = ["SoftPromptModule", "prepend_soft_prompt"]
