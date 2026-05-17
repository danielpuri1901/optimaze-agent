"""Soft-prompt prefix-tuning trainer for the optimaze proposer.

Trains a tiny prefix tensor on top of a frozen base LM (default Qwen2.5-7B-Instruct).
Loss is computed only on target tokens, not prompt tokens, so the model learns to
emit configs / rationales conditioned on the prompt context.

This module is deliberately lazy with its imports: ``transformers`` is only loaded
inside :meth:`SoftPromptTrainer.train`, so importing :mod:`optimaze.training.train`
costs only ``torch`` (already required at base install) and is fine in unit-test
environments that stub out the base model.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from optimaze.training.soft_prompt import SoftPromptModule, prepend_soft_prompt

if TYPE_CHECKING:
    from optimaze.training.dataset_builder import TrainingExample

logger = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    base_model_id: str = "Qwen/Qwen2.5-7B-Instruct"
    n_prefix_tokens: int = 20
    batch_size: int = 4
    grad_accum_steps: int = 4
    learning_rate: float = 1e-3
    n_epochs: int = 10
    max_seq_length: int = 1024
    warmup_steps: int = 50
    output_dir: Path = field(default_factory=lambda: Path("./training_out"))
    save_every_n_epochs: int = 2
    seed: int = 42
    dtype: str = "bfloat16"
    device: str = "auto"
    use_qlora_base: bool = False


@dataclass
class TrainResult:
    final_loss: float
    final_perplexity: float
    artifact_path: Path
    log_path: Path
    epochs_completed: int


def _resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and bool(getattr(mps_backend, "is_available", lambda: False)()):
        return torch.device("mps")
    return torch.device("cpu")


def _resolve_dtype(dtype: str) -> torch.dtype:
    mapping: dict[str, torch.dtype] = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype}'. Choose from {sorted(mapping)}.")
    return mapping[dtype]


class _DummyTokenizer:
    """Test-time tokenizer used when no real tokenizer is supplied.

    Encodes characters as their ordinal modulo a small vocab. Real training paths
    construct a tokenizer via :class:`AutoTokenizer.from_pretrained` (see
    :meth:`SoftPromptTrainer._load_base_model_and_tokenizer`).
    """

    def __init__(self, vocab_size: int = 50) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1

    def __call__(self, text: str, **_: Any) -> dict[str, torch.Tensor]:
        ids = [(ord(c) % (self.vocab_size - 2)) + 2 for c in text[:128]]
        if not ids:
            ids = [self.eos_token_id]
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
        }


class SoftPromptTrainer:
    """Prefix-tuning trainer. Build the trainer, hand it examples, get a TrainResult."""

    def __init__(self, train_config: TrainConfig) -> None:
        self.config = train_config
        self.config.output_dir = Path(self.config.output_dir)

        # Test / advanced hook: inject a (base_model, tokenizer) pair to skip the
        # full transformers load. Set via :meth:`set_base_model` before train().
        self._injected_base: torch.nn.Module | None = None
        self._injected_tokenizer: Any | None = None

    def set_base_model(self, base_model: torch.nn.Module, tokenizer: Any) -> None:
        """Inject a pre-loaded base model + tokenizer (skips transformers loading)."""
        self._injected_base = base_model
        self._injected_tokenizer = tokenizer

    def train(
        self,
        examples: list[TrainingExample],
        eval_examples: list[TrainingExample] | None = None,
    ) -> TrainResult:
        if not examples:
            raise ValueError("Cannot train on an empty examples list.")

        torch.manual_seed(self.config.seed)
        device = _resolve_device(self.config.device)
        if self.config.use_qlora_base and device.type == "mps":
            raise RuntimeError(
                "use_qlora_base=True is not supported on MPS (bitsandbytes is "
                "CUDA-only). Set use_qlora_base=False or run on a CUDA device."
            )

        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.config.output_dir / "train.log"
        artifact_path = self.config.output_dir / "optimaze_prefix.pt"

        base_model, tokenizer = self._load_base_model_and_tokenizer(device)
        for p in base_model.parameters():
            p.requires_grad = False
        base_model.eval()

        soft_prompt = SoftPromptModule.from_base_model(
            base_model,
            n_prefix_tokens=self.config.n_prefix_tokens,
            seed=self.config.seed,
        ).to(device)

        optimizer = torch.optim.AdamW(
            soft_prompt.parameters(),
            lr=self.config.learning_rate,
        )

        embed_layer = base_model.get_input_embeddings()

        final_loss = math.inf
        epochs_completed = 0
        step = 0

        progress_cls: Any
        try:
            from rich.progress import Progress  # type: ignore[import-not-found]

            progress_cls = Progress
        except ImportError:  # pragma: no cover - rich is in base deps
            progress_cls = None

        log_file = log_path.open("w", encoding="utf-8")
        try:
            for epoch in range(self.config.n_epochs):
                epoch_loss = 0.0
                epoch_steps = 0
                batches = list(self._iter_batches(examples))

                progress_ctx = progress_cls() if progress_cls is not None else None
                if progress_ctx is not None:
                    progress_ctx.start()
                    task_id = progress_ctx.add_task(
                        f"epoch {epoch + 1}/{self.config.n_epochs}",
                        total=len(batches),
                    )

                try:
                    optimizer.zero_grad()
                    for batch_idx, batch in enumerate(batches):
                        loss = self._compute_batch_loss(
                            batch=batch,
                            base_model=base_model,
                            embed_layer=embed_layer,
                            soft_prompt=soft_prompt,
                            tokenizer=tokenizer,
                            device=device,
                        )
                        scaled = loss / max(1, self.config.grad_accum_steps)
                        scaled.backward()

                        if (batch_idx + 1) % max(1, self.config.grad_accum_steps) == 0:
                            optimizer.step()
                            optimizer.zero_grad()

                        epoch_loss += float(loss.detach().item())
                        epoch_steps += 1
                        step += 1

                        log_file.write(
                            json.dumps(
                                {
                                    "step": step,
                                    "epoch": epoch,
                                    "loss": float(loss.detach().item()),
                                    "lr": float(self.config.learning_rate),
                                    "ts": time.time(),
                                }
                            )
                            + "\n"
                        )
                        log_file.flush()
                        if progress_ctx is not None:
                            progress_ctx.advance(task_id)
                    # Flush any remaining grads not aligned with accum boundary.
                    if epoch_steps % max(1, self.config.grad_accum_steps) != 0:
                        optimizer.step()
                        optimizer.zero_grad()
                finally:
                    if progress_ctx is not None:
                        progress_ctx.stop()

                final_loss = epoch_loss / max(1, epoch_steps)
                epochs_completed = epoch + 1
                logger.info("epoch %d done, avg loss %.4f", epoch, final_loss)

                if (epoch + 1) % max(1, self.config.save_every_n_epochs) == 0:
                    ckpt = self.config.output_dir / f"checkpoint_epoch{epoch + 1}.pt"
                    soft_prompt.save(ckpt)
        finally:
            log_file.close()

        soft_prompt.save(artifact_path)

        eval_perplexity = math.exp(min(20.0, final_loss))
        if eval_examples:
            eval_metrics = self.evaluate(eval_examples)
            eval_perplexity = float(eval_metrics["perplexity"])

        config_dump = self.config.output_dir / "train_config.json"
        cfg_payload = asdict(self.config)
        cfg_payload["output_dir"] = str(cfg_payload["output_dir"])
        config_dump.write_text(json.dumps(cfg_payload, indent=2))

        return TrainResult(
            final_loss=float(final_loss),
            final_perplexity=float(eval_perplexity),
            artifact_path=artifact_path,
            log_path=log_path,
            epochs_completed=epochs_completed,
        )

    def evaluate(self, examples: list[TrainingExample]) -> dict[str, float | int]:
        if not examples:
            return {"loss": 0.0, "perplexity": 1.0, "n_examples": 0}
        device = _resolve_device(self.config.device)
        base_model, tokenizer = self._load_base_model_and_tokenizer(device)
        for p in base_model.parameters():
            p.requires_grad = False
        base_model.eval()

        soft_prompt = SoftPromptModule.from_base_model(
            base_model,
            n_prefix_tokens=self.config.n_prefix_tokens,
            seed=self.config.seed,
        ).to(device)
        embed_layer = base_model.get_input_embeddings()

        total_loss = 0.0
        n = 0
        with torch.no_grad():
            for batch in self._iter_batches(examples):
                loss = self._compute_batch_loss(
                    batch=batch,
                    base_model=base_model,
                    embed_layer=embed_layer,
                    soft_prompt=soft_prompt,
                    tokenizer=tokenizer,
                    device=device,
                )
                total_loss += float(loss.detach().item())
                n += 1
        avg = total_loss / max(1, n)
        return {
            "loss": float(avg),
            "perplexity": float(math.exp(min(20.0, avg))),
            "n_examples": len(examples),
        }

    # ---- internals ----------------------------------------------------------

    def _load_base_model_and_tokenizer(self, device: torch.device) -> tuple[torch.nn.Module, Any]:
        if self._injected_base is not None and self._injected_tokenizer is not None:
            return self._injected_base.to(device), self._injected_tokenizer

        try:
            from transformers import (  # type: ignore[import-not-found]
                AutoModelForCausalLM,
                AutoTokenizer,
            )
        except ImportError as exc:
            raise ImportError(
                "Training requires transformers. pip install 'optimaze[train]'"
            ) from exc

        dtype = _resolve_dtype(self.config.dtype)
        model_kwargs: dict[str, Any] = {"torch_dtype": dtype}

        if self.config.use_qlora_base:
            if device.type != "cuda":
                raise RuntimeError(
                    "use_qlora_base=True requires CUDA (bitsandbytes is CUDA-only)."
                )
            try:
                from transformers import (  # type: ignore[import-not-found]
                    BitsAndBytesConfig,
                )
            except ImportError as exc:
                raise ImportError(
                    "use_qlora_base=True requires bitsandbytes. "
                    "pip install 'optimaze[train]' (only available on Linux/CUDA)."
                ) from exc
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
            )

        tokenizer = AutoTokenizer.from_pretrained(self.config.base_model_id)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model_id,
            **model_kwargs,
        )
        model.to(device)
        return model, tokenizer

    def _iter_batches(self, examples: list[TrainingExample]):
        bs = max(1, self.config.batch_size)
        for i in range(0, len(examples), bs):
            yield examples[i : i + bs]

    def _compute_batch_loss(
        self,
        *,
        batch: list[TrainingExample],
        base_model: torch.nn.Module,
        embed_layer: torch.nn.Module,
        soft_prompt: SoftPromptModule,
        tokenizer: Any,
        device: torch.device,
    ) -> torch.Tensor:
        total = torch.zeros((), device=device, dtype=torch.float32)
        count = 0
        for ex in batch:
            input_ids, labels, attention_mask = self._encode_pair(
                ex.prompt_text, ex.target_text, tokenizer, device
            )
            if input_ids.shape[1] == 0:
                continue

            input_embeds = embed_layer(input_ids)
            new_embeds, new_mask = prepend_soft_prompt(
                input_embeds, soft_prompt, attention_mask
            )

            prefix_pad = torch.full(
                (labels.shape[0], soft_prompt.n_prefix_tokens),
                -100,
                dtype=labels.dtype,
                device=labels.device,
            )
            new_labels = torch.cat([prefix_pad, labels], dim=1)

            outputs = base_model(
                inputs_embeds=new_embeds,
                attention_mask=new_mask,
                labels=new_labels,
            )
            loss = outputs.loss
            if loss is None:
                loss = self._manual_lm_loss(outputs, new_labels)
            total = total + loss.to(total.dtype)
            count += 1
        if count == 0:
            return total
        return total / count

    @staticmethod
    def _manual_lm_loss(outputs: Any, labels: torch.Tensor) -> torch.Tensor:
        logits = outputs.logits
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
        return loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )

    def _encode_pair(
        self,
        prompt: str,
        target: str,
        tokenizer: Any,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tokenize prompt+target and build labels where prompt tokens are masked."""
        prompt_enc = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        target_enc = tokenizer(target, add_special_tokens=False, return_tensors="pt")
        p_ids = prompt_enc["input_ids"]
        t_ids = target_enc["input_ids"]

        max_len = self.config.max_seq_length
        # Truncate prompt from the left if joint length exceeds max_seq_length.
        joint_len = p_ids.shape[1] + t_ids.shape[1]
        if joint_len > max_len:
            overflow = joint_len - max_len
            p_ids = p_ids[:, overflow:] if overflow < p_ids.shape[1] else p_ids[:, -1:]

        input_ids = torch.cat([p_ids, t_ids], dim=1).to(device)
        attention_mask = torch.ones_like(input_ids, device=device)

        labels = torch.full_like(input_ids, -100)
        labels[:, p_ids.shape[1] :] = t_ids.to(device)

        return input_ids, labels, attention_mask


__all__ = ["SoftPromptTrainer", "TrainConfig", "TrainResult"]
