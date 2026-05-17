"""Backend-agnostic LLM client interface for optimaze proposers.

Implementations:
    - QwenLocalClient: default backend, supports soft-prompt prefix embeddings.
    - AnthropicClient: hosted backend via the ``anthropic`` SDK.
    - OpenAIClient: hosted backend via the ``openai`` SDK.

All optional dependencies (``torch``, ``transformers``, ``anthropic``, ``openai``)
are imported lazily so ``import optimaze`` stays cheap and degrades cleanly when
extras are not installed.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    pass


class LLMError(Exception):
    """Uniform error raised by every LLMClient implementation.

    The original SDK exception (if any) is preserved as ``__cause__`` via
    ``raise ... from exc`` so callers can introspect it without taking a hard
    dependency on the underlying SDK's exception hierarchy.
    """


@runtime_checkable
class LLMClient(Protocol):
    """Protocol all concrete LLM clients must satisfy."""

    name: str
    supports_soft_prefix: bool

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        soft_prefix_path: Path | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        seed: int | None = None,
    ) -> str:
        """Generate a completion for ``prompt``. See concrete clients for details."""
        ...


class QwenLocalClient:
    """Default local backend wrapping Qwen2.5-7B-Instruct via transformers.

    The model and tokenizer are loaded lazily on the first ``generate`` call so
    importing this module is free of heavy dependencies.

    When a ``soft_prefix_path`` is supplied to ``generate``, the saved torch
    tensor (shape ``(n_prefix_tokens, hidden_dim)``) is prepended to the prompt
    embeddings and the model is invoked via ``inputs_embeds=`` instead of
    ``input_ids=``.
    """

    name: str = "qwen-local"
    supports_soft_prefix: bool = True

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-7B-Instruct",
        device: str = "auto",
    ) -> None:
        self.model_id = model_id
        self.device = device
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._torch: Any | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import (  # type: ignore[import-not-found]
                AutoModelForCausalLM,
                AutoTokenizer,
            )
        except ImportError as exc:  # pragma: no cover - import guard
            raise LLMError(
                "transformers/torch are required for QwenLocalClient. "
                "pip install 'optimaze' (base install includes them)."
            ) from exc

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                device_map=self.device,
            )
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Failed to load Qwen model '{self.model_id}': {exc}") from exc

        self._torch = torch

    def _build_chat_prompt(self, prompt: str, system: str | None) -> str:
        assert self._tokenizer is not None
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        apply = getattr(self._tokenizer, "apply_chat_template", None)
        if apply is None:
            # Fallback for tokenizers without chat-template support.
            if system:
                return f"{system}\n\n{prompt}"
            return prompt
        result = apply(messages, tokenize=False, add_generation_prompt=True)
        return str(result)

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        soft_prefix_path: Path | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        seed: int | None = None,
    ) -> str:
        """Generate text from Qwen; optionally prepend a learned soft prefix."""
        self._ensure_loaded()
        assert self._model is not None
        assert self._tokenizer is not None
        torch = self._torch
        assert torch is not None

        if seed is not None:
            torch.manual_seed(seed)

        chat_prompt = self._build_chat_prompt(prompt, system)

        try:
            tokenized = self._tokenizer(chat_prompt, return_tensors="pt")
            input_ids = tokenized["input_ids"].to(self._model.device)
            attention_mask = tokenized.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self._model.device)

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_tokens,
                "temperature": temperature,
                "do_sample": temperature > 0,
            }

            if soft_prefix_path is not None:
                prefix = self._load_prefix(soft_prefix_path)
                output_ids = self._generate_with_prefix(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    prefix=prefix,
                    gen_kwargs=gen_kwargs,
                )
            else:
                if attention_mask is not None:
                    gen_kwargs["attention_mask"] = attention_mask
                output_ids = self._model.generate(input_ids, **gen_kwargs)

            # Strip the prompt tokens from the output if present.
            prompt_len = input_ids.shape[1]
            new_tokens = output_ids[0][prompt_len:] if output_ids.shape[1] > prompt_len else output_ids[0]
            text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
            return str(text)
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Qwen generation failed: {exc}") from exc

    def _load_prefix(self, soft_prefix_path: Path) -> Any:
        torch = self._torch
        assert torch is not None
        assert self._model is not None
        if not Path(soft_prefix_path).exists():
            raise LLMError(f"Soft prefix file not found: {soft_prefix_path}")
        try:
            prefix = torch.load(soft_prefix_path, map_location=self._model.device)
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Failed to load soft prefix '{soft_prefix_path}': {exc}") from exc

        if prefix.dim() != 2:
            raise LLMError(
                f"Soft prefix tensor must be 2-D (n_prefix_tokens, hidden_dim); "
                f"got shape {tuple(prefix.shape)}"
            )

        expected_hidden = int(self._model.config.hidden_size)
        actual_hidden = int(prefix.shape[1])
        if actual_hidden != expected_hidden:
            raise LLMError(
                f"Soft prefix hidden_dim mismatch: prefix has {actual_hidden}, "
                f"model expects {expected_hidden}."
            )
        return prefix

    def _generate_with_prefix(
        self,
        *,
        input_ids: Any,
        attention_mask: Any,
        prefix: Any,
        gen_kwargs: dict[str, Any],
    ) -> Any:
        torch = self._torch
        assert torch is not None
        assert self._model is not None

        embed_layer = self._model.get_input_embeddings()
        prompt_embeds = embed_layer(input_ids)  # (1, seq_len, hidden)

        # Cast prefix to match dtype/device of prompt embeddings, then expand
        # to match the batch dimension (always 1 for our single-prompt path).
        prefix = prefix.to(device=prompt_embeds.device, dtype=prompt_embeds.dtype)
        prefix_batched = prefix.unsqueeze(0).expand(prompt_embeds.shape[0], -1, -1)

        inputs_embeds = torch.cat([prefix_batched, prompt_embeds], dim=1)

        n_prefix = prefix.shape[0]
        if attention_mask is not None:
            prefix_mask = torch.ones(
                (attention_mask.shape[0], n_prefix),
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )
            full_mask = torch.cat([prefix_mask, attention_mask], dim=1)
            gen_kwargs["attention_mask"] = full_mask

        return self._model.generate(inputs_embeds=inputs_embeds, **gen_kwargs)


class AnthropicClient:
    """Hosted backend using Anthropic's Messages API.

    ``ANTHROPIC_API_KEY`` is read from the environment when ``api_key`` is None.
    Ignores ``soft_prefix_path``.
    """

    name: str = "anthropic"
    supports_soft_prefix: bool = False

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-sonnet-4-6",
    ) -> None:
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.model = model
        self._client: Any | None = None

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise LLMError(
                "ANTHROPIC_API_KEY not set; pass api_key= or export the env var."
            )
        try:
            import anthropic  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LLMError(
                "The 'anthropic' package is not installed. "
                "pip install 'optimaze[hosted-llm]'"
            ) from exc
        try:
            self._client = anthropic.Anthropic(api_key=self.api_key)
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Failed to initialize Anthropic client: {exc}") from exc
        return self._client

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        soft_prefix_path: Path | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        seed: int | None = None,
    ) -> str:
        """Generate via Anthropic Messages API. ``soft_prefix_path`` is ignored."""
        client = self._ensure_client()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system is not None:
            kwargs["system"] = system
        # Anthropic API does not currently accept ``seed``; intentionally omitted.
        try:
            response = client.messages.create(**kwargs)
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Anthropic API call failed: {exc}") from exc
        try:
            blocks = response.content
            parts: list[str] = []
            for block in blocks:
                text = getattr(block, "text", None)
                if text is None and isinstance(block, dict):
                    text = block.get("text")
                if text:
                    parts.append(text)
            return "".join(parts)
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Failed to parse Anthropic response: {exc}") from exc


class OpenAIClient:
    """Hosted backend using OpenAI's Chat Completions API.

    ``OPENAI_API_KEY`` is read from the environment when ``api_key`` is None.
    Ignores ``soft_prefix_path``.
    """

    name: str = "openai"
    supports_soft_prefix: bool = False

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o",
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.model = model
        self._client: Any | None = None

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise LLMError(
                "OPENAI_API_KEY not set; pass api_key= or export the env var."
            )
        try:
            import openai  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LLMError(
                "The 'openai' package is not installed. "
                "pip install 'optimaze[hosted-llm]'"
            ) from exc
        try:
            self._client = openai.OpenAI(api_key=self.api_key)
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Failed to initialize OpenAI client: {exc}") from exc
        return self._client

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        soft_prefix_path: Path | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        seed: int | None = None,
    ) -> str:
        """Generate via OpenAI Chat Completions API. ``soft_prefix_path`` is ignored."""
        client = self._ensure_client()
        messages: list[dict[str, str]] = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if seed is not None:
            kwargs["seed"] = seed
        try:
            response = client.chat.completions.create(**kwargs)
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"OpenAI API call failed: {exc}") from exc
        try:
            choice = response.choices[0]
            message = choice.message
            content = getattr(message, "content", None)
            if content is None and isinstance(message, dict):
                content = message.get("content")
            return str(content or "")
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Failed to parse OpenAI response: {exc}") from exc


_BACKENDS: dict[str, type] = {
    "qwen-local": QwenLocalClient,
    "anthropic": AnthropicClient,
    "openai": OpenAIClient,
}


def build_client(backend: str, **kwargs: Any) -> LLMClient:
    """Construct an ``LLMClient`` for the named backend.

    Valid backends: ``qwen-local``, ``anthropic``, ``openai``.
    """
    try:
        cls = _BACKENDS[backend]
    except KeyError as exc:
        valid = ", ".join(sorted(_BACKENDS))
        raise LLMError(
            f"Unknown LLM backend '{backend}'. Valid options: {valid}."
        ) from exc
    return cls(**kwargs)  # type: ignore[no-any-return]


__all__ = [
    "AnthropicClient",
    "LLMClient",
    "LLMError",
    "OpenAIClient",
    "QwenLocalClient",
    "build_client",
]
