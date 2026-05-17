"""Unit tests for ``optimaze.agents.llm_client``.

These tests never make real network calls and never load Qwen. The hosted SDKs
(``anthropic``, ``openai``) and the ``transformers`` heavy machinery are stubbed
via ``sys.modules`` injection so the module's lazy-import paths exercise the
intended code without pulling actual model weights.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from optimaze.agents.llm_client import (
    AnthropicClient,
    LLMClient,
    LLMError,
    OpenAIClient,
    QwenLocalClient,
    build_client,
)

# ---------------------------------------------------------------------------
# build_client factory
# ---------------------------------------------------------------------------


def test_build_client_returns_qwen_local() -> None:
    client = build_client("qwen-local")
    assert isinstance(client, QwenLocalClient)
    assert client.name == "qwen-local"
    assert client.supports_soft_prefix is True


def test_build_client_returns_anthropic() -> None:
    client = build_client("anthropic", api_key="test-key")
    assert isinstance(client, AnthropicClient)
    assert client.name == "anthropic"
    assert client.supports_soft_prefix is False


def test_build_client_returns_openai() -> None:
    client = build_client("openai", api_key="test-key")
    assert isinstance(client, OpenAIClient)
    assert client.name == "openai"
    assert client.supports_soft_prefix is False


def test_build_client_rejects_unknown_backend() -> None:
    with pytest.raises(LLMError) as exc_info:
        build_client("nonsense")
    msg = str(exc_info.value)
    assert "nonsense" in msg
    assert "qwen-local" in msg
    assert "anthropic" in msg
    assert "openai" in msg


def test_clients_satisfy_protocol() -> None:
    # ``LLMClient`` is a runtime_checkable Protocol; the concrete types should
    # type-check as instances.
    assert isinstance(QwenLocalClient(), LLMClient)
    assert isinstance(AnthropicClient(api_key="x"), LLMClient)
    assert isinstance(OpenAIClient(api_key="x"), LLMClient)


# ---------------------------------------------------------------------------
# Anthropic client
# ---------------------------------------------------------------------------


def test_anthropic_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    client = AnthropicClient()
    with pytest.raises(LLMError) as exc_info:
        client.generate("hello")
    assert "ANTHROPIC_API_KEY" in str(exc_info.value)


def _install_fake_anthropic_module(response_text: str = "hi from claude") -> MagicMock:
    """Install a fake ``anthropic`` module in ``sys.modules`` and return the
    mock client constructor for assertions."""
    fake_module = types.ModuleType("anthropic")

    block = MagicMock()
    block.text = response_text
    response = MagicMock()
    response.content = [block]

    instance = MagicMock()
    instance.messages.create.return_value = response

    constructor = MagicMock(return_value=instance)
    fake_module.Anthropic = constructor  # type: ignore[attr-defined]
    sys.modules["anthropic"] = fake_module
    return constructor


def test_anthropic_generate_with_mocked_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    constructor = _install_fake_anthropic_module(response_text="hello world")
    try:
        client = AnthropicClient(api_key="sk-test", model="claude-sonnet-4-6")
        out = client.generate("ping", system="be brief", max_tokens=64, temperature=0.1)
        assert out == "hello world"

        constructor.assert_called_once_with(api_key="sk-test")
        instance = constructor.return_value
        instance.messages.create.assert_called_once()
        kwargs = instance.messages.create.call_args.kwargs
        assert kwargs["model"] == "claude-sonnet-4-6"
        assert kwargs["max_tokens"] == 64
        assert kwargs["temperature"] == 0.1
        assert kwargs["system"] == "be brief"
        assert kwargs["messages"] == [{"role": "user", "content": "ping"}]
    finally:
        sys.modules.pop("anthropic", None)


def test_anthropic_sdk_exception_wrapped(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_module = types.ModuleType("anthropic")
    instance = MagicMock()
    instance.messages.create.side_effect = RuntimeError("boom")
    fake_module.Anthropic = MagicMock(return_value=instance)  # type: ignore[attr-defined]
    sys.modules["anthropic"] = fake_module
    try:
        client = AnthropicClient(api_key="sk-test")
        with pytest.raises(LLMError) as exc_info:
            client.generate("hi")
        assert "Anthropic API call failed" in str(exc_info.value)
        assert isinstance(exc_info.value.__cause__, RuntimeError)
    finally:
        sys.modules.pop("anthropic", None)


# ---------------------------------------------------------------------------
# OpenAI client
# ---------------------------------------------------------------------------


def test_openai_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = OpenAIClient()
    with pytest.raises(LLMError) as exc_info:
        client.generate("hello")
    assert "OPENAI_API_KEY" in str(exc_info.value)


def _install_fake_openai_module(response_text: str = "hi from gpt") -> MagicMock:
    fake_module = types.ModuleType("openai")

    message = MagicMock()
    message.content = response_text
    choice = MagicMock()
    choice.message = message
    response = MagicMock()
    response.choices = [choice]

    instance = MagicMock()
    instance.chat.completions.create.return_value = response

    constructor = MagicMock(return_value=instance)
    fake_module.OpenAI = constructor  # type: ignore[attr-defined]
    sys.modules["openai"] = fake_module
    return constructor


def test_openai_generate_with_mocked_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    constructor = _install_fake_openai_module(response_text="hello world")
    try:
        client = OpenAIClient(api_key="sk-test", model="gpt-4o")
        out = client.generate(
            "ping",
            system="be brief",
            max_tokens=64,
            temperature=0.2,
            seed=7,
        )
        assert out == "hello world"
        constructor.assert_called_once_with(api_key="sk-test")
        instance = constructor.return_value
        instance.chat.completions.create.assert_called_once()
        kwargs = instance.chat.completions.create.call_args.kwargs
        assert kwargs["model"] == "gpt-4o"
        assert kwargs["max_tokens"] == 64
        assert kwargs["temperature"] == 0.2
        assert kwargs["seed"] == 7
        assert kwargs["messages"] == [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "ping"},
        ]
    finally:
        sys.modules.pop("openai", None)


def test_openai_sdk_exception_wrapped(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_module = types.ModuleType("openai")
    instance = MagicMock()
    instance.chat.completions.create.side_effect = RuntimeError("kaboom")
    fake_module.OpenAI = MagicMock(return_value=instance)  # type: ignore[attr-defined]
    sys.modules["openai"] = fake_module
    try:
        client = OpenAIClient(api_key="sk-test")
        with pytest.raises(LLMError) as exc_info:
            client.generate("hi")
        assert "OpenAI API call failed" in str(exc_info.value)
        assert isinstance(exc_info.value.__cause__, RuntimeError)
    finally:
        sys.modules.pop("openai", None)


# ---------------------------------------------------------------------------
# Qwen local client (no real Qwen load)
# ---------------------------------------------------------------------------


class _FakeTensor:
    """Minimal tensor stand-in supporting the operations the client uses."""

    def __init__(self, shape: tuple[int, ...], dtype: str = "float", device: str = "cpu") -> None:
        self._shape = shape
        self.dtype = dtype
        self.device = device

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    def dim(self) -> int:
        return len(self._shape)

    def to(self, device: Any = None, dtype: Any = None) -> _FakeTensor:
        new_dtype = dtype if dtype is not None else self.dtype
        new_device = device if device is not None else self.device
        return _FakeTensor(self._shape, dtype=new_dtype, device=new_device)

    def unsqueeze(self, dim: int) -> _FakeTensor:
        new_shape = list(self._shape)
        new_shape.insert(dim, 1)
        return _FakeTensor(tuple(new_shape), dtype=self.dtype, device=self.device)

    def expand(self, *sizes: int) -> _FakeTensor:
        expanded = []
        for cur, want in zip(self._shape, sizes, strict=False):
            expanded.append(cur if want == -1 else want)
        return _FakeTensor(tuple(expanded), dtype=self.dtype, device=self.device)

    def __getitem__(self, item: Any) -> _FakeTensor:
        # Supports patterns like ``output_ids[0]`` and ``new_tokens[prompt_len:]``
        # used by the client; we only need a sensible shape downstream.
        if isinstance(item, int):
            return _FakeTensor(self._shape[1:], dtype=self.dtype, device=self.device)
        if isinstance(item, slice):
            return _FakeTensor(self._shape, dtype=self.dtype, device=self.device)
        return _FakeTensor(self._shape, dtype=self.dtype, device=self.device)


def _make_qwen_stubs(hidden_size: int = 16) -> tuple[MagicMock, MagicMock, MagicMock]:
    """Build stub torch + transformers modules and a per-instance fake model.

    Returns the (torch_module, transformers_module, model_mock) triple so the
    test can poke at the model after generation.
    """
    # Fake model
    model = MagicMock()
    model.config = MagicMock()
    model.config.hidden_size = hidden_size
    model.device = "cpu"

    # Embedding layer just records its calls and returns a prompt embedding
    # tensor shaped (1, seq_len, hidden_size).
    def fake_embed(input_ids: _FakeTensor) -> _FakeTensor:
        seq_len = input_ids.shape[1]
        return _FakeTensor((1, seq_len, hidden_size), dtype="float", device="cpu")

    embed_layer = MagicMock(side_effect=fake_embed)
    model.get_input_embeddings.return_value = embed_layer

    # generate returns ids long enough that decode of [prompt_len:] is non-empty
    model.generate.return_value = _FakeTensor((1, 16), dtype="long", device="cpu")

    # Fake tokenizer
    tokenizer = MagicMock()
    tokenizer.apply_chat_template.return_value = "<chat>prompt</chat>"

    def tokenize_call(text: str, return_tensors: str = "pt") -> dict[str, _FakeTensor]:
        return {
            "input_ids": _FakeTensor((1, 8), dtype="long", device="cpu"),
            "attention_mask": _FakeTensor((1, 8), dtype="long", device="cpu"),
        }

    tokenizer.side_effect = tokenize_call
    tokenizer.decode.return_value = "qwen says hi"

    # Fake transformers module
    transformers_mod = types.ModuleType("transformers")
    transformers_mod.AutoTokenizer = MagicMock()  # type: ignore[attr-defined]
    transformers_mod.AutoTokenizer.from_pretrained.return_value = tokenizer
    transformers_mod.AutoModelForCausalLM = MagicMock()  # type: ignore[attr-defined]
    transformers_mod.AutoModelForCausalLM.from_pretrained.return_value = model

    # Fake torch module
    torch_mod = types.ModuleType("torch")

    def fake_cat(tensors: list[_FakeTensor], dim: int = 0) -> _FakeTensor:
        # Shapes must agree on every dim except ``dim``.
        if not tensors:
            raise ValueError("cat on empty list")
        ref = list(tensors[0].shape)
        total = sum(int(t.shape[dim]) for t in tensors)
        ref[dim] = total
        return _FakeTensor(
            tuple(ref),
            dtype=tensors[0].dtype,
            device=tensors[0].device,
        )

    def fake_ones(shape: tuple[int, ...], dtype: Any = None, device: Any = None) -> _FakeTensor:
        return _FakeTensor(tuple(shape), dtype=dtype or "long", device=device or "cpu")

    def fake_load(path: Any, map_location: Any = None) -> _FakeTensor:
        # Default loader returns a correctly-sized prefix; individual tests
        # override this when they need to test mismatch behavior.
        return _FakeTensor((4, hidden_size), dtype="float", device="cpu")

    torch_mod.cat = fake_cat  # type: ignore[attr-defined]
    torch_mod.ones = fake_ones  # type: ignore[attr-defined]
    torch_mod.load = fake_load  # type: ignore[attr-defined]
    torch_mod.manual_seed = MagicMock()  # type: ignore[attr-defined]

    return torch_mod, transformers_mod, model


@pytest.fixture
def qwen_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    torch_mod, transformers_mod, model = _make_qwen_stubs(hidden_size=16)
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)
    return {"torch": torch_mod, "transformers": transformers_mod, "model": model}


def test_qwen_lazy_no_load_on_construct(monkeypatch: pytest.MonkeyPatch) -> None:
    # Just constructing the client must not import torch/transformers nor load
    # any model. Easiest check: it doesn't raise even when those modules are
    # absent.
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.delitem(sys.modules, "transformers", raising=False)
    client = QwenLocalClient()
    assert client._model is None  # noqa: SLF001
    assert client._tokenizer is None  # noqa: SLF001


def test_qwen_generate_without_prefix_uses_input_ids(qwen_env: dict[str, Any]) -> None:
    model = qwen_env["model"]
    client = QwenLocalClient()
    out = client.generate("hello", seed=42, max_tokens=8, temperature=0.0)
    assert out == "qwen says hi"
    # Without soft prefix we must NOT touch the embeddings layer.
    model.get_input_embeddings.assert_not_called()
    # generate must have been called with positional input_ids and without
    # inputs_embeds.
    assert model.generate.call_count == 1
    call = model.generate.call_args
    assert call.args, "expected positional input_ids in model.generate()"
    assert "inputs_embeds" not in call.kwargs
    # seed propagated to torch.manual_seed
    qwen_env["torch"].manual_seed.assert_called_once_with(42)


def test_qwen_generate_with_prefix_uses_inputs_embeds(
    qwen_env: dict[str, Any], tmp_path: Path
) -> None:
    model = qwen_env["model"]
    prefix_path = tmp_path / "prefix.pt"
    prefix_path.write_bytes(b"\x00")  # any content; torch.load is stubbed

    client = QwenLocalClient()
    out = client.generate("hello", soft_prefix_path=prefix_path)
    assert out == "qwen says hi"

    # The embedding layer must have been called (we go through the embed path).
    model.get_input_embeddings.assert_called_once()
    assert model.generate.call_count == 1
    call = model.generate.call_args
    # Must be called via inputs_embeds keyword, not via positional input_ids.
    assert "inputs_embeds" in call.kwargs
    assert call.args == ()
    inputs_embeds = call.kwargs["inputs_embeds"]
    # (1, prefix_len + prompt_len, hidden) = (1, 4 + 8, 16)
    assert inputs_embeds.shape == (1, 12, 16)
    # attention_mask should be extended to cover the prefix tokens.
    assert call.kwargs["attention_mask"].shape == (1, 12)


def test_qwen_prefix_hidden_dim_mismatch_raises(
    qwen_env: dict[str, Any], tmp_path: Path
) -> None:
    # Make torch.load return a prefix with the wrong hidden dim.
    qwen_env["torch"].load = lambda path, map_location=None: _FakeTensor(  # type: ignore[attr-defined]
        (4, 32), dtype="float", device="cpu"
    )

    prefix_path = tmp_path / "prefix.pt"
    prefix_path.write_bytes(b"\x00")

    client = QwenLocalClient()
    with pytest.raises(LLMError) as exc_info:
        client.generate("hello", soft_prefix_path=prefix_path)
    msg = str(exc_info.value)
    assert "hidden_dim mismatch" in msg
    assert "32" in msg
    assert "16" in msg


def test_qwen_missing_prefix_file_raises(qwen_env: dict[str, Any], tmp_path: Path) -> None:
    client = QwenLocalClient()
    missing = tmp_path / "does_not_exist.pt"
    with pytest.raises(LLMError) as exc_info:
        client.generate("hello", soft_prefix_path=missing)
    assert "not found" in str(exc_info.value).lower()
