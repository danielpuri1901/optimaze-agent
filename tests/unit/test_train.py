"""Unit tests for ``optimaze.training.train``.

These tests never load Qwen. A tiny CausalLM stand-in (Embedding → Linear)
substitutes for the real base model via ``SoftPromptTrainer.set_base_model``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from optimaze.training.dataset_builder import TrainingExample
from optimaze.training.train import (
    SoftPromptTrainer,
    TrainConfig,
    _DummyTokenizer,
    _resolve_device,
    _resolve_dtype,
)


@dataclass
class _Output:
    loss: torch.Tensor
    logits: torch.Tensor


class _TinyLM(torch.nn.Module):
    """Embedding -> Linear -> logits, with HF-style call signature."""

    def __init__(self, vocab_size: int = 50, hidden_dim: int = 16) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, hidden_dim)
        self.head = torch.nn.Linear(hidden_dim, vocab_size, bias=False)
        # Minimal config attr the trainer never reads, but keeps it HF-ish.
        self.config = type("C", (), {"hidden_size": hidden_dim, "vocab_size": vocab_size})()

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.embed

    def forward(
        self,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **_: Any,
    ) -> _Output:
        logits = self.head(inputs_embeds)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
        return _Output(loss=loss, logits=logits)


def _make_examples(n: int = 4) -> list[TrainingExample]:
    out: list[TrainingExample] = []
    for i in range(n):
        out.append(
            TrainingExample(
                instance_id=f"inst-{i}",
                instance_features={"n_vars": 100 + i},
                neighbors=[],
                prompt_text=f"problem features sparse density {i}",
                target_text='{"params":{"Method":2}}',
                reward=0.5,
            )
        )
    return out


def test_resolve_device_cpu_when_no_accel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    mps = getattr(torch.backends, "mps", None)
    if mps is not None:
        monkeypatch.setattr(mps, "is_available", lambda: False, raising=False)
    assert _resolve_device("auto").type == "cpu"


def test_resolve_device_explicit() -> None:
    assert _resolve_device("cpu").type == "cpu"


def test_resolve_dtype() -> None:
    assert _resolve_dtype("float32") == torch.float32
    assert _resolve_dtype("bfloat16") == torch.bfloat16
    with pytest.raises(ValueError):
        _resolve_dtype("nope")


def test_qlora_mps_raises(tmp_path: Path) -> None:
    cfg = TrainConfig(
        n_prefix_tokens=2,
        batch_size=1,
        grad_accum_steps=1,
        n_epochs=1,
        output_dir=tmp_path,
        use_qlora_base=True,
        device="mps",
    )
    trainer = SoftPromptTrainer(cfg)
    trainer.set_base_model(_TinyLM(), _DummyTokenizer())
    if not (
        getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()  # type: ignore[attr-defined]
    ):
        # On non-mac machines we can only check that an explicit mps device errors.
        pass
    with pytest.raises(RuntimeError):
        trainer.train(_make_examples(2))


def test_train_empty_examples_raises(tmp_path: Path) -> None:
    cfg = TrainConfig(output_dir=tmp_path, n_epochs=1)
    trainer = SoftPromptTrainer(cfg)
    trainer.set_base_model(_TinyLM(), _DummyTokenizer())
    with pytest.raises(ValueError):
        trainer.train([])


@pytest.mark.slow
def test_train_one_epoch_cpu(tmp_path: Path) -> None:
    cfg = TrainConfig(
        n_prefix_tokens=4,
        batch_size=2,
        grad_accum_steps=1,
        n_epochs=1,
        max_seq_length=64,
        warmup_steps=0,
        output_dir=tmp_path,
        save_every_n_epochs=1,
        device="cpu",
        dtype="float32",
    )
    trainer = SoftPromptTrainer(cfg)
    base = _TinyLM(vocab_size=50, hidden_dim=16)
    base_params_before = {
        n: p.detach().clone() for n, p in base.named_parameters()
    }
    trainer.set_base_model(base, _DummyTokenizer(vocab_size=50))

    examples = _make_examples(4)
    result = trainer.train(examples)

    assert result.epochs_completed == 1
    assert result.artifact_path.exists()
    assert result.log_path.exists()
    assert torch.isfinite(torch.tensor(result.final_loss)).item()

    # Base model parameters should be frozen — unchanged after training.
    for name, p in base.named_parameters():
        assert torch.allclose(
            p.detach(), base_params_before[name]
        ), f"base param {name} changed during training (should be frozen)"
        # And explicitly: no grad accumulated on base params.
        assert p.grad is None or torch.all(p.grad == 0).item()


@pytest.mark.slow
def test_evaluate_returns_metrics(tmp_path: Path) -> None:
    cfg = TrainConfig(
        n_prefix_tokens=2,
        batch_size=2,
        n_epochs=1,
        max_seq_length=32,
        output_dir=tmp_path,
        device="cpu",
        dtype="float32",
    )
    trainer = SoftPromptTrainer(cfg)
    trainer.set_base_model(_TinyLM(vocab_size=50, hidden_dim=16), _DummyTokenizer(vocab_size=50))
    metrics = trainer.evaluate(_make_examples(2))
    assert metrics["n_examples"] == 2
    assert metrics["loss"] >= 0
    assert metrics["perplexity"] >= 1.0


def test_train_log_jsonl_format(tmp_path: Path) -> None:
    """A separate light-weight check that the log is JSONL with required fields."""
    cfg = TrainConfig(
        n_prefix_tokens=2,
        batch_size=2,
        grad_accum_steps=1,
        n_epochs=1,
        max_seq_length=32,
        output_dir=tmp_path,
        save_every_n_epochs=1,
        device="cpu",
        dtype="float32",
    )
    trainer = SoftPromptTrainer(cfg)
    trainer.set_base_model(_TinyLM(vocab_size=50, hidden_dim=16), _DummyTokenizer(vocab_size=50))
    trainer.train(_make_examples(2))

    log_path = tmp_path / "train.log"
    lines = [line for line in log_path.read_text().splitlines() if line.strip()]
    assert lines, "expected at least one training step log line"
    import json

    parsed = [json.loads(line) for line in lines]
    for row in parsed:
        assert {"step", "epoch", "loss", "lr"} <= row.keys()
