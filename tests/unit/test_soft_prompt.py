"""Unit tests for ``optimaze.training.soft_prompt``."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from optimaze.training.soft_prompt import SoftPromptModule, prepend_soft_prompt


class _FakeBaseModel(torch.nn.Module):
    """Minimal stand-in: just exposes get_input_embeddings()."""

    def __init__(self, vocab_size: int = 100, hidden_dim: int = 32) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, hidden_dim)

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.embed


def test_init_shape_and_trainable() -> None:
    sp = SoftPromptModule(n_prefix_tokens=4, hidden_dim=8)
    assert sp.prefix.shape == (4, 8)
    assert sp.prefix.requires_grad is True
    assert sp.n_params == 32
    trainable = [p for p in sp.parameters() if p.requires_grad]
    assert len(trainable) == 1


def test_init_with_provided_embeddings() -> None:
    init = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    sp = SoftPromptModule(n_prefix_tokens=3, hidden_dim=4, init_embeddings=init)
    assert torch.allclose(sp.prefix.detach(), init)


def test_init_rejects_bad_init_shape() -> None:
    with pytest.raises(ValueError):
        SoftPromptModule(
            n_prefix_tokens=3,
            hidden_dim=4,
            init_embeddings=torch.zeros(2, 4),
        )


def test_init_rejects_nonpositive() -> None:
    with pytest.raises(ValueError):
        SoftPromptModule(n_prefix_tokens=0, hidden_dim=4)
    with pytest.raises(ValueError):
        SoftPromptModule(n_prefix_tokens=4, hidden_dim=0)


def test_from_base_model_seeds_from_vocab() -> None:
    base = _FakeBaseModel(vocab_size=100, hidden_dim=32)
    sp = SoftPromptModule.from_base_model(base, n_prefix_tokens=5, seed=42)
    assert sp.prefix.shape == (5, 32)

    # Verify each prefix row equals SOME row of the embedding table.
    vocab = base.embed.weight.detach()
    for i in range(5):
        row = sp.prefix.detach()[i]
        match = (vocab == row).all(dim=1)
        assert bool(match.any()), f"prefix row {i} not found in vocab embeddings"


def test_from_base_model_is_seeded_deterministic() -> None:
    base = _FakeBaseModel(vocab_size=200, hidden_dim=16)
    a = SoftPromptModule.from_base_model(base, n_prefix_tokens=6, seed=11)
    b = SoftPromptModule.from_base_model(base, n_prefix_tokens=6, seed=11)
    assert torch.allclose(a.prefix.detach(), b.prefix.detach())


def test_from_base_model_rejects_missing_method() -> None:
    class _Bad(torch.nn.Module):
        pass

    with pytest.raises(ValueError):
        SoftPromptModule.from_base_model(_Bad(), n_prefix_tokens=4)


def test_forward_shape() -> None:
    sp = SoftPromptModule(n_prefix_tokens=4, hidden_dim=8)
    out = sp(3)
    assert out.shape == (3, 4, 8)
    # All three batch slots share the same underlying prefix.
    assert torch.allclose(out[0], out[1])


def test_forward_rejects_bad_batch() -> None:
    sp = SoftPromptModule(n_prefix_tokens=4, hidden_dim=8)
    with pytest.raises(ValueError):
        sp(0)


def test_prepend_soft_prompt_shapes() -> None:
    sp = SoftPromptModule(n_prefix_tokens=4, hidden_dim=8)
    embeds = torch.randn(2, 6, 8)
    mask = torch.ones(2, 6, dtype=torch.long)
    new_e, new_m = prepend_soft_prompt(embeds, sp, mask)
    assert new_e.shape == (2, 10, 8)
    assert new_m is not None
    assert new_m.shape == (2, 10)
    # Prefix mask must be all ones.
    assert torch.all(new_m[:, :4] == 1).item()
    # Original mask is preserved on the right.
    assert torch.all(new_m[:, 4:] == mask).item()


def test_prepend_soft_prompt_no_mask() -> None:
    sp = SoftPromptModule(n_prefix_tokens=2, hidden_dim=4)
    embeds = torch.randn(1, 3, 4)
    new_e, new_m = prepend_soft_prompt(embeds, sp, None)
    assert new_e.shape == (1, 5, 4)
    assert new_m is None


def test_prepend_soft_prompt_dtype_coerced() -> None:
    sp = SoftPromptModule(n_prefix_tokens=2, hidden_dim=4)
    embeds = torch.randn(1, 3, 4, dtype=torch.float64)
    new_e, _ = prepend_soft_prompt(embeds, sp, None)
    assert new_e.dtype == torch.float64


def test_prepend_soft_prompt_rejects_wrong_hidden() -> None:
    sp = SoftPromptModule(n_prefix_tokens=2, hidden_dim=8)
    embeds = torch.randn(1, 3, 4)
    with pytest.raises(ValueError):
        prepend_soft_prompt(embeds, sp, None)


def test_prepend_soft_prompt_rejects_non_3d() -> None:
    sp = SoftPromptModule(n_prefix_tokens=2, hidden_dim=4)
    with pytest.raises(ValueError):
        prepend_soft_prompt(torch.zeros(3, 4), sp, None)


def test_save_load_round_trip(tmp_path: Path) -> None:
    sp = SoftPromptModule(n_prefix_tokens=5, hidden_dim=16)
    # Mutate so init != save state.
    with torch.no_grad():
        sp.prefix.add_(1.5)
    target = tmp_path / "prefix.pt"
    sp.save(target)
    assert target.exists()
    meta = target.with_suffix(target.suffix + ".meta.json")
    assert meta.exists()

    restored = SoftPromptModule.load(target)
    assert restored.n_prefix_tokens == 5
    assert restored.hidden_dim == 16
    assert torch.allclose(restored.prefix.detach(), sp.prefix.detach())


def test_load_rejects_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        SoftPromptModule.load(tmp_path / "nope.pt")


def test_load_rejects_wrong_dim(tmp_path: Path) -> None:
    bad = tmp_path / "bad.pt"
    torch.save(torch.zeros(3, 4, 5), bad)
    with pytest.raises(ValueError):
        SoftPromptModule.load(bad)


def test_forward_grad_flows_to_prefix() -> None:
    sp = SoftPromptModule(n_prefix_tokens=2, hidden_dim=4)
    out = sp(3).sum()
    out.backward()
    assert sp.prefix.grad is not None
    assert torch.any(sp.prefix.grad != 0).item()
