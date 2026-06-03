"""Unit tests for ``optimaze.cli``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from optimaze import cli as cli_mod
from optimaze.core.trial_store import TrialOutcome
from optimaze.harness.eval_runner import EvalReport

runner = CliRunner()


@dataclass
class _FakeResult:
    best_config: dict[str, Any]
    best_outcome: TrialOutcome
    baseline_outcome: TrialOutcome | None
    improvement_pct: float
    rationale: str
    trials: list[TrialOutcome]
    stopped_reason: str


def _fake_outcome() -> TrialOutcome:
    from datetime import datetime, timezone

    return TrialOutcome(
        trial_id="t1",
        instance_id="toy",
        config={"Method": 1},
        config_hash="h",
        solve_time_s=0.5,
        objective=1.0,
        gap=0.0,
        bb_nodes=1,
        status=2,
        hit_time_limit=False,
        error=None,
        started_at=datetime.now(timezone.utc),
        duration_wall_s=0.5,
        log_path=None,
        rationale=None,
    )


class _FakeOrch:
    last_init_kwargs: dict[str, Any] = {}

    def __init__(self, **kwargs: Any) -> None:
        type(self).last_init_kwargs = kwargs
        self.kwargs = kwargs

    def tune(self, model_path: Path, **kwargs: Any) -> _FakeResult:
        out = _fake_outcome()
        return _FakeResult(
            best_config=dict(out.config),
            best_outcome=out,
            baseline_outcome=out,
            improvement_pct=42.0,
            rationale="ok",
            trials=[out],
            stopped_reason="max_trials",
        )


def test_version_prints_version() -> None:
    result = runner.invoke(cli_mod.app, ["version"])
    assert result.exit_code == 0
    assert "0.4.1" in result.stdout


def test_eval_missing_catalog(tmp_path: Path) -> None:
    missing = tmp_path / "nope.json"
    result = runner.invoke(
        cli_mod.app,
        ["eval", "--catalog", str(missing), "--output", str(tmp_path / "out")],
    )
    assert result.exit_code == 2
    assert "not found" in result.stdout.lower()


def test_eval_writes_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = tmp_path / "catalog.json"
    catalog.write_text("[]")
    out = tmp_path / "evalout"

    captured: dict[str, Any] = {}

    class _FakeLoader:
        def __init__(self, catalog_path: Path) -> None:
            captured["catalog"] = catalog_path

    class _FakeRunner:
        def __init__(self, **kwargs: Any) -> None:
            captured["runner_kwargs"] = kwargs

        def run_tier(self, tier: str, **kwargs: Any) -> EvalReport:
            captured["tier"] = tier
            return EvalReport(
                tier=tier,
                n_instances=2,
                n_trials=8,
                median_speedup=1.35,
                pct_improved=0.5,
                pct_optimal=1.0,
                per_instance={
                    "a": {
                        "best_speedup": 1.6,
                        "n_trials": 4,
                        "baseline_time_s": 1.0,
                        "best_time_s": 0.625,
                        "best_status": 2,
                    },
                    "b": {
                        "best_speedup": 1.1,
                        "n_trials": 4,
                        "baseline_time_s": 2.0,
                        "best_time_s": 1.8,
                        "best_status": 2,
                    },
                },
            )

    monkeypatch.setattr(cli_mod, "MIPLIBLoader", _FakeLoader)
    monkeypatch.setattr(cli_mod, "EvalRunner", _FakeRunner)

    result = runner.invoke(
        cli_mod.app,
        [
            "eval",
            "--tier",
            "ci",
            "--catalog",
            str(catalog),
            "--output",
            str(out),
            "--budget-per-instance",
            "30",
        ],
    )

    assert result.exit_code == 0, result.stdout
    # ran the requested tier
    assert captured["tier"] == "ci"
    # --budget-per-instance is wired to the runner's per-trial timeout
    assert captured["runner_kwargs"].get("timeout_per_trial_s") == 30
    # machine-readable report serialized to disk
    report_json = out / "eval_report.json"
    assert report_json.exists()
    data = json.loads(report_json.read_text())
    assert data["tier"] == "ci"
    assert data["n_instances"] == 2
    assert data["median_speedup"] == 1.35
    assert data["per_instance"]["a"]["best_speedup"] == 1.6
    # human-readable summary too
    assert (out / "eval_report.md").exists()


def test_tune_missing_model(tmp_path: Path) -> None:
    missing = tmp_path / "nope.mps"
    result = runner.invoke(cli_mod.app, ["tune", str(missing)])
    assert result.exit_code == 2
    assert "not found" in result.stdout.lower()


def test_tune_runs_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "toy.mps"
    model.write_text("dummy")
    monkeypatch.setattr(cli_mod, "Orchestrator", _FakeOrch)
    monkeypatch.setattr(cli_mod, "build_client", lambda backend, **kw: _StubLLM())

    result = runner.invoke(
        cli_mod.app,
        [
            "tune",
            str(model),
            "--budget",
            "10",
            "--max-trials",
            "2",
            "--output",
            str(tmp_path / "out"),
            "--llm",
            "anthropic",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "done" in result.stdout
    # llm_client was passed in because --use-llm defaults to True.
    assert _FakeOrch.last_init_kwargs.get("llm_client") is not None


def test_tune_no_llm_flag_disables_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "toy.mps"
    model.write_text("dummy")
    monkeypatch.setattr(cli_mod, "Orchestrator", _FakeOrch)

    called = {"build": 0}

    def _build(backend: str, **kw: Any) -> Any:
        called["build"] += 1
        return _StubLLM()

    monkeypatch.setattr(cli_mod, "build_client", _build)

    result = runner.invoke(
        cli_mod.app,
        [
            "tune",
            str(model),
            "--no-llm",
            "--output",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 0
    assert _FakeOrch.last_init_kwargs.get("llm_client") is None
    assert called["build"] == 0


def test_tune_repo_failure_is_graceful(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A git failure during --repo must degrade to a warning, not crash the tune
    # (and must not hit the network in unit tests).
    import optimaze.integrations.git_committer as gc_mod

    model = tmp_path / "toy.mps"
    model.write_text("dummy")
    monkeypatch.setattr(cli_mod, "Orchestrator", _FakeOrch)

    class _BoomCommitter:
        def __init__(self, repo_url: str, **kwargs: Any) -> None: ...

        def __enter__(self) -> "_BoomCommitter":
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def commit_artifacts(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("git exploded")

    monkeypatch.setattr(gc_mod, "GitCommitter", _BoomCommitter)

    result = runner.invoke(
        cli_mod.app,
        [
            "tune",
            str(model),
            "--no-llm",
            "--repo",
            "git@example.com:foo/bar.git",
            "--output",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 0
    assert "git commit failed" in result.stdout


def test_tune_repo_invokes_commit_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --repo must call the real GitCommitter API (commit_artifacts), not the
    # non-existent commit_tuning_result, which silently no-op'd via the warning path.
    import optimaze.integrations.git_committer as gc_mod

    model = tmp_path / "toy.mps"
    model.write_text("dummy")
    monkeypatch.setattr(cli_mod, "Orchestrator", _FakeOrch)

    calls: dict[str, Any] = {}

    class _FakeCommitter:
        def __init__(self, repo_url: str, **kwargs: Any) -> None:
            calls["repo"] = repo_url

        def __enter__(self) -> "_FakeCommitter":
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def commit_artifacts(
            self, artifacts: Any, instance_id: str, rationale_short: str
        ) -> None:
            calls["instance_id"] = instance_id
            calls["artifacts"] = artifacts
            calls["rationale"] = rationale_short

    monkeypatch.setattr(gc_mod, "GitCommitter", _FakeCommitter)

    result = runner.invoke(
        cli_mod.app,
        [
            "tune",
            str(model),
            "--no-llm",
            "--repo",
            "git@example.com:foo/bar.git",
            "--output",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert calls.get("repo") == "git@example.com:foo/bar.git"
    assert calls.get("instance_id") == "toy"
    assert calls["artifacts"].best_config_json.name == "best_config.json"
    assert calls["artifacts"].trials_jsonl.name == "trials.jsonl"


def test_build_index_missing_catalog(tmp_path: Path) -> None:
    result = runner.invoke(
        cli_mod.app, ["build-index", "--catalog", str(tmp_path / "nope.json")]
    )
    assert result.exit_code == 2
    assert "not found" in result.stdout.lower()


def test_build_index_invokes_builder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from optimaze.harness.index_builder import IndexBuildResult

    catalog = tmp_path / "catalog.json"
    catalog.write_text("[]")
    captured: dict[str, Any] = {}

    class _FakeLoader:
        def __init__(self, catalog_path: Path) -> None:
            captured["catalog"] = catalog_path

    def _fake_build(
        loader: Any, index_dir: Any, normalizer: Any, *, tier: Any = None, **kwargs: Any
    ) -> IndexBuildResult:
        captured["tier"] = tier
        captured["index_dir"] = index_dir
        return IndexBuildResult(
            n_instances=5,
            n_skipped=1,
            index_dir=Path(index_dir),
            normalizer_path=Path(normalizer),
        )

    monkeypatch.setattr(cli_mod, "MIPLIBLoader", _FakeLoader)
    monkeypatch.setattr(cli_mod, "build_instance_index", _fake_build)

    result = runner.invoke(
        cli_mod.app,
        [
            "build-index",
            "--tier",
            "dev",
            "--catalog",
            str(catalog),
            "--index-dir",
            str(tmp_path / "idx"),
            "--normalizer",
            str(tmp_path / "n.npz"),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert captured["tier"] == "dev"
    assert "indexed 5" in result.stdout


class _StubLLM:
    name = "stub"
    supports_soft_prefix = False

    def generate(self, *args: Any, **kwargs: Any) -> str:  # pragma: no cover
        return "{}"
