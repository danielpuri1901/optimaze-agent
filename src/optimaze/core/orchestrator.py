"""Online tuning orchestrator.

Composes the phase 1-3 pieces (config space, trial pool, proposer, perf differ,
instance embedder, instance index) into the loop described in spec section 10.
"""

from __future__ import annotations

import contextlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from rich.console import Console

from optimaze.agents.llm_client import LLMClient, build_client
from optimaze.agents.perf_differ import PerfDiffer
from optimaze.agents.proposer import BanditProposer, Proposal
from optimaze.config import OptimazeConfig
from optimaze.core.config_space import ConfigSpace
from optimaze.core.trial_store import TrialOutcome, TrialStore
from optimaze.features.constraint_graph import extract_features_from_mps
from optimaze.features.instance_embedder import InstanceEmbedder
from optimaze.retrieval.instance_index import InstanceIndex, KNNResult
from optimaze.trials.param_trial import TrialSpec
from optimaze.trials.trial_pool import TrialPool

if TYPE_CHECKING:
    from concurrent.futures import Future


def _instance_id_from_path(path: Path) -> str:
    name = path.name
    for suffix in (".mps.gz", ".lp.gz", ".mps", ".lp", ".py"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


@dataclass
class TuningResult:
    best_config: dict[str, Any]
    best_outcome: TrialOutcome
    baseline_outcome: TrialOutcome | None
    improvement_pct: float
    rationale: str
    trials: list[TrialOutcome]
    stopped_reason: str


class Orchestrator:
    """Drives the online tuning loop end-to-end."""

    def __init__(
        self,
        config: OptimazeConfig | None = None,
        llm_client: LLMClient | None = None,
        instance_index: InstanceIndex | None = None,
        trial_store: TrialStore | None = None,
        *,
        console: Console | None = None,
        config_space: ConfigSpace | None = None,
        embedder: InstanceEmbedder | None = None,
        proposer: BanditProposer | None = None,
        perf_differ: PerfDiffer | None = None,
        trial_pool_factory: Any = None,
    ) -> None:
        self.config = config or OptimazeConfig()
        self.console = console or Console()
        self.config_space = config_space or ConfigSpace()

        self._llm_client = llm_client
        self._llm_client_resolved = llm_client is not None

        self.instance_index = instance_index if instance_index is not None else self._load_index()
        self.trial_store = trial_store if trial_store is not None else TrialStore()
        self.embedder = embedder or InstanceEmbedder(normalizer_path=self.config.normalizer_path)
        self.perf_differ = perf_differ or PerfDiffer(llm_client=self._llm_client)
        self.proposer = proposer or BanditProposer(
            self.config_space,
            llm_client=self._llm_client,
            rng=np.random.default_rng(self.config.seed),
        )
        self._trial_pool_factory = trial_pool_factory or TrialPool

    @property
    def llm_client(self) -> LLMClient | None:
        if self._llm_client_resolved:
            return self._llm_client
        try:
            self._llm_client = build_client(self.config.llm_backend)
        except Exception:
            self._llm_client = None
        self._llm_client_resolved = True
        return self._llm_client

    def _load_index(self) -> InstanceIndex:
        path = self.config.instance_index_path
        if path is not None:
            try:
                if Path(path).exists():
                    return InstanceIndex.load(Path(path))
            except Exception:
                pass
        return InstanceIndex()

    def _cold_start_priors(
        self,
        instance_id: str,
        instance_vec: np.ndarray,
        k: int = 5,
    ) -> tuple[list[KNNResult], list[dict[str, Any]]]:
        """Return (similar instances, prior configs) via k-NN over the index."""
        if len(self.instance_index) == 0:
            return [], []
        neighbors = self.instance_index.knn(instance_vec, k=k, exclude_id=instance_id)
        priors: list[dict[str, Any]] = []
        seen_hashes: set[str] = set()
        for n in neighbors:
            top = self.trial_store.best_for_instance(n.instance_id, k=3)
            for outcome in top:
                if outcome.config_hash in seen_hashes:
                    continue
                seen_hashes.add(outcome.config_hash)
                priors.append(dict(outcome.config))
        return neighbors, priors

    def _should_stop(
        self,
        trials: list[TrialOutcome],
        wall_elapsed_s: float,
        budget_s: float,
        max_trials: int,
    ) -> tuple[bool, str]:
        if wall_elapsed_s >= budget_s:
            return True, "budget"
        if len(trials) >= max_trials:
            return True, "max_trials"
        n_no_imp = self.config.convergence_no_improvement_count
        usable = [(i, t) for i, t in enumerate(trials) if t.error is None]
        if len(usable) >= n_no_imp + 1:
            best_idx, _ = min(usable, key=lambda it: it[1].solve_time_s)
            if (len(trials) - 1) - best_idx >= n_no_imp:
                return True, "no_improvement"
        return False, ""

    def tune(
        self,
        model_path: Path,
        *,
        budget_seconds: float | None = None,
        max_trials: int | None = None,
        seed: int | None = None,
        instance_id: str | None = None,
    ) -> TuningResult:
        model_path = Path(model_path)
        budget_s = float(
            budget_seconds if budget_seconds is not None else self.config.default_budget_seconds
        )
        max_n = int(max_trials if max_trials is not None else self.config.default_max_trials)
        effective_seed = seed if seed is not None else self.config.seed
        inst_id = instance_id or _instance_id_from_path(model_path)

        self.console.print(
            f"[bold]optimaze[/] tuning [cyan]{inst_id}[/] "
            f"(budget={budget_s:.0f}s, max_trials={max_n})"
        )

        features = extract_features_from_mps(model_path)
        instance_vec = self.embedder.embed(features)

        neighbors, priors = self._cold_start_priors(inst_id, instance_vec)
        self.console.print(
            f"[dim]cold-start: {len(neighbors)} neighbors, {len(priors)} prior configs[/]"
        )

        feature_dict = self._features_to_dict(features)
        state = self.proposer.initialize_state(
            instance_id=inst_id,
            instance_features=feature_dict,
            similar_instances=neighbors,
            prior_configs=priors,
        )

        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        log_dir = self.config.output_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        trial_timeout = float(self.config.default_trial_timeout_seconds)
        trials: list[TrialOutcome] = []
        baseline: TrialOutcome | None = None
        stopped_reason = "budget"

        pool = self._trial_pool_factory(n_workers=self.config.trial_pool_workers)
        wall_start = time.monotonic()
        try:
            while True:
                wall_elapsed = time.monotonic() - wall_start
                stop, reason = self._should_stop(trials, wall_elapsed, budget_s, max_n)
                if stop:
                    stopped_reason = reason
                    break

                proposal: Proposal = self.proposer.propose(state)
                spec = TrialSpec(
                    instance_id=inst_id,
                    model_path=model_path,
                    config=proposal.config,
                    timeout_s=trial_timeout,
                    seed=effective_seed,
                    rationale=proposal.rationale,
                )
                future: Future = pool.submit(spec)
                outcome = future.result()
                trials.append(outcome)
                self.trial_store.record(outcome)

                if baseline is None and proposal.source == "default":
                    baseline = outcome

                reward = self.perf_differ.compute_reward(outcome, baseline)
                with contextlib.suppress(KeyError):
                    self.proposer.update(state, proposal.arm_id, reward)

                self._log_trial(len(trials), proposal, outcome, reward)
        except KeyboardInterrupt:
            self.console.print("[yellow]interrupted; saving partial results...[/]")
            self._write_outputs(inst_id, trials, baseline, None)
            with contextlib.suppress(Exception):
                pool.shutdown(wait=False)
            raise
        finally:
            with contextlib.suppress(Exception):
                pool.shutdown(wait=True)

        if not trials:
            raise RuntimeError("tuning finished with zero trials")

        report = self.perf_differ.rank(trials, baseline=baseline)
        best_outcome = report.best
        improvement_pct = report.improvement_pct

        self._write_outputs(inst_id, trials, baseline, report)

        return TuningResult(
            best_config=dict(best_outcome.config),
            best_outcome=best_outcome,
            baseline_outcome=baseline,
            improvement_pct=improvement_pct,
            rationale=report.explanation,
            trials=trials,
            stopped_reason=stopped_reason,
        )

    def _log_trial(
        self,
        idx: int,
        proposal: Proposal,
        outcome: TrialOutcome,
        reward: float,
    ) -> None:
        tag = f"[{proposal.source}]"
        status = "ERR" if outcome.error else f"status={outcome.status}"
        self.console.print(
            f"  trial #{idx:>3} {tag:<18} "
            f"solve_time={outcome.solve_time_s:7.2f}s  "
            f"{status:<14} reward={reward:.3f}"
        )

    def _write_outputs(
        self,
        instance_id: str,
        trials: list[TrialOutcome],
        baseline: TrialOutcome | None,
        report: Any,
    ) -> None:
        out_dir = self.config.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        best = report.best if report is not None and trials else (trials[0] if trials else None)
        improvement = float(report.improvement_pct) if report is not None else 0.0

        if best is not None:
            best_payload = {
                "instance_id": instance_id,
                "config": dict(best.config),
                "solve_time_s": best.solve_time_s,
                "improvement_pct": improvement,
                "baseline_solve_time_s": baseline.solve_time_s if baseline else None,
            }
            (out_dir / "best_config.json").write_text(json.dumps(best_payload, indent=2))

        trials_path = out_dir / "trials.jsonl"
        with trials_path.open("w", encoding="utf-8") as f:
            for t in trials:
                f.write(json.dumps(_outcome_to_jsonl(t)) + "\n")

        (out_dir / "tuning_report.md").write_text(
            _build_report_md(instance_id, trials, baseline, best, improvement, report)
        )

    @staticmethod
    def _features_to_dict(features: Any) -> dict[str, Any]:
        if hasattr(features, "__dict__"):
            return {k: v for k, v in features.__dict__.items() if not k.startswith("_")}
        try:
            from dataclasses import asdict

            return asdict(features)
        except Exception:
            return {}


def _outcome_to_jsonl(o: TrialOutcome) -> dict[str, Any]:
    started = o.started_at
    if isinstance(started, datetime):
        if started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
        started_iso = started.isoformat()
    else:
        started_iso = str(started)
    return {
        "trial_id": o.trial_id,
        "instance_id": o.instance_id,
        "config": o.config,
        "config_hash": o.config_hash,
        "solve_time_s": o.solve_time_s,
        "objective": o.objective,
        "gap": o.gap,
        "bb_nodes": o.bb_nodes,
        "status": o.status,
        "hit_time_limit": o.hit_time_limit,
        "error": o.error,
        "started_at": started_iso,
        "duration_wall_s": o.duration_wall_s,
        "rationale": o.rationale,
    }


def _build_report_md(
    instance_id: str,
    trials: list[TrialOutcome],
    baseline: TrialOutcome | None,
    best: TrialOutcome | None,
    improvement_pct: float,
    report: Any,
) -> str:
    lines: list[str] = []
    lines.append(f"# optimaze tuning report — {instance_id}")
    lines.append("")
    lines.append(f"- trials: {len(trials)}")
    if baseline is not None:
        lines.append(f"- baseline solve_time: {baseline.solve_time_s:.3f}s")
    if best is not None:
        lines.append(f"- best solve_time: {best.solve_time_s:.3f}s")
        lines.append(f"- improvement: {improvement_pct:.2f}%")
        lines.append("")
        lines.append("## Best config")
        for k, v in sorted(best.config.items()):
            lines.append(f"- `{k}` = {v}")
    if report is not None and getattr(report, "explanation", None):
        lines.append("")
        lines.append("## Rationale")
        lines.append(str(report.explanation))
    lines.append("")
    lines.append("## Trial log")
    for i, t in enumerate(trials, start=1):
        status = f"err={t.error}" if t.error else f"status={t.status}"
        lines.append(f"{i}. {t.solve_time_s:.3f}s  {status}  {t.rationale or ''}")
    lines.append("")
    return "\n".join(lines)


__all__ = ["Orchestrator", "TuningResult"]
