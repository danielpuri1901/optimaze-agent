"""Typer-based command-line interface for optimaze."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import typer
from rich.console import Console

from optimaze import __version__
from optimaze.agents.llm_client import LLMError, build_client
from optimaze.config import OptimazeConfig
from optimaze.core.config_space import ConfigSpace
from optimaze.core.orchestrator import Orchestrator
from optimaze.core.trial_store import TrialStore
from optimaze.harness.eval_runner import EvalReport, EvalRunner
from optimaze.harness.index_builder import build_instance_index
from optimaze.harness.miplib_loader import MIPLIBLoader

app = typer.Typer(help="optimaze — AI agent that auto-tunes Gurobi MIP solver runs")
console = Console()


@app.command()
def tune(
    model_path: Path = typer.Argument(..., help="Path to .mps/.mps.gz model file"),
    repo: str | None = typer.Option(None, "--repo", help="Git repo URL to commit improvements to"),
    budget: int = typer.Option(600, "--budget", help="Wall-clock budget in seconds"),
    max_trials: int = typer.Option(50, "--max-trials"),
    backend: str = typer.Option(
        "qwen-local", "--llm", help="LLM backend: qwen-local | anthropic | openai"
    ),
    seed: int | None = typer.Option(None, "--seed"),
    output_dir: Path = typer.Option(Path("./optimaze_out"), "--output"),
    use_llm: bool = typer.Option(
        True, "--use-llm/--no-llm", help="Disable LLM-driven proposals (pure bandit)"
    ),
) -> None:
    """Tune Gurobi parameters for a single MIP instance."""
    if not model_path.exists():
        console.print(f"[red]error[/]: model file not found: {model_path}")
        raise typer.Exit(code=2)

    cfg = OptimazeConfig(
        llm_backend=backend,
        output_dir=output_dir,
        seed=seed,
    )

    llm_client = None
    if use_llm:
        try:
            llm_client = build_client(backend)
        except LLMError as exc:
            console.print(f"[yellow]warning[/]: LLM backend init failed ({exc}); falling back.")
            llm_client = None

    orchestrator = Orchestrator(config=cfg, llm_client=llm_client, console=console)

    try:
        result = orchestrator.tune(
            model_path,
            budget_seconds=budget,
            max_trials=max_trials,
            seed=seed,
        )
    except KeyboardInterrupt:
        console.print("[red]aborted by user[/]")
        raise typer.Exit(code=130) from None

    console.print(
        f"\n[bold green]done[/] — best solve_time={result.best_outcome.solve_time_s:.3f}s, "
        f"improvement={result.improvement_pct:.2f}%, stopped={result.stopped_reason}"
    )
    console.print(f"outputs written to [cyan]{output_dir}[/]")

    if repo:
        try:
            from optimaze.integrations.git_committer import CommitArtifacts, GitCommitter
        except Exception as exc:
            console.print(
                f"[yellow]warning[/]: GitCommitter unavailable ({exc}); "
                "skipping --repo commit step."
            )
        else:
            try:
                artifacts = CommitArtifacts(
                    best_config_json=output_dir / "best_config.json",
                    tuning_report_md=output_dir / "tuning_report.md",
                    trials_jsonl=output_dir / "trials.jsonl",
                )
                with GitCommitter(repo) as committer:
                    commit_result = committer.commit_artifacts(
                        artifacts,
                        instance_id=model_path.stem,
                        rationale_short=(result.rationale or "")[:200],
                    )
                if commit_result is not None and commit_result.pr_url:
                    console.print(f"opened PR: [cyan]{commit_result.pr_url}[/]")
                elif commit_result is not None and commit_result.pushed:
                    console.print(f"pushed branch [cyan]{commit_result.branch_name}[/]")
            except Exception as exc:
                console.print(f"[yellow]warning[/]: git commit failed: {exc}")


@app.command()
def eval(
    tier: str = typer.Option("dev", help="MIPLIB tier: dev | ci | benchmark"),
    catalog: Path = typer.Option(Path("data/miplib_catalog.json")),
    output: Path = typer.Option(Path("./eval_out")),
    budget_per_instance: int = typer.Option(120, "--budget-per-instance"),
) -> None:
    """Run a batch evaluation over a MIPLIB tier."""
    if not catalog.exists():
        console.print(f"[red]error[/]: catalog file not found: {catalog}")
        raise typer.Exit(code=2)

    output.mkdir(parents=True, exist_ok=True)

    loader = MIPLIBLoader(catalog)
    config_space = ConfigSpace()
    trial_store = TrialStore(path=output / "trial_store")
    eval_runner = EvalRunner(
        loader=loader,
        config_space=config_space,
        trial_store=trial_store,
        timeout_per_trial_s=float(budget_per_instance),
        log_dir=output / "logs",
    )

    try:
        report = eval_runner.run_tier(tier)
    except KeyboardInterrupt:
        console.print("[red]aborted by user[/]")
        raise typer.Exit(code=130) from None

    trial_store.flush()

    (output / "eval_report.json").write_text(json.dumps(asdict(report), indent=2, default=str))
    (output / "eval_report.md").write_text(_render_eval_md(report))

    console.print(
        f"\n[bold green]done[/] — tier={report.tier}, instances={report.n_instances}, "
        f"trials={report.n_trials}, median_speedup={report.median_speedup:.2f}x, "
        f"improved={report.pct_improved:.0%}, optimal={report.pct_optimal:.0%}"
    )
    console.print(f"report written to [cyan]{output}[/]")


def _render_eval_md(report: EvalReport) -> str:
    lines = [
        f"# optimaze eval report — tier `{report.tier}`",
        "",
        f"- instances: {report.n_instances}",
        f"- trials: {report.n_trials}",
        f"- median speedup: {report.median_speedup:.2f}x",
        f"- improved (>=10% faster): {report.pct_improved:.0%}",
        f"- solved to optimal: {report.pct_optimal:.0%}",
        "",
        "## Per-instance",
        "",
        "| instance | best speedup | baseline (s) | best (s) | trials |",
        "|---|---|---|---|---|",
    ]
    for name, d in sorted(report.per_instance.items()):
        bs = d.get("best_speedup")
        bt = d.get("baseline_time_s")
        be = d.get("best_time_s")
        nt = d.get("n_trials")
        bs_s = f"{bs:.2f}x" if isinstance(bs, (int, float)) else "—"
        bt_s = f"{bt:.3f}" if isinstance(bt, (int, float)) else "—"
        be_s = f"{be:.3f}" if isinstance(be, (int, float)) else "—"
        lines.append(f"| {name} | {bs_s} | {bt_s} | {be_s} | {nt} |")
    return "\n".join(lines) + "\n"


@app.command(name="build-index")
def build_index(
    tier: str | None = typer.Option(
        None, "--tier", help="MIPLIB tier to index: dev | ci | benchmark (default: all)"
    ),
    catalog: Path = typer.Option(Path("data/miplib_catalog.json")),
    index_dir: Path = typer.Option(Path("./optimaze_index"), "--index-dir"),
    normalizer: Path = typer.Option(Path("./optimaze_index/normalizer.npz"), "--normalizer"),
) -> None:
    """Build the k-NN retrieval index + feature normalizer from a MIPLIB catalog."""
    if not catalog.exists():
        console.print(f"[red]error[/]: catalog file not found: {catalog}")
        raise typer.Exit(code=2)

    loader = MIPLIBLoader(catalog)
    result = build_instance_index(
        loader,
        index_dir,
        normalizer,
        tier=tier,
        on_progress=lambda name: console.print(f"  embedding [dim]{name}[/]"),
    )
    console.print(
        f"\n[bold green]done[/] — indexed {result.n_instances} instances "
        f"(skipped {result.n_skipped})"
    )
    console.print(f"index:      [cyan]{result.index_dir}[/]")
    console.print(f"normalizer: [cyan]{result.normalizer_path}[/]")


@app.command()
def version() -> None:
    """Print the optimaze package version."""
    console.print(f"optimaze {__version__}")


if __name__ == "__main__":
    app()
