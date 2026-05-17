"""Typer-based command-line interface for optimaze."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from optimaze import __version__
from optimaze.agents.llm_client import LLMError, build_client
from optimaze.config import OptimazeConfig
from optimaze.core.orchestrator import Orchestrator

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
            from optimaze.integrations.git_committer import GitCommitter  # type: ignore
        except Exception as exc:
            console.print(
                f"[yellow]warning[/]: GitCommitter unavailable ({exc}); "
                "skipping --repo commit step."
            )
        else:
            try:
                GitCommitter(repo).commit_tuning_result(result, output_dir)
            except Exception as exc:
                console.print(f"[yellow]warning[/]: git commit failed: {exc}")


@app.command()
def eval(
    tier: str = typer.Option("dev", help="MIPLIB tier: dev | ci | benchmark"),
    catalog: Path = typer.Option(Path("data/miplib_catalog.json")),
    output: Path = typer.Option(Path("./eval_out")),
    budget_per_instance: int = typer.Option(120, "--budget-per-instance"),
) -> None:
    """Run a batch evaluation over a MIPLIB tier (Phase 5)."""
    # TODO(phase-5): full offline harness lives in optimaze.harness.eval_runner.
    _ = (tier, catalog, output, budget_per_instance)
    console.print("eval is built in Phase 5")
    raise typer.Exit(code=1)


@app.command()
def version() -> None:
    """Print the optimaze package version."""
    console.print(f"optimaze {__version__}")


if __name__ == "__main__":
    app()
