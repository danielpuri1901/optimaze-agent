# Changelog

All notable changes to `optimaze` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned for v0.4.2
- Ship the trained soft-prompt artifact `optimaze_prefix.pt` in the wheel.
- ML-eval report: tuning quality on the ci-tier (50 MIPLIB instances), with
  soft-prompt ablation vs. hard-prompt fallback.
- Polish `formulation_trial` and plumb it through the CLI behind
  `--model-source` for `.py` Gurobi models.

## [0.4.1] - 2026-06-03

### Added
- `optimaze eval` is implemented — runs the active-learning harness over a
  MIPLIB tier and writes `eval_report.{json,md}` (was a Phase-5 stub).
- `optimaze build-index` — builds the faiss retrieval index and fits/saves the
  feature normalizer from a MIPLIB catalog.

### Fixed
- Solve time is measured with the harness's own wall clock instead of
  `model.Runtime`, which diverged from real elapsed time under system load
  (observed: 110s reported for an 8.9s solve).
- Trial-pool watchdog no longer kills jobs merely queued behind a slow trial;
  per-job deadlines start when a job runs, and jobs orphaned by a worker kill
  are re-queued.
- `--repo` calls the real `GitCommitter.commit_artifacts` (previously a
  non-existent method, so the feature silently no-op'd).
- The instance embedder loads the fitted normalizer, so k-NN retrieval is no
  longer dominated by raw instance size.

### Changed
- README leads with the multi-agent loop framing; fixed stale repo URLs.

### Planned for v0.5
- Four named formulation rewrites (aggregate constraints, eliminate
  redundant vars, symmetry-breaking, tighten bounds), surfaced via the CLI.
- Param interaction modelling beyond factored Beta posteriors.

## [0.4.0] - 2026-05-18

Full rewrite. The v0.3.x line was a single-agent code-rewriter that called a
hosted cloud service and was gated behind a license key; v0.4.0 is an
entirely different product. Old `--key`, `OPTIMAZE_KEY`, and `optimaze.com`
plumbing is removed. The package is now fully MIT and runs end-to-end on the
user's machine (Gurobi license stays local; no cloud round-trip).

### Added
- **Multi-agent architecture** under `optimaze.core` and `optimaze.agents`:
  - `Orchestrator` drives the online tuning loop.
  - `BanditProposer` does Thompson sampling over factored Beta posteriors
    on a 9-parameter Gurobi config space, with optional LLM-driven creative
    arms.
  - `TrialPool` runs trials in a pool of warm Gurobi worker subprocesses
    (4 workers by default).
  - `PerfDiffer` ranks trials, updates posteriors, and emits an
    auditable rationale comparing the best config to baseline + runner-up.
- **MIPLIB-backed retrieval** via k-NN over 24-dimensional instance
  embeddings (`features/instance_embedder.py`,
  `retrieval/instance_index.py`). Cold-start uses the top-k similar
  instances from the shipped index to seed prior arms.
- **Pluggable LLM backend** via the `LLMClient` protocol
  (`agents/llm_client.py`): `QwenLocalClient` (default), `AnthropicClient`,
  `OpenAIClient`. `--no-llm` runs pure bandit, no model load, no API key.
- **MIPLIB harness** under `optimaze.harness`: `MIPLIBLoader`,
  `ActiveLearner`, `EvalRunner`. Catalogues 240 MIPLIB 2017 instances in
  three tiers (dev=10, ci=50, benchmark=180).
- **Soft-prompt training pipeline** under `optimaze.training`:
  `SoftPromptModule`, `DatasetBuilder`, `SoftPromptTrainer`. PEFT prefix
  tuning over Qwen2.5-7B (~20 tokens, ~80k params). Code ships in 0.4.0;
  trained artifact lands in 0.4.1.
- **Formulation rewriting** primitives under `optimaze.formulation`:
  `FormulationRewriter`, `SafeFormulationEval`,
  `trials/formulation_trial.py`. Modules are in-tree; CLI surfacing lands
  in v0.5.
- **CLI** (`optimaze.cli`) built on Typer: `tune`, `eval`, `version`.
- **Outputs** written to `./optimaze_out/`: `best_config.json`,
  `tuning_report.md`, `trials.jsonl`, `logs/`.
- 227 unit tests covering config space, trial store, proposer, trial pool,
  instance index, embedder, LLM client conformance, and orchestrator
  end-to-end with mocked Gurobi.

### Preserved from v0.3
- Local Gurobi execution (user's license stays local — EULA-compliant
  pattern).
- `--repo` git-commit-improvements UX (now via `integrations/git_committer.py`).
- PyPI package name (`optimaze`).

### Removed
- **License-key gating.** `--key` flag and `OPTIMAZE_KEY` env var are gone.
  Package is fully MIT open-source.
- **Cloud service dependency.** `OPTIMAZE_SERVER` env var, `optimaze.com`
  endpoint, log-shipping, and remote code generation are all removed.
- **Single-agent code rewriter.** The old `LLMAdvisor` /
  `RuleBasedDecision` / `ImprovementCatalog` stack is superseded by the
  multi-agent bandit + retrieval design (see
  `docs/superpowers/specs/2026-05-17-optimaze-v2-design.md`).
- **`optimize` subcommand.** Replaced by `optimaze tune`.

### Known limitations
- The trained soft-prompt artifact (`optimaze_prefix.pt`) is not yet
  shipped. v0.4.0 ships with a hard-prompt fallback in `BanditProposer` and
  `QwenLocalClient` that degrades cleanly when the prefix file is absent.
  The artifact ships in v0.4.1.
- Formulation rewriting modules are present but the CLI path is param-only
  in v0.4.0 (raw `.mps` / `.mps.gz` input).
- Param posteriors are factored (one Beta per dim); interactions are a v0.5
  problem.

## [0.3.2] - 2025-02

Last release of the v0.3 line. Single-agent code rewriter that uploaded
solver logs to a hosted service, generated Python source-code diffs (big-M
tightening, symmetry breaking, valid inequalities, branching priorities,
warm starting, lazy constraints, solver parameters), and committed them to
the user's git repo. Gated behind `--key` / `OPTIMAZE_KEY`. EULA-compliant
split (Gurobi local; log analysis and code generation cloud-side). Now
superseded by the v0.4 multi-agent rewrite.

## [0.3.1] - 2025-02

Bug fixes to the v0.3 hosted-service code path.

## [0.3.0] - 2025-02

Initial PyPI release. Cloud-backed single-agent code rewriter. License-key
gated.
