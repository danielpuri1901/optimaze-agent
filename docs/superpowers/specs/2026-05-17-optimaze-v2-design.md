# Optimaze v2 — Design Spec

**Date:** 2026-05-17
**Package:** `optimaze` (PyPI), bumping `0.3.2` → `0.4.0`
**Repo:** `/Users/danielpuri/Desktop/Optimization/gurobi optimisation agent/` (final GitHub name TBD before push)
**License:** MIT (fully open-source — removes existing license-key gating)

## 1. One-line pitch

A multi-agent system that auto-tunes Gurobi MIP solver runs by jointly proposing parameter configurations and lightweight formulation rewrites, using a soft-prompt-specialized proposer trained offline on MIPLIB trial data.

## 2. Problem & differentiator

Gurobi has ~50 tunable parameters and ships its own black-box parameter tuner (`grbtune`). What's missing:

1. **Structural reasoning.** `grbtune` is exhaustive search; it doesn't read the model. We use an LLM that takes problem features (sparsity, integrality, constraint-graph structure) into account when proposing configs.
2. **Cold-start priors.** New instances start from k-NN retrieval over previously-tuned MIPLIB instances — not from scratch.
3. **Joint param + formulation tuning.** We can also rewrite the user's Python source (aggregate constraints, eliminate redundant vars, add symmetry-breaking, tighten bounds) — `grbtune` only touches params.
4. **Auditable output.** Optional `--repo` commits the tuned config and any formulation diffs to the user's git repo as a branch/PR.
5. **Open-source + reproducible.** Pretrained artifacts ship in the wheel; no cloud service required.

## 3. Runtime topology

Two clearly-separated subsystems:

- **Offline (us, on training hardware):** harness runs trials on MIPLIB, builds the instance index, trains the soft prompt. Produces three artifacts shipped in the wheel.
- **Online (users, on their machine):** loads artifacts, runs the tuning loop against the user's model. No GPU required for inference (CPU Qwen, or `--llm anthropic`/`--llm openai` for hosted alternatives).

LLM backend is pluggable via an `LLMClient` protocol. Soft prompt applies only to `qwen-local`; hosted backends use a hard-prompt template with the same context.

## 4. Architecture (online)

```
user model (.mps or .py)
    │
    ▼
InstanceEmbedder ──► feature vector
    │
    ▼
InstanceIndex (faiss k-NN) ──► priors from similar historical instances
    │
    ▼
BanditProposer (Thompson sampling + LLM rationale)
    │
    ▼
TrialPool (warm Gurobi worker subprocesses)
    │
    ▼
PerfDiffer ──► updates bandit posterior, generates explanation
    │
    └──► loop until budget exhausted or convergence
    │
    ▼
Emit: best_config.json, tuning_report.md, trials.jsonl
Optional --repo: GitCommitter opens branch + PR
```

## 5. Architecture (offline)

```
MIPLIB instances (240 catalogued, tiered dev=10/ci=50/benchmark=180)
    │
    ▼
ActiveLearningHarness (Bayesian acquisition picks informative trials)
    │
    ├─► TrialPool ──► trial_outcomes.parquet
    └─► InstanceEmbedder ──► instance_index.faiss
            │
            ▼
        DatasetBuilder (turns outcomes into (features → config + rationale) pairs;
                         rationales labeled by Claude/GPT at training time)
            │
            ▼
        SoftPromptTrainer (PEFT prefix tuning over Qwen2.5-7B, ~20 tokens, ~80k params)
            │
            ▼
        optimaze_prefix.pt
```

## 6. Components

| Component | Module | Purpose | Key interface |
|---|---|---|---|
| Orchestrator | `core/orchestrator.py` | Drives online loop | `tune(model_path, budget) → TuningResult` |
| TrialStore | `core/trial_store.py` | Persistent trial record | `record`, `query`, `to_dataset` |
| ConfigSpace | `core/config_space.py` | Tunable params + ranges | `sample`, `nearby`, `serialize` |
| BanditProposer | `agents/proposer.py` | Picks next config | `propose(state) → (config, rationale)` |
| PerfDiffer | `agents/perf_differ.py` | Ranks + explains trials | `rank(trials) → ranking + rationale` |
| LLMClient | `agents/llm_client.py` | Backend protocol | `generate(prompt, prefix?) → str` |
| QwenLocalClient | `agents/llm_client.py` | Default backend (Qwen + soft prefix) | implements `LLMClient` |
| AnthropicClient | `agents/llm_client.py` | Hosted alternative | implements `LLMClient` |
| OpenAIClient | `agents/llm_client.py` | Hosted alternative | implements `LLMClient` |
| InstanceEmbedder | `features/instance_embedder.py` | Model → vector | `embed(model) → np.ndarray` |
| ConstraintGraphFeatures | `features/constraint_graph.py` | Spectral features | `features(model) → dict` |
| InstanceIndex | `retrieval/instance_index.py` | k-NN over faiss | `knn(vec, k) → results` |
| TrialPool | `trials/trial_pool.py` | Warm worker pool | `submit(model, config, timeout) → future` |
| ParamTrial | `trials/param_trial.py` | Param-only trial | trial primitive |
| FormulationTrial | `trials/formulation_trial.py` | Rewrite + run | trial primitive |
| ActiveLearner | `harness/active_learner.py` | Informative trial selection | `next_trials(budget) → list` |
| MIPLIBLoader | `harness/miplib_loader.py` | Catalog reader | `iter(tier) → instances` |
| EvalRunner | `harness/eval_runner.py` | Batch tier sweeps | `run(tier, configs) → outcomes` |
| SoftPromptModule | `training/soft_prompt.py` | PEFT prefix module | torch module |
| DatasetBuilder | `training/dataset_builder.py` | Outcomes → training pairs | `build() → HF Dataset` |
| SoftPromptTrainer | `training/train.py` | Trains the prefix | `train(dataset) → prefix.pt` |
| FormulationRewriter | `formulation/rewriter.py` | LLM-driven Python AST edits | `rewrite(source, suggestion) → new_source` |
| SafeFormulationEval | `formulation/safe_eval.py` | Sandboxed exec | subprocess + resource limits |
| GitCommitter | `integrations/git_committer.py` | `--repo` plumbing | branch, commit, optional PR |
| CLI | `cli.py` | User entry points | Typer app |

## 7. Config space

| Param | Type | Range | Notes |
|---|---|---|---|
| `Method` | int | 0..5 | Root LP method |
| `MIPFocus` | int | 0..3 | Feasibility vs. bound vs. balanced |
| `Cuts` | int | -1..3 | Cut aggressiveness |
| `Heuristics` | float | 0.0..1.0 | Heuristic effort |
| `Presolve` | int | -1..2 | Presolve aggressiveness |
| `Symmetry` | int | -1..2 | Symmetry detection |
| `VarBranch` | int | -1..3 | Branching strategy |
| `BranchDir` | int | -1..1 | Branch direction |
| `NodeMethod` | int | 0..2 | Node LP method |

~50k combinations. Factored posteriors (one per param dimension) for tractability; param interactions are a v0.5 problem.

## 8. Formulation rewrite types

Four named rewrite types in v1, picked by the LLM (not free-form code gen):

1. **Aggregate constraints** — merge redundant/dominated rows
2. **Eliminate redundant variables** — detect and remove unused or implied vars
3. **Add symmetry-breaking constraints** — when symmetric structure detected
4. **Tighten variable bounds** — substitute computed bounds where loose

Only fires when user passes `--model-source path/to/model.py`. Raw `.mps` input is param-only.

## 9. Bandit math

- Each config arm: Beta posterior over normalized speedup `r = clip(baseline_time / trial_time, 0, 5) / 5`
- Update: `α += r`, `β += (1 - r)` per trial
- Selection: Thompson sample `θ ~ Beta(α, β)` per arm, pick max
- For continuous-valued params (Heuristics float): GP posterior over the 1-D dimension
- Joint config space: factored (one posterior per param), combined when proposing
- LLM proposals injected with decaying probability ε (starts at 0.3) as "exploration" arms

## 10. Data flow

### Online — `optimaze tune model.mps --budget 600s`

1. CLI → Orchestrator
2. Load model; `InstanceEmbedder.embed` → vector
3. `InstanceIndex.knn(vec, k=5)` → 5 similar MIPLIB instances; pull top-3 configs each → 15 prior arms
4. Loop until budget exhausted or 5 trials without improvement:
   - `BanditProposer.propose` → (config, rationale)
   - `TrialPool.submit` → outcome
   - `TrialStore.record`
   - `PerfDiffer.rank` → updates posterior, generates explanation
5. Emit `./optimaze_out/{best_config.json, tuning_report.md, trials.jsonl}`
6. If `--repo`: open branch, commit diffs, optionally open PR

### Offline — `optimaze train-prefix --tier ci`

1. `MIPLIBLoader` iterates ci-tier instances
2. `InstanceEmbedder` embeds each → `InstanceIndex.add`
3. `ActiveLearner` schedules trials: initial LHS round (5 configs × 50 instances = 250 trials), then adaptive expansion
4. `TrialPool` runs trials in parallel → `trial_outcomes.parquet`
5. `DatasetBuilder` converts outcomes to training pairs; rationales labeled by `AnthropicClient` at training time only
6. `SoftPromptTrainer` trains 20-token prefix on frozen Qwen2.5-7B; saves to `artifacts/optimaze_prefix.pt`
7. Ship updated artifacts in next PyPI release

## 11. Error handling

| Failure | Detection | Response |
|---|---|---|
| Gurobi crash | Worker exit ≠ 0 | Record `status=ERROR`, treat as worst reward, continue |
| Trial timeout | `TimeLimit` + watchdog | Record termination state with `hit_time_limit=True` |
| Infeasible config | Gurobi `INF_OR_UNBD` | Mark arm invalid, skip |
| LLM failure | Exception | Fall back to pure bandit this round, log warning |
| Missing soft prefix | File not found | Warn, fall back to hard-prompt template |
| `--repo` push failure | Subprocess error | Save locally, print recovery instructions, don't fail tune |
| Invalid formulation rewrite | AST parse + smoke import | Discard, fall back to param-only |

## 12. Stopping criteria

1. Wall-clock budget exhausted (primary; default 10 min)
2. 5 consecutive trials without best-so-far improvement (secondary)
3. Bandit posterior entropy drop below threshold (tertiary)

User overrides: `--budget Xs`, `--max-trials N`.

## 13. Testing strategy

**Unit (every PR, <30s total):**
- `ConfigSpace` sampling + serialization
- `InstanceEmbedder` shape invariants
- `BanditProposer` posterior updates (golden inputs/outputs)
- `TrialStore` round-trip
- `LLMClient` mock conformance
- `FormulationRewriter` AST validity

**Integration (every PR, ~2 min, gated `pytest -m gurobi` when license available):**
- `TrialPool` lifecycle: 4 workers, 20 fake trials, clean shutdown
- Orchestrator on toy MIP (3 vars, 2 constraints) with mocked LLM
- End-to-end `optimaze tune` on one dev-tier instance with `--budget 60s` — must not regress vs. default

**ML eval (nightly / pre-release):**
- Tuning quality: ≥60% of ci-tier instances see ≥10% speedup vs. default
- Soft-prompt ablation: prefix must give ≥1.2x median speedup over no-prefix Qwen
- Cold-start kNN: % of held-out instances where retrieved config beats default
- vs. `grbtune`: equal-budget comparison; differentiate on first-trial quality and rationale, not raw exhaustive performance

**Reproducibility:** all randomness behind `--seed`; ML eval results checked into `reports/` tagged with artifact version.

## 14. Package layout

```
optimaze/
├── core/                    # orchestrator, trial store, config space
├── agents/                  # proposer, perf_differ, llm_client
├── features/                # instance_embedder, constraint_graph
├── retrieval/               # instance_index (faiss)
├── trials/                  # trial_pool, param_trial, formulation_trial
├── harness/                 # offline-only: active_learner, eval_runner
├── training/                # offline-only: soft_prompt, dataset_builder, train
├── formulation/             # rewriter, safe_eval
├── integrations/            # git_committer
├── artifacts/               # shipped in wheel
│   ├── optimaze_prefix.pt
│   ├── instance_index.faiss
│   └── trial_outcomes.parquet
├── cli.py
└── config.py
```

**Optional dependency groups:**
- `pip install optimaze` — base (Qwen CPU, Gurobi, faiss-cpu, torch CPU)
- `pip install optimaze[train]` — adds PEFT, datasets, accelerate
- `pip install optimaze[hosted-llm]` — adds anthropic, openai
- `pip install optimaze[gpu]` — adds faiss-gpu, torch GPU

## 15. Out of scope for v1

**Cut entirely from v1:**
- Multi-tenant cloud service (no optimaze.com server)
- Web UI (CLI only; Streamlit demo lives in `examples/`)
- Free-form formulation code generation (only 4 named rewrite types)
- GPU-accelerated harness (Gurobi doesn't benefit from GPU)
- Param interaction modeling (factored posteriors only)
- Distributed multi-machine training
- Real-time tuning of streaming problems
- Multiple base models (Qwen2.5-7B only)
- License-key gating (removed from v0.3)

**Punted to v0.2:**
- LoRA fine-tune swap-in (triggered when harness has ≥1k labeled trials)
- `examples/` walkthroughs
- HuggingFace Hub mirror of prefix artifact

**Punted to v0.5:**
- Param interaction modeling
- Free-form formulation rewrites
- User-side retraining (works but undocumented in v1)
- Streamlit demo
- GNN constraint-graph embeddings

## 16. Inherited from existing v0.3

Preserved from existing `optimaze` repo:
- Local Gurobi execution (user's license stays local — EULA-compliant pattern)
- `--repo` git-commit-improvements UX
- Package name on PyPI

Removed:
- License-key gating (`--key` flag)
- Cloud server dependency (`optimaze.com`)
- Single-agent design

## 17. Inputs available at design time

- `data/miplib_catalog.json` — 240 MIPLIB instances catalogued (10/50/180 tiers, all difficulty-medium except 6 hard, no easy tag)
- `data/baselines_dev.json` — Gurobi default baselines on 10 dev instances (10/10 ran; 7 optimal, 1 infeasible, 2 timeouts at 120s on `gen-ip054` and `markshare2`)
- `scripts/build_catalog.py` — reusable catalog builder
- `scripts/run_baseline.py --tier {dev|ci|benchmark}` — reusable baseline runner

## 18. Build order

Dependency-driven; pieces inside each phase are parallelizable.

**Phase 1 — Foundations**
- `config.py`, `core/config_space.py`
- `core/trial_store.py`
- `agents/llm_client.py` (protocol + Anthropic/OpenAI/Qwen stubs)
- repo scaffolding (`pyproject.toml`, package init, CI)

**Phase 2 — Trial execution**
- `trials/trial_pool.py` (warm Gurobi worker pool)
- `trials/param_trial.py`
- `features/instance_embedder.py` + `features/constraint_graph.py`

**Phase 3 — Retrieval + bandit**
- `retrieval/instance_index.py`
- `agents/proposer.py` (bandit math + LLM hybrid)
- `agents/perf_differ.py`

**Phase 4 — Orchestrator + CLI**
- `core/orchestrator.py`
- `cli.py` (`tune`, `eval`, `train-prefix` commands)
- `integrations/git_committer.py`

**Phase 5 — Offline pipeline**
- `harness/miplib_loader.py`
- `harness/active_learner.py`
- `harness/eval_runner.py`

**Phase 6 — Soft prompt training** *(gated on user confirmation)*
- `training/soft_prompt.py`
- `training/dataset_builder.py`
- `training/train.py`
- Actual training run on collected harness data → `optimaze_prefix.pt`

**Phase 7 — Formulation rewriting**
- `formulation/rewriter.py`
- `formulation/safe_eval.py`
- `trials/formulation_trial.py`

**Phase 8 — Polish + ship**
- README, examples
- ML eval reports
- PyPI release as `0.4.0`
