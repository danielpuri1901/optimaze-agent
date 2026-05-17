# optimaze examples

Three runnable examples covering the typical ways to use the package. Each
script has a module docstring with details. All assume you're running from
the repo root.

| Script | What it shows | Network / API key |
|---|---|---|
| [`01_tune_mps.py`](01_tune_mps.py) | High-level `Orchestrator.tune()` on a MIPLIB dev-tier instance with no LLM (pure bandit). The simplest end-to-end path. | none |
| [`02_compare_baselines.py`](02_compare_baselines.py) | Lower-level `TrialPool` + `ConfigSpace` API: run Gurobi default vs. a hand-picked tuned config across three dev-tier instances; print a side-by-side table. | none |
| [`03_with_anthropic_llm.py`](03_with_anthropic_llm.py) | Same flow as `01` but with `build_client("anthropic")` wired in so the proposer adds LLM-driven creative arms. | `ANTHROPIC_API_KEY` |

## Running

```bash
# 1) Pure bandit — works offline once Gurobi is installed
python examples/01_tune_mps.py

# 2) Side-by-side comparison — also pure bandit
python examples/02_compare_baselines.py

# 3) With Anthropic LLM (needs optimaze[hosted-llm] + API key)
pip install 'optimaze[hosted-llm]'
export ANTHROPIC_API_KEY=sk-ant-...
python examples/03_with_anthropic_llm.py
```

All examples need a working Gurobi license on the local machine — Gurobi
runs in-process inside `TrialPool` workers.

## Output

Examples 01 and 03 write `best_config.json`, `tuning_report.md`, and
`trials.jsonl` to `./optimaze_out/` (or `./optimaze_out_anthropic/` for
example 03). Example 02 prints its comparison table to stdout and does not
write any files.
