# Contributing to optimaze

Thanks for taking a look. This file is the short version; see
[`docs/superpowers/specs/2026-05-17-optimaze-v2-design.md`](docs/superpowers/specs/2026-05-17-optimaze-v2-design.md)
for the full architectural picture before doing anything substantial.

## Setup

```bash
git clone https://github.com/danielpuri1901/optimaze-agent.git
cd optimaze-agent
pip install -e '.[dev,train,hosted-llm]'
```

You need a working Gurobi license to run anything under `@pytest.mark.gurobi`
or the integration tests. The unit tests mock Gurobi and run on a stock
Python install.

## Tests

The project uses three pytest markers, declared in `pyproject.toml`:

- `gurobi` — needs a working Gurobi license at import time
- `slow` — takes more than 5 seconds
- `gpu` — needs a CUDA device

```bash
# Fast unit tests only (the default working set)
pytest -m 'not gurobi and not slow and not gpu'

# Full unit suite
pytest tests/unit

# Integration smoke test (needs Gurobi)
pytest tests/integration -m gurobi
```

## Code style

`ruff` + `mypy` are the source of truth. Settings live in `pyproject.toml`:

```bash
ruff check src tests
ruff format --check src tests
mypy src
```

Line length is 100. We target Python 3.10+.

## Where things live

Use the spec (section 6, "Components" table) as the map. Quick pointers:

- Online loop: `src/optimaze/core/`, `src/optimaze/agents/`
- Trial execution: `src/optimaze/trials/`
- Retrieval + features: `src/optimaze/retrieval/`, `src/optimaze/features/`
- Offline harness / training: `src/optimaze/harness/`, `src/optimaze/training/`
- Formulation rewriting: `src/optimaze/formulation/`
- CLI: `src/optimaze/cli.py`
- Shipped artifacts (faiss index, soft prefix, trial outcomes): `src/optimaze/artifacts/`

## Conventions

- Don't add backwards-compat shims. v0.4.0 is the new baseline; prefer a
  simple breaking change to a layer of adapters.
- Add unit tests next to whatever you change. Integration tests should be
  gated by an appropriate marker.
- Don't introduce new top-level dependencies without weighing wheel size;
  hosted-LLM and training deps belong in their optional extras.
- Don't make up benchmark numbers in docs. Only quote artifacts that are
  checked in under `reports/` or `optimaze_out/`.
