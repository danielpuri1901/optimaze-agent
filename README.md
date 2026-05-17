# Optimaze

**AI agent that auto-tunes Gurobi MIP solver runs.**

[![PyPI](https://img.shields.io/pypi/v/optimaze)](https://pypi.org/project/optimaze/)
![Python](https://img.shields.io/badge/python-3.10+-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Optimaze is a multi-agent system that jointly proposes Gurobi parameter configurations and lightweight formulation rewrites, using a soft-prompt-specialized proposer trained offline on MIPLIB benchmark data. Pretrained artifacts ship with the package — no GPU required for inference.

## Install

```bash
pip install optimaze
```

For training the soft-prompt model yourself: `pip install optimaze[train]`.
For Anthropic/OpenAI backends: `pip install optimaze[hosted-llm]`.

## Quick start

```bash
# Tune a raw MPS file (parameter tuning only)
optimaze tune model.mps --budget 600

# Tune a Python Gurobi model (param + formulation rewriting)
optimaze tune model.py --budget 600

# Push improvements as a PR to your repo
optimaze tune model.py --repo https://github.com/you/repo
```

## How it works

1. **Embed your model** — extract structural features (sparsity, integrality, constraint graph)
2. **Retrieve priors** — k-NN lookup over historical MIPLIB instances; reuse what worked on similar problems
3. **Bandit + LLM proposer** — Thompson sampling explores the config space; Qwen2.5-7B with a trained soft prompt adds structural reasoning
4. **Trial pool** — warm Gurobi worker subprocesses run trials in parallel
5. **Rank and explain** — best config selected; rationale generated; optional git commit

## Architecture

See [docs/superpowers/specs/](docs/superpowers/specs/) for the full design spec.

## License

MIT.
