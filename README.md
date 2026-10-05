# optimaze

optimaze tunes Gurobi parameters for a mixed-integer programming model.
It compares each trial with the default configuration and writes a report of the results.

[PyPI package](https://pypi.org/project/optimaze/) · [Source](https://github.com/danielpuri1901/optimaze-agent)

## Current scope

The repository version is 0.4.1.
The command accepts `.mps` and `.mps.gz` model files.
It tunes solver parameters; formulation rewriting is not connected to the command.

The proposer uses Thompson sampling, a method that selects trials from estimates updated by earlier results.
It can also use a nearest-neighbor index of model features when that index is available.
An optional language model proposes additional configurations.

Training code is included.
The trained soft-prompt artifact is not shipped.

## Install

```bash
pip install optimaze
```

Trials require a working Gurobi license.
Gurobi runs on your machine.

## Start without a language model

```bash
optimaze tune model.mps --no-llm --budget 60 --max-trials 10 --seed 42
```

This mode makes no language-model call and downloads no language model.
The default mode uses a local Qwen model and may download it if it is not cached.

Optional hosted backends use your Anthropic or OpenAI API key:

```bash
pip install 'optimaze[hosted-llm]'
optimaze tune model.mps --llm anthropic --budget 60 --max-trials 10
```

Hosted calls can incur charges.

## Tuning workflow

1. `InstanceEmbedder` extracts structural features from the model.
2. `InstanceIndex` retrieves priors from similar models when an index is configured.
3. `BanditProposer` selects a configuration with Thompson sampling and can add language-model proposals.
4. `TrialPool` runs configurations in Gurobi worker processes.
5. `PerfDiffer` compares outcomes with the baseline and updates the proposer.

The loop stops when its budget is spent or progress stalls.
The default Gurobi configuration is tried first.
Reports record the observed result; changes in parameters alone do not establish why a trial was faster.

## Library use

```python
from pathlib import Path
from optimaze.config import OptimazeConfig
from optimaze.core.orchestrator import Orchestrator

orchestrator = Orchestrator(config=OptimazeConfig(output_dir=Path("./optimaze_out")))
result = orchestrator.tune(Path("model.mps"), budget_seconds=60, max_trials=10, seed=42)
print(result.best_outcome.solve_time_s, result.improvement_pct)
```

Use the command's `--no-llm` route above when you want to avoid a model load.

## Output

The default output directory is `optimaze_out/`.

| File | Contents |
| --- | --- |
| `best_config.json` | The selected solver parameters. |
| `trials.jsonl` | Trial settings and measured outcomes. |
| `tuning_report.md` | Baseline comparison and an explanation of the selected configuration. |
| `logs/` | Gurobi trial logs. |

## Evidence

The earlier README records one four-trial smoke test on `markshare_4_0`, with the language model disabled and seed 42.
The default solve took 0.308 seconds; the selected configuration took 0.236 seconds.
The report gives a 23.32% improvement.

This is one recorded example, not a new run or a result across the full MIPLIB collection.
It does not establish a typical speedup or a comparison with Gurobi's own tuner.

The command also provides evaluation and index-building routes:

```bash
optimaze eval --help
optimaze build-index --help
```

## Development

```bash
pip install -e '.[dev]'
pytest
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for development guidance.
Older design documents describe planned features as well as implemented features.
Use the command and current source to determine what is available.

The offline pipeline lives under `optimaze.harness` and `optimaze.training`.
It builds trial datasets and an instance index, and includes prefix-training code.
The `train` extra installs its optional dependencies:

```bash
pip install 'optimaze[train]'
```

See the [design document](docs/superpowers/specs/2026-05-17-optimaze-v2-design.md) for the earlier architecture and roadmap.
Its release targets and benchmark goals are plans, not proof that the artifacts have shipped.

## Citation

```bibtex
@software{puri_optimaze_2026,
  author  = {Puri, Daniel},
  title   = {optimaze: parameter tuning for Gurobi MIP solvers},
  year    = {2026},
  version = {0.4.1},
  url     = {https://github.com/danielpuri1901/optimaze-agent}
}
```

## License

MIT.
See [`LICENSE`](LICENSE).
