# Reproducibility guide

## Environment

Use Python 3.11 or newer on CPU.

```bash
python -m venv .venv
```

Linux or macOS:

```bash
source .venv/bin/activate
pip install -e ".[dev]"
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Acceptance commands

```bash
pytest -q
python -m robustask.cli smoke --seed 13 --out artifacts/smoke
python -m robustask.cli inspect-run artifacts/smoke
```

## Focused runs

```bash
python -m robustask.cli evaluate --config configs/toylogic.yaml --out artifacts/toylogic
python -m robustask.cli evaluate --config configs/booksafe.yaml --out artifacts/booksafe
```

## Seed policy

The run seed initializes process-level Python and NumPy generators. Episode seeds are derived with BLAKE2s from:

- run seed
- task identifier
- profile name
- policy name

Python's process-randomized `hash` function is not used.

## Artifact format

`metrics.json` contains run metadata, aggregate policy metrics, selective risk, oracle regret, and the kill-criterion calculation.

`metrics_by_profile.csv` contains policy and profile slices.

`trajectories.jsonl` records actions, allowed observations, posterior risk, and goal beliefs.

`calibration.csv` contains binned field-confidence calibration.

`summary.md` is a human-readable report.

`catastrophic_error_by_profile.png` compares selected policies.

## Add a user profile

1. Add a parameter mapping in `robustask/simulators.py`
2. Add the same profile parameters to the experiment YAML when tuning them
3. Add the profile name to the configured profile list
4. Mark it as held out only if thresholds were not tuned on it
5. Add a deterministic profile test

The simulator may use the private profile name. Observations must never contain it.

## Add a benchmark

1. Generate `TaskInstance` values with public `TaskSpec` and private `HiddenState`
2. Define a complete goal table over public field domains
3. Define terminal actions and an explicit loss matrix
4. Mark critical fields and optional verifiers
5. Add the generator to `build_tasks`
6. Add a small test for inference and loss behavior
7. Document whether data is generated, local, or downloaded

## External data policy

The required benchmark never downloads external data. Optional adapters take explicit local paths. A missing path must produce either a labeled generated fallback or a clear error.
