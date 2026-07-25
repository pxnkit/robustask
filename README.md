# RobustAsk

RobustAsk is an offline research framework for clarification when a user answer may be wrong.

Most clarification systems model a missing value and assume that asking reveals useful information. RobustAsk treats the answer as an observation from an uncertain channel. The controller estimates field values, user reliability, systematic confusion, and fatigue before it chooses whether to ask, rephrase, cross-check, use a deterministic verifier, act, or abstain.

The repository is designed for reproducible systems research. The default benchmark needs no API key, GPU, model download, or external dataset.

## Research status

This is a runnable research prototype with a paper scaffold. It is not presented as a completed paper result.

The built-in smoke run checks installation, policy behavior, metrics, plots, and artifact contracts. Its sample is intentionally small. A successful smoke criterion is evidence that the experiment is worth scaling, not evidence that the research claim is established.

The first frozen five-seed BookSafe study is reported in
[results/booksafe_5seed/README.md](results/booksafe_5seed/README.md). It
substantially reduced catastrophic errors in the configured synthetic test,
but missed the truthful-user non-inferiority margin. The recorded kill
criterion is therefore not met.

## What is implemented

- Exact discrete inference over task fields and terminal goals
- Beta reliability posteriors for each user-provided field
- Dirichlet-style categorical confusion counts
- A fatigue adjustment in reliability logit space
- Hard reliability updates after deterministic verification
- Fractional reliability updates when only user answers are available
- Robust value of sample information based on decision-risk reduction
- Typed actions for ask, rephrase, cross-check, tool, act, and abstain
- Six base user profiles and three held-out profile mixtures
- ToyLogic tasks with one, two, or three missing values
- BookSafe tasks with asymmetric and catastrophic parameter losses
- Eight comparison policies plus the RobustAsk controller
- Calibration, selective-risk, regret, burden, and bootstrap metrics
- Local adapters for Logic-Q style CSV and normalized clarification data
- Deterministic tests and a complete offline artifact pipeline

## Design boundary

The evaluator owns ground truth. A normal controller receives only:

- the public task schema
- priors and constraints
- observations emitted by an allowed interaction
- its current belief state
- the remaining interaction budget

It does not receive the simulator profile label, true field values, or oracle decision. Oracle policies are isolated by name and receive evaluator-only context that normal policies never see.

## Decision rule

For belief state $b$, the risk of stopping is

```math
R(b) = \min_d \mathbb{E}_{h \sim b}[L(d, h)]
```

For an information action $a$, RobustAsk scores a conservative decision-risk reduction

```math
\begin{aligned}
\operatorname{RVSI}(a) ={}&
\min_{\rho \in \mathcal{C}(b)}
\mathbb{E}_{o \mid a, \rho}
\left[R(b) - R(b^{a,o})\right] \\
&- c_{\text{burden}}(a)
- c_{\text{tool}}(a)
\end{aligned}
```

$\mathcal{C}(b)$ is a small grid drawn from the current Beta credible interval. Deterministic verification uses an exact observation model. The implementation optimizes expected decision loss rather than raw entropy reduction.

## Install

Python 3.11 or newer is required.

```bash
git clone https://github.com/pxnkit/robustask.git
cd robustask
python -m venv .venv
```

Activate the environment on Linux or macOS:

```bash
source .venv/bin/activate
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the project:

```bash
pip install -e ".[dev]"
```

## Run the offline smoke benchmark

```bash
python -m robustask.cli smoke --seed 13 --out artifacts/smoke
python -m robustask.cli inspect-run artifacts/smoke
```

The smoke command generates 100 tasks, evaluates six profiles and five policies, writes every required artifact, and fails if an artifact is missing. All nine policy implementations remain available to focused experiment configurations.

Expected files:

```text
artifacts/smoke/
  metrics.json
  metrics_by_profile.csv
  trajectories.jsonl
  calibration.csv
  summary.md
  catastrophic_error_by_profile.png
```

## Run focused experiments

```bash
python -m robustask.cli evaluate --config configs/toylogic.yaml --out artifacts/toylogic
python -m robustask.cli evaluate --config configs/booksafe.yaml --out artifacts/booksafe
```

Run the frozen five-seed BookSafe study:

```bash
python -m robustask.cli study-booksafe --config configs/booksafe_5seed.yaml --out artifacts/booksafe_5seed
python -m robustask.cli inspect-study artifacts/booksafe_5seed
```

This protocol compares all nine policies on 100 BookSafe tasks per seed. It
evaluates the three held-out profile mixtures plus a truthful control. The
runner writes a SHA-256 digest of the complete configuration before the first
evaluation starts, then reports seed-level metrics and paired bootstrap
intervals.

Prepare a local Logic-Q style dataset:

```bash
python -m robustask.cli prepare questbench --source PATH --out data/questbench
```

If the path has no recognized CSV, the adapter writes a manifest that clearly labels the generated fallback. It never downloads data unless download behavior is explicitly requested. Automatic download is not implemented in this release.

## Benchmarks

### ToyLogic

ToyLogic generates boolean constraint problems whose answer is a public function of one to three hidden fields. The benchmark isolates sequential acquisition behavior while keeping exact inference cheap enough for unit tests.

### BookSafe

BookSafe generates booking, refund, account update, medical intake, and form submission tasks. A wrong critical value can create catastrophic loss. Some fields support a deterministic verifier with a stated cost.

The tasks are synthetic. They are not operational medical, financial, or account-management systems.

## Simulated user channels

Base profiles:

- truthful
- unsure
- contradictory
- systematically mistaken
- overconfident
- fatigued

Held-out mixtures:

- fatigued and overconfident
- unsure and systematic
- contradictory and fatigued

Profile parameters live in YAML. Each episode receives a stable seed derived from the run seed, task identifier, profile, and policy.

## Policies

- `ActImmediatelyBaseline`
- `AskAllBaseline`
- `AskOnceMostUncertainBaseline`
- `EntropyGainTruthfulBaseline`
- `EVPIWithoutReliabilityBaseline`
- `StaticReliabilityBayesBaseline`
- `OracleReliabilityPolicy`
- `OracleFullInformationPolicy`
- `RobustAskController`

Every policy runs through the same simulator, belief boundary, loss function, and metric writer.

## Metrics

The evaluator reports:

- task success
- catastrophic error rate
- expected utility
- mean and median question count
- tool count and interaction burden
- abstention rate, precision, and recall
- regret against both oracle policies
- Brier score and negative log likelihood
- expected calibration error
- selective risk at multiple coverage levels
- per-profile breakdowns
- paired bootstrap confidence intervals

The summary evaluates the configured smoke kill criterion at a matched question budget. It also states whether the sample is statistically conclusive.

## Reproducibility

All stochastic components use explicit NumPy generators or stable derived seeds. Run configuration, seed, elapsed time, task count, and external-data status are recorded in `metrics.json`.

See [docs/reproducibility.md](docs/reproducibility.md) for extension instructions and artifact details.

## Scope and attribution

This repository does not claim to introduce clarification, value of information, false-premise correction, structured tool uncertainty, or user simulation. Its target is narrower: decisions under uncertain and changing answer reliability.

All code and built-in synthetic data in this repository were created for RobustAsk. External papers, datasets, figures, archives, and reference implementations are not bundled, copied, or required for the offline benchmark. Prior research is discussed as prior research in [paper/related_work.md](paper/related_work.md).

## Current limitations

- The task state is small and discrete
- Field posteriors are factorized before the public goal mapping
- Reliability and truth can be weakly identifiable without verification
- The fatigue model is intentionally simple
- Synthetic profiles are not validated against human interactions
- The optional language model backend renders actions but does not train a model
- The smoke benchmark is too small for a publication claim

## License

MIT
