# Related work and positioning

## Missing information in reasoning

[QuestBench](https://arxiv.org/abs/2503.22674) formalizes underspecified reasoning as constraint satisfaction with missing assignments and evaluates whether a model selects a sufficient question. Its main setting focuses on tasks solvable with at most one question. RobustAsk uses small symbolic tasks to study a different variable: whether the answer channel itself is trustworthy across multiple turns.

## Information-driven interaction learning

[InfoPO](https://arxiv.org/abs/2603.00656) assigns turn-level information credit by measuring how feedback changes a policy's next-action distribution relative to a masked-feedback counterfactual. RobustAsk does not implement that training method. It is an inference-time Bayesian controller whose objective is expected decision-loss reduction under uncertain answer reliability.

## Value of information clarification

Expected value of information has a long history in decision analysis. [Rao and Daumé](https://arxiv.org/abs/1805.04655) use a neural expected value of perfect information idea to rank clarification questions. A recent [value of information framework for human-agent communication](https://arxiv.org/abs/2601.06407) weighs expected utility gains against user cost.

RobustAsk uses decision-risk reduction rather than claiming a new origin for value of information. Its additional concern is channel uncertainty. A response can be wrong, systematically transformed, or less reliable after fatigue.

## Structured tool uncertainty

[Structured Uncertainty guided Clarification for LLM Agents](https://arxiv.org/abs/2511.08798) models uncertainty over tool parameters and introduces SAGE-Agent and ClarifyBench for multi-turn tool-call disambiguation. RobustAsk does not claim the first structured or EVPI-based clarification agent. BookSafe adds noisy answer channels and reliability learning to a small synthetic parameter-risk setting.

## Missing information and false premises

[AskBench](https://arxiv.org/abs/2602.11199) evaluates when and what to ask across intent-deficient queries and misleading premises. RobustAsk does not claim the first false-premise benchmark. Its primary failure mode is different: the question can be appropriate while the answer is unreliable.

## User trait simulation

[TraitBasis](https://arxiv.org/abs/2510.04491) studies controlled and composable user traits for agent stress testing. RobustAsk uses explicit probabilistic channels rather than activation steering. Its profiles are transparent test fixtures for accuracy, uncertainty, contradiction, overconfidence, systematic confusion, and fatigue. Human fidelity is not assumed.

## Calibration and selective prediction

[On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) motivates checking whether predictive confidence matches empirical correctness. [Calibrated Selective Classification](https://arxiv.org/abs/2208.12084) studies calibration when a model can reject uncertain cases.

RobustAsk reports Brier score, negative log likelihood, expected calibration error, abstention quality, and selective risk. These metrics are descriptive in the smoke run and need larger samples for reliable comparison.

## Scope statement

The intended contribution is reliability-aware clarification under a noisy and changing observation channel. The project does not claim priority for clarification, value of information, false-premise correction, structured tool uncertainty, or user simulation.
