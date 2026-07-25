# Experiment plan

## Primary question

At a comparable mean question budget, does RobustAsk reduce catastrophic action errors on held-out noisy-user profiles without materially lowering truthful-user completion?

## Splits

Tuning profiles:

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

Thresholds must be fixed before held-out evaluation.

## Benchmark matrix

Run ToyLogic at \(k_{\text{missing}} \in \{1,2,3\}\). Run BookSafe by scenario, field count, verifier availability, and critical-field count.

Use the same task identifiers and simulator seeds for every policy. Report five or more run seeds for scaled experiments.

## Main comparisons

- Act immediately
- Ask all
- Ask once for the most uncertain field
- Entropy gain with a truthful channel
- EVPI without reliability uncertainty
- Static reliability Bayes
- RobustAsk
- Oracle reliability
- Full-information oracle

## Primary metrics

- catastrophic error rate on BookSafe
- task success
- truthful-user completion
- mean question count
- interaction burden
- expected utility

## Secondary metrics

- abstention precision and recall
- regret against both oracles
- field Brier score
- field negative log likelihood
- expected calibration error
- selective risk
- profile and scenario breakdowns

## Kill criterion

At the same mean question budget, RobustAsk should reduce high-risk action errors on held-out noisy-user profiles by at least 25 percent relative to the best non-reliability baseline. Truthful-user completion should stay within a two percentage point non-inferiority margin.

The comparison should use paired tasks. A smoke result is not sufficient evidence. A scaled result should include a paired bootstrap interval and a sensitivity analysis for the budget-matching tolerance.

## Human validation

A follow-up study should measure whether people produce the intended uncertainty, contradiction, systematic confusion, overconfidence, and fatigue patterns. It should also test whether the simulator's declared-confidence distribution matches human responses. The study requires consent, privacy review, fair compensation, and a preregistered analysis.
