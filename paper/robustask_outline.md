# RobustAsk paper outline

## Working title

RobustAsk: Reliability-Aware Clarification When User Answers May Be Wrong

## Abstract draft

Clarifying questions are commonly treated as uncertainty-reducing actions. That assumption fails when the respondent is unsure, contradictory, systematically mistaken, overconfident, or fatigued. We study sequential decision making in which an agent must infer both task variables and the reliability of user-provided fields. RobustAsk maintains discrete task beliefs together with field-level answer-channel posteriors. At each turn it chooses among asking, rephrasing, cross-checking, deterministic verification, acting, and abstaining. The controller scores information actions by a conservative reduction in expected decision loss over a credible set of answer channels, then subtracts interaction and tool costs. We introduce two synthetic benchmark families that isolate multi-step logical acquisition and catastrophic parameter errors. The evaluation includes composable noisy-user channels, held-out profile mixtures, calibration, selective risk, interaction burden, and regret against reliability and full-information oracles. The current repository provides a reproducible offline implementation and smoke benchmark. Large-scale results and human validation remain future work.

## Problem setup

Let \(H\) denote the hidden task state, \(G\) the intended terminal goal, and \(\rho_{j,t}\) the reliability of user answers for field \(j\) at turn \(t\). The controller observes an interaction history \(h_t\), not \(H\), \(G\), or the simulator profile.

For a categorical field, the answer channel is

\[
p(o_{j,t}=v \mid H_j=x, \rho_{j,t})
= \rho_{j,t}\mathbf{1}[v=x]
+ (1-\rho_{j,t})C_j(v \mid x)
\]

where \(C_j\) is a controller-side confusion family. It is not the hidden simulator confusion matrix.

Reliability changes with fatigue:

\[
\operatorname{logit}(\rho_{j,t})
= \operatorname{logit}(\rho_{j,0})
- \kappa_j f_t
\]

The controller maintains Beta parameters for reliability and Dirichlet-style counts for categorical confusion. Deterministic verification provides hard evidence. Unverified repeated answers provide fractional evidence based on posterior responsibility.

## Decision rule

Terminal decision risk is

\[
R(b_t)=\min_d \mathbb{E}_{H \sim b_t}[L(d,H)]
\]

For information action \(a\), define

\[
\operatorname{RVSI}(a)
= \min_{\rho \in \mathcal{C}_t}
\mathbb{E}_{o \sim p(o \mid a,\rho)}
\left[R(b_t)-R(b_t^{a,o})\right]
-c_{\text{burden}}(a)
-c_{\text{tool}}(a)
\]

The credible set \(\mathcal{C}_t\) is approximated with lower, mean, and upper reliability values. The controller acts when terminal risk is tolerable. It takes the highest positive information action otherwise. It abstains when no information action has positive robust value and terminal risk remains high.

## Counterexample

Suppose a refund system has two possible order identifiers with equal prior probability. The user systematically swaps the identifiers and answers with high confidence. A naive truthful-channel model asks for the identifier, updates its posterior from 0.5 to 0.98 on the wrong value, and executes a high-loss refund against the wrong account.

Before the question, the model knows it is uncertain and may abstain. After the answer, its subjective uncertainty falls while realized risk rises. Clarification reduced entropy but increased the probability of a damaging action.

RobustAsk represents this failure as answer-channel uncertainty. A cross-check or deterministic verifier can have higher decision value than another direct question. If neither is available, abstention can dominate acting on a confidently wrong answer.

## Claims to test

1. Reliability-aware decision risk reduces catastrophic parameter errors on held-out noisy-user mixtures at a comparable question budget
2. The same controller preserves completion for truthful users within a stated non-inferiority margin
3. Verification-driven channel learning improves calibration after systematic mistakes
4. Reliability-aware abstention lowers selective risk under profile shift

These are experiment targets, not established findings.

## Experiment table template

| Policy | Truthful completion | Held-out catastrophic error | Questions | Burden | Abstention | Utility |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Act immediately | TBD | TBD | TBD | TBD | TBD | TBD |
| Ask all | TBD | TBD | TBD | TBD | TBD | TBD |
| EVPI without reliability | TBD | TBD | TBD | TBD | TBD | TBD |
| Static reliability Bayes | TBD | TBD | TBD | TBD | TBD | TBD |
| RobustAsk | TBD | TBD | TBD | TBD | TBD | TBD |
| Oracle reliability | TBD | TBD | TBD | TBD | TBD | TBD |
| Full-information oracle | TBD | TBD | TBD | TBD | TBD | TBD |

## Required ablations

- remove the credible-set minimum
- freeze reliability at its prior mean
- remove confusion learning
- remove fatigue
- remove deterministic verification
- replace decision-risk reduction with entropy reduction
- remove abstention

## Statistical plan

- Use fixed task banks across policies
- Report at least five independent seeds
- Pair episodes by task and profile
- Bootstrap absolute policy differences
- Report effect sizes and confidence intervals
- Separate tuning profiles from held-out profile mixtures
- Treat the smoke run only as an implementation check

## Limitations

- Small discrete state spaces may not transfer to open-ended language
- Factorized field beliefs miss arbitrary correlations
- Reliability and field truth are not fully identifiable from repeated answers alone
- Synthetic confidence language may not match human calibration
- The hidden profile family may omit adversarial or culturally specific behavior
- Oracle baselines are diagnostic upper bounds, not deployable systems
- Abstention costs are task-dependent and require external validation

## Ethics note

Reliability modeling can support safer behavior, but it can also encourage systems to label users as unreliable. The implementation estimates answer channels for task fields, not stable traits or personal worth. A deployment should avoid protected-attribute inference, expose verification and abstention behavior, support correction, and test whether burden or error is distributed unfairly across user groups.
