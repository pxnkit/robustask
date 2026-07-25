# BookSafe five-seed result

This result comes from the frozen synthetic BookSafe protocol in
[`configs/booksafe_5seed.yaml`](../../configs/booksafe_5seed.yaml).

Protocol SHA-256:
`68ffd6ca73cbf79d266658e44219b9449be7f839147a51404040a91990b0cd05`

The protocol was committed before the full evaluation began. The run used
five seeds, 100 generated tasks per seed, four evaluation profiles, and all
nine policies. It completed 18,000 episodes offline on CPU.
The five evaluation runs took 337.52 seconds in total on the test machine,
excluding final aggregation.

## Outcome

The configured kill criterion was **not met**.

RobustAsk reduced catastrophic errors on the three held-out noisy profiles
from 79.4% for the nearest question-budget baseline to 3.2%. The paired
absolute reduction was 76.2 percentage points, with a 95% bootstrap interval
from 73.9 to 78.4 points.

The failure came from the truthful control. RobustAsk completed 97.6% of
truthful cases while the comparison baseline completed 100%. The difference
was negative 2.4 percentage points, which missed the allowed negative
2.0-point margin by 0.4 points.

RobustAsk averaged 0.625 user questions and 1.786 deterministic tool checks.
The nearest question-budget baseline averaged 1.0 user question and no tool
checks. Counting every question and tool call as an information action,
RobustAsk used 2.411 actions and the baseline used 1.0. This distinction
matters when interpreting the safety improvement.

## Aggregate policy metrics

| Policy | Success | Catastrophic error | Questions | Tools | Abstention | Utility |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle full information | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Oracle reliability | 0.665 | 0.027 | 0.683 | 1.786 | 0.123 | -1.662 |
| RobustAsk | 0.686 | 0.027 | 0.625 | 1.786 | 0.082 | -1.622 |
| Static reliability Bayes | 0.648 | 0.032 | 0.746 | 1.786 | 0.149 | -1.796 |
| EVPI without reliability | 0.398 | 0.532 | 2.506 | 0.000 | 0.000 | -11.658 |
| Ask all | 0.397 | 0.534 | 2.506 | 0.000 | 0.000 | -11.699 |
| Entropy gain truthful | 0.389 | 0.549 | 2.506 | 0.000 | 0.000 | -11.987 |
| Ask once most uncertain | 0.173 | 0.773 | 1.000 | 0.000 | 0.000 | -16.572 |
| Act immediately | 0.094 | 0.872 | 0.000 | 0.000 | 0.000 | -18.770 |

## RobustAsk by profile

| Profile | Success | Completion | Catastrophic error | Abstention |
| --- | ---: | ---: | ---: | ---: |
| Truthful | 0.738 | 0.976 | 0.010 | 0.024 |
| Fatigued overconfident | 0.666 | 0.892 | 0.024 | 0.108 |
| Unsure systematic | 0.688 | 0.918 | 0.024 | 0.082 |
| Contradictory fatigue | 0.650 | 0.886 | 0.048 | 0.114 |

## Interpretation

The run supports the basic safety mechanism on this generator, but it does
not satisfy the full project claim. It also shows that the large improvement
depends partly on deterministic verification rather than questions alone.

The three named profile mixtures had appeared in an earlier smoke run. This
is a locked multi-seed evaluation, but it is not a strictly blind test and
should not be described as a paper-level result.

The next controller revision should be tuned only on the six development
profiles. A new set of profile mixtures should then be generated and kept
unseen until a second protocol is committed. That evaluation should match
both user-question count and total information-action cost.
