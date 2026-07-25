# RobustAsk synthetic benchmark card

## Summary

RobustAsk includes two generated benchmark families for testing clarification under answer-channel uncertainty.

ToyLogic contains small boolean constraint tasks with one to three unavailable values.

BookSafe contains synthetic parameterized actions for booking, refund, account update, medical intake, and form submission scenarios. Critical parameter errors receive a larger loss.

## Data generation

Tasks are generated locally from explicit domains and seeded NumPy random generators. Every task has:

- a controller-visible `TaskSpec`
- an evaluator-only `HiddenState`
- a public mapping from complete assignments to terminal decisions
- an explicit loss matrix

No external dataset is required or downloaded.

## User channels

Profiles are parameterized observation channels. They control accuracy, uncertainty, contradiction, confidence, fatigue, and categorical confusion. Held-out mixtures combine mechanisms that are not used for threshold tuning.

## Intended use

- controller development
- regression tests for belief updates
- safety-oriented policy comparisons
- calibration and selective-risk experiments

## Out-of-scope use

- medical decision support
- financial transactions
- real account updates
- claims about human behavior without validation
- ranking or judging individual users

## Known limitations

The language is templated. Field domains are small. Profiles are synthetic. The benchmark does not capture social context, strategic deception, accessibility needs, cultural variation, or natural conversational repair.

## Optional adapters

The Logic-Q style adapter reads a local CSV when a recognized answer column is available. If parsing is impossible, it writes a manifest that labels generated fallback data. The structured clarification adapter expects normalized `TaskInstance` JSONL and raises a clear error when data is absent.
