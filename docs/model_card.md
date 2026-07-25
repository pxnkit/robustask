# RobustAsk controller card

## Model details

RobustAsk is a deterministic Bayesian decision controller. It is not a pretrained language model.

It maintains:

- categorical posteriors over fields
- a posterior over terminal goals
- Beta reliability parameters per field
- categorical confusion counts
- a simple fatigue state
- a full observation log

## Inputs

- public task schema
- constraints and priors
- allowed observations
- interaction budget

## Outputs

One typed action:

- ask
- rephrase
- cross-check
- tool
- act
- abstain

## Objective

The controller minimizes posterior expected terminal loss. Information actions are selected by conservative expected risk reduction over a small reliability credible set, less burden and tool cost.

## Safety properties

- simulator truth is outside the controller schema
- deterministic verification is explicitly costed
- abstention is available when residual risk is high
- every random component is seeded
- trajectories expose the controller's belief before and after observations

## Limitations

Exact enumeration scales poorly with many fields. Reliability priors affect behavior. Fractional reliability learning is not identifiable without additional assumptions. The fatigue model is not fitted to human data. The controller does not parse free-form language.
