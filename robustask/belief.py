"""Exact discrete inference for task values and user reliability."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable

import numpy as np
from scipy.stats import beta as beta_distribution

from robustask.schema import (
    BeliefState,
    BetaParameters,
    Observation,
    TaskSpec,
)

EPSILON = 1e-12


def normalize(values: dict[str, float]) -> dict[str, float]:
    """Normalize a finite nonnegative mapping."""

    total = float(sum(max(0.0, value) for value in values.values()))
    if total <= EPSILON:
        uniform = 1.0 / max(1, len(values))
        return {key: uniform for key in values}
    return {key: max(0.0, float(value)) / total for key, value in values.items()}


def assignment_key(field_names: Iterable[str], values: Iterable[str]) -> str:
    """Create the stable key used by a task's public goal table."""

    return "|".join(f"{name}={value}" for name, value in zip(field_names, values, strict=True))


def initialize_belief(
    task: TaskSpec,
    reliability_alpha: float = 6.0,
    reliability_beta: float = 4.0,
) -> BeliefState:
    """Construct a prior belief using only controller-visible task data."""

    field_posteriors = {
        field.name: normalize(dict(field.prior))
        for field in task.fields
    }
    reliability = {
        field.name: BetaParameters(alpha=reliability_alpha, beta=reliability_beta)
        for field in task.fields
    }
    confusion_parameters: dict[str, dict[str, dict[str, float]]] = {}
    for field in task.fields:
        rows: dict[str, dict[str, float]] = {}
        for true_value in field.domain:
            rows[true_value] = {
                answer: 0.05 if answer == true_value else 1.0
                for answer in field.domain
            }
        confusion_parameters[field.name] = rows

    belief = BeliefState(
        goal_posterior={
            goal: 1.0 / len(task.goal_hypotheses)
            for goal in task.goal_hypotheses
        },
        field_posteriors=field_posteriors,
        reliability=reliability,
        confusion_parameters=confusion_parameters,
    )
    for field_name, value in task.initial_evidence.items():
        belief = update_belief(
            task,
            belief,
            Observation(
                turn=0,
                action_type="initial",
                field=field_name,
                value=value,
                declared_confidence=1.0,
                source="initial",
                raw_text=f"Known value for {field_name}",
                cost=0.0,
            ),
        )
    return recompute_goal_posterior(task, belief)


def recompute_goal_posterior(task: TaskSpec, belief: BeliefState) -> BeliefState:
    """Enumerate field assignments and map them to terminal goals."""

    goal_table = task.metadata.get("goal_table", {})
    if not goal_table:
        belief.goal_posterior = normalize(belief.goal_posterior)
        return belief

    names = [field.name for field in task.fields]
    domains = [field.domain for field in task.fields]
    masses = {goal: 0.0 for goal in task.goal_hypotheses}
    for values in itertools.product(*domains):
        probability = 1.0
        for name, value in zip(names, values, strict=True):
            probability *= belief.field_posteriors[name].get(value, 0.0)
        goal = goal_table.get(assignment_key(names, values))
        if goal in masses:
            masses[goal] += probability
    belief.goal_posterior = normalize(masses)
    return belief


def effective_reliability(
    belief: BeliefState,
    field: str,
    fatigue_kappa: float = 0.16,
) -> float:
    """Apply a simple logit fatigue penalty to posterior mean reliability."""

    mean = float(np.clip(belief.reliability[field].mean, 1e-5, 1.0 - 1e-5))
    logit = math.log(mean / (1.0 - mean))
    adjusted = 1.0 / (1.0 + math.exp(-(logit - fatigue_kappa * belief.fatigue_state)))
    return float(np.clip(adjusted, 0.01, 0.99))


def credible_reliability_grid(
    belief: BeliefState,
    field: str,
    credible_interval: float = 0.8,
    fatigue_kappa: float = 0.16,
) -> list[float]:
    """Return a small reliability grid from a Beta credible interval."""

    params = belief.reliability[field]
    tail = (1.0 - credible_interval) / 2.0
    raw = [
        float(beta_distribution.ppf(tail, params.alpha, params.beta)),
        params.mean,
        float(beta_distribution.ppf(1.0 - tail, params.alpha, params.beta)),
    ]
    base_mean = params.mean
    effective_mean = effective_reliability(belief, field, fatigue_kappa)
    shift = effective_mean - base_mean
    return sorted({float(np.clip(value + shift, 0.02, 0.98)) for value in raw})


def _confusion_probability(
    belief: BeliefState,
    field: str,
    true_value: str,
    answer: str,
) -> float:
    row = belief.confusion_parameters[field][true_value]
    normalized = normalize(row)
    return normalized.get(answer, 0.0)


def hypothetical_field_update(
    task: TaskSpec,
    belief: BeliefState,
    field_name: str,
    answer: str,
    reliability: float,
) -> BeliefState:
    """Update a copied field posterior under a fixed answer channel."""

    updated = belief.model_copy(deep=True)
    prior = updated.field_posteriors[field_name]
    likelihoods: dict[str, float] = {}
    for true_value in prior:
        confusion = _confusion_probability(updated, field_name, true_value, answer)
        likelihoods[true_value] = (
            reliability * float(answer == true_value)
            + (1.0 - reliability) * confusion
        )
    updated.field_posteriors[field_name] = normalize(
        {value: prior[value] * likelihoods[value] for value in prior}
    )
    return recompute_goal_posterior(task, updated)


def observation_distribution(
    belief: BeliefState,
    field_name: str,
    reliability: float,
) -> dict[str, float]:
    """Predict the answer distribution for a hypothetical channel."""

    posterior = belief.field_posteriors[field_name]
    answer_values = list(posterior)
    probabilities: dict[str, float] = {}
    for answer in answer_values:
        mass = 0.0
        for true_value, prior_mass in posterior.items():
            confusion = _confusion_probability(
                belief,
                field_name,
                true_value,
                answer,
            )
            likelihood = (
                reliability * float(answer == true_value)
                + (1.0 - reliability) * confusion
            )
            mass += prior_mass * likelihood
        probabilities[answer] = mass
    return normalize(probabilities)


def _apply_hard_verification(
    belief: BeliefState,
    field_name: str,
    true_value: str,
) -> None:
    if field_name in belief.verified_fields:
        return
    params = belief.reliability[field_name]
    for previous in belief.evidence_log:
        if (
            previous.field == field_name
            and previous.value is not None
            and previous.source not in {"tool", "verifier", "initial"}
        ):
            if previous.value == true_value:
                params.alpha += 1.0
            else:
                params.beta += 1.0
                row = belief.confusion_parameters[field_name][true_value]
                if previous.value in row:
                    row[previous.value] += 1.0
    belief.verified_fields.append(field_name)


def update_belief(
    task: TaskSpec,
    belief: BeliefState,
    observation: Observation,
    fatigue_kappa: float = 0.16,
) -> BeliefState:
    """Apply an observation without consulting simulator ground truth."""

    updated = belief.model_copy(deep=True)
    field_name = observation.field
    if field_name is None or field_name not in updated.field_posteriors:
        updated.evidence_log.append(observation)
        return updated

    field_spec = task.field(field_name)
    if observation.source in {"tool", "verifier", "initial"}:
        if observation.value not in field_spec.domain:
            raise ValueError(f"invalid verified value for {field_name}")
        if observation.source in {"tool", "verifier"}:
            _apply_hard_verification(updated, field_name, observation.value)
        updated.field_posteriors[field_name] = {
            value: float(value == observation.value)
            for value in field_spec.domain
        }
        updated.evidence_log.append(observation)
        return recompute_goal_posterior(task, updated)

    if observation.turn > 1:
        updated.fatigue_state = max(
            updated.fatigue_state,
            float(observation.turn - 1),
        )

    if observation.value is None or observation.value not in field_spec.domain:
        updated.reliability[field_name].beta += 0.25
        updated.evidence_log.append(observation)
        return recompute_goal_posterior(task, updated)

    answer = observation.value
    prior = dict(updated.field_posteriors[field_name])
    reliability = effective_reliability(updated, field_name, fatigue_kappa)
    if observation.source == "cross_check":
        reliability = max(reliability, 0.85)
    elif observation.action_type == "rephrase":
        reliability = min(0.98, reliability + 0.04)
    answer_probabilities = observation_distribution(updated, field_name, reliability)
    evidence_probability = max(answer_probabilities.get(answer, 0.0), EPSILON)
    truth_component = reliability * prior.get(answer, 0.0)
    responsibility = float(np.clip(truth_component / evidence_probability, 0.0, 1.0))

    updated = hypothetical_field_update(
        task,
        updated,
        field_name,
        answer,
        reliability,
    )
    updated.reliability[field_name].alpha += responsibility
    updated.reliability[field_name].beta += 1.0 - responsibility

    for true_value, true_mass in prior.items():
        confusion = _confusion_probability(
            updated,
            field_name,
            true_value,
            answer,
        )
        wrong_responsibility = (
            true_mass * (1.0 - reliability) * confusion / evidence_probability
        )
        if answer in updated.confusion_parameters[field_name][true_value]:
            updated.confusion_parameters[field_name][true_value][answer] += (
                wrong_responsibility
            )

    updated.evidence_log.append(observation)
    return recompute_goal_posterior(task, updated)
