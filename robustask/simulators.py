"""Composable, seedable user observation channels."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from robustask.actions import Action, Ask, CrossCheck, Rephrase, Tool
from robustask.schema import HiddenState, Observation, TaskSpec, UserProfile


DEFAULT_PROFILE_PARAMETERS: dict[str, dict[str, Any]] = {
    "truthful": {
        "base_accuracy_by_field": {"*": 0.95},
        "unsure_rate": 0.02,
        "contradiction_rate": 0.01,
        "overconfidence_rate": 0.03,
        "fatigue_start_turn": 99,
        "fatigue_slope": 0.0,
        "fatigue_floor": 0.90,
        "burden_sensitivity": 0.8,
    },
    "unsure": {
        "base_accuracy_by_field": {"*": 0.82},
        "unsure_rate": 0.38,
        "contradiction_rate": 0.04,
        "overconfidence_rate": 0.02,
        "fatigue_start_turn": 99,
        "fatigue_slope": 0.0,
        "fatigue_floor": 0.70,
        "burden_sensitivity": 1.2,
    },
    "contradictory": {
        "base_accuracy_by_field": {"*": 0.80},
        "unsure_rate": 0.04,
        "contradiction_rate": 0.52,
        "overconfidence_rate": 0.18,
        "fatigue_start_turn": 99,
        "fatigue_slope": 0.0,
        "fatigue_floor": 0.60,
        "burden_sensitivity": 1.1,
    },
    "systematically_mistaken": {
        "base_accuracy_by_field": {"*": 0.36},
        "unsure_rate": 0.02,
        "contradiction_rate": 0.02,
        "overconfidence_rate": 0.60,
        "fatigue_start_turn": 99,
        "fatigue_slope": 0.0,
        "fatigue_floor": 0.30,
        "burden_sensitivity": 1.0,
    },
    "overconfident": {
        "base_accuracy_by_field": {"*": 0.64},
        "unsure_rate": 0.01,
        "contradiction_rate": 0.06,
        "overconfidence_rate": 0.86,
        "fatigue_start_turn": 99,
        "fatigue_slope": 0.0,
        "fatigue_floor": 0.50,
        "burden_sensitivity": 0.9,
    },
    "fatigued": {
        "base_accuracy_by_field": {"*": 0.91},
        "unsure_rate": 0.04,
        "contradiction_rate": 0.06,
        "overconfidence_rate": 0.10,
        "fatigue_start_turn": 1,
        "fatigue_slope": 0.20,
        "fatigue_floor": 0.38,
        "burden_sensitivity": 1.7,
    },
    "fatigued_overconfident": {
        "base_accuracy_by_field": {"*": 0.75},
        "unsure_rate": 0.02,
        "contradiction_rate": 0.08,
        "overconfidence_rate": 0.82,
        "fatigue_start_turn": 1,
        "fatigue_slope": 0.18,
        "fatigue_floor": 0.30,
        "burden_sensitivity": 1.7,
    },
    "unsure_systematic": {
        "base_accuracy_by_field": {"*": 0.46},
        "unsure_rate": 0.31,
        "contradiction_rate": 0.03,
        "overconfidence_rate": 0.28,
        "fatigue_start_turn": 99,
        "fatigue_slope": 0.0,
        "fatigue_floor": 0.35,
        "burden_sensitivity": 1.4,
    },
    "contradictory_fatigue": {
        "base_accuracy_by_field": {"*": 0.76},
        "unsure_rate": 0.06,
        "contradiction_rate": 0.43,
        "overconfidence_rate": 0.22,
        "fatigue_start_turn": 1,
        "fatigue_slope": 0.16,
        "fatigue_floor": 0.34,
        "burden_sensitivity": 1.8,
    },
}


def build_profiles(
    names: list[str],
    overrides: dict[str, dict[str, Any]] | None = None,
) -> list[UserProfile]:
    """Build named profiles from YAML-compatible parameter dictionaries."""

    overrides = overrides or {}
    profiles: list[UserProfile] = []
    for name in names:
        if name not in DEFAULT_PROFILE_PARAMETERS and name not in overrides:
            raise KeyError(f"unknown user profile: {name}")
        parameters = dict(DEFAULT_PROFILE_PARAMETERS.get(name, {}))
        parameters.update(overrides.get(name, {}))
        parameters.setdefault("confusion_matrices", {})
        profiles.append(UserProfile(name=name, **parameters))
    return profiles


def profile_accuracy(profile: UserProfile, field: str, turn: int) -> float:
    """Return the hidden channel accuracy after fatigue."""

    base = profile.base_accuracy_by_field.get(
        field,
        profile.base_accuracy_by_field.get("*", 0.7),
    )
    fatigue_steps = max(0, turn - profile.fatigue_start_turn)
    degraded = base - profile.fatigue_slope * fatigue_steps
    return float(np.clip(max(profile.fatigue_floor, degraded), 0.01, 0.99))


class UserSimulator:
    """Stateful simulator that never emits its hidden profile label."""

    def __init__(
        self,
        task: TaskSpec,
        hidden: HiddenState,
        profile: UserProfile,
        seed: int,
    ) -> None:
        self._task = task
        self._hidden = hidden
        self._profile = profile
        self._rng = np.random.default_rng(seed)
        self._history: dict[str, list[str]] = defaultdict(list)

    def oracle_reliability(self, field: str, turn: int) -> float:
        """Evaluator-only reliability for the declared oracle baseline."""

        return profile_accuracy(self._profile, field, turn)

    def _systematic_wrong_value(self, field: str, true_value: str) -> str:
        field_spec = self._task.field(field)
        configured = self._profile.confusion_matrices.get(field, {}).get(true_value)
        if configured:
            values = list(configured)
            probabilities = np.asarray([configured[value] for value in values], dtype=float)
            probabilities = probabilities / probabilities.sum()
            return str(self._rng.choice(values, p=probabilities))
        domain = field_spec.domain
        index = domain.index(true_value)
        return domain[(index + 1) % len(domain)]

    def _random_wrong_value(self, field: str, true_value: str) -> str:
        candidates = [
            value for value in self._task.field(field).domain
            if value != true_value
        ]
        return str(self._rng.choice(candidates))

    def _answer_value(self, field: str, action: Action, turn: int) -> tuple[str, bool]:
        true_value = self._hidden.field_values[field]
        accuracy = profile_accuracy(self._profile, field, turn)
        if isinstance(action, Rephrase):
            accuracy = min(0.98, accuracy + 0.04)
        if isinstance(action, CrossCheck):
            accuracy = max(accuracy, 0.88)

        prior_answers = self._history[field]
        if prior_answers and self._rng.random() < self._profile.contradiction_rate:
            candidates = [
                value for value in self._task.field(field).domain
                if value != prior_answers[-1]
            ]
            value = str(self._rng.choice(candidates))
            return value, value == true_value

        if self._rng.random() < accuracy:
            return true_value, True
        if "systematic" in self._profile.name:
            value = self._systematic_wrong_value(field, true_value)
        else:
            value = self._random_wrong_value(field, true_value)
        return value, False

    def respond(self, action: Action, turn: int) -> Observation:
        """Produce an allowed observation for one information action."""

        if isinstance(action, Tool):
            field = action.field
            if field is None:
                raise ValueError("verification tool requires a field argument")
            field_spec = self._task.field(field)
            if not field_spec.allow_tool_verify:
                raise ValueError(f"field {field} does not allow deterministic verification")
            value = self._hidden.field_values[field]
            return Observation(
                turn=turn,
                action_type=action.action_type.value,
                field=field,
                value=value,
                declared_confidence=1.0,
                source="tool",
                raw_text=f"Verified {field}: {value}",
                cost=0.20,
            )

        if not isinstance(action, (Ask, Rephrase, CrossCheck)):
            raise TypeError("simulator only responds to information actions")
        field = action.field
        unsure_rate = self._profile.unsure_rate
        if isinstance(action, Rephrase):
            unsure_rate *= 0.65
        if isinstance(action, CrossCheck):
            unsure_rate *= 0.25

        fatigue_steps = max(0, turn - self._profile.fatigue_start_turn)
        burden_multiplier = self._profile.burden_sensitivity * (
            1.0 + 0.12 * fatigue_steps
        )
        base_cost = {
            "ask": 0.06,
            "rephrase": 0.08,
            "cross_check": 0.10,
        }[action.action_type.value]

        if self._rng.random() < unsure_rate:
            return Observation(
                turn=turn,
                action_type=action.action_type.value,
                field=field,
                value=None,
                declared_confidence=0.15,
                source="cross_check" if isinstance(action, CrossCheck) else "user",
                raw_text="I am not sure about that value",
                cost=base_cost * burden_multiplier,
            )

        value, correct = self._answer_value(field, action, turn)
        self._history[field].append(value)
        if correct:
            confidence = profile_accuracy(self._profile, field, turn)
        elif self._rng.random() < self._profile.overconfidence_rate:
            confidence = 0.94
        else:
            confidence = 0.38
        source = "cross_check" if isinstance(action, CrossCheck) else "user"
        return Observation(
            turn=turn,
            action_type=action.action_type.value,
            field=field,
            value=value,
            declared_confidence=float(confidence),
            source=source,
            raw_text=f"The {field} is {value}",
            cost=base_cost * burden_multiplier,
        )
