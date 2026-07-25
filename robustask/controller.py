"""Reliability-aware decision controller based on robust risk reduction."""

from __future__ import annotations

import math
from collections.abc import Iterable

from robustask.actions import (
    Abstain,
    Act,
    Action,
    Ask,
    CrossCheck,
    Rephrase,
    Tool,
)
from robustask.belief import (
    credible_reliability_grid,
    hypothetical_field_update,
    observation_distribution,
    recompute_goal_posterior,
)
from robustask.losses import best_terminal_decision
from robustask.schema import (
    BeliefState,
    ControllerConfig,
    DecisionContext,
    TaskSpec,
)


def field_entropy(posterior: dict[str, float]) -> float:
    """Shannon entropy in nats."""

    return -sum(
        probability * math.log(max(probability, 1e-12))
        for probability in posterior.values()
        if probability > 0.0
    )


class RobustAskController:
    """Select information actions using robust expected decision-risk reduction."""

    policy_name = "RobustAskController"

    def __init__(self, config: ControllerConfig | None = None) -> None:
        self.config = config or ControllerConfig()

    def _threshold(self, task: TaskSpec, name: str) -> float:
        return float(task.metadata.get(name, getattr(self.config, name)))

    def _action_cost(self, action: Action) -> float:
        if isinstance(action, Ask):
            return self.config.ask_cost
        if isinstance(action, Rephrase):
            return self.config.rephrase_cost
        if isinstance(action, CrossCheck):
            return self.config.cross_check_cost
        if isinstance(action, Tool):
            return self.config.tool_cost
        return 0.0

    def _perfect_observation_risk(
        self,
        task: TaskSpec,
        belief: BeliefState,
        field: str,
    ) -> float:
        expected_risk = 0.0
        for value, probability in belief.field_posteriors[field].items():
            updated = belief.model_copy(deep=True)
            updated.field_posteriors[field] = {
                candidate: float(candidate == value)
                for candidate in updated.field_posteriors[field]
            }
            recompute_goal_posterior(task, updated)
            _, risk = best_terminal_decision(task, updated)
            expected_risk += probability * risk
        return expected_risk

    def score_action(
        self,
        task: TaskSpec,
        belief: BeliefState,
        action: Action,
        reliability_grid: Iterable[float] | None = None,
    ) -> float:
        """Compute robust value of sample information for one action."""

        _, current_risk = best_terminal_decision(task, belief)
        cost = self._action_cost(action)
        if isinstance(action, Tool):
            field = action.field
            if field is None:
                return float("-inf")
            future_risk = self._perfect_observation_risk(task, belief, field)
            return current_risk - future_risk - cost

        if not isinstance(action, (Ask, Rephrase, CrossCheck)):
            return float("-inf")
        field = action.field
        if reliability_grid is None:
            grid = credible_reliability_grid(
                belief,
                field,
                self.config.credible_interval,
                self.config.fatigue_kappa,
            )
        else:
            grid = list(reliability_grid)

        if isinstance(action, Rephrase):
            grid = [min(0.98, value + 0.05) for value in grid]
        elif isinstance(action, CrossCheck):
            grid = [min(0.98, max(0.65, value + 0.18)) for value in grid]

        channel_values: list[float] = []
        for reliability in grid:
            distribution = observation_distribution(belief, field, reliability)
            expected_future_risk = 0.0
            for answer, probability in distribution.items():
                updated = hypothetical_field_update(
                    task,
                    belief,
                    field,
                    answer,
                    reliability,
                )
                _, future_risk = best_terminal_decision(task, updated)
                expected_future_risk += probability * future_risk
            channel_values.append(current_risk - expected_future_risk)
        return min(channel_values, default=0.0) - cost

    def candidate_actions(
        self,
        task: TaskSpec,
        belief: BeliefState,
        context: DecisionContext,
    ) -> list[Action]:
        """Enumerate legal information actions from controller observations."""

        candidates: list[Action] = []
        ordered_fields = sorted(
            task.fields,
            key=lambda field: (
                not field.is_critical,
                -field.risk_weight,
                -field_entropy(belief.field_posteriors[field.name]),
                field.name,
            ),
        )
        for field in ordered_fields:
            name = field.name
            if name not in context.asked_fields:
                candidates.append(Ask(name))
            elif name not in context.rephrased_fields:
                candidates.append(Rephrase(name))
            if name in context.asked_fields and name not in context.cross_checked_fields:
                candidates.append(CrossCheck(name))
            if field.allow_tool_verify and name not in context.tool_fields:
                candidates.append(
                    Tool(
                        tool_name=task.verifiers.get(name, f"verify_{name}"),
                        args={"field": name},
                    )
                )
        return candidates

    def select_action(
        self,
        task: TaskSpec,
        belief: BeliefState,
        context: DecisionContext,
    ) -> Action:
        """Apply the thresholded robust decision rule."""

        decision, risk = best_terminal_decision(task, belief)
        act_threshold = self._threshold(task, "act_threshold")
        abstain_threshold = self._threshold(task, "abstain_threshold")

        if context.information_actions >= context.max_information_actions:
            if risk <= act_threshold:
                return Act(decision)
            return Abstain(
                f"information budget exhausted with posterior risk {risk:.3f}"
            )

        if risk <= act_threshold:
            return Act(decision)

        scored = [
            (self.score_action(task, belief, action), action)
            for action in self.candidate_actions(task, belief, context)
        ]
        if scored:
            best_value, best_action = max(
                scored,
                key=lambda item: (
                    item[0],
                    -self._action_cost(item[1]),
                    str(item[1]),
                ),
            )
            if best_value > 1e-9:
                return best_action

        if risk >= abstain_threshold:
            return Abstain(f"no positive information action at risk {risk:.3f}")
        return Act(decision)
