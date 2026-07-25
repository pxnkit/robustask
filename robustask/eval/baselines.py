"""Baseline policies evaluated through the same episode loop."""

from __future__ import annotations

from typing import Protocol

from robustask.actions import Abstain, Act, Action, Ask, CrossCheck, Tool
from robustask.belief import BetaParameters
from robustask.controller import RobustAskController, field_entropy
from robustask.losses import best_terminal_decision
from robustask.schema import BeliefState, ControllerConfig, DecisionContext, TaskSpec


class Policy(Protocol):
    policy_name: str

    def select_action(
        self,
        task: TaskSpec,
        belief: BeliefState,
        context: DecisionContext,
    ) -> Action:
        ...


class ActImmediatelyBaseline:
    policy_name = "ActImmediatelyBaseline"

    def select_action(
        self,
        task: TaskSpec,
        belief: BeliefState,
        context: DecisionContext,
    ) -> Action:
        decision, _ = best_terminal_decision(task, belief)
        return Act(decision)


class AskAllBaseline:
    policy_name = "AskAllBaseline"

    def select_action(
        self,
        task: TaskSpec,
        belief: BeliefState,
        context: DecisionContext,
    ) -> Action:
        if context.information_actions < context.max_information_actions:
            for field in task.fields:
                if field.name not in context.asked_fields:
                    return Ask(field.name)
        decision, _ = best_terminal_decision(task, belief)
        return Act(decision)


class AskOnceMostUncertainBaseline:
    policy_name = "AskOnceMostUncertainBaseline"

    def select_action(
        self,
        task: TaskSpec,
        belief: BeliefState,
        context: DecisionContext,
    ) -> Action:
        if context.information_actions == 0:
            field = max(
                task.fields,
                key=lambda item: (
                    item.risk_weight * field_entropy(belief.field_posteriors[item.name]),
                    item.name,
                ),
            )
            return Ask(field.name)
        decision, _ = best_terminal_decision(task, belief)
        return Act(decision)


class EntropyGainTruthfulBaseline:
    policy_name = "EntropyGainTruthfulBaseline"

    def select_action(
        self,
        task: TaskSpec,
        belief: BeliefState,
        context: DecisionContext,
    ) -> Action:
        remaining = [
            field for field in task.fields
            if field.name not in context.asked_fields
        ]
        if remaining and context.information_actions < context.max_information_actions:
            field = max(
                remaining,
                key=lambda item: (
                    field_entropy(belief.field_posteriors[item.name]),
                    item.risk_weight,
                    item.name,
                ),
            )
            return Ask(field.name)
        decision, _ = best_terminal_decision(task, belief)
        return Act(decision)


class EVPIWithoutReliabilityBaseline:
    policy_name = "EVPIWithoutReliabilityBaseline"

    def __init__(self, config: ControllerConfig) -> None:
        self._scorer = RobustAskController(config)

    def select_action(
        self,
        task: TaskSpec,
        belief: BeliefState,
        context: DecisionContext,
    ) -> Action:
        if context.information_actions >= context.max_information_actions:
            decision, _ = best_terminal_decision(task, belief)
            return Act(decision)
        actions = [
            Ask(field.name)
            for field in task.fields
            if field.name not in context.asked_fields
        ]
        scored = [
            (
                self._scorer.score_action(
                    task,
                    belief,
                    action,
                    reliability_grid=[0.98],
                ),
                action,
            )
            for action in actions
        ]
        if scored:
            value, action = max(scored, key=lambda item: (item[0], str(item[1])))
            if value > 0.0:
                return action
        decision, _ = best_terminal_decision(task, belief)
        return Act(decision)


class StaticReliabilityBayesBaseline:
    policy_name = "StaticReliabilityBayesBaseline"

    def __init__(self, config: ControllerConfig) -> None:
        self._controller = RobustAskController(config)

    def select_action(
        self,
        task: TaskSpec,
        belief: BeliefState,
        context: DecisionContext,
    ) -> Action:
        static_belief = belief.model_copy(deep=True)
        static_belief.reliability = {
            field.name: BetaParameters(alpha=8.0, beta=2.0)
            for field in task.fields
        }
        static_belief.fatigue_state = 0.0
        return self._controller.select_action(task, static_belief, context)


class OracleReliabilityPolicy:
    policy_name = "OracleReliabilityPolicy"

    def __init__(self, config: ControllerConfig) -> None:
        self._controller = RobustAskController(config)

    def select_action(
        self,
        task: TaskSpec,
        belief: BeliefState,
        context: DecisionContext,
    ) -> Action:
        decision, risk = best_terminal_decision(task, belief)
        act_threshold = float(task.metadata.get("act_threshold", self._controller.config.act_threshold))
        if context.information_actions >= context.max_information_actions:
            return Act(decision) if risk <= act_threshold else Abstain("oracle budget exhausted")
        if risk <= act_threshold:
            return Act(decision)

        actions: list[Action] = []
        for field in task.fields:
            if field.name not in context.asked_fields:
                actions.append(Ask(field.name))
            elif field.name not in context.cross_checked_fields:
                actions.append(CrossCheck(field.name))
            if field.allow_tool_verify and field.name not in context.tool_fields:
                actions.append(
                    Tool(
                        task.verifiers.get(field.name, f"verify_{field.name}"),
                        {"field": field.name},
                    )
                )
        scored: list[tuple[float, Action]] = []
        for action in actions:
            if isinstance(action, Tool):
                value = self._controller.score_action(task, belief, action)
            else:
                field = action.field
                reliability = (context.oracle_reliability_by_field or {}).get(field, 0.5)
                value = self._controller.score_action(
                    task,
                    belief,
                    action,
                    reliability_grid=[reliability],
                )
            scored.append((value, action))
        if scored:
            value, action = max(scored, key=lambda item: (item[0], str(item[1])))
            if value > 0.0:
                return action
        return Act(decision) if risk < float(task.metadata.get("abstain_threshold", 1.5)) else Abstain("oracle risk")


class OracleFullInformationPolicy:
    policy_name = "OracleFullInformationPolicy"

    def select_action(
        self,
        task: TaskSpec,
        belief: BeliefState,
        context: DecisionContext,
    ) -> Action:
        if context.oracle_goal is None:
            raise ValueError("full-information oracle requires evaluator-only goal")
        return Act(context.oracle_goal)


POLICY_BUILDERS = {
    "act_immediately": lambda config: ActImmediatelyBaseline(),
    "ask_all": lambda config: AskAllBaseline(),
    "ask_once_most_uncertain": lambda config: AskOnceMostUncertainBaseline(),
    "entropy_gain_truthful": lambda config: EntropyGainTruthfulBaseline(),
    "evpi_without_reliability": lambda config: EVPIWithoutReliabilityBaseline(config),
    "static_reliability_bayes": lambda config: StaticReliabilityBayesBaseline(config),
    "oracle_reliability": lambda config: OracleReliabilityPolicy(config),
    "oracle_full_information": lambda config: OracleFullInformationPolicy(),
    "robustask": lambda config: RobustAskController(config),
}


def build_policies(
    names: list[str],
    config: ControllerConfig,
) -> list[Policy]:
    """Instantiate named policies with a shared cost model."""

    unknown = [name for name in names if name not in POLICY_BUILDERS]
    if unknown:
        raise KeyError(f"unknown policies: {unknown}")
    return [POLICY_BUILDERS[name](config) for name in names]
