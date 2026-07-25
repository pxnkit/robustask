"""A small deterministic facade for the non-LLM smoke benchmark."""

from __future__ import annotations

from robustask.actions import Action
from robustask.eval.baselines import Policy
from robustask.schema import BeliefState, DecisionContext, TaskSpec


class DeterministicAgent:
    """Delegate every decision to a typed policy."""

    def __init__(self, policy: Policy) -> None:
        self.policy = policy

    def act(
        self,
        task: TaskSpec,
        belief: BeliefState,
        context: DecisionContext,
    ) -> Action:
        return self.policy.select_action(task, belief, context)
