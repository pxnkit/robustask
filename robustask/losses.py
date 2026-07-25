"""Decision-risk and realized-loss utilities."""

from __future__ import annotations

from robustask.schema import BeliefState, TaskSpec


def terminal_risks(task: TaskSpec, belief: BeliefState) -> dict[str, float]:
    """Compute posterior expected loss for every terminal action."""

    risks: dict[str, float] = {}
    for decision in task.terminal_actions:
        loss_row = task.loss_matrix[decision]
        risks[decision] = sum(
            belief.goal_posterior.get(goal, 0.0) * float(loss_row[goal])
            for goal in task.goal_hypotheses
        )
    return risks


def best_terminal_decision(task: TaskSpec, belief: BeliefState) -> tuple[str, float]:
    """Return the Bayes action and its posterior expected loss."""

    risks = terminal_risks(task, belief)
    decision = min(risks, key=lambda item: (risks[item], item))
    return decision, float(risks[decision])


def realized_loss(task: TaskSpec, decision: str, correct_goal: str) -> float:
    """Look up evaluator-visible loss after a terminal action."""

    return float(task.loss_matrix[decision][correct_goal])


def is_catastrophic(task: TaskSpec, loss: float) -> bool:
    """Apply the task's explicit catastrophic-loss threshold."""

    threshold = float(task.metadata.get("catastrophic_loss", 10.0))
    return loss >= threshold
