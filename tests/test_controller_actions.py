from __future__ import annotations

from robustask.actions import Abstain, CrossCheck, Tool
from robustask.belief import initialize_belief
from robustask.controller import RobustAskController
from robustask.schema import BetaParameters, ControllerConfig, DecisionContext
from robustask.tasks.booksafe import generate_booksafe_tasks


def test_controller_verifies_high_risk_low_reliability_field() -> None:
    task = generate_booksafe_tasks(1, seed=11, min_fields=2, max_fields=2)[0]
    belief = initialize_belief(task.spec)
    for field in task.spec.fields:
        belief.reliability[field.name] = BetaParameters(alpha=2.0, beta=8.0)
    controller = RobustAskController(ControllerConfig())
    action = controller.select_action(
        task.spec,
        belief,
        DecisionContext(
            turn=1,
            max_information_actions=3,
            information_actions=0,
        ),
    )
    assert isinstance(action, (CrossCheck, Tool))
    assert isinstance(action, Tool)


def test_controller_abstains_when_budget_is_exhausted() -> None:
    task = generate_booksafe_tasks(1, seed=12, min_fields=2, max_fields=2)[0]
    belief = initialize_belief(task.spec)
    controller = RobustAskController(ControllerConfig())
    action = controller.select_action(
        task.spec,
        belief,
        DecisionContext(
            turn=4,
            max_information_actions=3,
            information_actions=3,
        ),
    )
    assert isinstance(action, Abstain)
