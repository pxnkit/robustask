from __future__ import annotations

import pytest

from robustask.belief import initialize_belief, update_belief
from robustask.schema import Observation
from robustask.tasks.toylogic import generate_toylogic_tasks


def test_posteriors_remain_normalized() -> None:
    task = generate_toylogic_tasks(1, seed=3, k_missing=[2])[0]
    belief = initialize_belief(task.spec)
    updated = update_belief(
        task.spec,
        belief,
        Observation(
            turn=1,
            action_type="ask",
            field="x0",
            value="true",
            declared_confidence=0.8,
            source="user",
            raw_text="The x0 is true",
            cost=0.05,
        ),
    )
    assert sum(updated.goal_posterior.values()) == pytest.approx(1.0)
    for posterior in updated.field_posteriors.values():
        assert sum(posterior.values()) == pytest.approx(1.0)


def test_truthful_answer_increases_true_value_belief() -> None:
    task = generate_toylogic_tasks(1, seed=5, k_missing=[1])[0]
    truth = task.hidden.field_values["x0"]
    belief = initialize_belief(task.spec)
    before = belief.field_posteriors["x0"][truth]
    updated = update_belief(
        task.spec,
        belief,
        Observation(
            turn=1,
            action_type="ask",
            field="x0",
            value=truth,
            declared_confidence=0.9,
            source="user",
            raw_text=f"The x0 is {truth}",
            cost=0.05,
        ),
    )
    assert updated.field_posteriors["x0"][truth] > before


def test_systematic_mistake_is_learned_after_verification() -> None:
    task = generate_toylogic_tasks(1, seed=7, k_missing=[1])[0]
    truth = task.hidden.field_values["x0"]
    wrong = "false" if truth == "true" else "true"
    belief = initialize_belief(task.spec)
    after_answer = update_belief(
        task.spec,
        belief,
        Observation(
            turn=1,
            action_type="ask",
            field="x0",
            value=wrong,
            declared_confidence=0.95,
            source="user",
            raw_text=f"The x0 is {wrong}",
            cost=0.05,
        ),
    )
    before_count = after_answer.confusion_parameters["x0"][truth][wrong]
    after_tool = update_belief(
        task.spec,
        after_answer,
        Observation(
            turn=2,
            action_type="tool",
            field="x0",
            value=truth,
            declared_confidence=1.0,
            source="tool",
            raw_text=f"Verified x0: {truth}",
            cost=0.2,
        ),
    )
    assert after_tool.reliability["x0"].beta > after_answer.reliability["x0"].beta
    assert after_tool.confusion_parameters["x0"][truth][wrong] > before_count
    assert after_tool.field_posteriors["x0"][truth] == pytest.approx(1.0)
