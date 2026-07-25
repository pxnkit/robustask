from __future__ import annotations

from robustask.actions import Ask
from robustask.belief import initialize_belief
from robustask.schema import DecisionContext
from robustask.simulators import UserSimulator, build_profiles
from robustask.tasks.toylogic import generate_toylogic_tasks


def test_controller_visible_models_exclude_hidden_state() -> None:
    task = generate_toylogic_tasks(1, seed=31, k_missing=[1])[0]
    visible = task.spec.model_dump()
    assert "hidden" not in visible
    assert "field_values" not in visible
    context = DecisionContext(
        turn=1,
        max_information_actions=2,
        information_actions=0,
    )
    assert context.oracle_goal is None
    assert context.oracle_reliability_by_field is None
    belief = initialize_belief(task.spec)
    assert not hasattr(belief, "profile_name")


def test_observation_does_not_expose_profile_or_oracle_labels() -> None:
    task = generate_toylogic_tasks(1, seed=32, k_missing=[1])[0]
    profile = build_profiles(["systematically_mistaken"])[0]
    simulator = UserSimulator(task.spec, task.hidden, profile, seed=8)
    observation = simulator.respond(Ask("x0"), turn=1)
    dumped = observation.model_dump()
    assert "profile" not in dumped
    assert "ground_truth" not in dumped
    assert profile.name not in observation.raw_text
