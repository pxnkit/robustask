from __future__ import annotations

from robustask.actions import Ask
from robustask.simulators import UserSimulator, build_profiles, profile_accuracy
from robustask.tasks.toylogic import generate_toylogic_tasks


def test_fatigue_decreases_effective_reliability() -> None:
    profile = build_profiles(["fatigued"])[0]
    early = profile_accuracy(profile, "x0", turn=1)
    late = profile_accuracy(profile, "x0", turn=6)
    assert late < early
    assert late >= profile.fatigue_floor


def test_simulator_is_seed_reproducible() -> None:
    task = generate_toylogic_tasks(1, seed=21, k_missing=[1])[0]
    profile = build_profiles(["overconfident"])[0]
    first = UserSimulator(task.spec, task.hidden, profile, seed=99)
    second = UserSimulator(task.spec, task.hidden, profile, seed=99)
    assert first.respond(Ask("x0"), turn=1) == second.respond(Ask("x0"), turn=1)
