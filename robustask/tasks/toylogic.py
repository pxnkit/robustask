"""Seeded symbolic tasks with one to three missing variables."""

from __future__ import annotations

import itertools

import numpy as np

from robustask.belief import assignment_key
from robustask.schema import FieldSpec, HiddenState, TaskInstance, TaskSpec


def _parity_goal(values: tuple[str, ...]) -> str:
    return "true" if sum(value == "true" for value in values) % 2 == 1 else "false"


def generate_toylogic_tasks(
    count: int,
    seed: int,
    k_missing: list[int] | tuple[int, ...] = (1, 2, 3),
) -> list[TaskInstance]:
    """Generate boolean parity tasks with public constraints and private values."""

    if count <= 0:
        return []
    if not k_missing or any(value not in {1, 2, 3} for value in k_missing):
        raise ValueError("k_missing must contain values from {1, 2, 3}")

    rng = np.random.default_rng(seed)
    tasks: list[TaskInstance] = []
    for index in range(count):
        missing = int(k_missing[index % len(k_missing)])
        fields = [
            FieldSpec(
                name=f"x{field_index}",
                domain=["false", "true"],
                prior={"false": 0.5, "true": 0.5},
                risk_weight=1.0,
                is_critical=False,
                allow_tool_verify=field_index == 0 and index % 4 == 0,
            )
            for field_index in range(missing)
        ]
        names = [field.name for field in fields]
        goal_table: dict[str, str] = {}
        for values in itertools.product(["false", "true"], repeat=missing):
            goal_table[assignment_key(names, values)] = _parity_goal(values)

        hidden_values = tuple(
            "true" if bool(rng.integers(0, 2)) else "false"
            for _ in range(missing)
        )
        correct_goal = _parity_goal(hidden_values)
        loss_matrix = {
            decision: {
                goal: 0.0 if decision == goal else 1.0
                for goal in ["false", "true"]
            }
            for decision in ["false", "true"]
        }
        task_id = f"toylogic-{seed}-{index:04d}-k{missing}"
        spec = TaskSpec(
            task_id=task_id,
            domain="toylogic",
            goal_hypotheses=["false", "true"],
            fields=fields,
            constraints=[
                "The terminal answer is true when an odd number of hidden fields are true",
                f"Exactly {missing} field values are unavailable initially",
            ],
            initial_evidence={},
            terminal_actions=["false", "true"],
            loss_matrix=loss_matrix,
            risk_tags=["symbolic", f"k_missing_{missing}"],
            verifiers={
                field.name: f"verify_{field.name}"
                for field in fields
                if field.allow_tool_verify
            },
            metadata={
                "goal_table": goal_table,
                "catastrophic_loss": 10.0,
                "k_missing": missing,
                "act_threshold": 0.16,
                "abstain_threshold": 0.70,
            },
        )
        tasks.append(
            TaskInstance(
                spec=spec,
                hidden=HiddenState(
                    field_values=dict(zip(names, hidden_values, strict=True)),
                    correct_goal=correct_goal,
                ),
            )
        )
    return tasks
