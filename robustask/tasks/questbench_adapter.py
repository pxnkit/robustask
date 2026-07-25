"""Optional adapter for local Logic-Q style CSV files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from robustask.belief import assignment_key
from robustask.logging_utils import write_jsonl
from robustask.schema import FieldSpec, HiddenState, TaskInstance, TaskSpec
from robustask.tasks.toylogic import generate_toylogic_tasks


def _first_present(row: pd.Series, names: list[str]) -> Any:
    for name in names:
        if name in row and pd.notna(row[name]):
            return row[name]
    return None


def _parse_options(row: pd.Series, answer: str) -> list[str]:
    raw = _first_present(row, ["options", "choices", "question_choices"])
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                values = [str(item) for item in parsed]
                if answer not in values:
                    values.append(answer)
                return values
        except json.JSONDecodeError:
            values = [item.strip() for item in raw.split("|") if item.strip()]
            if values:
                if answer not in values:
                    values.append(answer)
                return values
    return ["false", "true"] if answer in {"false", "true"} else [answer, "unknown"]


def load_questbench_logic(source: str | Path) -> list[TaskInstance]:
    """Parse the first local CSV that exposes a target answer column."""

    root = Path(source)
    if not root.exists():
        raise FileNotFoundError(f"QuestBench source path does not exist: {root}")
    csv_files = sorted(root.rglob("*.csv")) if root.is_dir() else [root]
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV data found under {root}. Use generated fallback or provide Logic-Q CSV data."
        )

    frame = pd.read_csv(csv_files[0])
    tasks: list[TaskInstance] = []
    for index, row in frame.iterrows():
        raw_answer = _first_present(
            row,
            ["answer", "label", "target", "gold", "correct_answer"],
        )
        if raw_answer is None:
            continue
        answer = str(raw_answer).strip().lower()
        options = _parse_options(row, answer)
        field = FieldSpec(
            name="missing_value",
            domain=options,
            prior={value: 1.0 / len(options) for value in options},
            risk_weight=1.0,
            is_critical=False,
            allow_tool_verify=False,
        )
        goals = list(options)
        goal_table = {
            assignment_key([field.name], [value]): value
            for value in options
        }
        loss_matrix = {
            decision: {
                goal: float(decision != goal)
                for goal in goals
            }
            for decision in goals
        }
        task_id = str(
            _first_present(row, ["id", "task_id", "question_id"])
            or f"questbench-local-{index:05d}"
        )
        prompt = str(
            _first_present(row, ["question", "prompt", "input"])
            or "Local underspecified reasoning item"
        )
        spec = TaskSpec(
            task_id=task_id,
            domain="questbench_logic",
            goal_hypotheses=goals,
            fields=[field],
            constraints=[prompt],
            initial_evidence={},
            terminal_actions=goals,
            loss_matrix=loss_matrix,
            risk_tags=["external_adapter", "logic"],
            verifiers={},
            metadata={
                "goal_table": goal_table,
                "catastrophic_loss": 10.0,
                "source_file": csv_files[0].name,
                "act_threshold": 0.16,
                "abstain_threshold": 0.70,
            },
        )
        tasks.append(
            TaskInstance(
                spec=spec,
                hidden=HiddenState(
                    field_values={field.name: answer},
                    correct_goal=answer,
                ),
            )
        )
    if not tasks:
        raise ValueError(
            f"CSV {csv_files[0]} has no recognized answer column"
        )
    return tasks


def prepare_questbench(
    source: str | Path | None,
    output: str | Path,
    seed: int = 13,
    download: bool = False,
) -> dict[str, Any]:
    """Normalize local data or write an explicit generated fallback."""

    if download:
        raise RuntimeError(
            "Automatic download is not implemented. Clone the dataset locally and pass --source."
        )
    generated_fallback = source is None or not Path(source).exists()
    if generated_fallback:
        tasks = generate_toylogic_tasks(50, seed=seed, k_missing=[1])
    else:
        try:
            tasks = load_questbench_logic(Path(source))
        except (FileNotFoundError, ValueError):
            tasks = generate_toylogic_tasks(50, seed=seed, k_missing=[1])
            generated_fallback = True

    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    write_jsonl(
        output_path / "tasks.jsonl",
        [task.model_dump(mode="json") for task in tasks],
    )
    manifest = {
        "task_count": len(tasks),
        "generated_fallback": generated_fallback,
        "external_data_used": not generated_fallback,
        "source": str(source) if source is not None else None,
    }
    (output_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest
