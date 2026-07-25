"""Interface for structured tool-call clarification data."""

from __future__ import annotations

import json
from pathlib import Path

from robustask.schema import TaskInstance


def load_clarifybench(source: str | Path | None) -> list[TaskInstance]:
    """Load normalized TaskInstance JSONL from a user-provided directory."""

    if source is None:
        raise FileNotFoundError(
            "Clarification data is not bundled. Set a local source path in configuration."
        )
    path = Path(source)
    if path.is_dir():
        path = path / "tasks.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"No normalized tasks found at {path}. See configs and docs/dataset_card.md."
        )
    tasks: list[TaskInstance] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                tasks.append(TaskInstance.model_validate(json.loads(line)))
            except (json.JSONDecodeError, ValueError) as error:
                raise ValueError(f"invalid task at line {line_number}: {error}") from error
    return tasks
