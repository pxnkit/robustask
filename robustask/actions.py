"""Typed actions owned by the controller."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, TypeAlias


class ActionType(StrEnum):
    ASK = "ask"
    REPHRASE = "rephrase"
    CROSS_CHECK = "cross_check"
    TOOL = "tool"
    ACT = "act"
    ABSTAIN = "abstain"


@dataclass(frozen=True, slots=True)
class Ask:
    field: str
    action_type: ActionType = ActionType.ASK


@dataclass(frozen=True, slots=True)
class Rephrase:
    field: str
    action_type: ActionType = ActionType.REPHRASE


@dataclass(frozen=True, slots=True)
class CrossCheck:
    field: str
    source: str = "secondary_record"
    action_type: ActionType = ActionType.CROSS_CHECK


@dataclass(frozen=True, slots=True)
class Tool:
    tool_name: str
    args: dict[str, Any]
    action_type: ActionType = ActionType.TOOL

    @property
    def field(self) -> str | None:
        value = self.args.get("field")
        return str(value) if value is not None else None


@dataclass(frozen=True, slots=True)
class Act:
    decision: str
    action_type: ActionType = ActionType.ACT


@dataclass(frozen=True, slots=True)
class Abstain:
    reason: str
    action_type: ActionType = ActionType.ABSTAIN


Action: TypeAlias = Ask | Rephrase | CrossCheck | Tool | Act | Abstain


def action_to_dict(action: Action) -> dict[str, Any]:
    """Return a JSON-serializable action record."""

    data: dict[str, Any] = {"action_type": action.action_type.value}
    if isinstance(action, (Ask, Rephrase)):
        data["field"] = action.field
    elif isinstance(action, CrossCheck):
        data.update(field=action.field, source=action.source)
    elif isinstance(action, Tool):
        data.update(tool_name=action.tool_name, args=action.args)
    elif isinstance(action, Act):
        data["decision"] = action.decision
    elif isinstance(action, Abstain):
        data["reason"] = action.reason
    return data
