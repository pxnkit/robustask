"""Typed data contracts shared by tasks, controllers, and evaluators."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class FieldSpec(BaseModel):
    """A task field whose value may need to be acquired."""

    model_config = ConfigDict(extra="forbid")

    name: str
    domain: list[str]
    prior: dict[str, float]
    risk_weight: float = 1.0
    is_critical: bool = False
    allow_tool_verify: bool = False

    @model_validator(mode="after")
    def validate_domain_and_prior(self) -> "FieldSpec":
        if not self.domain:
            raise ValueError("field domain cannot be empty")
        if set(self.domain) != set(self.prior):
            raise ValueError("prior keys must match the field domain")
        total = sum(self.prior.values())
        if total <= 0:
            raise ValueError("prior mass must be positive")
        self.prior = {key: float(value / total) for key, value in self.prior.items()}
        return self


class TaskSpec(BaseModel):
    """Controller-visible task definition.

    Hidden values are intentionally absent from this schema.
    """

    model_config = ConfigDict(extra="forbid")

    task_id: str
    domain: str
    goal_hypotheses: list[str]
    fields: list[FieldSpec]
    constraints: list[str] = Field(default_factory=list)
    initial_evidence: dict[str, str] = Field(default_factory=dict)
    terminal_actions: list[str]
    loss_matrix: dict[str, dict[str, float]]
    risk_tags: list[str] = Field(default_factory=list)
    verifiers: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("goal_hypotheses", "terminal_actions")
    @classmethod
    def nonempty_unique(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("list cannot be empty")
        if len(value) != len(set(value)):
            raise ValueError("values must be unique")
        return value

    def field(self, name: str) -> FieldSpec:
        for field_spec in self.fields:
            if field_spec.name == name:
                return field_spec
        raise KeyError(f"unknown field: {name}")


class UserProfile(BaseModel):
    """Hidden user observation channel used only by the simulator."""

    model_config = ConfigDict(extra="forbid")

    name: str
    base_accuracy_by_field: dict[str, float]
    confusion_matrices: dict[str, dict[str, dict[str, float]]] = Field(default_factory=dict)
    unsure_rate: float = 0.0
    contradiction_rate: float = 0.0
    overconfidence_rate: float = 0.0
    fatigue_start_turn: int = 99
    fatigue_slope: float = 0.0
    fatigue_floor: float = 0.0
    burden_sensitivity: float = 1.0

    @field_validator(
        "unsure_rate",
        "contradiction_rate",
        "overconfidence_rate",
        "fatigue_floor",
    )
    @classmethod
    def probability(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("probability must be in [0, 1]")
        return float(value)

    @field_validator("base_accuracy_by_field")
    @classmethod
    def accuracy_values(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("at least one accuracy value is required")
        if any(not 0.0 <= item <= 1.0 for item in value.values()):
            raise ValueError("accuracy must be in [0, 1]")
        return value


class Observation(BaseModel):
    """A controller-visible interaction observation."""

    model_config = ConfigDict(extra="forbid")

    turn: int
    action_type: str
    field: str | None = None
    value: str | None = None
    declared_confidence: float | None = None
    source: str
    raw_text: str
    cost: float = 0.0

    @field_validator("declared_confidence")
    @classmethod
    def optional_probability(cls, value: float | None) -> float | None:
        if value is not None and not 0.0 <= value <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        return value


class BetaParameters(BaseModel):
    """Beta distribution parameters for field reliability."""

    model_config = ConfigDict(extra="forbid")

    alpha: float = 6.0
    beta: float = 4.0

    @model_validator(mode="after")
    def positive(self) -> "BetaParameters":
        if self.alpha <= 0 or self.beta <= 0:
            raise ValueError("Beta parameters must be positive")
        return self

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)


class BeliefState(BaseModel):
    """Controller belief over goals, fields, and answer-channel reliability."""

    model_config = ConfigDict(extra="forbid")

    goal_posterior: dict[str, float]
    field_posteriors: dict[str, dict[str, float]]
    reliability: dict[str, BetaParameters]
    confusion_parameters: dict[str, dict[str, dict[str, float]]]
    fatigue_state: float = 0.0
    evidence_log: list[Observation] = Field(default_factory=list)
    verified_fields: list[str] = Field(default_factory=list)


class HiddenState(BaseModel):
    """Evaluator-only state that is never passed to a normal policy."""

    model_config = ConfigDict(extra="forbid")

    field_values: dict[str, str]
    correct_goal: str


class TaskInstance(BaseModel):
    """A task paired with evaluator-only ground truth."""

    model_config = ConfigDict(extra="forbid")

    spec: TaskSpec
    hidden: HiddenState


class ControllerConfig(BaseModel):
    """Decision thresholds and interaction costs."""

    model_config = ConfigDict(extra="ignore")

    act_threshold: float = 0.18
    abstain_threshold: float = 1.5
    credible_interval: float = 0.8
    ask_cost: float = 0.06
    rephrase_cost: float = 0.08
    cross_check_cost: float = 0.10
    tool_cost: float = 0.20
    fatigue_kappa: float = 0.16


class DecisionContext(BaseModel):
    """Episode state passed to a policy at decision time."""

    model_config = ConfigDict(extra="forbid")

    turn: int
    max_information_actions: int
    information_actions: int
    asked_fields: list[str] = Field(default_factory=list)
    rephrased_fields: list[str] = Field(default_factory=list)
    cross_checked_fields: list[str] = Field(default_factory=list)
    tool_fields: list[str] = Field(default_factory=list)
    oracle_reliability_by_field: dict[str, float] | None = None
    oracle_goal: str | None = None
