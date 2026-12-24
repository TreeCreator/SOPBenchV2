from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class PlannerRequirements(BaseModel):
    prompt_requirements: list[str] = Field(default_factory=list)


class PlannerStepContext(BaseModel):
    step_index: int
    action: str
    expected_outcome: Literal["success", "failure"]
    action_description: str | None = None
    action_return_description: str | None = None
    constraint_descriptions: list[str] | None = None
    failed_constraint_descriptions: list[str] | None = None
    parameter_placeholders: list[str] | None = None


ConstraintProgressionValue = Literal["T", "F", "not_applicable"]


class ConstraintProgressionRow(BaseModel):
    constraint_name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    values: list[ConstraintProgressionValue] = Field(default_factory=list)


class PlannerEvidencePacket(BaseModel):
    domain: str
    dependency_parameter_keys: list[str] = Field(default_factory=list)
    step_contexts: list[PlannerStepContext] = Field(default_factory=list)
    constraint_progression: list[ConstraintProgressionRow] = Field(default_factory=list)
    state_change_summaries: list[str] = Field(default_factory=list)
    deterministic_filter_guidance: list[str] = Field(default_factory=list)
    verifier_owned_checks: list[str] = Field(default_factory=list)
    implicit_rules: list[str] = Field(default_factory=list)
    inherent_limitations: list[str] = Field(default_factory=list)


class PlannerCondition(BaseModel):
    condition: str
    rationale: str
    related_steps: list[int] = Field(default_factory=list)
    related_constraints: list[str] = Field(default_factory=list)


class PlannerRejectionWitness(BaseModel):
    inherent_contradiction: str
    repairable_by_generated_values: bool


class SequencePlanningResult(BaseModel):
    decision: Literal["pass", "conditional_pass", "reject"]
    rationale: str
    database_conditions: list[PlannerCondition] = Field(default_factory=list)
    dependency_parameter_conditions: list[PlannerCondition] = Field(default_factory=list)
    user_known_conditions: list[PlannerCondition] = Field(default_factory=list)
    rejection_witness: PlannerRejectionWitness | None = None


class InitialStateCritique(BaseModel):
    decision: Literal["pass", "retry"]
    rationale: str
    failed_database_conditions: list[str] = Field(default_factory=list)
    failed_dependency_parameter_conditions: list[str] = Field(default_factory=list)
    retry_guidance: list[str] = Field(default_factory=list)


class PlannerValidationIssue(BaseModel):
    code: str
    path: str
    message: str
    expected: Any | None = None
    actual: Any | None = None


class PlannerUsageEntry(BaseModel):
    model: str | None = None
    prompt_tokens: int | None
    completion_tokens: int | None


class BlueprintAdmissibilityDecision(BaseModel):
    admitted: bool
    planning_result: SequencePlanningResult | None = None
    validator_errors: list[str] = Field(default_factory=list)
    usage_entries: list[Any] = Field(default_factory=list)


class BlueprintExecutionState(BaseModel):
    accepted_prefix_length: int = 0
