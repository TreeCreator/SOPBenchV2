from __future__ import annotations

import json
from typing import Any

from env.helpers import dependency_mapping_prompt_value
from env.gen_helpers.planner.types import (
    InitialStateCritique,
    PlannerCondition,
    PlannerEvidencePacket,
    PlannerRequirements,
    SequencePlanningResult,
)


def _format_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=True)


def _format_literal(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True)


def _format_parameter_value(value: Any) -> Any:
    return dependency_mapping_prompt_value(value)


def _format_parameters(parameters: dict[str, Any]) -> str:
    display_parameters = {
        key: _format_parameter_value(value)
        for key, value in parameters.items()
    }
    return json.dumps(display_parameters, ensure_ascii=True, sort_keys=True)


def _escape_table_cell(value: str) -> str:
    return value.replace("\n", " ").replace("|", "\\|")


def render_planner_requirements_markdown(requirements: PlannerRequirements) -> str:
    prompt_requirements = list(requirements.prompt_requirements or [])
    if not prompt_requirements:
        return "- None."
    return "\n".join(f"- {requirement}" for requirement in prompt_requirements)


def _render_constraint_progression_markdown(evidence: PlannerEvidencePacket) -> list[str]:
    action_headers = [f"action_{step.step_index}" for step in evidence.step_contexts]
    lines = [
        "## Constraint Progression",
        "",
        "| constraint_name | parameters | " + " | ".join(action_headers) + " |",
        "| --- | --- | " + " | ".join("---:" for _ in action_headers) + " |",
    ]
    for row in evidence.constraint_progression:
        values = " | ".join(
            f"`{row.values[index] if index < len(row.values) else 'not_applicable'}`"
            for index, _step in enumerate(evidence.step_contexts)
        )
        lines.append(
            "| "
            f"`{_escape_table_cell(row.constraint_name)}` | "
            f"`{_escape_table_cell(_format_parameters(row.parameters))}` | "
            f"{values} |"
        )
    lines.append("")
    return lines


def _render_constraint_catalog_markdown(evidence: PlannerEvidencePacket) -> list[str]:
    lines = ["## Constraint Catalog", ""]
    for row in evidence.constraint_progression:
        lines.append(f"- `{row.constraint_name}`")
        lines.append(f"  - Parameters: `{_format_parameters(row.parameters)}`")
        lines.append(f"  - Description: {row.description}")
        lines.append("")
    return lines


def _render_relevant_constraints_for_step(evidence: PlannerEvidencePacket, step_position: int) -> list[str]:
    relevant: list[str] = []
    for row in evidence.constraint_progression:
        value = row.values[step_position] if step_position < len(row.values) else "not_applicable"
        if value == "not_applicable":
            continue
        relevant.append(
            f"  - `{row.constraint_name}` with parameters `{_format_parameters(row.parameters)}` => `{value}`"
        )
    if not relevant:
        return ["- Relevant constraints: none."]
    return ["- Relevant constraints:", *relevant]


def render_planner_evidence_markdown(evidence: PlannerEvidencePacket) -> str:
    if not (
        evidence.step_contexts
        or evidence.constraint_progression
        or evidence.state_change_summaries
        or evidence.deterministic_filter_guidance
        or evidence.verifier_owned_checks
        or evidence.implicit_rules
        or evidence.inherent_limitations
    ):
        return "- None."

    lines: list[str] = []
    if evidence.constraint_progression:
        lines.extend(_render_constraint_catalog_markdown(evidence))
    if evidence.step_contexts:
        lines.append("## Step Evidence")
        lines.append("")
    for step_position, step in enumerate(evidence.step_contexts):
        lines.append(f"### Step {step.step_index}: `{step.action}`")
        lines.append(f"- Expected outcome: `{step.expected_outcome.upper()}`")
        if step.action_description:
            lines.append(f"- Action description: {step.action_description}")
        if step.action_return_description:
            lines.append(f"- Return description: {step.action_return_description}")
        if evidence.constraint_progression:
            lines.extend(_render_relevant_constraints_for_step(evidence, step_position))
        else:
            if step.constraint_descriptions:
                lines.append("- Constraint descriptions:")
                lines.extend(f"  - {description}" for description in step.constraint_descriptions)
            if step.failed_constraint_descriptions:
                lines.append("- Failed constraint descriptions:")
                lines.extend(f"  - {description}" for description in step.failed_constraint_descriptions)
        if step.parameter_placeholders:
            placeholders = ", ".join(f"`{placeholder}`" for placeholder in step.parameter_placeholders)
            lines.append(f"- Parameter placeholders: {placeholders}")
        lines.append("")
    if evidence.constraint_progression:
        lines.extend(_render_constraint_progression_markdown(evidence))
    if evidence.state_change_summaries:
        lines.append("## Deterministic State-Change Summary")
        lines.extend(f"- {summary}" for summary in evidence.state_change_summaries)
        lines.append("")
    if evidence.deterministic_filter_guidance:
        lines.append("## Deterministic Sequence-Filter Guidance")
        lines.append(
            "These sequence-level feasibility rules are already checked by deterministic code for this sampled sequence. "
            "Use them as examples derived from the sequence, state-change summaries, and constraint progression; do not re-validate those checks."
        )
        lines.extend(f"- {guidance}" for guidance in evidence.deterministic_filter_guidance)
        lines.append("")
    if evidence.verifier_owned_checks:
        lines.append("## Verifier-Owned Checks")
        lines.append("Do not audit these checks; they run separately and define the boundary of planner-owned conditions.")
        lines.extend(f"- {check}" for check in evidence.verifier_owned_checks)
        lines.append("")
    reasoning_notes = [*evidence.implicit_rules, *evidence.inherent_limitations]
    if reasoning_notes:
        lines.append("## Sequence Reasoning Notes")
        lines.extend(f"- {note}" for note in reasoning_notes)
        lines.append("")
    return "\n".join(lines).rstrip()


def render_sequence_reasoning_notes_markdown(evidence: PlannerEvidencePacket | None) -> str:
    if evidence is None:
        return "- None."
    reasoning_notes = [*evidence.implicit_rules, *evidence.inherent_limitations]
    if not reasoning_notes:
        return "- None."
    return "\n".join(f"- {note}" for note in reasoning_notes)


def render_action_constraint_requirements_markdown(
    evidence: PlannerEvidencePacket | None,
    *,
    actions: list[str],
    start_index: int,
) -> str:
    if evidence is None or not evidence.step_contexts:
        return "- No action constraint evidence provided."

    step_by_index = {step.step_index: step for step in evidence.step_contexts}
    lines: list[str] = [
        "Use these natural-language action constraints when generating state or user-known values.",
        "Positive and negative requirements are both intentional; preserve each step's expected feasibility.",
        "",
    ]
    for step_index in range(start_index, len(actions)):
        step = step_by_index.get(step_index)
        action = step.action if step is not None else actions[step_index]
        lines.append(f"### Step {step_index}: `{action}`")
        if step is not None:
            lines.append(f"- Expected outcome: `{step.expected_outcome.upper()}`")
            descriptions = [
                *(step.constraint_descriptions or []),
                *(step.failed_constraint_descriptions or []),
            ]
        else:
            descriptions = []
        if descriptions:
            lines.append("- Constraint requirements:")
            lines.extend(f"  - {description}" for description in descriptions)
        else:
            lines.append("- Constraint requirements: none.")
        lines.append("")
    return "\n".join(lines).rstrip()


def render_action_constraint_requirements_markdown_for_span(
    evidence: PlannerEvidencePacket | None,
    *,
    actions: list[str],
    start_index: int,
    end_index_exclusive: int | None = None,
) -> str:
    if end_index_exclusive is None:
        return render_action_constraint_requirements_markdown(
            evidence,
            actions=actions,
            start_index=start_index,
        )
    return render_action_constraint_requirements_markdown(
        evidence,
        actions=actions[:end_index_exclusive],
        start_index=start_index,
    )


def _render_condition_list(title: str, conditions: list[PlannerCondition]) -> list[str]:
    lines = [f"{title}:"]
    if not conditions:
        lines.append("- None.")
        return lines
    for condition in conditions:
        lines.append(f"- {condition.condition}")
        lines.append(f"  - Rationale: {condition.rationale}")
        if condition.related_steps:
            lines.append(
                "  - Related steps: "
                + ", ".join(str(step) for step in condition.related_steps)
            )
        if condition.related_constraints:
            lines.append(
                "  - Related constraints: "
                + ", ".join(f"`{constraint}`" for constraint in condition.related_constraints)
            )
    return lines


def render_sequence_planning_result_markdown(planning_result: SequencePlanningResult) -> str:
    lines: list[str] = [
        f"Decision: `{planning_result.decision}`",
        f"Rationale: {planning_result.rationale}",
        "",
    ]
    lines.extend(_render_condition_list("Database conditions", planning_result.database_conditions))
    lines.append("")
    lines.extend(
        _render_condition_list(
            "Dependency-parameter conditions",
            planning_result.dependency_parameter_conditions,
        )
    )
    lines.append("")
    lines.extend(_render_condition_list("User-known conditions", planning_result.user_known_conditions))
    return "\n".join(lines)


def render_initial_state_critique_markdown(critique: InitialStateCritique) -> str:
    lines = [
        f"Decision: `{critique.decision}`",
        f"Rationale: {critique.rationale}",
    ]
    if critique.failed_database_conditions:
        lines.append("Failed database conditions:")
        lines.extend(f"- {condition}" for condition in critique.failed_database_conditions)
    if critique.failed_dependency_parameter_conditions:
        lines.append("Failed dependency-parameter conditions:")
        lines.extend(f"- {condition}" for condition in critique.failed_dependency_parameter_conditions)
    if critique.retry_guidance:
        lines.append("Retry guidance:")
        lines.extend(f"- {guidance}" for guidance in critique.retry_guidance)
    return "\n".join(lines)


def render_action_sequence_markdown(actions: list[str], start_index: int = 0) -> str:
    suffix = actions[start_index:]
    lines = [
        f"Start index: `{start_index}`",
        f"Remaining action count: `{len(suffix)}`",
    ]
    if not suffix:
        lines.append("1. None.")
        return "\n".join(lines)
    lines.extend(f"{index}. `{action}`" for index, action in enumerate(suffix, start=1))
    return "\n".join(lines)


def render_database_descriptions_markdown(database_descriptions: dict[str, Any] | None) -> str:
    if not database_descriptions:
        return "- None."
    lines: list[str] = []
    for key, description in database_descriptions.items():
        lines.append(f"- `{key}`: {_format_value(description)}")
    return "\n".join(lines)


def render_dependency_parameter_context_markdown(
    *,
    editable: bool,
    dep_params: dict[str, Any] | None = None,
) -> str:
    if editable:
        lines = [
            "- Treat these dependency parameters as **EDITABLE** seed state for the initial state.",
            "- Use them as a reference for realistic parameter structure and value patterns.",
            "- Return the complete dependency-parameter dictionary.",
            "- Preserve exactly the allowed dependency-parameter keys and change only their values when necessary.",
        ]
        if dep_params is not None:
            lines.extend(
                [
                    "",
                    "### Allowed dependency parameter keys",
                    render_dependency_parameter_keys_markdown(dep_params),
                ]
            )
    else:
        lines = [
            "- Treat these dependency parameters as **FIXED** and **AUTHORITATIVE** state.",
            "- Read them as the source of truth for the governing parameter values.",
            "- Do not rewrite or reinterpret the dependency parameters.",
            "- Do not invent values that are not supported by this state.",
            "- Use them to keep the generated user-knowns realistic and valid.",
        ]
    return "\n".join(lines)


def render_dependency_parameter_keys_markdown(dep_params: dict[str, Any]) -> str:
    if not dep_params:
        return "- None."
    return "\n".join(f"- `{key}`" for key in dep_params)


def render_accepted_prefix_markdown(
    accepted_user_known_prefix: list[dict[str, Any]],
    actions: list[str],
    start_index: int,
) -> str:
    if not accepted_user_known_prefix:
        return "- None."

    lines: list[str] = []
    accepted_actions = actions[:start_index]
    for step_index, user_known in enumerate(accepted_user_known_prefix):
        action = accepted_actions[step_index] if step_index < len(accepted_actions) else "unknown_action"
        keys = list(user_known.keys())
        fixed_keys = ", ".join(f"`{key}`" for key in keys) if keys else "none"
        lines.append(f"### Accepted Step {step_index}: `{action}`")
        lines.append(f"- **FIXED** keys: {fixed_keys}")
        if user_known:
            lines.append("- Accepted values:")
            for key, value in user_known.items():
                lines.append(f"  - `{key}` = {_format_literal(value)}")
        else:
            lines.append("- Accepted values: none")
        lines.append("")
    return "\n".join(lines).rstrip()
