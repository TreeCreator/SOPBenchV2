from __future__ import annotations

from dataclasses import dataclass
import json
import re
from textwrap import dedent
from typing import Any

from env.gen_helpers.planner.markdown_rendering import (
    render_action_sequence_markdown,
    render_action_constraint_requirements_markdown_for_span,
    render_accepted_prefix_markdown,
    render_database_descriptions_markdown,
    render_dependency_parameter_context_markdown,
    render_dependency_parameter_keys_markdown,
    render_planner_requirements_markdown,
    render_sequence_reasoning_notes_markdown,
    render_sequence_planning_result_markdown,
)
from env.gen_helpers.planner.types import PlannerEvidencePacket, PlannerRequirements, SequencePlanningResult


@dataclass(frozen=True)
class PromptModule:
    key: str
    title: str
    body: str


def _normalize_block(text: str) -> str:
    return dedent(text).strip()


def _json_block(value: Any, indent_amount: int) -> str:
    return json.dumps(value, indent=indent_amount)


def _render_prompt(modules: list[PromptModule]) -> str:
    rendered_blocks = []
    for module in modules:
        body = _normalize_block(module.body)
        if not body:
            continue
        rendered_blocks.append(f"## {module.title}\n{body}")
    return "\n\n".join(rendered_blocks)


def _goal_module(subject: str) -> PromptModule:
    return PromptModule("A", "Goal", subject)


def _hard_rules_module(guidance: list[str]) -> PromptModule:
    return PromptModule("B", "Hard Rules", "\n".join(f"- {item}" for item in guidance))


def _initial_state_output_contract_module() -> PromptModule:
    return PromptModule(
        "C",
        "Output Contract",
        """
        Return only the structured fields requested by the schema.
        - `initial_database_str` must be a JSON string encoding the complete database dictionary.
        - `dependency_parameters_str` must be a JSON string encoding the complete dependency-parameter dictionary.
        - Treat the provided database and dependency-parameter examples as editable seeds for structure and realism.
        - Do not add free-form prose outside the structured fields.
        """,
    )


def _planning_result_module(planning_result: SequencePlanningResult) -> PromptModule:
    return PromptModule("D", "Planner Conditions", render_sequence_planning_result_markdown(planning_result))


def _sequence_requirements_module(sequence_requirements: list[str]) -> PromptModule:
    requirements = PlannerRequirements(prompt_requirements=sequence_requirements)
    return PromptModule(
        "E",
        "Sequence Requirements",
        render_planner_requirements_markdown(requirements),
    )


def _initial_state_generation_guidance_module(generation_guidance_prompts: list[str]) -> PromptModule:
    body = "\n".join(
        [
            "Generate the initial database and dependency parameters so these requirements hold:",
            *[f"- {prompt}" for prompt in generation_guidance_prompts],
        ]
    )
    return PromptModule("F", "Initial-State Generation Guidance", body)


def _user_known_generation_conditions_module(planning_result: SequencePlanningResult) -> PromptModule:
    if not planning_result.user_known_conditions:
        return PromptModule("P", "Planner User-Known Conditions", "- None.")
    lines = ["Satisfy these planner-proposed user-known conditions:"]
    for condition in planning_result.user_known_conditions:
        lines.append(f"- {condition.condition}")
        lines.append(f"  - Rationale: {condition.rationale}")
    return PromptModule("P", "Planner User-Known Conditions", "\n".join(lines))


def _action_sequence_module(
    actions: list[str],
    start_index: int,
    title: str,
    end_index_exclusive: int | None = None,
) -> PromptModule:
    rendered_actions = actions if end_index_exclusive is None else actions[:end_index_exclusive]
    return PromptModule("F", title, render_action_sequence_markdown(rendered_actions, start_index))


def _action_constraint_requirements_module(
    planner_evidence: PlannerEvidencePacket | None,
    *,
    actions: list[str],
    start_index: int,
    end_index_exclusive: int | None = None,
) -> PromptModule:
    return PromptModule(
        "F2",
        "Action Constraint Requirements",
        render_action_constraint_requirements_markdown_for_span(
            planner_evidence,
            actions=actions,
            start_index=start_index,
            end_index_exclusive=end_index_exclusive,
        ),
    )


def _sequence_reasoning_notes_module(planner_evidence: PlannerEvidencePacket | None) -> PromptModule:
    return PromptModule(
        "F3",
        "Sequence Reasoning Notes",
        render_sequence_reasoning_notes_markdown(planner_evidence),
    )


def _database_field_descriptions_module(
    database_descriptions: dict[str, Any] | None,
) -> PromptModule:
    body = "\n".join(
        [
            "Treat the database field descriptions as a concise schema map.",
            "Use them to understand field roles, not as a literal state payload.",
            "",
            render_database_descriptions_markdown(database_descriptions),
        ]
    )
    return PromptModule("G", "Database Field Descriptions", body)


def _database_seed_module(database: dict, indent_amount: int, *, editable: bool) -> PromptModule:
    value_label = "Editable database seed:" if editable else "Authoritative database state:"
    body = "\n".join([value_label, "```json", _json_block(database, indent_amount), "```"])
    title = "Editable Database Seed" if editable else "Authoritative Database State"
    return PromptModule("H", title, body)


def _dependency_parameter_context_module(
    *,
    editable: bool,
    dep_params: dict[str, Any] | None = None,
) -> PromptModule:
    body = render_dependency_parameter_context_markdown(editable=editable, dep_params=dep_params)
    title = "Dependency Parameter Context" if editable else "Authoritative Dependency Parameter State"
    return PromptModule("I", title, body)


def _dependency_parameter_keys_module(dep_params: dict[str, Any]) -> PromptModule:
    return PromptModule(
        "J",
        "Dependency Parameter Keys",
        render_dependency_parameter_keys_markdown(dep_params),
    )


def _dependency_parameter_seed_module(dep_params: dict, indent_amount: int, *, editable: bool) -> PromptModule:
    value_label = (
        "Editable dependency-parameter seed:"
        if editable
        else "Authoritative dependency-parameter state:"
    )
    body = "\n".join([value_label, "```json", _json_block(dep_params, indent_amount), "```"])
    title = "Editable Dependency-Parameter Seed" if editable else "Authoritative Dependency-Parameter State"
    return PromptModule("K", title, body)


def _user_known_output_contract_module() -> PromptModule:
    return PromptModule(
        "L",
        "Output Contract",
        """
        Return only the structured fields requested by the schema.
        - `user_known_list_str` must be a JSON string encoding a list of dictionaries.
        - Generate exactly one user-known dictionary per remaining action, in order.
        - Each `user_known` dictionary must contain exactly the listed keys for its step.
        - Extra keys inside `user_known` are invalid.
        - Each dictionary should contain only information the user could plausibly know.
        - Keep values realistic, internally consistent, and aligned with the fixed authoritative state.
        - When constraints require an existing relationship, choose a coherent value tuple from the authoritative state rather than mixing fields from unrelated rows.
        - When constraints require a mismatch or failed relationship, change the smallest relevant field while preserving any other required relationships for that step.
        - For a step whose expected outcome is `FAILURE`, do not generate a fully successful user-known tuple; intentionally make one listed failed dependency or constraint false while preserving unrelated required relationships.
        - If accepted prefix identity values cannot satisfy the current step's constraints, choose a different coherent identity tuple unless planner conditions explicitly tie the current step to the accepted prefix identity.
        - Vary non-identity user-known values across steps when constraints allow, but keep identity fields such as usernames consistent when planner or domain constraints require one user.
        - Do not invent facts that contradict or extend the fixed authoritative state.
        - `generation_reasoning_str` is optional and will be ignored by verification.
        - Do not add free-form prose outside the structured fields.
        """,
    )


def _quoted_csv(values: list[str]) -> str:
    return ", ".join(f"`{value}`" for value in values)


def _render_parameter_contract(parameter: dict[str, Any]) -> str:
    type_values = parameter.get("types") or []
    type_str = ", ".join(str(value) for value in type_values) if type_values else "unknown"
    description = parameter.get("description") or "No description provided."
    return f"Parameter `{parameter['name']}`: types `{type_str}`; description: {description}"


def _step_user_known_contract_module(
    step_user_known_contracts: list[dict[str, Any]],
    *,
    start_index: int,
) -> PromptModule:
    sections: list[str] = [
        "Use this exact per-step user-known contract for the remaining suffix.",
        "Do not omit required keys, rename keys, or add extra keys.",
        "",
    ]
    for idx, contract in enumerate(step_user_known_contracts, start=start_index):
        sections.append(f"Step {idx}: `{contract['action']}`")
        exact_keys = contract.get("exact_keys") or []
        if exact_keys:
            sections.append(f"Exact required keys: {_quoted_csv(exact_keys)}")
        else:
            sections.append("Exact required keys: none; return an empty dictionary for this step.")
        for parameter in contract.get("parameters") or []:
            sections.append(_render_parameter_contract(parameter))
        sections.append("")
    return PromptModule("M", "Per-Step User-Known Contract", "\n".join(sections).rstrip())


def _accepted_prefix_module(
    accepted_user_known_prefix: list[dict[str, Any]],
    actions: list[str],
    start_index: int,
) -> PromptModule:
    body = render_accepted_prefix_markdown(accepted_user_known_prefix, actions, start_index)
    return PromptModule("N", "Accepted Prefix", body)


def _regeneration_guidance_module(retry_requirement_prompts: list[str]) -> PromptModule:
    if retry_requirement_prompts:
        has_preformatted_guidance = any("\n" in line or re.match(r"^\d+\.\s", line) for line in retry_requirement_prompts)
        rendered_prompts = (
            retry_requirement_prompts
            if has_preformatted_guidance
            else [f"- {line}" for line in retry_requirement_prompts]
        )
    else:
        rendered_prompts = [
            "- Preserve all accepted prefix values exactly.",
            "- Generate only the remaining suffix outputs.",
        ]
    body = "\n".join(["Generate the remaining suffix with these requirements:", *rendered_prompts])
    return PromptModule("O", "Suffix Generation Guidance", body)


def build_idgp_prompt(
    *,
    planning_result: SequencePlanningResult,
    planner_evidence: PlannerEvidencePacket | None = None,
    actions: list[str],
    sequence_requirements: list[str],
    example_database: dict,
    example_database_descriptions: dict[str, Any] | None,
    example_dep_params: dict,
    indent_amount: int,
    generation_guidance_prompts: list[str] | None = None,
) -> str:
    modules = [
        _goal_module("Generate the initial database and dependency parameters for this future-aware action sequence."),
        _hard_rules_module(
            [
                "Use the planner DB and dependency-parameter conditions as authoritative generation requirements.",
                "Do not try to satisfy planner user-known conditions in the initial database or dependency parameters.",
                "Keep the resulting state believable and internally consistent.",
                "Change dependency-parameter values only when necessary to satisfy the sequence-level requirements.",
            ]
        ),
        _initial_state_output_contract_module(),
        _planning_result_module(planning_result),
        _action_sequence_module(actions, 0, "Action Sequence"),
        _sequence_requirements_module(sequence_requirements),
        _action_constraint_requirements_module(planner_evidence, actions=actions, start_index=0),
        _sequence_reasoning_notes_module(planner_evidence),
    ]
    if generation_guidance_prompts:
        modules.append(_initial_state_generation_guidance_module(generation_guidance_prompts))
    modules.extend([
        _database_field_descriptions_module(example_database_descriptions),
        _database_seed_module(example_database, indent_amount, editable=True),
        _dependency_parameter_context_module(editable=True, dep_params=example_dep_params),
        _dependency_parameter_seed_module(example_dep_params, indent_amount, editable=True),
    ])
    return _render_prompt(modules)


def build_iugp_prompt(
    *,
    planning_result: SequencePlanningResult,
    planner_evidence: PlannerEvidencePacket | None = None,
    start_index: int,
    end_index_exclusive: int | None = None,
    actions: list[str],
    current_database: dict,
    dep_params: dict,
    step_user_known_contracts: list[dict[str, Any]],
    indent_amount: int,
) -> str:
    modules = [
        _goal_module("Generate the user-known dictionaries for the current future-aware suffix."),
        _hard_rules_module(
            [
                "Use the planner user-known conditions and fixed state as authoritative.",
                "Generate realistic user-known values that make sense for the remaining actions.",
            ]
        ),
        _user_known_output_contract_module(),
        _planning_result_module(planning_result),
        _user_known_generation_conditions_module(planning_result),
        _database_seed_module(current_database, indent_amount, editable=False),
        _dependency_parameter_context_module(editable=False),
        _dependency_parameter_keys_module(dep_params),
        _action_constraint_requirements_module(
            planner_evidence,
            actions=actions,
            start_index=0,
            end_index_exclusive=end_index_exclusive,
        ),
        _sequence_reasoning_notes_module(planner_evidence),
        _step_user_known_contract_module(step_user_known_contracts, start_index=start_index),
        _action_sequence_module(actions, start_index, "Current Target Span", end_index_exclusive=end_index_exclusive),
    ]
    return _render_prompt(modules)


def build_it_ugp_prompt(
    *,
    planning_result: SequencePlanningResult,
    planner_evidence: PlannerEvidencePacket | None = None,
    start_index: int,
    end_index_exclusive: int | None = None,
    actions: list[str],
    current_database: dict,
    dep_params: dict,
    accepted_user_known_prefix: list[dict],
    step_user_known_contracts: list[dict[str, Any]],
    retry_requirement_prompts: list[str],
    indent_amount: int,
) -> str:
    modules = [
        _goal_module("Generate the remaining user-known dictionaries for the current future-aware suffix."),
        _hard_rules_module(
            [
                "Use the planner user-known conditions and fixed state as authoritative.",
                "Preserve all accepted prefix values exactly.",
                "Generate only the remaining suffix outputs.",
            ]
        ),
        _user_known_output_contract_module(),
        _planning_result_module(planning_result),
        _user_known_generation_conditions_module(planning_result),
        _database_seed_module(current_database, indent_amount, editable=False),
        _dependency_parameter_context_module(editable=False),
        _dependency_parameter_keys_module(dep_params),
        _action_constraint_requirements_module(
            planner_evidence,
            actions=actions,
            start_index=start_index,
            end_index_exclusive=end_index_exclusive,
        ),
        _sequence_reasoning_notes_module(planner_evidence),
        _accepted_prefix_module(accepted_user_known_prefix, actions, start_index),
        _step_user_known_contract_module(step_user_known_contracts, start_index=start_index),
        _action_sequence_module(actions, start_index, "Current Target Span", end_index_exclusive=end_index_exclusive),
        _regeneration_guidance_module(retry_requirement_prompts),
    ]
    return _render_prompt(modules)
