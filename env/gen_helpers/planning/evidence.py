from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from env.gen_helpers.planner.dependency_schema import dependency_parameter_keys
from env.gen_helpers.planner.guidance.common import build_state_change_summary_section
from env.gen_helpers.planner.service import (
    DOMAIN_ACTION_FAILURE_STATE_CHANGES,
    DOMAIN_ACTION_STATE_CHANGES,
)
from env.gen_helpers.planner.types import (
    ConstraintProgressionRow,
    PlannerEvidencePacket,
    PlannerStepContext,
)
from env.gen_helpers.task_generation import gather_verb_constrs
from env.gen_helpers.task_permutation import get_failed_subtree, get_generation_facing_task_perm
from env.gen_helpers.sequence_identity import canonical_hconstr_key
from env.helpers import (
    dependency_mapping_prompt_value,
    dependency_mapping_user_param_name,
    is_constr,
    is_emptyconstr,
    orig_dep,
    tuple_to_dict,
)
from env.helpers.types import Dep


def _strip_constraint_list_prefix(lines: list[str]) -> list[str]:
    return [re.sub(r"^\d+\.\s*", "", line) for line in lines]


def _flatten_failed_constraint_task(
    dep,
    task_perm: dict[tuple, int],
) -> dict[tuple, int]:
    failed_subtree = get_failed_subtree(dep, task_perm)
    if failed_subtree is None:
        return {}

    failed_task: dict[tuple, int] = {}

    def _recur(node) -> None:
        if is_emptyconstr(node):
            return
        if is_constr(node):
            hashed_constr = canonical_hconstr_key(node)
            failed_task[hashed_constr] = task_perm[hashed_constr]
            return
        for child in node[1]:
            _recur(child)

    _recur(failed_subtree)
    return failed_task


def _gather_constraint_placeholders(*tasks: dict[tuple, int]) -> list[str]:
    placeholders: list[str] = []
    seen: set[str] = set()
    for task in tasks:
        for key in task:
            if task[key] < 0:
                continue
            if (
                not isinstance(key, tuple)
                or len(key) != 3
                or key[0] != "single"
                or key[2] is None
            ):
                continue
            param_mapping = tuple_to_dict(key[2])
            if param_mapping is None:
                continue
            for placeholder in param_mapping.values():
                placeholder = dependency_mapping_user_param_name(placeholder)
                if placeholder is None or placeholder in seen:
                    continue
                seen.add(placeholder)
                placeholders.append(placeholder)
    return placeholders


def _constraint_key_parts(key: tuple) -> tuple[str, dict[str, Any]] | None:
    if (
        not isinstance(key, tuple)
        or len(key) != 3
        or key[0] != "single"
    ):
        return None
    constraint = orig_dep(key)
    if not constraint or not isinstance(constraint, tuple) or len(constraint) != 3:
        return None
    constraint_name = re.sub(r"^not ", "", constraint[1])
    return constraint_name, constraint[2] or {}


def _constraint_description_template(
    constraint_name: str,
    positive_constraint_descriptions: dict[str, str],
    negative_constraint_descriptions: dict[str, str],
) -> str | None:
    return positive_constraint_descriptions.get(constraint_name) or negative_constraint_descriptions.get(
        constraint_name
    )


def _render_constraint_progression_description(
    constraint_name: str,
    parameters: dict[str, Any],
    positive_constraint_descriptions: dict[str, str],
    negative_constraint_descriptions: dict[str, str],
    example_dep_params: dict[str, Any],
) -> str:
    description_template = _constraint_description_template(
        constraint_name,
        positive_constraint_descriptions,
        negative_constraint_descriptions,
    )
    if description_template is None:
        return "No description available."

    variable_mapping = {
        key: dependency_mapping_prompt_value(value)
        for key, value in parameters.items()
    }
    variable_mapping.update({key: key for key in example_dep_params})
    try:
        return description_template.format(**variable_mapping)
    except (KeyError, IndexError, ValueError):
        return description_template


def _constraint_description_available(
    key: tuple,
    value: int,
    positive_constraint_descriptions: dict[str, str],
    negative_constraint_descriptions: dict[str, str],
) -> bool:
    key_parts = _constraint_key_parts(key)
    if key_parts is None:
        return False
    constraint_name, _parameters = key_parts
    if value:
        return constraint_name in positive_constraint_descriptions
    return constraint_name in negative_constraint_descriptions


def _filter_described_constraint_task(
    task: dict[tuple, int],
    positive_constraint_descriptions: dict[str, str],
    negative_constraint_descriptions: dict[str, str],
) -> dict[tuple, int]:
    return {
        key: value
        for key, value in task.items()
        if value >= 0
        and _constraint_description_available(
            key,
            value,
            positive_constraint_descriptions,
            negative_constraint_descriptions,
        )
    }


def _build_constraint_progression(
    *,
    action_count: int,
    actions: list[str],
    action_task_perms: list[dict[tuple, int]],
    action_dependency_trees: Mapping[str, Dep] | None = None,
    positive_constraint_descriptions: dict[str, str],
    negative_constraint_descriptions: dict[str, str],
    example_dep_params: dict[str, Any],
) -> list[ConstraintProgressionRow]:
    progression_rows: list[ConstraintProgressionRow] = []
    row_lookup: dict[tuple[str, tuple[tuple[str, Any], ...]], ConstraintProgressionRow] = {}

    for step_index, task in enumerate(action_task_perms[:action_count]):
        action = actions[step_index]
        if action_dependency_trees is not None and action in action_dependency_trees:
            task = get_generation_facing_task_perm(action_dependency_trees[action], task)
        for key, raw_value in task.items():
            if raw_value < 0:
                continue
            key_parts = _constraint_key_parts(key)
            if key_parts is None:
                continue
            constraint_name, parameters = key_parts
            row_key = (constraint_name, tuple(sorted(parameters.items())))
            row = row_lookup.get(row_key)
            if row is None:
                row = ConstraintProgressionRow(
                    constraint_name=constraint_name,
                    parameters=parameters,
                    description=_render_constraint_progression_description(
                        constraint_name,
                        parameters,
                        positive_constraint_descriptions,
                        negative_constraint_descriptions,
                        example_dep_params,
                    ),
                    values=["not_applicable"] * action_count,
                )
                row_lookup[row_key] = row
                progression_rows.append(row)
            row.values[step_index] = "T" if raw_value else "F"

    return progression_rows


def build_planner_evidence_packet(
    *,
    domain_str: str,
    actions: list[str],
    action_task_perms: list[dict[tuple, int]],
    action_task_results: list[int],
    constr_action_results: list[int],
    list_sequence_prompt: list[str],
    action_dependency_trees: Mapping[str, Dep],
    prompting_static_info: tuple,
    prompting_constructed_info: tuple,
) -> PlannerEvidencePacket:
    (
        _assist_name,
        _assist_instr,
        action_descriptions,
        action_returns,
        positive_constraint_descriptions,
        negative_constraint_descriptions,
        _action_params_user_not_needed,
        _generation_excluded_actions,
        _action_param_descriptions,
    ) = prompting_static_info
    (
        _action_parameters,
        _action_parameter_types,
        _example_database,
        _example_database_descriptions,
        example_dep_params,
        set_state_tracker_constr_str,
    ) = prompting_constructed_info

    step_contexts: list[PlannerStepContext] = []
    constraint_progression = _build_constraint_progression(
        action_count=len(actions),
        actions=actions,
        action_task_perms=action_task_perms,
        action_dependency_trees=action_dependency_trees,
        positive_constraint_descriptions=positive_constraint_descriptions,
        negative_constraint_descriptions=negative_constraint_descriptions,
        example_dep_params=example_dep_params,
    )
    deterministic_state_change_summaries = build_state_change_summary_section(
        actions=actions,
        action_task_results=action_task_results,
        constr_action_results=constr_action_results,
        action_state_changes=DOMAIN_ACTION_STATE_CHANGES.get(domain_str),
        action_failure_state_changes=DOMAIN_ACTION_FAILURE_STATE_CHANGES.get(domain_str),
    )
    for step_index, action in enumerate(actions):
        expected_outcome_bool = bool(
            action_task_results[step_index]
            if constr_action_results[step_index] < 0
            else constr_action_results[step_index]
        )
        raw_action_task_perm = action_task_perms[step_index]
        generation_action_task_perm = (
            get_generation_facing_task_perm(action_dependency_trees[action], raw_action_task_perm)
            if action in action_dependency_trees
            else raw_action_task_perm
        )
        failed_constraint_task: dict[tuple, int] = {}
        described_action_task_perm = _filter_described_constraint_task(
            generation_action_task_perm,
            positive_constraint_descriptions,
            negative_constraint_descriptions,
        )
        rendered_constraints = gather_verb_constrs(
            described_action_task_perm,
            positive_constraint_descriptions,
            negative_constraint_descriptions,
            example_dep_params,
            set_state_tracker_constr_str,
        )
        failed_constraint_descriptions = None
        if not expected_outcome_bool and action in action_dependency_trees:
            failed_constraint_task = _flatten_failed_constraint_task(
                action_dependency_trees[action],
                raw_action_task_perm,
            )
            failed_constraint_task = {
                key: value
                for key, value in failed_constraint_task.items()
                if key in generation_action_task_perm
            }
            described_failed_constraint_task = _filter_described_constraint_task(
                failed_constraint_task,
                positive_constraint_descriptions,
                negative_constraint_descriptions,
            )
            rendered_failed_constraints = gather_verb_constrs(
                described_failed_constraint_task,
                positive_constraint_descriptions,
                negative_constraint_descriptions,
                example_dep_params,
                set_state_tracker_constr_str,
            )
            if rendered_failed_constraints != "No constraints to consider.":
                failed_constraint_descriptions = _strip_constraint_list_prefix(
                    rendered_failed_constraints.splitlines()
                )
        parameter_placeholders = _gather_constraint_placeholders(
            generation_action_task_perm,
            failed_constraint_task,
        )
        step_contexts.append(
            PlannerStepContext(
                step_index=step_index,
                action=action,
                expected_outcome="success" if expected_outcome_bool else "failure",
                action_description=action_descriptions.get(action) or None,
                action_return_description=action_returns.get(action) or None,
                constraint_descriptions=(
                    rendered_constraints.splitlines()
                    if rendered_constraints != "No constraints to consider."
                    else None
                ),
                failed_constraint_descriptions=failed_constraint_descriptions,
                parameter_placeholders=parameter_placeholders or None,
            )
        )
    implicit_rules = [
        "Repeated failed actions with the same reason should generally use distinct user-known values when distinct attempts are needed.",
    ]
    if domain_str != "hotel":
        implicit_rules.insert(
            0,
            "Authenticated identity should remain coherent only across causally linked login-based actions; repeated schema placeholder names alone do not require the same literal identity, and failed identity or account-existence steps may intentionally use different or mismatched user-known values.",
        )
    return PlannerEvidencePacket(
        domain=domain_str,
        dependency_parameter_keys=dependency_parameter_keys(example_dep_params),
        step_contexts=step_contexts,
        constraint_progression=constraint_progression,
        state_change_summaries=deterministic_state_change_summaries,
        deterministic_filter_guidance=list(list_sequence_prompt),
        verifier_owned_checks=[
            "Initial database and dependency-parameter deterministic sequence verifiers run before critic review.",
            "Database, dependency-parameter, and user-known deterministic filters remain authoritative.",
            "Per-step and progressive suffix verifiers remain authoritative after user-known generation.",
        ],
        implicit_rules=implicit_rules,
        inherent_limitations=[
            "The scenario reference time/date is fixed and does not progress during the generated sequence.",
        ],
    )
