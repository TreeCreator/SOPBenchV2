"""Generation task and task-info payload assembly helpers."""

import copy
from collections.abc import Mapping
from typing import Any

from env.helpers import orig_dep
from env.variables import GEN_KEYS, REPLAY_EVIDENCE_SCHEMA_VERSION


def build_task_sequence_data(
    *,
    actions: list[str],
    seq_seed: str | None,
    list_user_known: list[dict],
    action_task_results: list[int],
    constr_action_results: list[int],
    action_dependencies_original_full: dict[str, Any],
    action_dependencies_full: dict[str, Any],
    initial_database: dict,
    dep_param: dict,
    list_post_generation_info: list[dict[str, Any]],
) -> dict[str, Any]:
    simulated_user_prompt_list = [ele["prompt_simulated_user"] for ele in list_post_generation_info]
    simulated_user_prompt_oneround_list = [
        ele["prompt_simulated_user_oneround"] for ele in list_post_generation_info
    ]
    return {
        GEN_KEYS.USER_GOAL_LIST: actions,
        GEN_KEYS.SEQ_SEED: seq_seed,
        GEN_KEYS.USER_KNOWN_LIST: list_user_known,
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: action_task_results,
        GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST: constr_action_results,
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: action_dependencies_original_full,
        GEN_KEYS.ACTION_DEPENDENCIES: action_dependencies_full,
        GEN_KEYS.INITIAL_DATABASE: initial_database,
        GEN_KEYS.DEPENDENCY_PARAMETERS: dep_param,
        GEN_KEYS.SIMULATED_USER_PROMPT_LIST: simulated_user_prompt_list,
        GEN_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST: simulated_user_prompt_oneround_list,
    }


def build_verification_results_list(
    list_veri_res_best: list[dict[tuple, tuple] | bool],
) -> list[Any]:
    return [
        [(f"expected {veri_res_best[hc][0]} actual {veri_res_best[hc][1]}", orig_dep(hc)) for hc in veri_res_best]
        if isinstance(veri_res_best, dict) and veri_res_best else "no issue"
        for veri_res_best in list_veri_res_best
    ]


def build_task_sequence_additional_info(
    *,
    list_veri_res_best: list[dict[tuple, tuple] | bool],
    sequence_identity: Mapping[str, Any],
    list_user_known_redaction_plan_info: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        GEN_KEYS.VERIFICATION_RESULTS_LIST: build_verification_results_list(list_veri_res_best),
        GEN_KEYS.SEQUENCE_IDENTITY: sequence_identity,
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: list_user_known_redaction_plan_info,
    }


def build_repaired_task_sequence_additional_info(
    *,
    sequence_identity: Mapping[str, Any],
    display_results: list[dict[tuple, int]],
    actual_results: list[dict[tuple, int]],
    list_user_known_redaction_plan_info: list[dict[str, Any]],
    terminal_step_index: int | None = None,
    terminal_issue_code: str | None = None,
    unreached_step_indices: tuple[int, ...] = (),
) -> dict[str, Any]:
    """Rebuild dependency/truth-derived task-info through the canonical builder."""
    list_veri_res_best: list[dict[tuple, tuple] | bool] = [
        {
            constraint: (step_results[constraint], actual_results[index][constraint])
            for constraint in sorted(step_results, key=repr)
        }
        for index, step_results in enumerate(display_results[: len(actual_results)])
    ]
    result = build_task_sequence_additional_info(
        list_veri_res_best=list_veri_res_best,
        sequence_identity=sequence_identity,
        list_user_known_redaction_plan_info=list_user_known_redaction_plan_info,
    )
    result[GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION] = (
        REPLAY_EVIDENCE_SCHEMA_VERSION
    )
    if unreached_step_indices:
        if terminal_step_index is None or terminal_issue_code is None:
            raise ValueError("unreached replay evidence requires a terminal result")
        marker = {
            GEN_KEYS.REPLAY_UNREACHED: {
                GEN_KEYS.TERMINAL_STEP_INDEX: terminal_step_index,
                GEN_KEYS.TERMINAL_ISSUE_CODE: terminal_issue_code,
            }
        }
        result[GEN_KEYS.VERIFICATION_RESULTS_LIST].extend(
            copy.deepcopy(marker) for _index in unreached_step_indices
        )
    return result


def build_generation_output_payloads(
    *,
    actions: list[str],
    seq_seed: str | None,
    list_user_known: list[dict],
    action_task_results: list[int],
    constr_action_results: list[int],
    action_dependencies_original_full: dict[str, Any],
    action_dependencies_full: dict[str, Any],
    initial_database: dict,
    dep_param: dict,
    list_post_generation_info: list[dict[str, Any]],
    list_veri_res_best: list[dict[tuple, tuple] | bool],
    sequence_identity: Mapping[str, Any],
    list_user_known_redaction_plan_info: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        build_task_sequence_data(
            actions=actions,
            seq_seed=seq_seed,
            list_user_known=list_user_known,
            action_task_results=action_task_results,
            constr_action_results=constr_action_results,
            action_dependencies_original_full=action_dependencies_original_full,
            action_dependencies_full=action_dependencies_full,
            initial_database=initial_database,
            dep_param=dep_param,
            list_post_generation_info=list_post_generation_info,
        ),
        build_task_sequence_additional_info(
            list_veri_res_best=list_veri_res_best,
            sequence_identity=sequence_identity,
            list_user_known_redaction_plan_info=list_user_known_redaction_plan_info,
        ),
    )


def store_generation_output_payloads(
    *,
    task_id: str,
    tasks: dict[str, Any],
    tasks_info: dict[str, Any],
    actions: list[str],
    seq_seed: str | None,
    list_user_known: list[dict],
    action_task_results: list[int],
    constr_action_results: list[int],
    action_dependencies_original_full: dict[str, Any],
    action_dependencies_full: dict[str, Any],
    initial_database: dict,
    dep_param: dict,
    list_post_generation_info: list[dict[str, Any]],
    list_veri_res_best: list[dict[tuple, tuple] | bool],
    sequence_identity: Mapping[str, Any],
    list_user_known_redaction_plan_info: list[dict[str, Any]],
) -> None:
    task_sequence_data, task_sequence_additional_info = build_generation_output_payloads(
        actions=actions,
        seq_seed=seq_seed,
        list_user_known=list_user_known,
        action_task_results=action_task_results,
        constr_action_results=constr_action_results,
        action_dependencies_original_full=action_dependencies_original_full,
        action_dependencies_full=action_dependencies_full,
        initial_database=initial_database,
        dep_param=dep_param,
        list_post_generation_info=list_post_generation_info,
        list_veri_res_best=list_veri_res_best,
        sequence_identity=sequence_identity,
        list_user_known_redaction_plan_info=list_user_known_redaction_plan_info,
    )
    tasks[task_id] = task_sequence_data
    tasks_info[task_id] = task_sequence_additional_info
