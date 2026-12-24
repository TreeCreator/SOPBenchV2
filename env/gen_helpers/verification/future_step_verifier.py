from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from typing import Any, Optional

from env.gen_helpers import (
    VerificationTaskPayload,
    apply_sensitive_randomization_state,
    dfsgather_params_task,
    get_generation_facing_task_perm,
    register_protected_return_values,
    scan_and_randomize_database,
    summarize_final_seen_delta,
    verify_correct_data_format,
    verify_generation_success,
)
from env.gen_helpers.generation_logging import log_transform_event
from env.variables import (
    gather_database_consistency_exception_rules,
    gather_sensitive_randomization_mapping,
)


def _future_aware_constraint_signature(constr: Any) -> str:
    try:
        if isinstance(constr, tuple) and len(constr) >= 2:
            name = str(constr[1])
            params = constr[2] if len(constr) >= 3 else ()
            if isinstance(params, tuple):
                if params and all(not isinstance(item, tuple) for item in params) and len(params) % 2 == 0:
                    param_names = [str(params[index]) for index in range(0, len(params), 2)]
                else:
                    param_names = []
                    for item in params:
                        if isinstance(item, tuple) and item:
                            param_names.append(str(item[0]))
                        else:
                            param_names.append(str(item))
                return f"{name}({','.join(param_names)})"
            if isinstance(params, Mapping):
                return f"{name}({','.join(str(key) for key in params)})"
            return f"{name}({params})"
    except Exception:
        pass
    return str(constr)


def _future_aware_verification_mismatches(veri: Any) -> list[dict[str, Any]]:
    if not isinstance(veri, Mapping):
        return []
    verification = veri.get("verification")
    if not isinstance(verification, Mapping):
        return []
    ignored_constraints = set(veri.get("ignored_constraints") or [])
    mismatches: list[dict[str, Any]] = []
    for key, result in verification.items():
        if key in ignored_constraints:
            continue
        try:
            expected, actual = result
        except Exception:
            continue
        if expected > -1 and expected != actual:
            mismatches.append(
                {
                    "constraint": _future_aware_constraint_signature(key),
                    "expected": expected,
                    "actual": actual,
                }
            )
    return mismatches


def verify_future_aware_step(
    *,
    action: str,
    user_known: dict,
    current_database: dict,
    dep_params: dict,
    action_task_perm: dict[tuple, int],
    action_task_result: bool,
    constr_action_result: bool,
    prompting_constructed_info: tuple,
    verification_static_info: tuple,
    verification_constructed_info: tuple,
    global_seed: int,
    final_seen: dict[str, dict[str, dict[str, Any]]],
    task_index: int,
    seq_seed: str | None = None,
    indent_amount: int = 2,
) -> tuple[
    bool,
    Optional[dict],
    dict,
    Optional[dict],
    Optional[dict[str, dict[str, dict[str, Any]]]],
    list[tuple[str, Any]],
]:
    (
        action_parameters,
        action_parameter_types,
        example_database,
        _example_database_descriptions,
        _example_dep_params,
        _set_state_tracker_constr_str,
    ) = prompting_constructed_info
    (
        _action_parameter_types_v,
        domain_str,
        aid,
        cl,
        cd,
    ) = verification_static_info
    (
        action_dependencies_full,
        action_dependencies_permutation_full,
        _action_parameters_v,
    ) = verification_constructed_info
    sensitive_randomization_mapping = gather_sensitive_randomization_mapping(domain_str)
    database_consistency_exception_rules = gather_database_consistency_exception_rules(domain_str)
    attempt_final_seen = copy.deepcopy(final_seen)
    generation_action_task_perm = (
        get_generation_facing_task_perm(action_dependencies_permutation_full[action], action_task_perm)
        if action in action_dependencies_permutation_full
        else action_task_perm
    )
    action_params = set(action_parameters[action]) if action in action_parameters else set()
    user_params = action_params | dfsgather_params_task(generation_action_task_perm)
    user_known_eval = copy.deepcopy(user_known)
    if sensitive_randomization_mapping:
        log_transform_event("raw_user_known", user_known, task_index, "pre_action", indent_amount)
        user_known_eval = apply_sensitive_randomization_state(
            user_known_eval,
            "user_known",
            sensitive_randomization_mapping,
            global_seed,
            attempt_final_seen,
            task_index,
        )
        if user_known_eval != user_known:
            log_transform_event("randomized_user_known", user_known_eval, task_index, "pre_action", indent_amount)
    task_obj = VerificationTaskPayload.from_dicts(copy.deepcopy(current_database), dep_params, user_known_eval)
    format_code = verify_correct_data_format(
        task_obj,
        example_database,
        dep_params,
        user_params,
        action_parameter_types,
        database_consistency_exception_rules,
    )
    if format_code:
        return False, None, {"basic_verification_code": format_code}, None, None, []
    gen_veri_results_encoded, final_db, gen_veri_data, ignored_constraints, action_return_log = verify_generation_success(
        task_obj,
        domain_str,
        action,
        aid,
        action_dependencies_full,
        action_dependencies_permutation_full,
        generation_action_task_perm,
        action_task_result,
        constr_action_result,
        cl,
        cd,
        action_parameters,
        seq_seed=seq_seed,
    )
    ok = gen_veri_results_encoded == (1 << 3) - 1
    randomized_final_db = final_db
    if ok and final_db is not None and sensitive_randomization_mapping:
        raw_final_db = copy.deepcopy(final_db)
        log_transform_event("raw_final_db", raw_final_db, task_index, "post_action", indent_amount)
        register_protected_return_values(
            sensitive_randomization_mapping,
            action_return_log,
            attempt_final_seen,
            task_index,
        )
        randomized_final_db = scan_and_randomize_database(
            final_db,
            sensitive_randomization_mapping,
            global_seed,
            attempt_final_seen,
            task_index,
        )
        if randomized_final_db != raw_final_db:
            log_transform_event("randomized_final_db", randomized_final_db, task_index, "post_action", indent_amount)
        final_seen_delta = summarize_final_seen_delta(final_seen, attempt_final_seen)
        if final_seen_delta:
            log_transform_event("final_seen_new_entries", final_seen_delta, task_index, "post_action", indent_amount)
            log_transform_event(
                "final_seen_after_post_action_randomization",
                attempt_final_seen,
                task_index,
                "post_action",
                indent_amount,
            )
    return ok, randomized_final_db if ok else None, {
        "verification": gen_veri_data,
        "ignored_constraints": list(ignored_constraints),
        "encoded": gen_veri_results_encoded,
    }, user_known_eval if ok else None, attempt_final_seen if ok else None, action_return_log if ok else []


async def async_verify_future_aware_step(
    **kwargs: Any,
) -> tuple[
    bool,
    Optional[dict],
    dict,
    Optional[dict],
    Optional[dict[str, dict[str, dict[str, Any]]]],
    list[tuple[str, Any]],
]:
    return verify_future_aware_step(**kwargs)


def _normalize_user_known_to_exact_keys(
    user_known: Mapping[str, Any],
    exact_keys: Iterable[str],
) -> dict[str, Any]:
    allowed_keys = set(exact_keys)
    return {key: value for key, value in user_known.items() if key in allowed_keys}
