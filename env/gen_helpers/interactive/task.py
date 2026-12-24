"""Interactive task generation with verifier tool-calls."""

from __future__ import annotations

from datetime import datetime
from textwrap import dedent
from typing import Any, Optional, cast
import copy
import json
import uuid

from opentelemetry.sdk.metrics import Counter, Histogram
from llm.helpers.types import ProviderCapabilityError, ProviderRequestOptions

from env.helpers import (
    OptionChecker,
    dict_to_tuple,
    dfsgather_dep_tree_vis,
    get_dict_str,
    modify_prompt,
)
from env.gen_helpers import (
    DatabaseFilter,
    SequenceFilterVerifier,
    Task,
    TaskInitial,
    TaskIterative,
    apply_sensitive_randomization_taskobj,
    dfsreplace_placeholder_taskobj,
    dfsgather_params_task,
    gather_verb_constrs,
    get_database_prompt,
    get_dep_params_prompt,
    get_generation_facing_task_perm,
    get_task_obj_str,
    get_user_known_prompt,
    modify_prompt_inter_task,
    modify_prompt_sequence_constr,
    register_protected_return_values,
    scan_and_randomize_database,
    summarize_final_seen_delta,
    verbalized_list_values,
    verify_correct_data_format,
    verify_generation_success,
)
from env.gen_helpers.generation_logging import log_transform_event
from env.gen_helpers.chat_types import ChatCompletionMessageParam
from env.gen_helpers.task_generation import (
    _capture_requested_model_context,
    _normalize_generation_usage,
)
from env.gen_helpers.interactive.retry import (
    _build_iterative_retry_prompt,
    _build_progressive_suffix_retry_prompt,
    _constraint_to_signature,
    _feedback_message,
)
from env.gen_helpers.interactive.runtime import (
    InteractiveSessionState,
    VerifierToolResult,
    get_interactive_runtime,
)
from env.gen_helpers.interactive.schema import (
    _classify_task_schema_error,
    _expected_payload_keys,
    _extract_json_object,
    _normalize_payload_for_task_schema,
    _schema_retry_message,
)
from env.gen_helpers.interactive.tools import (
    _assistant_message_param,
    _system_message,
    _tool_message,
    _user_message,
    get_expected_verifier_tool_name,
)
from env.gen_helpers.prompts.retry_guidance import build_progressive_suffix_retry_prompts
from env.gen_helpers.prompts.task_prompts import (
    prompt_task_initial_template,
    prompt_task_iterative_template,
    system_prompt,
)
from env.gen_helpers.verification.progressive_suffix import log_progressive_suffix_failure_event
from env.misc_helpers.logs_and_metrics import get_logger, get_metrics
from env.variables import (
    gather_database_consistency_exception_rules,
    gather_sensitive_randomization_mapping,
)

def _log_interactive_event(
    session: InteractiveSessionState,
    event_type: str,
    payload: dict[str, Any],
):
    runtime = get_interactive_runtime()
    if runtime is None:
        return
    runtime.event_logger.write(
        {
            "event_type": event_type,
            "sequence_id": session.sequence_id,
            "task_index": session.task_index,
            "task_attempt": session.task_attempt,
            "session_id": session.session_id,
            "turn_index": session.turn_index,
            "phase": session.phase,
            **payload,
        }
    )


def _log_prompt_sidecar_event(session: InteractiveSessionState, prompt_text: str):
    runtime = get_interactive_runtime()
    if runtime is None or runtime.prompt_logger is None:
        return
    runtime.prompt_logger.write(
        {
            "event_type": "prompt",
            "sequence_id": session.sequence_id,
            "task_index": session.task_index,
            "task_attempt": session.task_attempt,
            "session_id": session.session_id,
            "turn_index": session.turn_index,
            "phase": session.phase,
            "prompt_text": prompt_text,
            "prompt_size": len(prompt_text),
        }
    )

def _append_inline_retry_prompt(session: InteractiveSessionState, prompt_text: str):
    session.messages.append(_user_message(prompt_text))
    _log_prompt_sidecar_event(session, prompt_text)
    _log_interactive_event(session, "assistant_output", {"prompt_appended": True, "prompt_size": len(prompt_text)})


async def _chat_completion_create(client: Any, messages: list[ChatCompletionMessageParam], chatgpt_kwargs: dict) -> Any:
    if not hasattr(client, "complete_result"):
        raise ProviderCapabilityError("Interactive generation requires a provider-neutral complete_result() client.")
    requested_model = _capture_requested_model_context(
        chatgpt_kwargs,
        client,
    )
    result = await client.complete_result(
        messages=[dict(message) for message in messages],
        options=ProviderRequestOptions(
            temperature=chatgpt_kwargs.get("temperature"),
            top_p=chatgpt_kwargs.get("top_p"),
            max_tokens=chatgpt_kwargs.get("max_tokens", chatgpt_kwargs.get("max_completion_tokens")),
            params={
                key: value
                for key, value in chatgpt_kwargs.items()
                if key not in {"model", "temperature", "top_p", "max_tokens", "max_completion_tokens"}
            },
        ),
    )
    completion = getattr(result, "completion", None) or getattr(result, "raw_completion", None)
    usage = _normalize_generation_usage(
        result,
        client,
        requested_model=requested_model,
    )
    if completion is not None:
        return type(
            "_ProviderNeutralCompletion",
            (),
            {
                "choices": getattr(completion, "choices", []),
                "usage": usage,
            },
        )()
    return type(
        "_ProviderNeutralCompletion",
        (),
        {
            "choices": [type("_Choice", (), {"message": getattr(result, "message", None)})()],
            "usage": usage,
        },
    )()


def _parse_task_obj_from_payload(
    payload: dict[str, Any],
    task_type: type[Task],
    first_task_in_sequence: bool,
    initial_database: Optional[dict[str, Any]],
    dep_params: Optional[dict[str, Any]],
    indent_amount: int,
) -> tuple[Optional[Task], Optional[str]]:
    data = _normalize_payload_for_task_schema(payload, first_task_in_sequence)
    if not first_task_in_sequence:
        if "initial_database_str" not in data and initial_database is not None:
            data["initial_database_str"] = json.dumps(initial_database, indent=indent_amount)
        if "dependency_parameters_str" not in data and dep_params is not None:
            data["dependency_parameters_str"] = json.dumps(dep_params, indent=indent_amount)
    schema_error = _classify_task_schema_error(data, first_task_in_sequence)
    if schema_error is not None:
        return None, schema_error
    try:
        if task_type is TaskInitial:
            obj = TaskInitial.model_validate(data)
            return obj, None
        obj = TaskIterative.model_validate(data)
        if not first_task_in_sequence:
            obj.initial_database_str = json.dumps(initial_database, indent=indent_amount)
            obj.dependency_parameters_str = json.dumps(dep_params, indent=indent_amount)
        return obj, None
    except Exception as e:
        return None, _classify_task_schema_error(data, first_task_in_sequence, e) or str(e)


def _evaluate_candidate(
    task_obj: Task,
    first_task_in_sequence: bool,
    initial_database: Optional[dict[str, Any]],
    dep_params: Optional[dict[str, Any]],
    indent_amount: int,
    action: str,
    action_task_perm: dict[tuple, int],
    action_task_result: bool,
    constr_action_result: bool,
    sequence_filter_verifier: Optional[SequenceFilterVerifier],
    list_sequence_prompt: Optional[list[str]],
    post_action_sequence_prompt: Optional[list[str]],
    post_action_sequence_filter_verifier: Optional[SequenceFilterVerifier],
    database_filter: Optional[DatabaseFilter],
    example_database: dict,
    dep_params_for_prompt: dict,
    user_params: set[str],
    action_parameter_types: dict,
    verification_static_info: tuple,
    verification_constructed_info: tuple,
    final_seen: dict[str, dict[str, dict[str, Any]]],
    global_seed: int,
    task_index: int,
    seq_seed: str | None = None,
) -> tuple[VerifierToolResult, Any, dict[str, dict[str, dict[str, Any]]], Task, dict[tuple, tuple], list[tuple[str, Any]]]:
    logger = get_logger()
    (
        _action_parameter_types_ver,
        domain_str,
        aid,
        cl,
        cd,
    ) = verification_static_info
    (
        action_dependencies_full,
        action_dependencies_permutation_full,
        action_parameters_ver,
    ) = verification_constructed_info
    sensitive_randomization_mapping = gather_sensitive_randomization_mapping(domain_str)
    database_consistency_exception_rules = gather_database_consistency_exception_rules(domain_str)

    attempt_final_seen = copy.deepcopy(final_seen)
    task_obj_eval = copy.deepcopy(task_obj)
    if not first_task_in_sequence:
        task_obj_eval.initial_database_str = json.dumps(initial_database, indent=indent_amount)
        task_obj_eval.dependency_parameters_str = json.dumps(dep_params, indent=indent_amount)

    raw_initial_database = json.loads(task_obj_eval.initial_database_str) if first_task_in_sequence else None
    raw_user_known = json.loads(task_obj_eval.user_known_str)
    if sensitive_randomization_mapping:
        if first_task_in_sequence and raw_initial_database is not None:
            log_transform_event("raw_initial_database", raw_initial_database, task_index, "pre_action", indent_amount)
        log_transform_event("raw_user_known", raw_user_known, task_index, "pre_action", indent_amount)

    task_obj_eval = dfsreplace_placeholder_taskobj(task_obj_eval)
    post_placeholder_initial_database = json.loads(task_obj_eval.initial_database_str) if first_task_in_sequence else None
    post_placeholder_user_known = json.loads(task_obj_eval.user_known_str)
    if sensitive_randomization_mapping:
        if first_task_in_sequence and raw_initial_database is not None and post_placeholder_initial_database != raw_initial_database:
            log_transform_event(
                "post_placeholder_initial_database",
                post_placeholder_initial_database,
                task_index,
                "pre_action",
                indent_amount,
            )
        if post_placeholder_user_known != raw_user_known:
            log_transform_event(
                "post_placeholder_user_known",
                post_placeholder_user_known,
                task_index,
                "pre_action",
                indent_amount,
            )

    task_obj_eval = apply_sensitive_randomization_taskobj(
        task_obj_eval,
        sensitive_randomization_mapping,
        global_seed,
        attempt_final_seen,
        first_task_in_sequence,
        task_index,
    )
    randomized_initial_database = json.loads(task_obj_eval.initial_database_str) if first_task_in_sequence else None
    randomized_user_known = json.loads(task_obj_eval.user_known_str)
    if sensitive_randomization_mapping:
        if first_task_in_sequence and post_placeholder_initial_database is not None and randomized_initial_database != post_placeholder_initial_database:
            log_transform_event(
                "randomized_initial_database",
                randomized_initial_database,
                task_index,
                "pre_action",
                indent_amount,
            )
        if randomized_user_known != post_placeholder_user_known:
            log_transform_event(
                "randomized_user_known",
                randomized_user_known,
                task_index,
                "pre_action",
                indent_amount,
            )
        final_seen_pre_action_delta = summarize_final_seen_delta(final_seen, attempt_final_seen)
        if final_seen_pre_action_delta:
            log_transform_event(
                "final_seen_new_entries",
                final_seen_pre_action_delta,
                task_index,
                "pre_action",
                indent_amount,
            )
            log_transform_event(
                "final_seen_after_pre_action_randomization",
                attempt_final_seen,
                task_index,
                "pre_action",
                indent_amount,
            )

    basic_veri_failed = verify_correct_data_format(
        task_obj_eval,
        example_database,
        dep_params_for_prompt,
        user_params,
        action_parameter_types,
        database_consistency_exception_rules,
    )
    logger.debug(f"Basic data structure and parameter type verification code: {basic_veri_failed}")
    if bool(basic_veri_failed):
        return (
            VerifierToolResult(
                ok=False,
                failure_stage="format",
                summary=f"basic_format_error_code={basic_veri_failed}",
            ),
            None,
            final_seen,
            task_obj_eval,
            {},
            [],
        )

    if first_task_in_sequence and sequence_filter_verifier:
        task_db = json.loads(task_obj_eval.initial_database_str)
        task_dp = json.loads(task_obj_eval.dependency_parameters_str)
        sequence_filter_success = sequence_filter_verifier(database=task_db, dep_params=task_dp)
        failed_sequence_verifiers = getattr(sequence_filter_verifier, "last_failed_filters", [])
        logger.debug(
            f"Does the task sequence verifier exist?: {sequence_filter_verifier is not None}."
            + f" Was the verification successful?: {sequence_filter_success}."
        )
        if not sequence_filter_success:
            if failed_sequence_verifiers:
                logger.info(
                    "The sequence filter verifier has deemed this initial database and dependency parameter state invalid."
                )
                logger.info("These sequence filter verifiers failed:\n" + "\n".join(list(failed_sequence_verifiers)))
            return (
                VerifierToolResult(
                    ok=False,
                    failure_stage="sequence_filter",
                    summary="sequence_filter_verifier_failed",
                    failed_sequence_verifiers=list(failed_sequence_verifiers),
                ),
                None,
                final_seen,
                task_obj_eval,
                {},
                [],
            )

    if database_filter:
        passed_db_filter, list_db_prompt, list_failed_db_filter = True, [], []
        if first_task_in_sequence:
            task_db = json.loads(task_obj_eval.initial_database_str)
            passed_db_filter, list_db_prompt, list_failed_db_filter = database_filter.filter_state(task_db, 0)
        task_dp = json.loads(task_obj_eval.dependency_parameters_str)
        passed_dp_filter, list_dp_prompt, list_failed_dp_filter = database_filter.filter_state(task_dp, 1)
        task_uk = json.loads(task_obj_eval.user_known_str)
        passed_uk_filter, list_uk_prompt, list_failed_uk_filter = database_filter.filter_state(task_uk, 2, action=action)
        state_filter_success = passed_db_filter and passed_dp_filter and passed_uk_filter
        if not state_filter_success:
            failed_filters = [*list_failed_db_filter, *list_failed_dp_filter, *list_failed_uk_filter]
            summary = " | ".join([*list_db_prompt, *list_dp_prompt, *list_uk_prompt])
            logger.info(
                "State (database, user-known, dep param) deemed impossible in interactive verification.\n"
                + ("These are the failed database filters:\n" + "\n".join(failed_filters) if failed_filters else "")
                + ("\nThis is why the filters failed:\n" + summary if summary else "")
            )
            return (
                VerifierToolResult(
                    ok=False,
                    failure_stage="state_filter",
                    summary=summary if summary else "state_filter_failed",
                    failed_filters=failed_filters,
                    state_filter_prompts=[*list_db_prompt, *list_dp_prompt],
                    user_known_filter_prompts=list_uk_prompt,
                ),
                None,
                final_seen,
                task_obj_eval,
                {},
                [],
            )

    logger.debug("Dependency Simulation: Used for prompting the agent during simulation, not needed for generation.")
    logger.debug("Dependency Evaluation: Used to evaluate the agent during simulation.\n" + dfsgather_dep_tree_vis(action_dependencies_full[action]))
    logger.debug("Dependency Permutation: Used to permutate the tasks and verify the task generation success.\n" + dfsgather_dep_tree_vis(action_dependencies_permutation_full[action]))
    gen_veri_results_encoded, final_db, gen_veri_data, ignored_constraints, action_return_log = verify_generation_success(
        task_obj_eval,
        domain_str,
        action,
        aid,
        action_dependencies_full,
        action_dependencies_permutation_full,
        action_task_perm,
        action_task_result,
        constr_action_result,
        cl,
        cd,
        action_parameters_ver,
        seq_seed=seq_seed,
    )
    dict_gen_veri_results_encoded_bits = {
        "constr_values_fully_followed": bool(gen_veri_results_encoded & (1 << 0)),
        "user_goal_succ_verified": bool(gen_veri_results_encoded & (1 << 1)),
        "constr_action_succ_followed": bool(gen_veri_results_encoded & (1 << 2)),
    }
    logger.debug(
        f"Verification of task generation results:\n{get_dict_str(dict_gen_veri_results_encoded_bits)}"
        + f"\nSingle Constraint, Ideal Result, Actual Result:\n{get_dict_str(gen_veri_data)}"
    )
    if gen_veri_results_encoded < (1 << 3) - 1:
        mismatches = []
        for key, (expected, actual) in gen_veri_data.items():
            if expected > -1 and key not in ignored_constraints and expected != actual:
                mismatches.append(
                    {
                        "constraint": _constraint_to_signature(key),
                        "expected": expected,
                        "actual": actual,
                    }
                )
        return (
            VerifierToolResult(
                ok=False,
                failure_stage="constraint_verification",
                summary="constraint_values_not_followed",
                mismatches=mismatches,
                ignored_constraints=ignored_constraints,
            ),
            None,
            final_seen,
            task_obj_eval,
            gen_veri_data,
            [],
        )

    raw_final_db = copy.deepcopy(final_db)
    if sensitive_randomization_mapping:
        log_transform_event("raw_final_db", raw_final_db, task_index, "post_action", indent_amount)
        register_protected_return_values(
            sensitive_randomization_mapping,
            action_return_log,
            attempt_final_seen,
            task_index,
        )
    final_db = scan_and_randomize_database(
        final_db,
        sensitive_randomization_mapping,
        global_seed,
        attempt_final_seen,
        task_index,
    )
    if sensitive_randomization_mapping:
        if final_db != raw_final_db:
            log_transform_event("randomized_final_db", final_db, task_index, "post_action", indent_amount)
        final_seen_post_action_delta = summarize_final_seen_delta(final_seen, attempt_final_seen)
        if final_seen_post_action_delta:
            log_transform_event(
                "final_seen_new_entries",
                final_seen_post_action_delta,
                task_index,
                "post_action",
                indent_amount,
            )
            log_transform_event(
                "final_seen_after_post_action_randomization",
                attempt_final_seen,
                task_index,
                "post_action",
                indent_amount,
            )
    _ = raw_final_db
    logger.debug(f"Final database after action (valid generation):\n{json.dumps(final_db, indent=indent_amount)}")
    if post_action_sequence_filter_verifier:
        suffix_dep_params = json.loads(task_obj_eval.dependency_parameters_str)
        suffix_valid = post_action_sequence_filter_verifier(database=final_db, dep_params=suffix_dep_params)
        if not suffix_valid:
            failed_sequence_verifiers = getattr(post_action_sequence_filter_verifier, "last_failed_filters", [])
            failed_sequence_prompts = build_progressive_suffix_retry_prompts(
                getattr(post_action_sequence_filter_verifier, "last_failed_prompts", []),
                post_action_sequence_prompt or [],
            )
            return (
                VerifierToolResult(
                    ok=False,
                    failure_stage="progressive_suffix_sequence_filter",
                    summary="progressive_suffix_sequence_filter_failed",
                    failed_sequence_verifiers=list(failed_sequence_verifiers),
                    failed_sequence_prompts=list(failed_sequence_prompts),
                    remaining_actions=list(getattr(post_action_sequence_filter_verifier, "remaining_actions", [])),
                    accepted_database=initial_database if initial_database is not None else json.loads(task_obj_eval.initial_database_str),
                    rejected_database=final_db,
                ),
                None,
                final_seen,
                task_obj_eval,
                gen_veri_data,
                [],
            )
    return (
        VerifierToolResult(
            ok=True,
            failure_stage="none",
            summary="ok",
        ),
        final_db,
        attempt_final_seen,
        task_obj_eval,
        gen_veri_data,
        action_return_log,
    )


async def async_generate_task_interactive(
    action: str,
    action_task_perm: dict[tuple, int],
    action_task_result: bool,
    constr_action_result: bool,
    client: Any,
    chatgpt_kwargs: dict,
    indent_amount: int,
    prompting_static_info: tuple,
    prompting_constructed_info: tuple,
    verification_static_info: tuple,
    verification_constructed_info: tuple,
    generation_limit: int,
    failure_mode: int,
    list_sequence_prompt: Optional[list[str]],
    sequence_filter_verifier: Optional[SequenceFilterVerifier],
    post_action_sequence_prompt: Optional[list[str]],
    post_action_sequence_filter_verifier: Optional[SequenceFilterVerifier],
    database_filter: Optional[DatabaseFilter],
    initial_database: Optional[dict],
    dep_params: Optional[dict],
    list_user_known: list,
    list_prev_action: list,
    future_constraint_deadlock_explanation: Optional[str],
    global_seed: int,
    final_seen: dict[str, dict[str, dict[str, Any]]],
    task_index: int,
    option_checker: OptionChecker = OptionChecker(),
    seq_seed: str | None = None,
) -> tuple[
    Optional[Task],
    Any,
    tuple[Optional[dict[tuple, tuple]], bool, list[bool]],
    list[Any],
    dict[str, dict[str, dict[str, Any]]],
    list[tuple[str, Any]],
]:
    _ = failure_mode
    _ = option_checker
    logger = get_logger()
    runtime = get_interactive_runtime()
    first_task_in_sequence = not initial_database or not dep_params
    phase = "initial" if first_task_in_sequence else "iterative"
    if runtime is not None:
        runtime.on_task_entry(task_index)
        session = runtime.get_or_create_session(task_index, phase)
        logger.info(f"[interactive] using session_id={session.session_id} task_index={task_index} phase={phase}")
    else:
        session = InteractiveSessionState(
            session_id=f"task{task_index}-{uuid.uuid4().hex[:8]}",
            sequence_id=0,
            task_index=task_index,
            phase=phase,
            task_attempt=1,
        )

    (
        _assist_name,
        _assist_instr,
        ad,
        ar,
        pcd,
        ncd,
        apunn,
        _gea,
        apd,
    ) = prompting_static_info
    dep_action_result_match = action_task_result == constr_action_result
    user_goal_desc = f"{ad[action]} {ar[action] if dep_action_result_match else pcd[action] if constr_action_result else ncd[action]}"
    (
        action_parameters,
        action_parameter_types,
        example_database,
        example_database_descriptions,
        example_dep_params,
        set_state_tracker_constr_str,
    ) = prompting_constructed_info
    list_dep_param_strs_with_type = [f"{dep_param} ({type(example_dep_params[dep_param]).__name__})" for dep_param in example_dep_params]
    verb_dep_param_strs_with_type = verbalized_list_values(list_dep_param_strs_with_type)
    action_params = action_parameters[action]
    if apunn and action in apunn:
        action_params -= set(apunn)
    action_dependencies_permutation_full = (
        verification_constructed_info[1]
        if len(verification_constructed_info) > 1 and isinstance(verification_constructed_info[1], dict)
        else {}
    )
    action_dependency_tree = action_dependencies_permutation_full.get(action)
    generation_action_task_perm = (
        get_generation_facing_task_perm(action_dependency_tree, action_task_perm)
        if action_dependency_tree is not None
        else action_task_perm
    )
    user_params = action_params | dfsgather_params_task(generation_action_task_perm)
    user_param_descs = {}
    for param in user_params:
        param_desc = apd[param] if isinstance(apd[param], str) else f"[{'] or ['.join(apd[param])}]"
        user_param_descs[param] = param_desc
    verb_user_param_descs = (
        f"Here are the user known parameters and their descriptions: {str(user_param_descs)}"
        if user_param_descs
        else "There are no parameter descriptions"
    )
    user_param_strs_with_type = [f"{param} ({verbalized_list_values(action_parameter_types[param])})" for param in user_params]
    verb_user_param_strs_with_type = (
        f"which should only contain parameter(s) {verbalized_list_values(user_param_strs_with_type)}"
        if user_param_strs_with_type
        else "there are no user-known parameters, please just generate an empty dictionary: {}"
    )
    list_action_and_action_desc = [f"{prev_action}: {ad[prev_action]}" for prev_action in list_prev_action]
    user_known_prompt = get_user_known_prompt(verb_user_param_strs_with_type, verb_user_param_descs, list_user_known, list_action_and_action_desc)
    prompt_task_vars: dict[str, Optional[str]] = {
        "user_goal": action,
        "user_goal_desc": user_goal_desc,
        "user_known_prompt": user_known_prompt,
        "verb_constrs": None,
        "database_prompt": None,
        "dep_params_prompt": None,
    }
    task_constrs_orig = copy.deepcopy(generation_action_task_perm)
    if not dep_action_result_match:
        constr_action = tuple(("single", action, dict_to_tuple({p: p for p in action_params})))
        task_constrs_orig[constr_action] = constr_action_result
    veri_res_coll = {key: 0 for key in task_constrs_orig}

    usage_task_generation: list[Any] = []
    task_obj_best: Optional[Task] = None
    task_obj_best_prompt: Optional[Task] = None
    veri_res_best: Optional[dict[tuple, tuple]] = None
    task_obj_best_nfails = -1
    list_user_known_existence: list[bool] = []
    list_state_filter_prompt: list[str] = []
    list_user_known_filter_prompt: list[str] = []
    final_seen_result = copy.deepcopy(final_seen)
    final_db_result = None
    accepted_action_return_log: list[tuple[str, Any]] = []
    next_retry_prompt: Optional[str] = None

    gen_counter, gen_fail_counter, gen_success_counter, gen_duration_histogram, gen_retry_histogram = get_metrics("generate_task")
    (gen_counter, gen_fail_counter, gen_success_counter, gen_duration_histogram, gen_retry_histogram) = (
        cast(Counter, gen_counter),
        cast(Counter, gen_fail_counter),
        cast(Counter, gen_success_counter),
        cast(Histogram, gen_duration_histogram),
        cast(Histogram, gen_retry_histogram),
    )

    start_time = datetime.now().timestamp()
    verifier_calls_used = 0
    task_type = TaskInitial if first_task_in_sequence else TaskIterative

    while verifier_calls_used < generation_limit:
        task_constrs = task_constrs_orig if not task_obj_best else {key: task_constrs_orig[key] for key in veri_res_coll if veri_res_coll[key] > 0}
        if not task_constrs:
            task_constrs = task_constrs_orig
        if initial_database and dep_params:
            database_for_prompt = initial_database
            dep_params_for_prompt = dep_params
        elif task_obj_best_prompt:
            database_for_prompt = json.loads(task_obj_best_prompt.initial_database_str)
            dep_params_for_prompt = json.loads(task_obj_best_prompt.dependency_parameters_str)
        else:
            database_for_prompt = example_database
            dep_params_for_prompt = example_dep_params
        if next_retry_prompt is not None:
            prompt_task = next_retry_prompt
            next_retry_prompt = None
        else:
            verb_constrs = gather_verb_constrs(task_constrs, pcd, ncd, example_dep_params, set_state_tracker_constr_str, veri_res_coll)
            database_prompt = get_database_prompt(database_for_prompt, example_database_descriptions, not initial_database, indent_amount)
            dep_params_prompt = get_dep_params_prompt(dep_params_for_prompt, verb_dep_param_strs_with_type, not dep_params, indent_amount)
            prompt_task_vars |= {
                "verb_constrs": verb_constrs,
                "database_prompt": database_prompt,
                "dep_params_prompt": dep_params_prompt,
            }
            prompt_template = prompt_task_initial_template if first_task_in_sequence else prompt_task_iterative_template
            prompt_task = modify_prompt(prompt_template).format(**prompt_task_vars)
            if future_constraint_deadlock_explanation:
                instr_pos = 6 if first_task_in_sequence else 8
                prompt_task = modify_prompt_inter_task(prompt_task, instr_pos, first_task_in_sequence, future_constraint_deadlock_explanation)
            state_filter_prompts = [*(list_sequence_prompt or []), *list_state_filter_prompt]
            if state_filter_prompts or list_user_known_filter_prompt:
                instr_pos = 6 if first_task_in_sequence else 8
                if future_constraint_deadlock_explanation:
                    instr_pos += 1
                if not first_task_in_sequence:
                    instr_pos += 1
                prompt_task = modify_prompt_sequence_constr(
                    prompt_task,
                    instr_pos,
                    state_filter_prompts,
                    list_user_known_filter_prompt,
                )
        logger.debug("TASK PROMPT:\n" + prompt_task)

        if not session.messages:
            session.messages.append(_system_message(dedent(system_prompt)))
        session.messages.append(_user_message(prompt_task))
        _log_prompt_sidecar_event(session, prompt_task)
        _log_interactive_event(session, "assistant_output", {"prompt_appended": True, "prompt_size": len(prompt_task)})

        task_obj_candidate: Optional[Task] = None
        while verifier_calls_used < generation_limit and task_obj_candidate is None:
            retry_after_tool_feedback = False
            try:
                completion_task = await _chat_completion_create(client, session.messages, chatgpt_kwargs)
            except Exception as e:
                verifier_calls_used += 1
                _log_interactive_event(
                    session,
                    "budget_update",
                    {
                        "reason": f"completion_error:{type(e).__name__}",
                        "budget_before": verifier_calls_used - 1,
                        "budget_after": verifier_calls_used,
                    },
                )
                break
            usage = getattr(completion_task, "usage", None)
            if usage is not None:
                usage_task_generation.append(usage)
            msg = completion_task.choices[0].message
            assistant_message = _assistant_message_param(msg)
            session.messages.append(assistant_message)
            _log_interactive_event(session, "assistant_output", {"assistant_message": assistant_message})
            session.turn_index += 1
            tool_calls = getattr(msg, "tool_calls", None)
            if tool_calls:
                for tc in tool_calls:
                    fn = getattr(getattr(tc, "function", None), "name", "")
                    args_raw = getattr(getattr(tc, "function", None), "arguments", "{}")
                    try:
                        args = json.loads(args_raw) if isinstance(args_raw, str) else {}
                    except Exception:
                        args = {}
                    task_obj_tool_eval = None
                    gen_veri_data_tool: dict[tuple, tuple] = {}
                    logger.info(
                        f"[interactive] tool call: session_id={session.session_id} task_index={task_index} "
                        + f"turn={session.turn_index} tool={fn}"
                    )
                    _log_interactive_event(session, "tool_call", {"tool_name": fn, "tool_args_summary": args})
                    expected_tool = get_expected_verifier_tool_name(first_task_in_sequence)
                    task_obj_tool_prompt: Optional[Task] = None
                    if fn != expected_tool:
                        tool_result = VerifierToolResult(
                            ok=False,
                            failure_stage="protocol",
                            summary=f"unexpected_tool:{fn}, expected:{expected_tool}",
                        )
                    else:
                        payload: dict[str, Any] = {"initial_reasoning": "N/A"}
                        if "initial_database_str" in args:
                            payload["initial_database_str"] = args["initial_database_str"]
                        elif not first_task_in_sequence:
                            payload["initial_database_str"] = json.dumps(initial_database)
                        if "dependency_parameters_str" in args:
                            payload["dependency_parameters_str"] = args["dependency_parameters_str"]
                        elif not first_task_in_sequence:
                            payload["dependency_parameters_str"] = json.dumps(dep_params)
                        if "user_known_str" in args:
                            payload["user_known_str"] = args["user_known_str"]
                        if not first_task_in_sequence:
                            payload.setdefault("valid_user_known_existence_explanation_str", "N/A")
                            payload.setdefault("valid_user_known_existence_decision_bool", True)
                        task_obj_tool, parse_error = _parse_task_obj_from_payload(
                            payload,
                            task_type,
                            first_task_in_sequence,
                            initial_database,
                            dep_params,
                            indent_amount,
                        )
                        if task_obj_tool is None:
                            tool_result = VerifierToolResult(
                                ok=False,
                                failure_stage="format",
                                summary=parse_error or "tool_args_invalid_schema",
                            )
                            task_obj_tool_eval = None
                            gen_veri_data_tool = {}
                        else:
                            task_obj_tool_prompt = dfsreplace_placeholder_taskobj(copy.deepcopy(task_obj_tool))
                            logger.info("Response:\n" + get_task_obj_str(task_obj_tool))
                            tool_result, _, _, task_obj_tool_eval, gen_veri_data_tool, _action_return_log_tool = _evaluate_candidate(
                                task_obj_tool,
                                first_task_in_sequence,
                                initial_database,
                                dep_params,
                                indent_amount,
                                action,
                                generation_action_task_perm,
                                action_task_result,
                                constr_action_result,
                                sequence_filter_verifier,
                                list_sequence_prompt,
                                post_action_sequence_prompt,
                                post_action_sequence_filter_verifier,
                                database_filter,
                                example_database,
                                dep_params_for_prompt,
                                user_params,
                                action_parameter_types,
                                verification_static_info,
                                verification_constructed_info,
                                final_seen_result,
                                global_seed,
                                task_index,
                            )
                    verifier_calls_used += 1
                    _log_interactive_event(
                        session,
                        "budget_update",
                        {
                            "reason": "tool_call_verifier",
                            "budget_before": verifier_calls_used - 1,
                            "budget_after": verifier_calls_used,
                        },
                    )
                    tool_result_payload: dict[str, Any] = {
                        "ok": tool_result.ok,
                        "failure_stage": tool_result.failure_stage,
                        "summary": tool_result.summary,
                        "mismatches": tool_result.mismatches,
                        "failed_filters": tool_result.failed_filters,
                        "failed_sequence_verifiers": tool_result.failed_sequence_verifiers,
                        "failed_sequence_prompts": tool_result.failed_sequence_prompts,
                        "remaining_actions": tool_result.remaining_actions,
                    }
                    logger.debug(
                        "[interactive] verifier result:\n"
                        + get_dict_str(
                            {
                                "tool_name": fn,
                                "ok": tool_result.ok,
                                "failure_stage": tool_result.failure_stage,
                                "summary": tool_result.summary,
                                "mismatches": tool_result.mismatches,
                                "failed_filters": tool_result.failed_filters,
                                "failed_sequence_verifiers": tool_result.failed_sequence_verifiers,
                                "failed_sequence_prompts": tool_result.failed_sequence_prompts,
                                "remaining_actions": tool_result.remaining_actions,
                            }
                        )
                    )
                    _log_interactive_event(session, "tool_result", {"tool_name": fn, "tool_result_summary": tool_result_payload})
                    session.messages.append(
                        _tool_message(
                            getattr(tc, "id", ""),
                            json.dumps(tool_result_payload, ensure_ascii=True),
                        )
                    )
                    if not first_task_in_sequence and tool_result.failure_stage == "constraint_verification" and task_obj_tool_eval is not None:
                        next_retry_prompt = _build_iterative_retry_prompt(
                            task_constrs=task_constrs,
                            gen_veri_data=gen_veri_data_tool,
                            ignored_constraints=tool_result.ignored_constraints,
                            user_known=json.loads(task_obj_tool_eval.user_known_str),
                            dep_params=dep_params_for_prompt,
                            positive_constraint_descriptions=pcd,
                            negative_constraint_descriptions=ncd,
                        )
                        retry_after_tool_feedback = next_retry_prompt is not None
                    elif tool_result.failure_stage == "progressive_suffix_sequence_filter":
                        suffix_retry_prompts = list(tool_result.failed_sequence_prompts)
                        if task_obj_best_nfails < 0 and task_obj_tool_prompt is not None:
                            task_obj_best = task_obj_tool_eval
                            task_obj_best_prompt = task_obj_tool_prompt
                            veri_res_best = gen_veri_data_tool
                            task_obj_best_nfails = 0
                        retry_instruction = "\n".join(f"- {prompt}" for prompt in suffix_retry_prompts)
                        log_progressive_suffix_failure_event(
                            runtime,
                            task_index,
                            phase,
                            tool_result.failed_sequence_verifiers,
                            tool_result.failed_sequence_prompts,
                            tool_result.remaining_actions,
                            tool_result.accepted_database,
                            tool_result.rejected_database,
                            retry_instruction,
                        )
                        if task_obj_tool_eval is not None:
                            next_retry_prompt = _build_progressive_suffix_retry_prompt(
                                task_index=task_index,
                                action=action,
                                remaining_actions=tool_result.remaining_actions,
                                suffix_prompts=suffix_retry_prompts,
                                task_constrs=task_constrs,
                                user_known=json.loads(task_obj_tool_eval.user_known_str),
                                dep_params=dep_params_for_prompt,
                                positive_constraint_descriptions=pcd,
                                negative_constraint_descriptions=ncd,
                            )
                        retry_after_tool_feedback = next_retry_prompt is not None
                    if verifier_calls_used >= generation_limit:
                        break
                if retry_after_tool_feedback:
                    break
                continue

            content = getattr(msg, "content", None)
            if not isinstance(content, str):
                verifier_calls_used += 1
                _append_inline_retry_prompt(session, "Invalid response format. Return a JSON object matching the schema.")
                _log_interactive_event(
                    session,
                    "budget_update",
                    {
                        "reason": "invalid_response_non_string",
                        "budget_before": verifier_calls_used - 1,
                        "budget_after": verifier_calls_used,
                    },
                )
                continue
            payload_candidate = _extract_json_object(content)
            if payload_candidate is None:
                verifier_calls_used += 1
                _append_inline_retry_prompt(session, "Response did not contain a valid JSON object. Try again.")
                logger.info(
                    f"[interactive] invalid response (no JSON object): session_id={session.session_id} "
                    + f"task_index={task_index} turn={session.turn_index}"
                )
                _log_interactive_event(
                    session,
                    "budget_update",
                    {
                        "reason": "invalid_response_no_json",
                        "budget_before": verifier_calls_used - 1,
                        "budget_after": verifier_calls_used,
                        "assistant_content_preview": content[:200],
                    },
                )
                continue
            payload: dict[str, Any] = payload_candidate
            task_obj_candidate, parse_error = _parse_task_obj_from_payload(
                payload,
                task_type,
                first_task_in_sequence,
                initial_database,
                dep_params,
                indent_amount,
            )
            if task_obj_candidate is None:
                verifier_calls_used += 1
                _append_inline_retry_prompt(session, _schema_retry_message(parse_error or "schema validation failed", payload))
                logger.info(
                    f"[interactive] invalid schema: session_id={session.session_id} "
                    + f"task_index={task_index} turn={session.turn_index} error={parse_error}"
                )
                _log_interactive_event(
                    session,
                    "budget_update",
                    {
                        "reason": "invalid_schema",
                        "budget_before": verifier_calls_used - 1,
                        "budget_after": verifier_calls_used,
                        "schema_error": parse_error,
                        "provided_keys": sorted(list(payload.keys())),
                        "expected_keys": _expected_payload_keys(first_task_in_sequence),
                        "assistant_content_preview": content[:200],
                    },
                )
                continue

        if task_obj_candidate is None:
            continue

        logger.info("Response:\n" + get_task_obj_str(task_obj_candidate))
        if not first_task_in_sequence:
            task_obj_iter = cast(TaskIterative, copy.deepcopy(task_obj_candidate))
            list_user_known_existence.append(task_obj_iter.valid_user_known_existence_decision_bool)

        task_obj_candidate_prompt = dfsreplace_placeholder_taskobj(copy.deepcopy(task_obj_candidate))
        (
            tool_result,
            final_db_candidate,
            final_seen_candidate,
            task_obj_candidate_eval,
            gen_veri_data,
            action_return_log_candidate,
        ) = _evaluate_candidate(
            task_obj_candidate,
            first_task_in_sequence,
            initial_database,
            dep_params,
            indent_amount,
            action,
            generation_action_task_perm,
            action_task_result,
            constr_action_result,
            sequence_filter_verifier,
            list_sequence_prompt,
            post_action_sequence_prompt,
            post_action_sequence_filter_verifier,
            database_filter,
            example_database,
            dep_params_for_prompt,
            user_params,
            action_parameter_types,
            verification_static_info,
            verification_constructed_info,
            final_seen_result,
            global_seed,
            task_index,
            seq_seed,
        )
        verifier_calls_used += 1
        _log_interactive_event(
            session,
            "budget_update",
            {
                "reason": "direct_candidate_verifier",
                "budget_before": verifier_calls_used - 1,
                "budget_after": verifier_calls_used,
            },
        )
        _log_interactive_event(
            session,
            "tool_result",
            {
                "tool_name": get_expected_verifier_tool_name(first_task_in_sequence),
                "tool_result_summary": {
                    "ok": tool_result.ok,
                    "failure_stage": tool_result.failure_stage,
                    "summary": tool_result.summary,
                    "mismatches": tool_result.mismatches,
                    "failed_sequence_prompts": tool_result.failed_sequence_prompts,
                    "remaining_actions": tool_result.remaining_actions,
                },
            },
        )
        logger.debug(
            "[interactive] verifier result:\n"
            + get_dict_str(
                {
                    "tool_name": get_expected_verifier_tool_name(first_task_in_sequence),
                    "ok": tool_result.ok,
                    "failure_stage": tool_result.failure_stage,
                    "summary": tool_result.summary,
                    "mismatches": tool_result.mismatches,
                    "failed_filters": tool_result.failed_filters,
                    "failed_sequence_verifiers": tool_result.failed_sequence_verifiers,
                    "failed_sequence_prompts": tool_result.failed_sequence_prompts,
                    "remaining_actions": tool_result.remaining_actions,
                }
            )
        )
        if tool_result.ok:
            task_obj_best = task_obj_candidate_eval
            veri_res_best = gen_veri_data
            final_db_result = final_db_candidate
            final_seen_result = final_seen_candidate
            accepted_action_return_log = action_return_log_candidate
            _log_interactive_event(session, "task_pass", {"verifier_calls_used": verifier_calls_used})
            break

        retry_prompt = None
        if not first_task_in_sequence and tool_result.failure_stage == "constraint_verification":
            retry_prompt = _build_iterative_retry_prompt(
                task_constrs=task_constrs,
                gen_veri_data=gen_veri_data,
                ignored_constraints=tool_result.ignored_constraints,
                user_known=json.loads(task_obj_candidate_eval.user_known_str),
                dep_params=dep_params_for_prompt,
                positive_constraint_descriptions=pcd,
                negative_constraint_descriptions=ncd,
            )
        mismatched_keys = set()
        for key, (expected, actual) in gen_veri_data.items():
            if expected > -1 and key not in tool_result.ignored_constraints and expected != actual:
                mismatched_keys.add(key)
        for key in mismatched_keys:
            veri_res_coll[key] = veri_res_coll.get(key, 0) + 1
        if task_obj_best_nfails < 0 or len(mismatched_keys) <= task_obj_best_nfails:
            task_obj_best = task_obj_candidate_eval
            task_obj_best_prompt = task_obj_candidate_prompt
            veri_res_best = gen_veri_data
        task_obj_best_nfails = len(mismatched_keys) if task_obj_best_nfails < 0 else min(task_obj_best_nfails, len(mismatched_keys))
        list_state_filter_prompt = []
        list_user_known_filter_prompt = []
        if tool_result.failed_filters:
            list_state_filter_prompt = list(tool_result.state_filter_prompts)
            list_user_known_filter_prompt = list(tool_result.user_known_filter_prompts)
            if not list_state_filter_prompt and not list_user_known_filter_prompt:
                list_state_filter_prompt.append(tool_result.summary)
        if tool_result.failure_stage == "progressive_suffix_sequence_filter":
            suffix_retry_prompts = list(tool_result.failed_sequence_prompts)
            retry_instruction = "\n".join(f"- {prompt}" for prompt in suffix_retry_prompts)
            log_progressive_suffix_failure_event(
                runtime,
                task_index,
                phase,
                tool_result.failed_sequence_verifiers,
                tool_result.failed_sequence_prompts,
                tool_result.remaining_actions,
                tool_result.accepted_database,
                tool_result.rejected_database,
                retry_instruction,
            )
            next_retry_prompt = _build_progressive_suffix_retry_prompt(
                task_index=task_index,
                action=action,
                remaining_actions=tool_result.remaining_actions,
                suffix_prompts=suffix_retry_prompts,
                task_constrs=task_constrs,
                user_known=json.loads(task_obj_candidate_eval.user_known_str),
                dep_params=dep_params_for_prompt,
                positive_constraint_descriptions=pcd,
                negative_constraint_descriptions=ncd,
            )
        elif retry_prompt is not None:
            next_retry_prompt = retry_prompt
        else:
            session.messages.append(_user_message(_feedback_message(tool_result)))
        _log_interactive_event(session, "task_fail", {"failure_stage": tool_result.failure_stage, "summary": tool_result.summary})

    generation_failed = final_db_result is None
    logger.info("GENERATION FAILED" if generation_failed else "GENERATION SUCCEEDED")
    gen_counter.add(1)
    if generation_failed:
        gen_fail_counter.add(1)
    else:
        gen_success_counter.add(1)
    gen_duration_histogram.record(datetime.now().timestamp() - start_time)
    gen_retry_histogram.record(verifier_calls_used)
    iterative_improvement_information = veri_res_best, not generation_failed, list_user_known_existence
    return (
        task_obj_best,
        final_db_result,
        iterative_improvement_information,
        usage_task_generation,
        final_seen_result,
        accepted_action_return_log if not generation_failed else [],
    )


__all__ = [
    "OptionChecker",
    "Task",
    "TaskInitial",
    "TaskIterative",
    "VerifierToolResult",
    "dict_to_tuple",
    "get_logger",
    "get_metrics",
    "gather_sensitive_randomization_mapping",
    "gather_database_consistency_exception_rules",
    "dfsreplace_placeholder_taskobj",
    "apply_sensitive_randomization_taskobj",
    "verify_correct_data_format",
    "dfsgather_dep_tree_vis",
    "verify_generation_success",
    "scan_and_randomize_database",
    "get_database_prompt",
    "get_dep_params_prompt",
    "get_user_known_prompt",
    "prompt_task_initial_template",
    "prompt_task_iterative_template",
    "_log_interactive_event",
    "_log_prompt_sidecar_event",
    "_append_inline_retry_prompt",
    "_parse_task_obj_from_payload",
    "_evaluate_candidate",
    "async_generate_task_interactive",
]
