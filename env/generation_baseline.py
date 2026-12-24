"""Baseline LLM task generation."""

import copy
import inspect
import json
import logging
import time
from collections.abc import Awaitable
from textwrap import dedent
from typing import Any, Callable, Optional, cast

from opentelemetry.sdk.metrics import Counter, Histogram
from tqdm import tqdm

from env.gen_helpers import (
    ActionReturnRecord,
    DatabaseFilter,
    GenerationFailureException,
    SequenceFilterVerifier,
    Task,
    TaskInitial,
    TaskIterative,
    TaskSequenceFilter,
    action_return_log_to_records,
    apply_sensitive_randomization_taskobj,
    dfsgather_params_task,
    dfsreplace_placeholder_taskobj,
    gather_verb_constrs,
    get_database_prompt,
    get_dep_params_prompt,
    get_generation_facing_task_perm,
    get_task_obj_str,
    get_user_known_prompt,
    modify_prompt_inter_task,
    modify_prompt_progressive_suffix_requirement,
    modify_prompt_sequence_constr,
    async_call_llm,
    async_reason_filter_single,
    async_reason_previous_valid_state,
    register_protected_return_values,
    scan_and_randomize_database,
    summarize_final_seen_delta,
    verbalized_list_values,
    verify_correct_data_format,
    verify_generation_success,
)
from env.gen_helpers.chat_types import ChatCompletionMessageParam, ChatCompletionSystemMessageParam, ChatCompletionUserMessageParam
from env.gen_helpers.generation_diagnostics import _get_generation_print_labels
from env.gen_helpers.generation_logging import _log_generation_prompt, log_transform_event
from env.gen_helpers import generation_postprocess
from env.gen_helpers.generation_postprocess import (
    build_action_descriptions,
    build_user_known_parameter_descriptions,
)
from env.gen_helpers.prompts.task_prompts import prompt_task_initial_template, prompt_task_iterative_template, system_prompt
from env.gen_helpers.verification import build_progressive_suffix_check, build_progressive_suffix_retry_prompts
from env.helpers import OptionChecker, dfsgather_dep_tree_vis, dict_to_tuple, get_dict_str, get_title_str, modify_prompt
from env.misc_helpers.logs_and_metrics import get_logger, get_metrics
from env.variables import gather_database_consistency_exception_rules, gather_sensitive_randomization_mapping

_PostGenerationResult = tuple[list[dict[str, Any]], list[Any], list[dict[str, Any]]]


async def _maybe_await_post_generation_result(
    value: _PostGenerationResult | Awaitable[_PostGenerationResult],
) -> _PostGenerationResult:
    if inspect.isawaitable(value):
        return await cast(Awaitable[_PostGenerationResult], value)
    return cast(_PostGenerationResult, value)


def _get_interactive_runtime_if_available():
    try:
        from env.gen_helpers.interactive.runtime import get_interactive_runtime
    except Exception:
        return None
    return get_interactive_runtime()



async def async_generate_task(
    action:str,
    action_task_perm:dict[tuple,int],
    action_task_result:bool,
    constr_action_result:bool,
    client: Any,
    chatgpt_kwargs:dict,
    indent_amount:int,
    prompting_static_info:tuple,
    prompting_constructed_info:tuple,
    verification_static_info:tuple,
    verification_constructed_info:tuple,
    generation_limit:int,
    failure_mode:int,
    list_sequence_prompt:Optional[list[str]],
    sequence_filter_verifier:Optional[SequenceFilterVerifier],
    post_action_sequence_prompt:Optional[list[str]],
    post_action_sequence_filter_verifier:Optional[SequenceFilterVerifier],
    database_filter:Optional[DatabaseFilter],
    initial_database:Optional[dict],
    dep_params:Optional[dict],
    list_user_known:list,
    list_prev_action:list,
    future_constraint_deadlock_explanation:Optional[str],
    global_seed:int,
    final_seen:dict[str, dict[str, dict[str, Any]]],
    task_index:int,
    option_checker:OptionChecker=OptionChecker(),
    seq_seed: str | None = None,
)->tuple[
    Optional[Task],
    Any,
    tuple[Optional[dict[tuple,tuple]], bool, list[bool]],
    list[Any],
    dict[str, dict[str, dict[str, Any]]],
    list[tuple[str, Any]],
]:
    # Retry model: this function owns per-task generation retries, where each LLM
    # candidate can be regenerated with format, filter, and verification feedback.
    # Sequence-level backtracking/reset retries are handled by async_generate_task_sequence.
    # setup variables
    task_obj:Optional[Task] = None
    final_db = None
    usage_task_generation: list[Any] = []
    generate_task_again = True
    gen_task_fail_counter = 0
    first_task_in_sequence = not initial_database or not dep_params
    logger = get_logger()
    gen_counter, gen_fail_counter, gen_success_counter, gen_duration_histogram, gen_retry_histogram = get_metrics("generate_task")
    (gen_counter, gen_fail_counter, gen_success_counter, gen_duration_histogram, gen_retry_histogram) = (
        cast(Counter, gen_counter), cast(Counter, gen_fail_counter), cast(Counter, gen_success_counter),
        cast(Histogram, gen_duration_histogram), cast(Histogram, gen_retry_histogram))
    # assemble the prompting information
    (
        assist_name,
        assist_instr,
        ad,
        ar,
        pcd,
        ncd,
        apunn,
        gea,
        apd
    ) = prompting_static_info
    dep_action_result_match = action_task_result == constr_action_result # two trackers for dep result and constraint action result
    user_goal_desc = f"{ad[action]} {ar[action] if dep_action_result_match else pcd[action] if constr_action_result else ncd[action]}"
    (
        action_parameters,
        action_parameter_types,
        example_database,
        example_database_descriptions,
        example_dep_params,
        set_state_tracker_constr_str
    ) = prompting_constructed_info
    list_dep_param_strs_with_type = [f"{dep_param} ({type(example_dep_params[dep_param]).__name__})" for dep_param in example_dep_params]
    verb_dep_param_strs_with_type = verbalized_list_values(list_dep_param_strs_with_type)
    action_params = action_parameters[action]
    if apunn and action in apunn: action_params -= set(apunn)
    # parse the verification information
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
        action_parameters_verification,
    ) = verification_constructed_info
    generation_action_task_perm = (
        get_generation_facing_task_perm(action_dependencies_permutation_full[action], action_task_perm)
        if action in action_dependencies_permutation_full
        else action_task_perm
    )
    user_params = action_params | dfsgather_params_task(generation_action_task_perm) # user known parameters = action and dependency parameters
    user_param_descs = {} # user_known
    for param in user_params:
        param_desc = apd[param] if isinstance(apd[param], str) else f"[{'] or ['.join(apd[param])}]"
        user_param_descs[param] = param_desc
    verb_user_param_descs = f"Here are the user known parameters and their descriptions: {str(user_param_descs)}"\
        if user_param_descs else "There are no parameter descriptions"
    user_param_strs_with_type = [f"{param} ({verbalized_list_values(action_parameter_types[param])})" for param in user_params] # parameters and their types
    verb_user_param_strs_with_type = f"which should only contain parameter(s) {verbalized_list_values(user_param_strs_with_type)}"\
        if user_param_strs_with_type else "there are no user-known parameters, please just generate an empty dictionary: {}"
    list_action_and_action_desc = [f"{prev_action}: {ad[prev_action]}" for prev_action in list_prev_action]
    user_known_prompt = get_user_known_prompt(verb_user_param_strs_with_type, verb_user_param_descs, list_user_known, list_action_and_action_desc)
    prompt_task_vars:dict[str,Optional[str]] = {
        # static information
        "user_goal":                        action,
        "user_goal_desc":                   user_goal_desc,
        "user_known_prompt":                user_known_prompt,
        # dynamic information each interation improvement
        "verb_constrs":                     None,
        "database_prompt":                  None,
        "dep_params_prompt":                None,
    }
    sensitive_randomization_mapping = gather_sensitive_randomization_mapping(domain_str)
    # iterative improvement
    task_obj_best: Optional[Task] = None
    veri_res_best: Optional[dict[tuple, tuple]] = None
    veri_res_coll = {key: 0 for key in generation_action_task_perm} # the constraints that have failed over a series of generation attempts
    task_constrs_orig = copy.deepcopy(generation_action_task_perm)
    if not dep_action_result_match: # adding the constraint action to the constraint descriptions
        constr_action = tuple(("single", action, dict_to_tuple({p: p for p in action_params})))
        task_constrs_orig[constr_action] = constr_action_result
        veri_res_coll[constr_action] = 0
    task_obj_best_nfails = -1 # counts the number of constraint mismatches the task_obj_best has
    list_user_known_existence: list[bool] = []
    list_state_filter_prompt: list[str] = []
    list_user_known_filter_prompt: list[str] = []
    progressive_suffix_retry_prompts: list[str] = []
    start_time = time.time()
    final_seen_result = copy.deepcopy(final_seen)
    accepted_action_return_log: list[tuple[str, Any]] = []
    task_obj_best_prompt: Optional[Task] = None
    # generate the task information using the LLM, retry with iterative improvement
    while generate_task_again and gen_task_fail_counter < generation_limit:
        # change the prompt every loop with improved items
        task_constrs = None
        if task_obj_best: task_constrs = {key: task_constrs_orig[key] for key in veri_res_coll if veri_res_coll[key] > 0}
        else: task_constrs = task_constrs_orig
        database_for_prompt, dep_params_for_prompt = None, None
        if initial_database and dep_params:
            database_for_prompt = initial_database
            dep_params_for_prompt = dep_params
        elif task_obj_best_prompt:
            database_for_prompt = json.loads(task_obj_best_prompt.initial_database_str)
            dep_params_for_prompt = json.loads(task_obj_best_prompt.dependency_parameters_str)
        else:
            database_for_prompt = example_database
            dep_params_for_prompt = example_dep_params
        # iterative prompt setup
        verb_constrs = gather_verb_constrs(task_constrs, pcd, ncd, example_dep_params, set_state_tracker_constr_str, veri_res_coll)
        database_prompt = get_database_prompt(database_for_prompt, example_database_descriptions, not initial_database, indent_amount)
        dep_params_prompt = get_dep_params_prompt(dep_params_for_prompt, verb_dep_param_strs_with_type, not dep_params, indent_amount)
        dynamic_prompt_info = {
            "verb_constrs":         verb_constrs,
            "database_prompt":      database_prompt,
            "dep_params_prompt":    dep_params_prompt,
        }
        prompt_task_vars |= dynamic_prompt_info
        global system_prompt, prompt_task_initial_template, prompt_task_iterative_template
        prompt_task_template_temp, task_type = "", Task
        if first_task_in_sequence: prompt_task_template_temp, task_type = prompt_task_initial_template, TaskInitial
        else: prompt_task_template_temp, task_type = prompt_task_iterative_template, TaskIterative
        prompt_task = modify_prompt(prompt_task_template_temp).format(**prompt_task_vars)
        if future_constraint_deadlock_explanation:
            instr_pos = 6 if first_task_in_sequence else 8
            prompt_task = modify_prompt_inter_task(prompt_task, instr_pos, first_task_in_sequence, future_constraint_deadlock_explanation)
        state_filter_prompts = [*(list_sequence_prompt or []), *list_state_filter_prompt]
        if state_filter_prompts or list_user_known_filter_prompt:
            instr_pos = 6 if first_task_in_sequence else 8
            if future_constraint_deadlock_explanation: instr_pos += 1
            if not first_task_in_sequence: instr_pos += 1
            prompt_task = modify_prompt_sequence_constr(
                prompt_task,
                instr_pos,
                state_filter_prompts,
                list_user_known_filter_prompt,
            )
        if progressive_suffix_retry_prompts:
            instr_pos = 6 if first_task_in_sequence else 8
            if future_constraint_deadlock_explanation:
                instr_pos += 1
            inserted_filter_sections = int(bool(state_filter_prompts)) + int(bool(list_user_known_filter_prompt))
            instr_pos += inserted_filter_sections
            if not first_task_in_sequence:
                instr_pos += 1
            prompt_task = modify_prompt_progressive_suffix_requirement(prompt_task, instr_pos, progressive_suffix_retry_prompts)
        _log_generation_prompt(logger, "TASK PROMPT", prompt_task)
        # AI generation, regenerate until success
        messages: list[ChatCompletionMessageParam] = [
            ChatCompletionSystemMessageParam(role="system", content=dedent(system_prompt)),
            ChatCompletionUserMessageParam(role="user", content=prompt_task),
        ]
        try:
            task_obj_raw, usage = await async_call_llm(
                messages,
                task_type,
                client,
                chatgpt_kwargs,
                generation_limit,
                logger,
            )
        except json.decoder.JSONDecodeError as e:
            gen_task_fail_counter += 1
            logger.error(e)
            tqdm.write(str(e))
            continue
        except Exception as e:
            gen_task_fail_counter += 1
            logger.error(e)
            tqdm.write(f"generation error: {e}")
            continue
        task_obj = cast(Optional[Task], task_obj_raw)
        if not task_obj: continue
        current_task_obj = task_obj
        if not first_task_in_sequence:
            assert initial_database is not None and dep_params is not None
            current_task_obj.initial_database_str = json.dumps(initial_database, indent=indent_amount)
            current_task_obj.dependency_parameters_str = json.dumps(dep_params, indent=indent_amount)
        if usage is not None:
            usage_task_generation.append(usage)
        attempt_final_seen = copy.deepcopy(final_seen)
        raw_initial_database = json.loads(current_task_obj.initial_database_str) if first_task_in_sequence else None
        raw_user_known = json.loads(current_task_obj.user_known_str)
        if sensitive_randomization_mapping:
            if first_task_in_sequence and raw_initial_database is not None:
                log_transform_event("raw_initial_database", raw_initial_database, task_index, "pre_action", indent_amount)
            log_transform_event("raw_user_known", raw_user_known, task_index, "pre_action", indent_amount)
        current_task_obj = dfsreplace_placeholder_taskobj(current_task_obj)
        task_obj_prompt = copy.deepcopy(current_task_obj)
        post_placeholder_initial_database = json.loads(current_task_obj.initial_database_str) if first_task_in_sequence else None
        post_placeholder_user_known = json.loads(current_task_obj.user_known_str)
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
        current_task_obj = apply_sensitive_randomization_taskobj(
            current_task_obj,
            sensitive_randomization_mapping,
            global_seed,
            attempt_final_seen,
            first_task_in_sequence,
            task_index,
        )
        randomized_initial_database = json.loads(current_task_obj.initial_database_str) if first_task_in_sequence else None
        randomized_user_known = json.loads(current_task_obj.user_known_str)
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
        logger.info("Response:\n" + get_task_obj_str(current_task_obj))
        if not first_task_in_sequence:
            task_obj_iter = cast(TaskIterative, copy.deepcopy(current_task_obj))
            vuke_bool = task_obj_iter.valid_user_known_existence_decision_bool
            list_user_known_existence.append(vuke_bool)
            vuke_expl = task_obj_iter.valid_user_known_existence_explanation_str
            logger.debug(f"Valid user known existence response:\nDecision: {vuke_bool}\nExplanation: {vuke_expl}")
        # verification: basic data structure format
        basic_veri_failed = verify_correct_data_format(
            current_task_obj,
            example_database,
            dep_params_for_prompt,
            user_params,
            action_parameter_types,
            gather_database_consistency_exception_rules(domain_str),
        )
        logger.debug(f"Basic data structure and parameter type verification code: {basic_veri_failed}")
        if bool(basic_veri_failed):
            gen_task_fail_counter += 1
            continue
        # verification: initial database for task sequence verification
        sequence_filter_success:bool = True
        failed_sequence_verifiers:list[str] = []
        if first_task_in_sequence and sequence_filter_verifier:
            task_db = json.loads(current_task_obj.initial_database_str)
            task_dp = json.loads(current_task_obj.dependency_parameters_str)
            sequence_filter_success = sequence_filter_verifier(database=task_db, dep_params=task_dp)
            failed_sequence_verifiers = getattr(sequence_filter_verifier, "last_failed_filters", [])
        logger.debug(f"Does the task sequence verifier exist?: {sequence_filter_verifier is not None}."\
            + f" Was the verification successful?: {sequence_filter_success}.")
        if not sequence_filter_success:
            logger.info(f"The sequence filter verifier has deemed this initial database and dependency parameter state"\
                + " invalid for the task sequence permutation.")
            if failed_sequence_verifiers:
                failed_verifiers_str = "These sequence filter verifiers failed:\n" + '\n'.join(failed_sequence_verifiers)
                logger.info(failed_verifiers_str)
            logger.info(f"the prompts used: {list_sequence_prompt}")
            gen_task_fail_counter += 1
            continue
        # verification: state-based filters, initial database and user-known
        state_filter_success:bool = True
        if database_filter:
            # call the filters
            passed_db_filter, list_db_prompt, list_failed_db_filter = True, [], []
            if first_task_in_sequence:
                task_db = json.loads(current_task_obj.initial_database_str)
                passed_db_filter, list_db_prompt, list_failed_db_filter = database_filter.filter_state(task_db, 0)
            task_dp = json.loads(current_task_obj.dependency_parameters_str)
            passed_dp_filter, list_dp_prompt, list_failed_dp_filter = database_filter.filter_state(task_dp, 1)
            task_uk = json.loads(current_task_obj.user_known_str)
            passed_uk_filter, list_uk_prompt, list_failed_uk_filter = database_filter.filter_state(task_uk, 2, action=action)
            # collect the results
            state_filter_success = passed_db_filter and passed_dp_filter and passed_uk_filter
            list_state_filter_prompt = [*list_db_prompt, *list_dp_prompt]
            list_user_known_filter_prompt = list_uk_prompt
            if not state_filter_success:
                # hijack the list_sequence_prompt to inject the list of state prompts
                list_failed_database_filter = [*list_failed_db_filter, *list_failed_dp_filter, *list_failed_uk_filter]
                failed_filter_str = "These are the failed database filters:\n" + '\n'.join(list_failed_database_filter)
                failed_filter_expl_str = "This is why the filters failed:\n" + '\n'.join([*list_state_filter_prompt, *list_user_known_filter_prompt])
                logger.info(f"State (database, user-known, dep param) deemed impossible. Resetting the generation sequence.\n{failed_filter_str}\n{failed_filter_expl_str}")
                gen_task_fail_counter += 1
                continue
        # verification: constraint permutation satisfaction
        logger.debug("Dependency Simulation: Used for prompting the agent during simulation, not needed for generation.")
        logger.debug("Dependency Evaluation: Used to evaluate the agent during simulation.\n"
            + dfsgather_dep_tree_vis(action_dependencies_full[action]))
        logger.debug("Dependency Permutation: Used to permutate the tasks and verify the task generation success.\n"
            + dfsgather_dep_tree_vis(action_dependencies_permutation_full[action]))
        gen_veri_results_encoded, final_db, gen_veri_data, ignored_constraints, action_return_log = verify_generation_success(
            current_task_obj,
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
            action_parameters_verification,
            seq_seed=seq_seed,
        )
        # bit order from right to left
        dict_gen_veri_results_encoded_bits = {
            "constr_values_fully_followed": bool(gen_veri_results_encoded & (1 << 0)),
            "user_goal_succ_verified": bool(gen_veri_results_encoded & (1 << 1)),
            "constr_action_succ_followed": bool(gen_veri_results_encoded & (1 << 2)),
        }
        logger.debug(f"Verification of task generation results:\n{get_dict_str(dict_gen_veri_results_encoded_bits)}"\
            + f"\nSingle Constraint, Ideal Result, Actual Result:\n{get_dict_str(gen_veri_data)}")
        # iterative improvement before continuing
        if gen_veri_results_encoded < (1 << 3) - 1:
            veri_res_set = set(
                key for key in gen_veri_data
                if gen_veri_data[key][0] > -1 and key not in ignored_constraints and gen_veri_data[key][0] != gen_veri_data[key][1]
            )
            for key in veri_res_set: veri_res_coll[key] += 1
            min_importance_value = min([veri_res_coll[key] for key in veri_res_coll if veri_res_coll[key] > 0]) if veri_res_set else 0
            if min_importance_value > 1:
                for key in veri_res_coll: veri_res_coll[key] -= (min_importance_value - 1) if veri_res_coll[key] > 0 else 0
            if task_obj_best_nfails < 0 or len(veri_res_set) <= task_obj_best_nfails:
                task_obj_best = current_task_obj
                task_obj_best_prompt = task_obj_prompt
                veri_res_best = gen_veri_data
            task_obj_best_nfails = len(veri_res_set) if task_obj_best_nfails < 0 else min(task_obj_best_nfails, len(veri_res_set))
            gen_task_fail_counter += 1
            continue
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
        logger.debug(f"Final database after action (valid generation):\n{json.dumps(final_db, indent=indent_amount)}")
        if post_action_sequence_filter_verifier:
            suffix_dep_params = json.loads(current_task_obj.dependency_parameters_str)
            suffix_valid = post_action_sequence_filter_verifier(database=final_db, dep_params=suffix_dep_params)
            if not suffix_valid:
                failed_suffix_verifiers = getattr(post_action_sequence_filter_verifier, "last_failed_filters", [])
                failed_suffix_prompts = getattr(post_action_sequence_filter_verifier, "last_failed_prompts", [])
                remaining_actions = list(getattr(post_action_sequence_filter_verifier, "remaining_actions", []))
                progressive_suffix_retry_prompts = build_progressive_suffix_retry_prompts(
                    failed_suffix_prompts,
                    post_action_sequence_prompt or [],
                )
                retry_instruction = modify_prompt_progressive_suffix_requirement(
                    "",
                    7 if first_task_in_sequence else 9,
                    progressive_suffix_retry_prompts,
                ).strip()
                logger.info(
                    "Progressive suffix verifier rejected candidate state.\n"
                    + f"current_task_index: {task_index}\n"
                    + f"remaining_actions: {remaining_actions}\n"
                    + f"failed_sequence_verifiers: {failed_suffix_verifiers}\n"
                    + f"failed_sequence_prompts: {progressive_suffix_retry_prompts}\n"
                    + f"accepted_pre_action_database:\n{json.dumps(initial_database if initial_database is not None else json.loads(current_task_obj.initial_database_str), indent=indent_amount)}\n"
                    + f"rejected_post_action_database:\n{json.dumps(final_db, indent=indent_amount)}\n"
                    + f"retry_instruction:\n{retry_instruction}"
                )
                log_transform_event(
                    "progressive_suffix_failure",
                    {
                        "remaining_actions": remaining_actions,
                        "failed_sequence_verifiers": failed_suffix_verifiers,
                        "failed_sequence_prompts": progressive_suffix_retry_prompts,
                        "accepted_pre_action_database": initial_database if initial_database is not None else json.loads(current_task_obj.initial_database_str),
                        "rejected_post_action_database": final_db,
                        "retry_instruction": retry_instruction,
                    },
                    task_index,
                    "post_action",
                    indent_amount,
                )
                task_obj_best_prompt = copy.deepcopy(task_obj_prompt)
                gen_task_fail_counter += 1
                continue
        # generation successful
        final_seen_result = attempt_final_seen
        accepted_action_return_log = action_return_log
        generate_task_again = False
    # logging the conclusion of the generation
    logger.info(f"GENERATION FAILED" if generate_task_again else f"GENERATION SUCCEEDED")
    gen_counter.add(1)
    if generate_task_again: gen_fail_counter.add(1)
    else: gen_success_counter.add(1)
    gen_duration_histogram.record(time.time() - start_time)
    gen_retry_histogram.record(gen_task_fail_counter)
    # return the task information
    iterative_improvement_information = veri_res_best, not generate_task_again, list_user_known_existence
    return (
        task_obj if not generate_task_again else task_obj_best if task_obj_best else task_obj,
        final_db,
        iterative_improvement_information,
        usage_task_generation,
        final_seen_result,
        accepted_action_return_log if not generate_task_again else [],
    )





async def async_generate_task_sequence(
    actions:list[str],
    action_task_perms:list[dict[tuple,int]],
    action_task_results:list[int],
    constr_action_results:list[int],
    sequence_filter:Optional[TaskSequenceFilter],
    list_sequence_prompt:list[str],
    sequence_filter_verifier:Optional[SequenceFilterVerifier],
    database_filter:Optional[DatabaseFilter],
    client: Any,
    chatgpt_kwargs:dict,
    indent_amount:int,
    prompting_static_info:tuple,
    prompting_constructed_info:tuple,
    verification_static_info:tuple,
    verification_constructed_info:tuple,
    assist_name:str,
    generation_limit_task:int,
    generation_limit_taskseq:int,
    failure_mode:int,
    global_seed:int,
    option_checker:OptionChecker=OptionChecker(),
    usage_collector: Optional[list[Any]] = None,
    seq_seed: str | None = None,
)->tuple[list[Any], dict, list[dict], list[dict], list[dict[tuple,tuple] | bool], list[Any], list[dict[str, Any]]]:
    """
    Tasks need to be generated forwards due to the user known parameters.
    Generating backwards would have been more optimal for generating the databases.
    Keep the same initial database, editting the user known.
    """
    # Retry model: this function owns sequence-level backtracking/reset retries,
    # while generate_task owns per-task generation retries for each candidate step.
    compact_post_generation_writer = None
    if not option_checker.check_option(0) and option_checker.check_option(1):
        compact_post_generation_label = _get_generation_print_labels()[2]
        compact_post_generation_writer = lambda action: tqdm.write(f"{compact_post_generation_label} {action}")
    # generate the list of task information
    list_initial_db = []        # list of initial databases for each single task, the first database being the most important
    dep_param = {}              # entire multi-task interaction uses single set of dependency parameters
    list_user_known = []        # each task has their own user known parameters, subquent user knowns only has additional information
    list_veri_res_best = []     # list of diagnostic constraints that help a developer manually fix the data
    list_post_generation_info: list[dict[str, Any]] = []
    list_user_known_redaction_plan_info: list[dict[str, Any]] = []
    usage_multi_task_generation = []
    list_action_return_records: list[ActionReturnRecord] = []
    list_action_return_record_history: list[list[ActionReturnRecord]] = []
    def _record_usage(*entries: Any) -> None:
        for entry in entries:
            if entry is None:
                continue
            if isinstance(entry, list):
                usage_multi_task_generation.extend(entry)
                if usage_collector is not None:
                    usage_collector.extend(entry)
            else:
                usage_multi_task_generation.append(entry)
                if usage_collector is not None:
                    usage_collector.append(entry)
    logger = get_logger()
    gen_counter, gen_fail_counter, gen_success_counter, gen_duration_histogram = get_metrics("generate_task_sequence")
    (gen_counter, gen_fail_counter, gen_success_counter, gen_duration_histogram) = (
        cast(Counter, gen_counter), cast(Counter, gen_fail_counter), cast(Counter, gen_success_counter),
        cast(Histogram, gen_duration_histogram))
    # handle the information for debug mode, make the print labels the same length
    list_print_label = _get_generation_print_labels()
    # prompting information needed later for iterative improvement and post-generation
    (
        assist_name,
        assist_instr,
        ad,
        ar,
        pcd,
        ncd,
        apunn,
        gea,
        apd
    ) = prompting_static_info
    (
        action_parameters,
        action_parameter_types,
        example_database,
        example_database_descriptions,
        example_dep_params,
        set_state_tracker_constr_str
    ) = prompting_constructed_info
    # begin the multi-task generation
    prev_final_db = None
    final_seen_seq:dict[str, dict[str, dict[str, Any]]] = {}
    list_final_seen_history:list[dict[str, dict[str, dict[str, Any]]]] = []
    list_vuke_expl = [] # list of tuples with explanation and index where the problem was first found, valid user known explanation
    i = 0
    num_gen_fails = 0
    start_time = time.time()
    interactive_runtime = _get_interactive_runtime_if_available()
    while i < len(actions) and num_gen_fails < generation_limit_taskseq:
        logger.info(get_title_str("Single Task Generation started."))
        # parsing the inputs
        action = actions[i]
        task_progress_str = f"{i} {action}"
        action_task_perm = action_task_perms[i]
        action_task_result = bool(action_task_results[i])
        constr_action_result = bool(action_task_results[i] if constr_action_results[i] < 0 else constr_action_results[i])
        # filtering out if the next task is impossible or not
        if i > 0 and sequence_filter:
            sing_valid, list_sing_prompt, list_failed_filter = sequence_filter.filter_task_single(
                action,
                action_task_perm,
                action_task_result,
                constr_action_result,
                prev_final_db,
                dep_param,
                list_user_known,
            )
            # logging the inputs
            generate_task_inputs_str = get_dict_str({
                "action": action,
                "action_task_result": action_task_result,
                "constr_action_result": constr_action_result,
            })
            logger.info(f"single task generation inputs:\n{generate_task_inputs_str}")
            logger.info(f"action_task_perm\n{get_dict_str(action_task_perm)}")
            if not sing_valid:
                failed_task_index = i
                # reason what can be done about the initial database when a filter single is violated
                filter_single_automated_explanation = ' '.join(list_sing_prompt) if list_sing_prompt else None
                fs_expl, usage_fs_expl = await async_reason_filter_single(
                    filter_single_automated_explanation,
                    list_initial_db,
                    actions,
                    action_task_results,
                    ad,
                    indent_amount,
                    client,
                    chatgpt_kwargs,
                    generation_limit_task,
                    logger,
                )
                _record_usage(usage_fs_expl)
                list_vuke_expl.append((fs_expl, i))
                # reset the sequence
                list_initial_db, dep_param, list_user_known, list_veri_res_best, prev_final_db = [], {}, [], [], None
                list_action_return_records, list_action_return_record_history = [], []
                final_seen_seq, list_final_seen_history = {}, []
                if interactive_runtime is not None:
                    interactive_runtime.restart_from_task(0, "single_filter_reset")
                i = 0
                num_gen_fails += 1
                failed_filter_str = "These are the failed single filters:" + '\n' + '\n'.join(list_failed_filter)
                simple_vuke_expl = f"Index, Explanation\n" + '\n'.join([f"{expl_ind} {expl}" for expl, expl_ind in list_vuke_expl])
                if not option_checker.check_option(0) and option_checker.check_option(1):
                    failed_filters_console = '\n'.join(f"- {filter_name}" for filter_name in list_failed_filter)
                    tqdm.write(
                        f"One or more single-task sequence filters failed for task {failed_task_index}:\n"
                        + f"{failed_filters_console}\n"
                        + "Restarting the current task-sequence generation attempt from task 0.\n\n"
                    )
                logger.info(f"Single task deemed impossible to generate. Resetting the generation sequence.\n{failed_filter_str}\nExplanation:\n{simple_vuke_expl}")
                continue
        # gathering the valid user known explanation
        list_collective_vuke_expl_parts = []
        for expl, expl_ind in list_vuke_expl:
            if i <= expl_ind: list_collective_vuke_expl_parts.append(f"* {expl}")
        collective_vuke_expl = None if not list_collective_vuke_expl_parts else '\n'.join(list_collective_vuke_expl_parts)
        post_action_sequence_prompt, post_action_sequence_filter_verifier = build_progressive_suffix_check(
            sequence_filter,
            actions,
            action_task_perms,
            action_task_results,
            constr_action_results,
            i + 1,
        )
        # generate the task
        task_obj, final_db, iterative_improvement_information, usage_task_generation, final_seen_candidate, action_return_log = await async_generate_task(
            action,
            action_task_perm,
            action_task_result,
            constr_action_result,
            client,
            chatgpt_kwargs,
            indent_amount,
            prompting_static_info,
            prompting_constructed_info,
            verification_static_info,
            verification_constructed_info,
            generation_limit_task,
            failure_mode,
            list_sequence_prompt if i == 0 else None,
            sequence_filter_verifier if i == 0 else None,
            post_action_sequence_prompt,
            post_action_sequence_filter_verifier,
            database_filter,
            prev_final_db,
            dep_param,
            list_user_known,
            actions[:i],
            collective_vuke_expl,
            global_seed,
            final_seen_seq,
            i,
            option_checker,
            seq_seed=seq_seed,
        )
        veri_res_best, generation_success, list_user_known_existence = iterative_improvement_information
        _record_usage(usage_task_generation)
        logger.info(get_title_str("Single Task Generation ended."))
        # inter-task iterative improvement
        if num_gen_fails == generation_limit_taskseq - 1 and failure_mode == 2:
            if not task_obj:
                raise GenerationFailureException(
                    "task object was None for manual fixing",
                    partial_usage=usage_multi_task_generation,
                )
        elif not task_obj or not generation_success:
            num_gen_fails += 1
            if not option_checker.check_option(0) and option_checker.check_option(1): tqdm.write(f"{list_print_label[0]} {task_progress_str}")
            if num_gen_fails == generation_limit_taskseq: continue
            if i > 0:
                # confidence of impossible state and constraints based on retires of the LLM
                vuke_confidence = sum(list_user_known_existence) / max(len(list_user_known_existence), 1)
                # gather the verbalized constraint information and the past user known information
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
                verb_constrs = gather_verb_constrs(generation_action_task_perm, pcd, ncd, example_dep_params, set_state_tracker_constr_str)
                # at this stage, len(list_user_known) == len(list_initial_db)-1, i < len(list_initial_db) - 1
                vuke_expl_ind = i
                i, vuke_expl, usage_previous_valid_state = await async_reason_previous_valid_state(
                    list_initial_db,
                    dep_param,
                    actions,
                    list_user_known,
                    ad,
                    action_parameters,
                    verb_constrs,
                    vuke_confidence,
                    indent_amount,
                    client,
                    chatgpt_kwargs,
                    generation_limit_task,
                    logger=logger,
                )
                _record_usage(usage_previous_valid_state)
                list_vuke_expl.append((vuke_expl, vuke_expl_ind))
                if i == 0:
                    list_initial_db, dep_param, list_user_known, list_veri_res_best, prev_final_db = [], {}, [], [], None
                    list_action_return_records, list_action_return_record_history = [], []
                    final_seen_seq, list_final_seen_history = {}, []
                    if interactive_runtime is not None:
                        interactive_runtime.restart_from_task(0, "task_restart")
                else:
                    # cut the later data, first task generates two database states
                    list_initial_db = list_initial_db[:i+1]
                    list_user_known = list_user_known[:i]
                    list_veri_res_best = list_veri_res_best[:i]
                    prev_final_db = list_initial_db[-1]
                    list_final_seen_history = list_final_seen_history[:i]
                    list_action_return_records = [
                        record for record in list_action_return_records if record.action_index < i
                    ]
                    list_action_return_record_history = list_action_return_record_history[:i]
                    final_seen_seq = copy.deepcopy(list_final_seen_history[-1]) if list_final_seen_history else {}
                    if interactive_runtime is not None:
                        interactive_runtime.restart_from_task(i, "task_backpedal")
            continue
        if not option_checker.check_option(0) and option_checker.check_option(1): tqdm.write(f"{list_print_label[1]} {task_progress_str}")
        accepted_action_index = i
        i += 1
        # record the results
        if not list_initial_db: list_initial_db.append(json.loads(task_obj.initial_database_str))
        list_initial_db.append(final_db)
        if not dep_param: dep_param = json.loads(task_obj.dependency_parameters_str)
        list_user_known.append(json.loads(task_obj.user_known_str))
        list_veri_res_best.append(veri_res_best)  
        list_action_return_records.extend(
            action_return_log_to_records(accepted_action_index, action_return_log, list_user_known[-1])
        )
        list_action_return_record_history.append(copy.deepcopy(list_action_return_records))
        # iteration state update
        final_seen_seq = final_seen_candidate
        list_final_seen_history.append(copy.deepcopy(final_seen_seq))
        prev_final_db = list_initial_db[-1]
    gen_counter.add(1)
    if len(actions) > len(list_user_known):
        logger.info("GENERATION FAILED")
        gen_fail_counter.add(1)
        if failure_mode == 0:
            raise GenerationFailureException(
                "task sequence generation was unsuccessful",
                partial_usage=usage_multi_task_generation,
            )
        elif failure_mode == 1:
            logger.warning("Sequence generation failed, moving onto the next sequence.")
            gen_duration_histogram.record(time.time() - start_time)
            return list_initial_db, dep_param, list_user_known, [], list_veri_res_best, usage_multi_task_generation, []
    # gather the user goal description
    list_action_desc = build_action_descriptions(
        actions=actions,
        action_task_results=action_task_results,
        constr_action_results=constr_action_results,
        action_descriptions=ad,
        action_return_descriptions=ar,
        positive_constraint_descriptions=pcd,
    )
    # gather user known parameter descriptions
    action_dependencies_permutation_full = (
        verification_constructed_info[1]
        if len(verification_constructed_info) > 1 and isinstance(verification_constructed_info[1], dict)
        else {}
    )
    list_verb_user_known_param_descs = build_user_known_parameter_descriptions(
        actions=actions,
        action_task_perms=action_task_perms,
        action_parameters=action_parameters,
        action_parameter_descriptions=apd,
        action_dependencies_permutation_full=action_dependencies_permutation_full,
        action_parameter_user_known_names=apunn,
    )
    domain_str_for_redaction = (
        verification_static_info[1]
        if len(verification_static_info) > 1 and isinstance(verification_static_info[1], str)
        else ""
    )
    post_generation_result: _PostGenerationResult | Awaitable[_PostGenerationResult] = (
        generation_postprocess.async_generate_and_emit_post_generation_info(
            actions=actions,
            list_action_desc=list_action_desc,
            list_verb_user_known_param_descs=list_verb_user_known_param_descs,
            list_user_known=list_user_known,
            assist_name=assist_name,
            client=client,
            chatgpt_kwargs=chatgpt_kwargs,
            generation_limit_task=generation_limit_task,
            logger=logger,
            compact_status_writer=compact_post_generation_writer,
            domain_str=domain_str_for_redaction,
            action_return_records=list_action_return_records,
        )
    )
    (
        list_post_generation_info,
        post_generation_usage,
        list_user_known_redaction_plan_info,
    ) = await _maybe_await_post_generation_result(post_generation_result)
    _record_usage(post_generation_usage)
    logger.info("GENERATION SUCCEEDED")
    gen_success_counter.add(1)
    gen_duration_histogram.record(time.time() - start_time)
    return (
        list_initial_db,
        dep_param,
        list_user_known,
        list_post_generation_info,
        list_veri_res_best,
        usage_multi_task_generation,
        list_user_known_redaction_plan_info,
    )
