"""
Evaluates the simulated interactions.
The key distinction between a metric and a statistic is that a metric is our custom evaluation methodology.
Any aggregates of metrics are considered as metrics.
All other information like message length is considered to be a statistic.
Together, the metrics and the statistics make up the evaluation.
"""

from env.variables import EVAL_KEYS, SIM_KEYS
from env.misc_helpers.util import DirectFilename
from env.misc_helpers.basic_read_and_write import normalize_json_data
from env.misc_helpers.data_read_and_write import (
    FileSearchError,
    is_direct_filename,
    read_direct_run,
    read_run,
    select_evaldata_file,
    select_simdata_file,
    write_direct_run_async,
    write_run_async,
)
from env.misc_helpers.argparse_helpers import expand_multi_value_arg, resolve_multi_value_args
from env.misc_helpers.lock_manager import ProcessSession, own_lock_invocation
from env.simulation import direct_run_file_path, get_simulation_run_dir, read_simulation_run
from env.helpers import (
    get_dict_str,
    get_title_str
)
from env.misc_helpers.logs_and_metrics import (
    setup_logger,
    set_logger,
    reset_logger,
)
from env.misc_helpers.pipeline_progress_display import (
    build_evaluation_progress_report,
    log_progress_report,
    print_progress_report
)
from env.eval_helpers.aggregate_evaluations import (
    evaluate_interaction,
    aggregate_task,
    aggregate_run
)
from env.misc_helpers.pipeline_progress_tracking import build_evaluation_progress_plan
from env.misc_helpers.stage_state import (
    EvaluationRunState,
    SimulationRunState,
)

import copy
import os
import time
from argparse import ArgumentParser, Namespace
from functools import partial
from itertools import product
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from typing import Any, Awaitable, Callable



"""Run file and directory management"""

def get_evaluation_run_dir(
    data_dir: str | Path,
    output_data_stage: str,
    user_model: str,
    assistant_model: str,
) -> Path:
    """Return the model-specific evaluation run directory used as evaluation output."""
    agent_models = {user_model, assistant_model}
    model_dir = "human" if "human" in agent_models else assistant_model
    return Path(data_dir) / output_data_stage / model_dir

def direct_evaluation_run_file_path(
    run_dir: str | Path,
    direct_filename: DirectFilename,
    run_type: str,
) -> Path | None:
    """Build an exact evaluation JSON path from a direct filename stem and run type."""
    if not is_direct_filename(direct_filename): return None
    filename = direct_filename if run_type is None else f"{direct_filename}_{run_type}"
    return direct_run_file_path(run_dir, filename)

def read_evaluation_run(
    evaluation_run_dir: str | Path,
    direct_output_filename: DirectFilename,
    eval_criteria_fn: Callable[..., bool],
    *,
    run_type: str,
    verify_direct_file: bool = False,
    allow_missing: bool = False,
    logger = None,
) -> tuple[dict | None, str | None]:
    """Read evaluation data through either direct filename access or evaluation search."""
    output_run_path = direct_evaluation_run_file_path(evaluation_run_dir, direct_output_filename, run_type)
    if output_run_path is not None:
        eval_data, eval_data_path = read_direct_run(
            output_run_path,
            eval_criteria_fn,
            verify_file=verify_direct_file,
            allow_missing=allow_missing,
            logger=logger,
        )
    else:
        eval_data, eval_data_path = read_run(evaluation_run_dir, eval_criteria_fn, logger=logger)
    eval_data = normalize_json_data(eval_data)
    return eval_data, eval_data_path

def evaluation_run_has_output(eval_data: Any) -> bool:
    """Return whether an evaluation run has actual evaluation output."""
    if not isinstance(eval_data, dict):
        return False
    conversations = eval_data.get(EVAL_KEYS.CONVERSATIONS)
    run_evaluation = eval_data.get(EVAL_KEYS.RUN_EVALUATION)
    return (
        (isinstance(conversations, dict) and bool(conversations))
        or (isinstance(run_evaluation, dict) and bool(run_evaluation))
    )

async def write_evaluation_run(
    eval_data: dict,
    eval_data_path: str | None,
    evaluation_run_dir: str | Path,
    parser: ArgumentParser,
    args: Namespace,
    important_arg_keys: list[str],
    hidden_arg_keys: list[str],
    exposed_arg_keys: list[str],
    direct_output_filename: DirectFilename,
    eval_criteria_fn: Callable[..., bool],
    *,
    run_type: str,
    output_path_key: str | None = None,
    logger = None,
    lock_session: ProcessSession | None = None,
) -> str:
    """Write evaluation data through either direct filename access or encoded-run writing."""
    output_run_path = direct_evaluation_run_file_path(
        evaluation_run_dir,
        direct_output_filename,
        run_type,
    )
    if output_run_path is not None:
        return await write_direct_run_async(
            eval_data,
            output_run_path,
            eval_criteria_fn,
            verify_file=args.verify_direct_file,
            prev_path_str=eval_data_path,
            run_type=run_type,
            output_path_key=output_path_key,
            indent_amount=args.indent_amount,
            force_write=args.new_run,
            logger=logger,
            lock_session=lock_session,
        )
    return await write_run_async(
        eval_data,
        evaluation_run_dir,
        prev_path_str=eval_data_path,
        parser=parser,
        args=args,
        encoded_arg_keys=important_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        run_type=run_type,
        output_path_key=output_path_key,
        indent_amount=args.indent_amount,
        force_write=args.new_run,
        logger=logger,
        lock_session=lock_session,
    )

EvaluationDocumentWriter = Callable[[dict, str | None], Awaitable[str]]

async def write_evaluation_run_state(
    eval_run_state: EvaluationRunState,
    eval_data_path: str | None,
    eval_data_path_filtered: str | None,
    *,
    write_eval_data: EvaluationDocumentWriter,
    write_eval_data_filtered: EvaluationDocumentWriter,
) -> tuple[str, str]:
    """Persist authoritative development data before its filtered projection."""
    # build and write the authoritative development data
    eval_data = eval_run_state.build_dev_data()
    eval_data_path = await write_eval_data(eval_data, eval_data_path)
    eval_run_state.info["eval_data_path"] = eval_data_path
    # distill and write the filtered evaluation projection
    eval_data_filtered = eval_run_state.build_eval_data(
        eval_data_path=eval_data_path_filtered,
    )
    eval_data_path_filtered = await write_eval_data_filtered(
        eval_data_filtered,
        eval_data_path_filtered,
    )
    return eval_data_path, eval_data_path_filtered


"""Evaluating the conversation"""

async def _evaluation_handler(
    args: Namespace,
    arg_groups: tuple[list[str], ...],
    parser: ArgumentParser,
    *,
    lock_session: ProcessSession,
    run_id: int | None = None
):
    """Handles the arguments passed into the conversation simulation experiment."""
    # handle the disable arguments
    display_progress: bool = args.display_progress
    display_dry_run_report: bool = args.display_dry_run_report
    # start the logger
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logs_path = os.path.join(args.diagnostics_dir, args.logs_dir)
    logger, log_path = setup_logger(
        logs_path,
        prefix=f"evaluation_{args.domain}",
        timestamp=timestamp,
        suffix=None if run_id is None else str(run_id)
    )
    logger_token = set_logger(logger)
    logger.info(get_title_str("Evaluation started."))
    # handle the output file name
    important_arg_keys, hidden_arg_keys, exposed_arg_keys = arg_groups
    dry_run = args.dry_run
    important_args = {k: getattr(args, k) for k in important_arg_keys}
    has_multi_value_args = any(len(expand_multi_value_arg(value)) > 1 for value in important_args.values())
    eval_criteria_fn = partial(select_evaldata_file, run_type=EVAL_KEYS.RUN_TYPE_DEV, **important_args)
    # derive the output file directory and load the output file
    evaluation_run_dirs: list[Path] = []
    for user_model, assistant_model in product(
        expand_multi_value_arg(args.user_model),
        expand_multi_value_arg(args.assistant_model),
    ):
        evaluation_run_dir = get_evaluation_run_dir(
            args.data_dir,
            args.output_data_stage,
            user_model,
            assistant_model,
        )
        if evaluation_run_dir not in evaluation_run_dirs:
            evaluation_run_dirs.append(evaluation_run_dir)
    eval_matches: list[tuple[dict, str | None]] = []
    eval_data_path_missing: str | None = None
    eval_missing_error: FileNotFoundError | None = None
    for evaluation_run_dir in evaluation_run_dirs:
        try:
            eval_data, eval_data_path = read_evaluation_run(
                evaluation_run_dir,
                run_type=EVAL_KEYS.RUN_TYPE_DEV,
                direct_output_filename=args.direct_output_filename,
                eval_criteria_fn=eval_criteria_fn,
                verify_direct_file=args.verify_direct_file,
                allow_missing=args.new_run,
                logger=logger,
            )
        except FileNotFoundError as e:
            eval_missing_error = e
            continue
        if eval_data is not None:
            eval_matches.append((eval_data, eval_data_path))
        elif eval_data_path is not None and eval_data_path_missing is None:
            eval_data_path_missing = eval_data_path
    if len(eval_matches) > 1:
        paths = "\n".join(path for _, path in eval_matches if path is not None)
        raise FileSearchError(f"more than one matches found with the paths below\n{paths}")
    if not eval_matches and eval_data_path_missing is None and eval_missing_error is not None:
        raise eval_missing_error
    eval_data, eval_data_path = eval_matches[0] if eval_matches else (None, eval_data_path_missing)

    # Resolve multi-value arguments before deriving run paths or metadata criteria.
    if has_multi_value_args:
        stored_args = eval_data.get(EVAL_KEYS.ARGS, {}) if eval_data else None
        resolve_multi_value_args(
            args,
            important_arg_keys,
            stored_args if isinstance(stored_args, dict) else None,
            getattr(args, "multi_value_strategy", "first"),
        )
    important_args = {k: getattr(args, k) for k in important_arg_keys}
    eval_criteria_fn = partial(select_evaldata_file, run_type=EVAL_KEYS.RUN_TYPE_DEV, **important_args)
    evaluation_run_dir = get_evaluation_run_dir(
        args.data_dir,
        args.output_data_stage,
        args.user_model,
        args.assistant_model,
    )
    args_dict = copy.deepcopy(vars(args))
    for key in hidden_arg_keys: args_dict.pop(key)
    logger.info(f"These are the resolved arguments:\n{get_dict_str(args_dict)}")
    if args.new_run or not eval_data: eval_data = {}

    # load the conversations
    simulation_run_dir = get_simulation_run_dir(
        args.data_dir,
        args.input_data_stage,
        args.user_model,
        args.assistant_model,
    )
    target_kwargs = important_args # simulation and evaluation use the same filter args
    sim_criteria_fn = partial(
        select_simdata_file,
        run_type=SIM_KEYS.RUN_TYPE_SIM,
        **target_kwargs,
    )
    sim_data, sim_data_path = read_simulation_run(
        simulation_run_dir,
        args.direct_input_filename,
        sim_criteria_fn,
        run_type=SIM_KEYS.RUN_TYPE_SIM,
        verify_direct_file=args.verify_direct_file,
        logger=logger,
    )
    if not sim_data:
        if dry_run:
            report = build_evaluation_progress_report(
                important_args,
                sim_data_path,
                eval_data_path,
                None,
                "Cannot inspect evaluation progress because simulation conversations are missing."
            )
            log_progress_report(report, logger)
            if display_dry_run_report: print_progress_report(report)
            logger.info(get_title_str("Evaluation dry run ended."))
            reset_logger(logger_token)
            return report
        raise FileSearchError(f"no task file found with these specifications\n{get_dict_str(target_kwargs)}")

    # Load simulation metadata after arguments are settled.
    sim_metadata_criteria_fn = partial(
        select_simdata_file,
        run_type=SIM_KEYS.RUN_TYPE_SIM_METADATA,
        **target_kwargs,
    )
    sim_metadata_data, sim_metadata_data_path = read_simulation_run(
        simulation_run_dir,
        args.direct_input_filename,
        sim_metadata_criteria_fn,
        run_type=SIM_KEYS.RUN_TYPE_SIM_METADATA,
        verify_direct_file=args.verify_direct_file,
        allow_missing=True,
        logger=logger,
    )
    if not sim_metadata_data: sim_metadata_data = {}
    # build the run states
    sim_run_state = SimulationRunState.from_documents(sim_data, sim_metadata_data)
    eval_run_state = EvaluationRunState.from_documents(eval_data)
    # package the arguments
    env_args = {
        "domain": args.domain,
        "env_mode": args.env_mode,
        "conversation_mode": args.conversation_mode,
        "user_prompting_mode": args.user_prompting_mode,
        "tool_list": args.tool_list,
        "remove_functions_at_simulation": args.remove_functions_at_simulation
    }
    # check for completion
    progress_plan = build_evaluation_progress_plan(
        eval_run_state,
        sim_run_state,
        validate_inputs=not args.new_run
    )
    if dry_run or not progress_plan.has_pending_work:
        report = build_evaluation_progress_report(
            important_args,
            sim_data_path,
            eval_data_path,
            progress_plan,
        )
        if dry_run:
            log_progress_report(report, logger)
            if display_dry_run_report: print_progress_report(report)
            logger.info(get_title_str("Evaluation dry run ended."))
        else:
            logger.info(get_title_str("All task sequences already evaluated, no changes needed."))
            logger.info(get_title_str("Evaluation ended."))
        reset_logger(logger_token)
        return report
    eval_run_state.args = copy.deepcopy(args_dict) # override the old arguments only when work may be saved
    # store crucial information in the experiments file
    eval_run_state.info = {
        "log_path": log_path,
        "sim_data_path": sim_data_path,
        "eval_data_path": eval_data_path,
        "start_time": time.time()
    }
    # replace invalidated tasks before their interaction records are rebuilt
    invalidated_task_ids = set(progress_plan.invalidated_task_ids)
    for task_id in progress_plan.invalidated_task_ids:
        eval_run_state.replace_task(
            task_id,
            sim_run_state.conversations[task_id].task,
        )
    # replace individually invalidated interactions not already reset with their task
    for task_id, interaction_indices in progress_plan.invalidated_interactions.items():
        if task_id in invalidated_task_ids: continue
        interaction_records = sim_run_state.conversations[task_id].ordered_interactions()
        for interaction_index in interaction_indices:
            interaction = interaction_records[interaction_index].interaction
            if interaction is None:
                raise ValueError(
                    f"simulation interaction {task_id!r}[{interaction_index}] has no payload to evaluate"
                )
            eval_run_state.replace_interaction(
                task_id,
                interaction_index,
                interaction,
            )
    # run the simulation evaluation for each interaction, aggregating at the end
    total_interactions = progress_plan.num_pending_interactions
    pbar = tqdm(total=total_interactions, desc="evaluating interactions", unit="interaction", disable=not display_progress)
    task_evaluation_updated = False
    try:
        for task_id in progress_plan.task_ids:
            # retrieve the task and interaction
            simulation_task = sim_run_state.conversations[task_id]
            task = simulation_task.task
            interaction_records = simulation_task.ordered_interactions()
            interactions_evaluation_updated = False
            # evaluate each interaction
            for i in list(progress_plan.get_interaction_indices(task_id)):
                pending_reason = progress_plan.get_interaction_reason(task_id, i)
                if pending_reason is not None:
                    logger.info(get_title_str(f"Task sequence {task_id} simulation {i} pending: {pending_reason}"))
                if not interactions_evaluation_updated: interactions_evaluation_updated = True
                # retrieve the interaction
                interaction = interaction_records[i].interaction
                if interaction is None:
                    raise ValueError(
                        f"simulation interaction {task_id!r}[{i}] has no payload to evaluate"
                    )
                # evaluate the interaction
                logger.info(get_title_str(f"Starting the evaluation of task sequence {task_id} simulation {i}"))
                interaction_evaluation = evaluate_interaction(
                    task,
                    interaction,
                    env_args=env_args
                )
                logger.info(get_title_str(f"Ending the evaluation of task sequence {task_id} simulation {i}"))
                # past the point of deepest existence checking, overriding everytime
                eval_run_state.record_interaction(
                    task_id,
                    i,
                    task=task,
                    interaction=interaction,
                    interaction_evaluation=interaction_evaluation,
                )
                progress_plan.complete_pending_interaction(task_id, i)
                # update the runtime trackers
                pbar.update(1)
            # evaluate the task sequence evaluations
            if not interactions_evaluation_updated and not progress_plan.is_task_pending(task_id):
                logger.info(get_title_str(f"Task sequence {task_id} has no evaluation updates, skipping."))
                continue
            if not task_evaluation_updated: task_evaluation_updated = True
            interactions_eval = eval_run_state.build_interactions_eval(task_id)
            eval_run_state.record_task_evaluation(
                task_id,
                aggregate_task(task, interactions_eval),
            )
            progress_plan.complete_pending_scope(task_id)
    finally: pbar.close()
    if not task_evaluation_updated and not progress_plan.run_reasons:
        logger.info(get_title_str(f"Run has no evaluation updates, exiting."))
        logger.info(get_title_str("Evaluation ended."))
        report = build_evaluation_progress_report(
            important_args,
            sim_data_path,
            eval_data_path,
            progress_plan,
        )
        reset_logger(logger_token)
        return report
    # calculating the run evaluations
    conversations_eval = eval_run_state.build_conversations_eval()
    eval_run_state.record_run_evaluation(aggregate_run(conversations_eval))
    progress_plan.complete_pending_run()
    # finalize and project the authoritative runtime state
    eval_run_state.info["end_time"] = time.time()
    eval_run_state.info["duration"] = (
        eval_run_state.info["end_time"] - eval_run_state.info["start_time"]
    )
    # prepare the evaluation document writers
    eval_criteria_fn_filtered = partial(select_evaldata_file, run_type=EVAL_KEYS.RUN_TYPE_EVAL, **important_args)
    _, eval_data_path_filtered = read_evaluation_run(
        evaluation_run_dir,
        args.direct_output_filename,
        eval_criteria_fn_filtered,
        run_type=EVAL_KEYS.RUN_TYPE_EVAL,
        verify_direct_file=args.verify_direct_file,
        allow_missing=args.new_run,
        logger=logger,
    )
    write_eval_data = partial(
        write_evaluation_run,
        evaluation_run_dir=evaluation_run_dir,
        parser=parser,
        args=args,
        important_arg_keys=important_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        direct_output_filename=args.direct_output_filename,
        eval_criteria_fn=eval_criteria_fn,
        run_type=EVAL_KEYS.RUN_TYPE_DEV,
        output_path_key="eval_data_path",
        logger=logger,
        lock_session=lock_session,
    )
    write_eval_data_filtered = partial(
        write_evaluation_run,
        evaluation_run_dir=evaluation_run_dir,
        parser=parser,
        args=args,
        important_arg_keys=important_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        direct_output_filename=args.direct_output_filename,
        eval_criteria_fn=eval_criteria_fn_filtered,
        run_type=EVAL_KEYS.RUN_TYPE_EVAL,
        output_path_key="eval_data_path",
        logger=logger,
        lock_session=lock_session,
    )
    eval_data_path, eval_data_path_filtered = await write_evaluation_run_state(
        eval_run_state,
        eval_data_path,
        eval_data_path_filtered,
        write_eval_data=write_eval_data,
        write_eval_data_filtered=write_eval_data_filtered,
    )
    # closing the evaluation
    report = build_evaluation_progress_report(
        important_args,
        sim_data_path,
        eval_data_path,
        progress_plan,
    )
    logger.info(get_title_str("Evaluation ended."))
    reset_logger(logger_token)
    return report

async def evaluation_handler(
    args: Namespace,
    arg_groups: tuple[list[str], ...],
    parser: ArgumentParser,
    *,
    lock_session: ProcessSession | None = None,
    project_root: str | Path | None = None,
    run_id: int | None = None,
):
    """Run one evaluation with an explicit or handler-owned lock session."""
    handler_args = args, arg_groups, parser
    if lock_session is not None:
        return await _evaluation_handler(
            *handler_args,
            lock_session=lock_session,
            run_id=run_id,
        )
    with own_lock_invocation(
        "evaluation",
        role="evaluation-handler",
        project_root=project_root,
    ) as owner:
        return await _evaluation_handler(
            *handler_args,
            lock_session=owner.session,
            run_id=run_id,
        )
