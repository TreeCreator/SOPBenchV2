"""Overarching evaluation"""

from env.variables import EVAL_KEYS
from env.misc_helpers.data_read_and_write import select_evaldata_file
from env.misc_helpers.lock_manager import ProcessSession
from env.misc_helpers.util import EMPTY
from env.helpers import get_dict_str, get_title_str
from env.misc_helpers.logs_and_metrics import setup_logger, set_logger, reset_logger
from env.misc_helpers.stage_state import FILTERED_KEYS, filter_data
from env.eval_helpers.aggregate_overarching import (
    aggregate_overarching,
    aggregate_overarching_custom
)
from env.eval_helpers.domain_evaluation import domain_evaluation
from env.evaluation import (
    get_evaluation_run_dir,
    read_evaluation_run,
    write_evaluation_run
)

import copy
import os
import time
from argparse import ArgumentParser, Namespace
from collections.abc import Iterator
from datetime import datetime
from functools import partial
from typing import Any


"""Overarching evaluation filter"""

def filter_oe_data(data: Any) -> Any:
    """Filters the unnecessary evaluation information out of an overarching evaluation tree."""
    if not isinstance(data, dict): return data
    data = copy.deepcopy(data)
    # leaf aggregation result
    if EVAL_KEYS.OVERALL_INTERACTION_EVALUATION in data:
        overall_interaction_evaluation = data[EVAL_KEYS.OVERALL_INTERACTION_EVALUATION]
        if not isinstance(overall_interaction_evaluation, dict): return data
        if EVAL_KEYS.OVERALL_INTERACTION_METRICS not in overall_interaction_evaluation: return data
        overall_interaction_metrics = overall_interaction_evaluation[EVAL_KEYS.OVERALL_INTERACTION_METRICS]
        if isinstance(overall_interaction_metrics, dict):
            overall_interaction_evaluation[EVAL_KEYS.OVERALL_INTERACTION_METRICS] = filter_data(
                overall_interaction_metrics,
                FILTERED_KEYS,
                exact_match=False
            )
        return data
    # dimension/group nesting
    for key, value in data.items():
        if isinstance(value, dict): data[key] = filter_oe_data(value)
    return data

def filter_eval_overarching_data(eval_data: dict[str, Any]) -> dict[str, Any]:
    """Filters the unnecessary evaluation information out of the overarching evaluation data."""
    eval_data = copy.deepcopy(eval_data)
    if EVAL_KEYS.OVERARCHING_EVALUATION in eval_data:
        eval_data[EVAL_KEYS.OVERARCHING_EVALUATION] = filter_oe_data(eval_data[EVAL_KEYS.OVERARCHING_EVALUATION])
    if EVAL_KEYS.OVERARCHING_CUSTOM_EVALUATION in eval_data:
        eval_data[EVAL_KEYS.OVERARCHING_CUSTOM_EVALUATION] = filter_oe_data(eval_data[EVAL_KEYS.OVERARCHING_CUSTOM_EVALUATION])
    return eval_data


"""Overarching evaluation handler"""

async def evaluation_overarching_handler(
    args: Namespace,
    arg_groups: tuple[list[str], ...],
    parser: ArgumentParser,
    list_args: list[tuple[Namespace, tuple[list[str], ...]]],
    *,
    lock_session: ProcessSession,
):
    """Handles the arguments passed into the overarching evaluation experiment."""
    # handle the disable arguments
    display_progress: bool = args.display_progress
    # start the logger
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logs_path = os.path.join(args.diagnostics_dir, args.logs_dir)
    domain = args.domain if hasattr(args, "domain") else "all"
    logger, log_path = setup_logger(
        logs_path,
        prefix=f"evaluation_overarching_{domain}",
        timestamp=timestamp
    )
    logger_token = set_logger(logger)
    logger.info(get_title_str("Overarching evaluation started."))
    # handle the output file name
    important_arg_keys, hidden_arg_keys, exposed_arg_keys = arg_groups
    args_dict = copy.deepcopy(vars(args))
    for key in hidden_arg_keys: args_dict.pop(key)
    logger.info(f"These are the arguments passed in:\n{get_dict_str(args_dict)}")
    # derive the output file directory and load the output file
    output_dirname = os.path.join(args.data_dir, args.output_data_stage)
    important_args = {k: getattr(args, k) for k in important_arg_keys}
    eval_criteria_fn_dev = partial(select_evaldata_file, run_type=EVAL_KEYS.RUN_TYPE_DEV, **important_args)
    eval_data, eval_data_path = read_evaluation_run(
        output_dirname,
        args.direct_output_filename,
        eval_criteria_fn_dev,
        run_type=EVAL_KEYS.RUN_TYPE_DEV,
        verify_direct_file=args.verify_direct_file,
        allow_missing=args.new_run,
        logger=logger
    )
    if args.new_run or not eval_data: eval_data = {}
    eval_data[EVAL_KEYS.ARGS] = args_dict # override the old arguments
    # store crucial information in the experiments file
    eval_data_info = {
        "log_path": log_path,
        "eval_data_path": eval_data_path,
        "start_time": time.time()
    }
    eval_data[EVAL_KEYS.INFO] = eval_data_info
    # run the evaluation aggregation across all evaluation runs, read as you go for efficiency
    def get_eval_data_iterator(
        list_args: list[tuple[Namespace, tuple[list[str], ...]]]
    ) -> Iterator[tuple[Any, str | None]]:
        for eval_args, eval_arg_groups in list_args:
            # read the evaluation run
            eval_dirname = get_evaluation_run_dir(
                args.data_dir,
                args.input_data_stage,
                eval_args.user_model,
                eval_args.assistant_model,
            )
            eval_important_arg_keys, _, _ = eval_arg_groups
            eval_important_args = {k: getattr(eval_args, k) for k in eval_important_arg_keys}
            eval_criteria_fn = partial(select_evaldata_file, run_type=EVAL_KEYS.RUN_TYPE_DEV, **eval_important_args)
            eval_data, eval_data_path = read_evaluation_run(
                eval_dirname,
                getattr(eval_args, "direct_output_filename", EMPTY),
                eval_criteria_fn,
                run_type=EVAL_KEYS.RUN_TYPE_DEV,
                verify_direct_file=getattr(eval_args, "verify_direct_file", False),
                logger=logger
            )
            assert eval_data is not None, f"Evaluation file with the following arguments not found:\n{get_dict_str(eval_important_args)}"
            yield eval_data, eval_data_path
    eval_data[EVAL_KEYS.OVERARCHING_EVALUATION] = aggregate_overarching(
        get_eval_data_iterator(list_args),
        display_progress=display_progress,
        num_runs=len(list_args)
    ) # use the z-test to measure how significant the results are across each layer of comparison, assuming one dimensional
    eval_data[EVAL_KEYS.OVERARCHING_CUSTOM_EVALUATION] = aggregate_overarching_custom(
        get_eval_data_iterator(list_args), # the previous iterator is consumed
        display_progress=display_progress,
        num_runs=len(list_args)
    )
    eval_data[EVAL_KEYS.OVERARCHING_DOMAIN_EVALUATION] = domain_evaluation(list_args)
    # writing the dev evaluations
    eval_data[EVAL_KEYS.INFO]["end_time"] = time.time()
    eval_data[EVAL_KEYS.INFO]["duration"] = eval_data[EVAL_KEYS.INFO]["end_time"] - eval_data[EVAL_KEYS.INFO]["start_time"]
    await write_evaluation_run(
        eval_data,
        eval_data_path,
        output_dirname,
        parser,
        args,
        important_arg_keys,
        hidden_arg_keys,
        exposed_arg_keys,
        args.direct_output_filename,
        eval_criteria_fn_dev,
        run_type=EVAL_KEYS.RUN_TYPE_DEV,
        output_path_key="eval_data_path",
        logger=logger,
        lock_session=lock_session,
    )
    # writing the filtered evaluations
    eval_data_filtered = filter_eval_overarching_data(eval_data)
    eval_criteria_fn_filtered = partial(select_evaldata_file, run_type=EVAL_KEYS.RUN_TYPE_EVAL, **important_args)
    _, eval_data_path_filtered = read_evaluation_run(
        output_dirname,
        args.direct_output_filename,
        eval_criteria_fn_filtered,
        run_type=EVAL_KEYS.RUN_TYPE_EVAL,
        verify_direct_file=args.verify_direct_file,
        allow_missing=args.new_run,
        logger=logger
    )
    await write_evaluation_run(
        eval_data_filtered,
        eval_data_path_filtered,
        output_dirname,
        parser,
        args,
        important_arg_keys,
        hidden_arg_keys,
        exposed_arg_keys,
        args.direct_output_filename,
        eval_criteria_fn_filtered,
        run_type=EVAL_KEYS.RUN_TYPE_EVAL,
        output_path_key="eval_data_path",
        logger=logger,
        lock_session=lock_session,
    )
    # closing the evaluation
    logger.info(get_title_str("Overarching evaluation ended."))
    reset_logger(logger_token)
