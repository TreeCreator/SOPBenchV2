"""
Manual operations over sets of pipeline runs.

Notes:
    Pipeline operations reuse ``run_pipeline.run_stage`` for process-based
    parallelism and the standard pipeline job display. Direct file access is
    enabled by default; every operation adapter used here must forward its
    resolved input and output filenames instead of falling back to file scans.
"""

from argparse import Namespace
from collections.abc import Callable, Sequence
from typing import Any

from env.misc_helpers.util import DirectFilename
from env.oper_helpers.operation_helpers import EMPTY
from env.oper_helpers.sim_operations import refresh_sim_tasks_from_generation
from env.simulation import get_simulation_run_dir
from run_pipeline import (
    apply_simulation_direct_file_access,
    parse_args as parse_pipeline_args,
    run_stage,
    simulation_orchestration,
)
from run_simulation import build_parser as build_simulation_parser

import asyncio


"""Generic operation helpers"""

def get_sim_filter_args(args: Namespace) -> dict[str, Any]:
    """Build the shared args filter for operations that select one simulation run."""
    filter_args = {
        "domain": args.domain,
        "assistant_model": args.assistant_model,
        "num_tasks_in_single_sequence": args.num_tasks_in_single_sequence,
        "num_sequences": args.num_sequences,
        "conversation_mode": args.conversation_mode,
        "user_prompting_mode": args.user_prompting_mode,
        "tool_list": args.tool_list,
    }
    if args.user_model is not None:
        filter_args["user_model"] = args.user_model
    return filter_args

def apply_sim_filter_operation(
    args: Namespace,
    operation: Callable,
    *operation_args: Any,
    direct_data_filename: DirectFilename = EMPTY,
    verify_direct_data_file: bool = False,
):
    """Apply a simulation operation with the shared simulation file selector shape."""
    return operation(
        args.data_dir,
        args.data_subdir,
        args.indent_amount,
        get_sim_filter_args(args),
        *operation_args,
        direct_data_filename=direct_data_filename,
        verify_direct_data_file=verify_direct_data_file,
    )


"""Pipeline operation helpers"""

def get_sim_pipeline_args(
    experiment: str,
    *,
    data_dir: str,
    data_subdir: str | None,
    input_data_stage: str,
    run_indicies: str | None = None,
    max_concurrent: int = 4,
    ignore_concurrent_limits: bool = False,
    direct_file_access: bool = True,
    display_progress: bool = False,
) -> tuple[list[Namespace], list[int] | None]:
    """Expand a simulation experiment into its selected run arguments."""
    pipeline_cli_args = [
        "sim",
        "--experiment",
        experiment,
        "--dry_run",
        "--disable_direct_file_access",
        "--max_concurrent",
        str(max_concurrent),
    ]
    if ignore_concurrent_limits:
        pipeline_cli_args.append("--ignore_concurrent_limits")
    if run_indicies is not None:
        pipeline_cli_args.extend(["--run_indicies", run_indicies])
    pipeline_args = parse_pipeline_args(pipeline_cli_args)
    list_sim_runs, selected_run_indicies = simulation_orchestration(pipeline_args)
    list_sim_args = [sim_args for sim_args, _, _, _ in list_sim_runs]
    for sim_args in list_sim_args:
        sim_args.data_dir = data_dir
        if data_subdir is not None:
            sim_args.output_data_stage = data_subdir
        sim_args.input_data_stage = input_data_stage
    if direct_file_access and list_sim_runs:
        apply_simulation_direct_file_access(
            list_sim_args,
            build_simulation_parser(),
            list_sim_runs[0][1],
            display_progress=display_progress,
            rename_existing=False,
        )
    return list_sim_args, selected_run_indicies

def apply_pipeline_operation(
    list_operation_args: Sequence[Any],
    operation: Callable,
    *,
    max_concurrent: int = 4,
    run_indicies: Sequence[int] | None = None,
) -> list[Any]:
    """Apply one operation with the standard process-based pipeline scheduler."""
    stage_results = asyncio.run(run_stage(
        list_operation_args,
        operation,
        stage="operation",
        max_concurrent=max_concurrent,
        process_handlers=True,
        run_indicies=run_indicies,
    ))
    if stage_results.exit_code:
        raise RuntimeError("one or more pipeline operations failed")
    return list(stage_results)

def apply_sim_pipeline_item(
    sim_args: Namespace,
    operation: Callable,
    operation_args: Sequence[Any],
    direct_data_filename: DirectFilename,
    verify_direct_data_file: bool,
):
    """Apply one prepared simulation operation item."""
    return apply_sim_filter_operation(
        sim_args,
        operation,
        *operation_args,
        direct_data_filename=direct_data_filename,
        verify_direct_data_file=verify_direct_data_file,
    )

def apply_sim_pipeline_operation(
    experiment: str,
    operation: Callable,
    *operation_args: Any,
    data_dir: str,
    data_subdir: str | None,
    input_data_stage: str,
    indent_amount: int = 2,
    run_indicies: str | None = None,
    max_concurrent: int = 4,
    ignore_concurrent_limits: bool = False,
    direct_file_access: bool = True,
    display_progress: bool = False,
    operation_args_fn: Callable[[Namespace], Sequence[Any]] | None = None,
) -> list[Any]:
    """Apply a single-simulation filter operation across an experiment."""
    list_sim_args, selected_run_indicies = get_sim_pipeline_args(
        experiment,
        data_dir=data_dir,
        data_subdir=data_subdir,
        input_data_stage=input_data_stage,
        run_indicies=run_indicies,
        max_concurrent=max_concurrent,
        ignore_concurrent_limits=ignore_concurrent_limits,
        direct_file_access=direct_file_access,
        display_progress=display_progress,
    )
    list_operation_args: list[tuple[Any, ...]] = []
    for sim_args in list_sim_args:
        sim_args.indent_amount = indent_amount
        if direct_file_access:
            sim_args.data_dir = str(get_simulation_run_dir(
                sim_args.data_dir,
                sim_args.output_data_stage,
                sim_args.user_model,
                sim_args.assistant_model,
            ))
            sim_args.data_subdir = None
        else:
            sim_args.data_subdir = data_subdir
        sim_operation_args = operation_args_fn(sim_args) if operation_args_fn else operation_args
        list_operation_args.append((
            sim_args,
            operation,
            tuple(sim_operation_args),
            sim_args.direct_output_filename if direct_file_access else EMPTY,
            sim_args.verify_direct_file if direct_file_access else False,
        ))
    return apply_pipeline_operation(
        list_operation_args,
        apply_sim_pipeline_item,
        max_concurrent=max_concurrent,
        run_indicies=selected_run_indicies,
    )


"""Refreshing simulation task data from generation data"""

def pipeline_refresh_sim_tasks_from_generation(
    experiment: str,
    *,
    data_dir: str,
    data_subdir: str | None,
    input_data_stage: str,
    indent_amount: int = 2,
    dry_run: bool = False,
    run_indicies: str | None = None,
    max_concurrent: int = 4,
    ignore_concurrent_limits: bool = False,
    direct_file_access: bool = True,
    display_progress: bool = False,
) -> list[Any]:
    """Refresh embedded task data for selected simulation runs in an experiment."""
    def get_refresh_args(sim_args: Namespace) -> tuple[Any, ...]:
        return (
            data_dir,
            input_data_stage,
            sim_args.direct_input_filename if direct_file_access else "",
            sim_args.verify_direct_file if direct_file_access else False,
            dry_run,
        )
    return apply_sim_pipeline_operation(
        experiment,
        refresh_sim_tasks_from_generation,
        data_dir=data_dir,
        data_subdir=data_subdir,
        input_data_stage=input_data_stage,
        indent_amount=indent_amount,
        run_indicies=run_indicies,
        max_concurrent=max_concurrent,
        ignore_concurrent_limits=ignore_concurrent_limits,
        direct_file_access=direct_file_access,
        display_progress=display_progress,
        operation_args_fn=get_refresh_args,
    )
