"""
General developer tools, applicable to all stages of the pipeline.
"""

from env.variables import KEYS
from env.misc_helpers.basic_read_and_write import write_data_file
from env.misc_helpers.data_read_and_write import (
    apply_migration_plans,
    get_run_json_files_paths,
    load_single_run_json,
)
from env.helpers.basic_operation import call_safely
from env.helpers.display_info import get_dict_str, get_title_str, get_dict_diff_str
from env.oper_helpers.operation_helpers import EmptyType, EMPTY, read_operation_write, get_args_hits
from env.misc_helpers.arg_encoding import (
    LoadedRun,
    MigrationAnalysis,
    MigrationPlan,
    analyze_migrate_and_encode_run_jsons,
    plan_migrate_and_encode_run_jsons,
)
from env.misc_helpers.pipeline_progress_tracking import (
    PipelinePathRenamePlan
)
from env.job_runner import JobSpec, run_jobs
from run_evaluation import evaluation_parse_args as eval_parse_args
from run_generation import parse_generation_args as gen_parse_args
from run_simulation import simulation_parse_args as sim_parse_args

import asyncio
import copy
import os
import shlex
from argparse import ArgumentParser, Namespace
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial, wraps
from pathlib import Path
from typing import Any


def oper_read_operation_write(operation: Callable):
    """
    Read, operation, and write wrapper for the operation functions.
    Wrapper input args: data_dir, data_subdir (optional), indent_amount (optional), and *args
    Wrapped input args: list_args, list_path_args, list_path_noargs (key, optional), and *args
    """
    # adapted operation
    @wraps(operation)
    def adapted_operation(
        list_data: list[Any],
        *args,
        list_path: list[str],
        **kwargs
    ):
        list_data = copy.deepcopy(list_data) # responsibility of the function to not modify the passed in parameters
        list_data_filter = [isinstance(data, dict) and KEYS.ARGS in data for data in list_data]
        list_args = [list_data[i][KEYS.ARGS] for i in range(len(list_data)) if list_data_filter[i]]
        list_path_args = [list_path[i] for i in range(len(list_path)) if list_data_filter[i]]
        assert len(list_args) == len(list_path_args)
        list_path_noargs = [list_path[i] for i in range(len(list_path)) if not list_data_filter[i]]
        list_res = call_safely(operation, list_args, list_path_args, *args, list_path_noargs=list_path_noargs, **kwargs)
        if not list_res: list_res = list_args
        assert isinstance(list_res, list) and len(list_args) == len(list_res)
        list_new_data = []
        res_counter = 0
        for i in range(len(list_data)):
            if list_data_filter[i]:
                list_data[i][KEYS.ARGS] = list_res[res_counter]
                res_counter += 1
            list_new_data.append(list_data[i])
        return list_new_data
    # overall wrapper
    @wraps(read_operation_write)
    def wrapper(
        data_dir: str,
        data_subdir: str | None = None,
        indent_amount: int = 2,
        *args,
        write_fn: partial | Callable | None = None,
        read_fn: partial | Callable | None = None,
        **kwargs
    ):
        run_dir = data_dir if not data_subdir else os.path.join(data_dir, data_subdir)
        args_stage = kwargs.pop("args_stage", None)
        args_str = kwargs.pop("args_str", None)
        list_path = get_run_json_files_paths(run_dir)
        if write_fn is None: write_fn = partial(write_data_file, indent=indent_amount)
        list_res = read_operation_write(adapted_operation)(list_path, *args, write_fn=write_fn, read_fn=read_fn, **kwargs)
        if list_res and operation.__name__ == "edit_data_args" and args_stage:
            normalize_run_filenames_by_arg_ordering(run_dir, args_stage, args_str, indent_amount)
    return wrapper

@oper_read_operation_write
def display_data_args(
    list_args: list[dict[str, Any]], # the arguments of each file
    list_path_args: list[str],
    arg_key: str | None,
    arg_value: Any,
    arg_key_value_pairs: dict[str, Any] | None,
    *,
    list_path_noargs: list[str] | None = None
):
    """
    Prints the arguments used in various runs based on filter specifications.
    
    Arguments:
        list_args (list[dict]): list of argument dictionaries
        list_path (list[str]): list of paths, mainly for display purposes
        arg_key (str | None): argument key to filter for
        arg_value (str | None): argument key value to filter for
        arg_key_value_pairs (dict[str, str] | None): argument key value pairs to filter, prioritized
    """
    # filter for the target args
    list_hit_path_filter = get_args_hits(list_args, arg_key_value_pairs, arg_key, arg_value)
    # count the occurance of each key
    arg_value_counts: dict[str, dict[str, int]] = {}
    for i in range(len(list_args)):
        if not list_hit_path_filter[i]: continue
        args = list_args[i]
        # recording the results
        for arg in args:
            if arg not in arg_value_counts: arg_value_counts[arg] = {args[arg]: 1}
            elif args[arg] not in arg_value_counts[arg]: arg_value_counts[arg][args[arg]] = 1
            else: arg_value_counts[arg][args[arg]] += 1
    num_hits = sum(list_hit_path_filter)
    # print paths without args
    if list_path_noargs:
        print(get_title_str("Run data paths without arguments"))
        for p in list_path_noargs: print(p)
    # print paths without hit args
    if len(list_path_args) - num_hits > 0:
        print(get_title_str("Run data paths without target arguments"))
        for i in range(len(list_path_args)):
            if not list_hit_path_filter[i]: print(list_path_args[i])
    # print paths with hit args
    if not num_hits:
        print("No runs with matching argument key and value found.")
        return
    print(get_title_str("Run data paths with target arguments"))
    print(f"Number of paths found: {num_hits}")
    for i in range(len(list_path_args)):
        if list_hit_path_filter[i]: print(list_path_args[i])
    # print the argument keys and value counts
    arg_value_counts_str = {}
    for arg in arg_value_counts:
        arg_value_count = arg_value_counts[arg]
        arg_value_counts_str[arg] = ' '.join([f"{arg_value} ({arg_value_count[arg_value]})" for arg_value in arg_value_count])
    print(get_title_str("Argument keys and value counts"))
    print(get_dict_str(arg_value_counts_str))

def custom_update_args(
    list_args: list[dict],
    list_hit_path_filter: list[bool]
) -> tuple[list[dict], list[bool]]:
    list_args = copy.deepcopy(list_args)
    list_edited_args_filter = copy.deepcopy(list_hit_path_filter)
    # fill in code and functionality as needed, editing the args directly
    return list_args, [False for _ in list_hit_path_filter]

@oper_read_operation_write
def edit_data_args(
    list_args: list[dict],
    list_path_args: list[str],
    arg_key: str | None | EmptyType,
    arg_value: Any,
    arg_key_value_pairs: dict[str, str] | None,
    arg_new_key: str | None | EmptyType,
    arg_new_value: Any,
    arg_new_key_value_pairs: dict[str, str] | None,
    use_custom_update_args: bool = False
) -> list[dict] | None:
    """
    Edits the argument dictionaries based on the key filters. The arg key, value, and pairs are mainly
    for filtering the args. The arg new key, value, and pairs are for editing the filtered args.
    
    In conjunction with `plan_migrate_and_encode_run_jsons`, this operation primarily removes keys from
    existing argument dictionaries, resolving the issues found in `encode_args_from_mapping`.
    
    A custom args update function can be defined at `custom_update_args`. The default function is adjusted
    with the inputted new key, value, and pairs, as shown below.
    
    The summary of this function is that it filters by the key and value pairs, and then assigns the new
    key and value pair.
    
    These are the following operations based on the inputted values, ordered by priority.
    The bottom combinations will not encompass the top combinations. `*` means any value,
    `+` means any not empty value, and `-` means `None` or `EMPTY`.
    | `arg_new_key_value_pairs` | `arg_new_value` | `arg_key` | `arg_new_key` | operation |
    |---------------------------|-----------------|-----------|---------------|-----------|
    | `+` | `*` | `*` | `*` | `args` are updated with the `arg_new_key_value_pairs` values |
    | `-` | `+` | `+` | `*` | `args` are updated at `arg_new_key` with `arg_new_value`. New key. |
    | `-` | `+` | `-` | `+` | `args` are updated at `arg_key` with `arg_new_value`. New value. |
    | `-` | `-` | `+` | `+` | `args` have the `arg_key` migrated to `arg_new_key`. `arg_key` is removed. |
    
    A special case of the last operation is if `arg_key` and `arg_new_key` are equivalent.
    In this case, the `arg_key` is simply removed.
    
    Expansions of this tool can be made. For example, the values at keys can be expressed as
    functions of other values. This can be done in the  `custom_update_args` function.
    """
    list_args_old = list_args
    # filter for the target args
    list_hit_path_filter = get_args_hits(list_args, arg_key_value_pairs, arg_key, arg_value)
    if not any(list_hit_path_filter):
        print("no hits were found")
        return
    # update the args dict
    def default_update_args(
        list_args: list[dict],
        list_hit_path_filter: list[bool]
    ) -> tuple[list[dict], list[bool]]:
        list_args = copy.deepcopy(list_args)
        list_edited_args_filter = copy.deepcopy(list_hit_path_filter)
        for i in range(len(list_args)):
            if not list_hit_path_filter[i]: continue
            # update the args, check for the same values
            if arg_new_key_value_pairs:
                # key value pairs were inputted, check if values are different
                if all(k in list_args[i] and list_args[i][k] == v for k, v in arg_new_key_value_pairs.items()):
                    list_edited_args_filter[i] = False
                else: list_args[i] |= arg_new_key_value_pairs
            elif arg_new_value is not EMPTY and (isinstance(arg_key, str) or isinstance(arg_new_key, str)):
                # assigning a new value to a new or existing key, check if the values are different
                arg_key_temp = arg_new_key if isinstance(arg_new_key, str) else arg_key
                if arg_key_temp in list_args[i] and list_args[i][arg_key_temp] == arg_new_value:
                    list_edited_args_filter[i] = False
                else: list_args[i][arg_key_temp] = arg_new_value
            elif arg_new_value is EMPTY and isinstance(arg_key, str) and isinstance(arg_new_key, str):
                # migrating from the old key to the new key, removes the key if they are the same
                list_args[i][arg_new_key] = list_args[i][arg_key]
                list_args[i].pop(arg_key)
            else: list_edited_args_filter[i] = False
        return list_args, list_edited_args_filter
    fn_update_args = custom_update_args if use_custom_update_args else default_update_args
    list_args, list_edited_args_filter = fn_update_args(list_args, list_hit_path_filter)
    if not any(list_edited_args_filter):
        print("no edits were made")
        return
    # print the edit information
    print(get_title_str("Argument paths and diffs"))
    for i in range(len(list_args)):
        if not list_edited_args_filter[i]: continue
        args_old, args, path = list_args_old[i], list_args[i], list_path_args[i]
        print(path)
        print(get_dict_diff_str(args_old, args))
    return list_args


"""Operations based on arguments from other modules"""

@dataclass
class ArgEncodingMigrationContext:
    run_dir: Path
    args: Namespace
    parser: ArgumentParser
    important_arg_keys: list[str]
    hidden_arg_keys: list[str]
    exposed_arg_keys: list[str]
    loaded_runs: list[LoadedRun]

def _format_grouped(groups: dict[Any, list[Path]]) -> str:
    if not groups: return "  (none)"
    lines: list[str] = []
    for key, paths in sorted(groups.items(), key=lambda item: str(item[0])):
        lines.append(f"  {key}:")
        lines.extend(f"    - {path}" for path in paths)
    return "\n".join(lines)

def display_arg_encoding_migration_analysis(
    run_dir: str | Path,
    analysis: MigrationAnalysis,
    loaded_runs_count: int,
) -> None:
    """Display the dry-run report for argument encoding migrations."""
    print("\n=== ARGUMENT ENCODING ANALYSIS ===")
    print(f"run_dir: {run_dir}")
    print(f"current_encoding: {analysis.current_encoding}")
    print(f"loaded_runs: {loaded_runs_count}")
    print(f"migration_plans: {len(analysis.plans)}")
    print("\n--- planned migrations ---")
    if not analysis.plans: print("  (none)")
    else:
        for plan in analysis.plans:
            print(f"  - from: {plan.source_path}")
            print(f"    to: {plan.dest_path}")
            print(f"    new_encoding: {plan.new_encoding}")
            print(f"    backfilled_keys: {plan.backfilled_keys}")
    print("\n--- failed migrations ---")
    if analysis.failures:
        for failure in analysis.failures:
            print(f"  - {failure.source_path}")
            print(f"    {failure.error_type}: {failure.message}")
    else: print("  (none)")
    print("\n--- current encoding matches ---")
    if analysis.diagnostics.current_encoding_matches:
        for path in analysis.diagnostics.current_encoding_matches:
            print(f"  - {path}")
    else: print("  (none)")
    print("\n--- duplicate encodings ---")
    print(_format_grouped(analysis.diagnostics.duplicate_encodings))
    print("\n--- duplicate destination paths ---")
    print(_format_grouped(analysis.diagnostics.duplicate_dest_paths))
    print("\n--- preexisting destination paths ---")
    print(_format_grouped(analysis.diagnostics.preexisting_dest_paths))
    print("\n--- unchanging paths ---")
    if not analysis.unchanged_paths: print("  (none)")
    else:
        for path in analysis.unchanged_paths: print(f"  - {path}")

def get_arg_encoding_context(args_str: str | None, args_stage: str) -> tuple[Namespace, tuple[list[str], list[str], list[str]], ArgumentParser]:
    argv = shlex.split(args_str) if args_str else []
    match args_stage:
        case "gen":
            args, parser, arg_groups, _sensitive_information = gen_parse_args(argv)
            return args, arg_groups, parser
        case "sim":
            args, arg_groups, parser, _api_keys, _logins = sim_parse_args(argv)
            return args, arg_groups, parser
        case "eval":
            args, arg_groups, parser = eval_parse_args(argv)
            return args, arg_groups, parser
        case _:
            raise ValueError(f"args_stage ({args_stage}) must be one of the valid choices.")

def _load_single_run_json_ignore_invalid(*, path: str | Path) -> LoadedRun | None:
    try: return load_single_run_json(path)
    except Exception: return None

def load_run_json_files_with_progress(run_dir: str | Path) -> list[LoadedRun]:
    """Load committed run JSON files with a visible job-runner progress bar."""
    run_dir = Path(run_dir)
    paths = get_run_json_files_paths(run_dir)
    jobs = [
        JobSpec(
            target=_load_single_run_json_ignore_invalid,
            kwargs={"path": path},
            job_id=path.name,
            error_input=path,
        )
        for path in paths
    ]
    results = asyncio.run(run_jobs(
        jobs,
        name="reading run files",
        max_concurrent=16,
        threaded=True,
    ))
    return [
        result
        for result in results
        if isinstance(result, LoadedRun)
    ]

def build_arg_encoding_migration_context(
    run_dir: str | Path,
    args_stage: str,
    args_str: str | None,
) -> ArgEncodingMigrationContext:
    """Build the shared argument encoding context for dry-run and apply operations."""
    run_dir = Path(run_dir)
    args, arg_groups, parser = get_arg_encoding_context(args_str, args_stage)
    important_arg_keys, hidden_arg_keys, exposed_arg_keys = arg_groups
    loaded_runs = load_run_json_files_with_progress(run_dir)
    return ArgEncodingMigrationContext(
        run_dir=run_dir,
        args=args,
        parser=parser,
        important_arg_keys=important_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        loaded_runs=loaded_runs,
    )

def build_arg_encoding_migration_analysis(
    context: ArgEncodingMigrationContext,
    *,
    analysis_mode: bool,
) -> MigrationAnalysis:
    """Build the migration analysis from a prepared migration context."""
    return analyze_migrate_and_encode_run_jsons(
        parser=context.parser,
        current_args=context.args,
        loaded_runs=context.loaded_runs,
        encoded_arg_keys=context.important_arg_keys,
        hidden_arg_keys=context.hidden_arg_keys,
        exposed_arg_keys=context.exposed_arg_keys,
        logger=None,
        analysis_mode=analysis_mode,
    )

def build_arg_encoding_migration_plans(
    context: ArgEncodingMigrationContext,
) -> tuple[str, list[MigrationPlan]]:
    """Build concrete filename migration plans from a prepared migration context."""
    return plan_migrate_and_encode_run_jsons(
        context.parser,
        context.args,
        context.loaded_runs,
        encoded_arg_keys=context.important_arg_keys,
        hidden_arg_keys=context.hidden_arg_keys,
        exposed_arg_keys=context.exposed_arg_keys,
    )

def apply_arg_encoding_migration_context(
    context: ArgEncodingMigrationContext,
    *,
    indent_amount: int = 2,
    display_progress: bool = False,
) -> list[PipelinePathRenamePlan]:
    """Apply the argument encoding migration from a prepared migration context."""
    _current_encoding, plans = build_arg_encoding_migration_plans(context)
    apply_migration_plans(
        plans,
        indent_amount=indent_amount,
        display_progress=display_progress,
    )
    return [
        PipelinePathRenamePlan(plan.source_path, plan.dest_path)
        for plan in plans
    ]

def normalize_run_filenames_by_arg_ordering(
    run_dir: str | Path,
    args_stage: str,
    args_str: str | None = None,
    indent_amount: int = 2,
    display_progress: bool = False,
) -> list[PipelinePathRenamePlan]:
    """Migrate run files so filenames match the sorted argument value ordering."""
    context = build_arg_encoding_migration_context(run_dir, args_stage, args_str)
    rename_plans = apply_arg_encoding_migration_context(
        context,
        indent_amount=indent_amount,
        display_progress=display_progress,
    )
    print(get_title_str("Argument ordering migration updates"))
    if not rename_plans:
        print("no migration updates were needed")
        return []
    for plan in rename_plans:
        print(f"{plan.source_path} -> {plan.dest_path}")
    return rename_plans

def rename_run_files_by_arg_encoding(
    data_dir: str,
    data_subdir: str | None,
    args_stage: str | None,
    args_str: str | None,
    indent_amount: int = 2,
    dry_run: bool = False,
) -> list[PipelinePathRenamePlan]:
    """Rename all run files in a directory using the current argument encoding algorithm."""
    if not args_stage:
        raise ValueError("`--args_stage` must be provided for rename_run_files_by_arg_encoding")
    run_dir = Path(data_dir)
    if data_subdir is not None: run_dir = run_dir / data_subdir
    context = build_arg_encoding_migration_context(run_dir, args_stage, args_str)
    if dry_run:
        analysis = build_arg_encoding_migration_analysis(context, analysis_mode=True)
        loaded_runs_count = len(context.loaded_runs)
        display_arg_encoding_migration_analysis(run_dir, analysis, loaded_runs_count)
        return [
            PipelinePathRenamePlan(plan.source_path, plan.dest_path)
            for plan in analysis.plans
        ]
    rename_plans = apply_arg_encoding_migration_context(
        context,
        indent_amount=indent_amount,
        display_progress=True,
    )
    print(get_title_str("Argument ordering migration updates"))
    if not rename_plans:
        print("no migration updates were needed")
        return []
    for plan in rename_plans:
        print(f"{plan.source_path} -> {plan.dest_path}")
    return rename_plans
