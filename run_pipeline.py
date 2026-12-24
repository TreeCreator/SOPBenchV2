"""Orchestrates batches of all other commands. For example, batches of generation or simulation."""

from env.helpers.display_info import get_dict_str
from env.misc_helpers.util import EMPTY, EmptyType, InvalidOption
from env.helpers.basic_operation import check_options
from env.misc_helpers.basic_read_and_write import read_data_file
from env.job_runner import JobSpec, _redact_error_input, run_jobs
from env.gen_helpers.gen_pipeline_progress import (
    GenerationBulkProgressRenderer,
    build_generation_progress_job,
    generation_progress_job_id,
)
from env.gen_helpers.generation_jobs import (
    build_generation_run_identities,
    build_generation_stage_args_from_row,
)
from env.gen_helpers.generation_progress import AsyncQueueGenerationProgressSink, GenerationProgressUpdate
from env.variables import KEYS, EVAL_KEYS, SIM_KEYS
from env.misc_helpers.data_read_and_write import (
    get_run_json_files_paths,
)
from env.misc_helpers.argparse_helpers import MULTI_VALUE_STRATEGIES
from env.misc_helpers.arg_encoding import (
    build_schema_from_current_args,
    encode_args_from_mapping,
    filter_args_dict_by_schema,
    filter_schema,
    infer_known_run_type_from_path,
    namespace_to_ordered_args_dict,
    unwrap_stored_arg_value,
)
from env.misc_helpers.pipeline_progress_display import (
    ProgressReport,
    build_pipeline_progress_report,
    print_progress_report,
)
from env.misc_helpers.lock_manager import (
    InvocationOwner,
    ProcessSession,
    RunInvocationRef,
    RunProcessSessionRef,
    join_lock_invocation,
    own_lock_invocation,
)
from run_generation import (
    async_dispatch_generation_batch_handlers,
    async_dispatch_generation_handler,
    build_generation_parser,
)
from llm.providers.model_specs import get_model_spec
from env.simulation import simulation_handler
from run_simulation import simulation_parse_args
from env.evaluation import evaluation_handler
from env.evaluation_overarching import evaluation_overarching_handler
from run_evaluation import evaluation_parse_args, evaluation_overarching_parse_args

import argparse
import asyncio
import copy
import inspect
import sys
import traceback
import uuid
from argparse import ArgumentParser, Namespace
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path
from tqdm import tqdm
from typing import Any, TypeVar

MAX_THREADS = {
    "user1": 12,
    "user2": 4,
    "user3": 4
}
CURRENT_USER = "user1"
T = TypeVar("T")


"""Parsing arguments"""

def _parser_dests(parser: ArgumentParser) -> set[str]:
    return {action.dest for action in parser._actions if action.dest != "help"}


def _copy_action_to_parser(parser: ArgumentParser, action: argparse.Action) -> None:
    kwargs: dict[str, Any] = {"default": action.default, "help": action.help, "dest": action.dest}
    option_strings = action.option_strings
    if action.type is not None:
        kwargs["type"] = action.type
    if action.choices is not None:
        kwargs["choices"] = action.choices
    if action.metavar is not None:
        kwargs["metavar"] = action.metavar
    if isinstance(action, argparse.BooleanOptionalAction):
        kwargs["action"] = argparse.BooleanOptionalAction
        option_strings = [option for option in option_strings if not option.startswith("--no-")]
    else:
        action_type = type(action).__name__
        if action_type == "_StoreTrueAction":
            kwargs["action"] = "store_true"
        elif action_type == "_StoreFalseAction":
            kwargs["action"] = "store_false"
        elif action.nargs is not None:
            kwargs["nargs"] = action.nargs
    parser.add_argument(*option_strings, **kwargs)


def inject_generation_args(parser_gen: ArgumentParser) -> ArgumentParser:
    generation_parser = build_generation_parser()
    existing_dests = _parser_dests(parser_gen)
    for action in generation_parser._actions:
        if action.dest == "help":
            continue
        if action.dest in existing_dests:
            continue
        _copy_action_to_parser(parser_gen, action)
        existing_dests.add(action.dest)
    return parser_gen


def build_parser() -> ArgumentParser:
    # arguments
    parser = ArgumentParser()

    subparsers = parser.add_subparsers(dest="stage", required=True, help="Signifies the which stage of the pipeline to run.")

    parser_common = ArgumentParser(add_help=False)
    # pipeline arguments
    parser_common.add_argument("--max_concurrent", type=int, default=4, help="Determines how many concurrent processes to have.")
    parser_common.add_argument("--ignore_concurrent_limits", action="store_true", help="Ignores the concurrent limits.")
    parser_common.add_argument("--run_indicies", type=str, default=EMPTY, help="Comma-separated zero-based run positions to run from the full run list.")
    parser_common.add_argument("--multi_value_strategy", type=str, default="first", choices=MULTI_VALUE_STRATEGIES, help="Strategy for choosing one option when multi-value filters must execute one run.")
    # stage arguments
    parser_common.add_argument("--new_run", action="store_true", help="Starts a new run, overriding the existing data.")
    parser_common.add_argument("--dry_run", action="store_true", help="Inspect pipeline progress and exit without running or writing stage data.")
    parser_common.add_argument("--display_progress", action="store_true", help="Displays the progress in each individual stage handler call.")
    parser_common.add_argument("--disable_direct_file_access", action="store_false", dest="direct_file_access", help="Disables direct filename precomputation for pipeline stages that support direct file access.")

    parser_gen = subparsers.add_parser("gen", allow_abbrev=False)
    parser_gen.add_argument("--generation_set", type=str, default=None, help="Named generation set to run.")
    parser_gen.add_argument("--max_concurrent", type=int, default=1, help="Maximum number of concurrent generation jobs.")
    parser_gen.add_argument("--run_indicies", type=str, default=EMPTY, help="Comma-separated zero-based run positions to run from the full generation plan.")
    inject_generation_args(parser_gen)
    
    parser_sim = subparsers.add_parser("sim", parents=[parser_common])
    parser_sim.add_argument("--experiment", type=str, help="Determines which experiment, set of simulations, to run.")
    
    parser_sim = subparsers.add_parser("eval", parents=[parser_common])
    parser_sim.add_argument("--evaluation_set", type=str, help="Determines which set of simulations to evaluate.")
    parser_sim.add_argument("--use_experiment", action="store_true", help="Uses a experiment set to evaluate.")
    parser_sim.add_argument("--options_chosen", type=int, default=3, help="First bit is running the evaluation. Second bit is running the overarching evaluation.")

    return parser

def process_args(args, parser) -> Namespace:
    # Add validation
    ignore_concurrent_limits = getattr(args, "ignore_concurrent_limits", False)
    max_concurrent = getattr(args, "max_concurrent", 1)
    if not ignore_concurrent_limits and not 0 < max_concurrent <= MAX_THREADS[CURRENT_USER]:
        raise ValueError("max_concurrent cannot be more than the preset maximum number of concurrent threads")
    if getattr(args, "stage", None) == "gen":
        has_direct_key = getattr(args, "openai_api_key", "EMPTY") != "EMPTY"
        has_key_file = getattr(args, "key_file", None) is not None
        has_openai_key_file = getattr(args, "openai_key_file", None) is not None
        generation_model = getattr(args, "generation_model", None) or getattr(args, "gpt_model", "gpt-5-mini")
        if (
            getattr(args, "allow_model_execution", False)
            and
            not getattr(args, "dry_run", False)
            and
            get_model_spec(generation_model).provider == "openai"
            and not has_direct_key
            and not has_key_file
            and not has_openai_key_file
        ):
            parser.error("--key_file is required when --openai_api_key is not provided")
        if args.generation_set is not None and args.generation_set not in generation_args_specs:
            parser.error(f"invalid generation set chosen: {args.generation_set}")

    return args

def parse_args(cli_args=None):
    parser = build_parser()
    args = parser.parse_args(cli_args) # if None, the parse_args function will read from command line
    if getattr(args, "stage", None) == "gen":
        args._explicit_generation_overrides = collect_explicit_generation_overrides(args, cli_args)
    return process_args(args, parser)


"""Helper functions"""

def get_stage_list_args(default_stage_args: Namespace, stage_args_spec: dict) -> list[Namespace]:
    # get the combinations of the stage argument specifications
    stage_arg_keys = list(stage_args_spec)
    stage_arg_values = []
    multi_value_types = (list, tuple, set, frozenset)
    for key in stage_arg_keys:
        raw_values = stage_args_spec[key]
        if isinstance(key, tuple) and (not key or not all(isinstance(arg_key, str) for arg_key in key)):
            raise ValueError("tuple spec keys must be non-empty tuples of argument names")
        is_single_tuple_value = isinstance(key, tuple) and isinstance(raw_values, (list, tuple)) and len(raw_values) == len(key) and not any(isinstance(item, multi_value_types) for item in raw_values)
        values = [raw_values] if is_single_tuple_value else list(raw_values) if isinstance(raw_values, multi_value_types) else [raw_values]
        if isinstance(key, tuple):
            for value in values:
                if not isinstance(value, (list, tuple)):
                    raise ValueError("tuple spec values must be tuples or lists")
                if len(value) != len(key):
                    raise ValueError("tuple spec values must match the spec key length")
        stage_arg_values.append(values)
    stage_arg_combinations = list(product(*stage_arg_values))
    # set the stage argument specifications
    stage_list_args: list[Namespace] = []
    for stage_arg_combination in stage_arg_combinations:
        stage_args = copy.deepcopy(default_stage_args)
        for key, value in zip(stage_arg_keys, stage_arg_combination):
            if isinstance(key, tuple):
                for arg_key, arg_value in zip(key, value):
                    if not hasattr(stage_args, arg_key): continue
                    setattr(stage_args, arg_key, arg_value)
                continue
            if not hasattr(stage_args, key): continue
            setattr(stage_args, key, value)
        stage_list_args.append(stage_args)
    return stage_list_args

def get_selected_run_indicies(list_args: Sequence[Any], run_indicies: str | EmptyType) -> list[int] | None:
    """Return in-range run indicies from a comma-separated zero-based index string."""
    if isinstance(run_indicies, EmptyType): return None
    selected_indicies: list[int] = []
    for raw_index in run_indicies.split(","):
        raw_index = raw_index.strip()
        if not raw_index:
            raise argparse.ArgumentTypeError("--run_indicies must be a comma-separated list of integers")
        try: run_index = int(raw_index)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("--run_indicies must be a comma-separated list of integers") from exc
        if run_index < 0:
            raise argparse.ArgumentTypeError("--run_indicies must contain non-negative integers")
        if run_index not in selected_indicies:
            selected_indicies.append(run_index)
    selected_indicies = [index for index in selected_indicies if index < len(list_args)]
    if not selected_indicies:
        raise argparse.ArgumentTypeError(
            f"--run_indicies selected no runs from {len(list_args)} available run(s)"
        )
    return selected_indicies

def filter_list_args_by_run_indicies(list_args: Sequence[T], run_indicies: str | EmptyType) -> list[T]:
    """Return only the list args selected by a comma-separated zero-based index string."""
    selected_indicies = get_selected_run_indicies(list_args, run_indicies)
    if selected_indicies is None: return list(list_args)
    return [list_args[index] for index in selected_indicies]

"""Mass filename derivation"""

@dataclass
class RunArgContext:
    path: Path
    args: dict[str, Any]
    run_type: str | None = None

@dataclass
class DirectRenamePlan:
    source_path: Path
    dest_path: Path

def stem_from_run_path(run_path: str | Path) -> str:
    """Return the filename stem from an exact run path."""
    return Path(run_path).stem

def direct_filename(filename: str, run_type: str | None = None) -> str:
    """Return the stored filename stem for a direct filename and optional run type."""
    return f"{filename}_{run_type}" if run_type else filename

def namespace_attrs(args: Namespace, keys: Sequence[str]) -> dict[str, Any]:
    """Return selected namespace attributes as a dict."""
    return {key: getattr(args, key) for key in keys}

def load_run_arg_contexts(
    run_stage_dir: str | Path,
    *,
    display_progress: bool = False,
    desc: str | None = None,
    ignore_invalid: bool = True,
) -> list[RunArgContext]:
    """Load only path, args, and run type from committed JSON files in a stage directory."""
    # load the committed run files once for the whole stage
    run_paths = get_run_json_files_paths(run_stage_dir, recursive=True)
    iterator = tqdm(
        run_paths,
        desc=desc or f"reading filename context {Path(run_stage_dir)}",
        unit="file",
        file=sys.stdout,
        disable=not display_progress,
    )
    contexts: list[RunArgContext] = []
    for run_path in iterator:
        try:
            # read each run document and retain only the filename context
            document = read_data_file(run_path)
            if not isinstance(document, dict): raise ValueError("run file must contain a JSON object")
            args = document.get(KEYS.ARGS)
            if not isinstance(args, dict): raise ValueError("run file missing args")
            args_dict = {key: unwrap_stored_arg_value(args[key]) for key in args}
            info = document.get(KEYS.INFO)
            run_type = None
            if isinstance(info, dict) and isinstance(info.get(KEYS.RUN_TYPE), str):
                run_type = info[KEYS.RUN_TYPE]
            if run_type is None:
                run_type = infer_known_run_type_from_path(run_path)
            contexts.append(RunArgContext(path=run_path, args=args_dict, run_type=run_type))
        except Exception:
            if not ignore_invalid: raise
    return contexts

def run_arg_context_matches(
    context: RunArgContext,
    target_args: Mapping[str, Any],
    *,
    run_type: str | None = None,
) -> bool:
    """Return whether a lightweight run context matches target args and optional run type."""
    if run_type and context.run_type != run_type: return False
    return all(key in context.args and context.args[key] == value for key, value in target_args.items())

def get_matching_context(
    contexts: Sequence[RunArgContext],
    target_args: Mapping[str, Any],
    *,
    run_type: str | None = None,
) -> RunArgContext | None:
    """Return a matching context from an already-loaded arg context."""
    matching_contexts = [
        context
        for context in contexts
        if run_arg_context_matches(context, target_args, run_type=run_type)
    ]
    if len(matching_contexts) > 1:
        paths_str = "\n".join(str(context.path) for context in matching_contexts)
        raise FileExistsError(f"Multiple run contexts match direct filename criteria:\n{paths_str}")
    if not matching_contexts:
        return None
    return matching_contexts[0]

def context_direct_filename(
    context: RunArgContext,
    *,
    run_type: str | None = None,
    strip_run_type_suffix: bool = False,
) -> str:
    """Return the direct filename stem represented by a run context."""
    filename = stem_from_run_path(context.path)
    if strip_run_type_suffix:
        suffix = f"_{run_type}" if run_type else ""
        if suffix and filename.endswith(suffix):
            filename = filename[:-len(suffix)]
    return filename

def observed_values_from_contexts(contexts: Sequence[RunArgContext]) -> dict[str, list[Any]]:
    """Collect observed arg values from lightweight contexts in context order."""
    observed: dict[str, list[Any]] = {}
    for context in contexts:
        for key, value in context.args.items():
            observed.setdefault(key, [])
            if value not in observed[key]:
                observed[key].append(value)
    return observed

def get_planned_direct_filename(
    parser: ArgumentParser,
    current_args: Namespace,
    contexts: Sequence[RunArgContext],
    arg_groups: tuple[list[str], ...],
) -> str:
    """Derive the filename stem for a run that is assumed to be written later."""
    encoded_arg_keys, hidden_arg_keys, exposed_arg_keys = arg_groups
    # mirror the stage filename schema without searching or migrating files
    schema = build_schema_from_current_args(parser, current_args)
    persisted_schema = filter_schema(schema, hidden_arg_keys)
    current_args_dict = namespace_to_ordered_args_dict(current_args, persisted_schema)
    encoding_schema = filter_schema(persisted_schema, encoded_arg_keys, False)
    observed_values_by_key = observed_values_from_contexts(contexts)
    return encode_args_from_mapping(
        args_dict=filter_args_dict_by_schema(current_args_dict, encoding_schema),
        schema=encoding_schema,
        observed_values_by_key=observed_values_by_key,
        exposed_arg_keys=exposed_arg_keys,
    )

def append_planned_run_context(
    contexts: list[RunArgContext],
    stage_dir: str | Path,
    filename: str,
    current_args: Namespace,
    *,
    run_type: str | None = None,
) -> None:
    """Add a planned run into the arg context for later filename derivations."""
    args_dict = copy.deepcopy(vars(current_args))
    contexts.append(
        RunArgContext(
            path=Path(stage_dir) / f"{direct_filename(filename, run_type)}.json",
            args=args_dict,
            run_type=run_type,
        )
    )

def validate_direct_rename_plans(plans: Sequence[DirectRenamePlan]) -> None:
    """Raise before renaming if destinations are ambiguous or would overwrite files."""
    dest_to_sources: dict[Path, list[Path]] = {}
    source_paths = {plan.source_path.resolve() for plan in plans}
    for plan in plans:
        dest_to_sources.setdefault(plan.dest_path.resolve(), []).append(plan.source_path)
    duplicate_dests = {dest: sources for dest, sources in dest_to_sources.items() if len(sources) > 1}
    if duplicate_dests:
        details = "\n".join(
            f"{dest} <- {', '.join(str(source) for source in sources)}"
            for dest, sources in duplicate_dests.items()
        )
        raise FileExistsError(f"Multiple direct filename renames target the same destination:\n{details}")
    for plan in plans:
        dest_resolved = plan.dest_path.resolve()
        if dest_resolved not in source_paths and plan.dest_path.exists():
            raise FileExistsError(
                "Direct filename rename destination already exists. "
                f"source={plan.source_path} dest={plan.dest_path}"
            )

def apply_direct_rename_plans(plans: Sequence[DirectRenamePlan]) -> None:
    """Apply path-only direct filename renames after all filenames are known."""
    if not plans: return
    validate_direct_rename_plans(plans)
    temp_records: list[tuple[Path, Path]] = []
    for plan in plans:
        temp_path = plan.source_path.with_name(f".__direct_rename__.{uuid.uuid4().hex}.{plan.source_path.name}.tmp")
        plan.source_path.replace(temp_path)
        temp_records.append((temp_path, plan.dest_path))
    for temp_path, dest_path in temp_records:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.replace(dest_path)

def derive_direct_filenames(
    items: Sequence[Namespace],
    stage_dir: str | Path,
    target_args_fn: Callable[[Namespace], Mapping[str, Any]],
    *,
    parser: ArgumentParser | None = None,
    arg_groups: tuple[list[str], ...] | None = None,
    run_type: str | None = None,
    strip_run_type_suffix: bool = False,
    allow_planned: bool = False,
    rename_existing: bool = False,
    display_progress: bool = False,
) -> list[str]:
    """
    Derive direct filename stems from one whole-stage arg context.

    Existing files seed the context. When `allow_planned` is true, missing
    filenames are assumed to be written successfully in item order.
    """
    if allow_planned and (parser is None or arg_groups is None):
        raise ValueError("allow_planned=True requires parser and arg_groups.")
    contexts = load_run_arg_contexts(
        stage_dir,
        display_progress=display_progress,
        desc=f"reading direct files {Path(stage_dir)}",
    )
    filenames: list[str] = []
    rename_plans: list[DirectRenamePlan] = []
    for item in items:
        # reuse an existing matching file, but normalize its name to the current schema
        target_args = target_args_fn(item)
        matching_context = get_matching_context(
            contexts,
            target_args,
            run_type=run_type,
        )
        desired_filename = None
        if rename_existing or matching_context is None:
            if parser is not None and arg_groups is not None:
                desired_filename = get_planned_direct_filename(
                    parser,
                    item,
                    contexts,
                    arg_groups,
                )
        if matching_context is None:
            if not allow_planned:
                raise FileNotFoundError(
                    "Could not derive direct filename from stage context. "
                    f"stage_dir={Path(stage_dir)} target_args={dict(target_args)} run_type={run_type}"
                )
            assert parser is not None and arg_groups is not None
            filename = desired_filename or get_planned_direct_filename(
                parser,
                item,
                contexts,
                arg_groups,
            )
            append_planned_run_context(contexts, stage_dir, filename, item, run_type=run_type)
        else:
            filename = context_direct_filename(
                matching_context,
                run_type=run_type,
                strip_run_type_suffix=strip_run_type_suffix,
            )
            if rename_existing and desired_filename is not None and filename != desired_filename:
                dest_path = matching_context.path.with_name(f"{direct_filename(desired_filename, run_type)}.json")
                rename_plans.append(DirectRenamePlan(matching_context.path, dest_path))
                matching_context.path = dest_path
                filename = desired_filename
        filenames.append(filename)
    apply_direct_rename_plans(rename_plans)
    return filenames

@dataclass
class DirectFileAccessSpec:
    target_attr: str
    stage_dir_fn: Callable[[Namespace], str | Path]
    target_args_fn: Callable[[Namespace], Mapping[str, Any]]
    run_type: str | None = None
    strip_run_type_suffix: bool = False
    allow_planned: bool = False
    rename_existing: bool = False
    enable_verify: bool = False

def apply_direct_file_access(
    items: list[Namespace],
    specs: Sequence[DirectFileAccessSpec],
    parser: ArgumentParser,
    arg_groups: tuple[list[str], ...],
    *,
    display_progress: bool = False,
) -> list[Namespace]:
    """Populate direct filename fields for a pipeline stage before dispatch."""
    for spec in specs:
        # group jobs by whole stage directory so each context is loaded once
        groups: dict[Path, list[Namespace]] = {}
        for item in items:
            stage_dir = Path(spec.stage_dir_fn(item))
            groups.setdefault(stage_dir, []).append(item)
        for stage_dir, group_items in groups.items():
            filenames = derive_direct_filenames(
                group_items,
                stage_dir,
                spec.target_args_fn,
                parser=parser,
                arg_groups=arg_groups,
                run_type=spec.run_type,
                strip_run_type_suffix=spec.strip_run_type_suffix,
                allow_planned=spec.allow_planned,
                rename_existing=spec.rename_existing,
                display_progress=display_progress,
            )
            for item, filename in zip(group_items, filenames):
                setattr(item, spec.target_attr, filename)
                if spec.enable_verify:
                    item.verify_direct_file = True
    return items

GenerationRunSpec = dict[str, Any]
GenerationSetSpec = dict[str, Any]

generation_args_specs: dict[str, GenerationSetSpec] = {
    "val": {
        "rows": [
            {
                "domain": "bank",
                "data_stage": "dev",
                "num_tasks_in_single_sequence": 3,
                "num_sequences": 3,
                "gpt_model": "gpt-5-nano",
                "generation_type": "legacy",
            },
            {
                "domain": "bank",
                "data_stage": "dev",
                "num_tasks_in_single_sequence": 3,
                "num_sequences": 3,
                "gpt_model": "gpt-5-nano",
                "generation_type": "interactive",
            },
            {
                "domain": "bank",
                "data_stage": "dev",
                "num_tasks_in_single_sequence": 3,
                "num_sequences": 3,
                "gpt_model": "gpt-5-nano",
                "generation_type": "future_aware",
                "planner_model": "gpt-5-nano",
                "critic_model": "gpt-5-nano",
            },
        ],
    },
    "full": {
        "rows": [
            *[
                {
                    "domain": domain,
                    "data_stage": "gen",
                    "num_tasks_in_single_sequence": 1,
                    "num_sequences": 10,
                    "generation_model": "gpt-5-mini",
                    "generation_type": "legacy",
                    "min_taskseq_gensuccprop": 0.5,
                    "max_completion_tokens": (
                        50000 if domain == "bank" else 15000
                    ),
                }
                for domain in (
                    "bank",
                    "dmv",
                    "healthcare",
                    "library",
                    "onlinemarket",
                    "hotel",
                    "university",
                )
            ],
            {
                "domain": "abcd",
                "data_stage": "gen",
                "num_tasks_in_single_sequence": 1,
                "num_sequences": 10,
                "generation_model": "gpt-5.4-mini",
                "generation_type": "future_aware",
                "generation_limit_taskseq": 5,
                "planner_model": "gpt-5.4-mini",
                "critic_model": "gpt-5.4-mini",
            },
            *[
                {
                    "domain": domain,
                    "data_stage": "gen",
                    "num_tasks_in_single_sequence": 3,
                    "num_sequences": 10,
                    "generation_model": "gpt-5-mini",
                    "generation_type": "legacy",
                    "min_taskseq_gensuccprop": 0.5,
                    "max_completion_tokens": (
                        50000
                        if domain in {"bank", "dmv", "healthcare"}
                        else 15000
                    ),
                }
                for domain in (
                    "bank",
                    "dmv",
                    "healthcare",
                    "library",
                    "onlinemarket",
                    "hotel",
                    "university",
                )
            ],
            {
                "domain": "abcd",
                "data_stage": "gen",
                "num_tasks_in_single_sequence": 3,
                "num_sequences": 10,
                "generation_model": "gpt-5.4-mini",
                "generation_type": "future_aware",
                "generation_limit_taskseq": 5,
                "planner_model": "gpt-5.4-mini",
                "critic_model": "gpt-5.4-mini",
            },
            *[
                {
                    "domain": domain,
                    "data_stage": "gen",
                    "num_tasks_in_single_sequence": 5,
                    "num_sequences": 10,
                    "generation_model": "gpt-5.4",
                    "generation_type": "future_aware",
                    "generation_limit_taskseq": 6,
                    "planner_model": "gpt-5.4-mini",
                    "critic_model": "gpt-5.4-mini",
                }
                for domain in (
                    "bank",
                    "dmv",
                    "healthcare",
                    "library",
                    "onlinemarket",
                    "hotel",
                    "university",
                    "abcd",
                )
            ],
            *[
                {
                    "domain": domain,
                    "data_stage": "gen",
                    "num_tasks_in_single_sequence": 10,
                    "num_sequences": 10,
                    "generation_model": "gpt-5.4",
                    "generation_type": "future_aware",
                    "generation_limit_taskseq": 8,
                    "planner_model": "gpt-5.4-mini",
                    "critic_model": "gpt-5.4-mini",
                }
                for domain in (
                    "bank",
                    "dmv",
                    "healthcare",
                    "library",
                    "onlinemarket",
                    "hotel",
                    "university",
                    "abcd",
                )
            ],
        ],
    },
}

def _ensure_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else [value]

def expand_generation_run_specs(spec: Mapping[str, Any]) -> list[GenerationRunSpec]:
    rows = spec.get("rows")
    if rows is None:
        raise ValueError("generation set spec requires rows")
    if not isinstance(rows, list):
        raise ValueError("generation set rows must be a list")
    sweep = spec.get("sweep", {})
    if not isinstance(sweep, Mapping):
        raise ValueError("generation set sweep must be a mapping")
    sweep_keys = list(sweep.keys())
    sweep_combinations = list(product(*(_ensure_list(sweep[key]) for key in sweep_keys))) if sweep_keys else [()]
    expanded: list[GenerationRunSpec] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("generation set rows must be mappings")
        for values in sweep_combinations:
            merged = dict(row)
            for key, value in zip(sweep_keys, values):
                if key in merged and merged[key] != value:
                    raise ValueError(f"generation row overrides swept key {key!r}")
                merged[key] = value
            expanded.append(merged)
    return expanded

def _generation_option_dest_map() -> dict[str, str]:
    option_dest: dict[str, str] = {}
    for action in build_generation_parser()._actions:
        if action.dest == "help":
            continue
        for option in action.option_strings:
            option_dest[option] = action.dest
    return option_dest

def collect_explicit_generation_overrides(args: Namespace, cli_args: Sequence[str] | None) -> dict[str, Any]:
    tokens = list(sys.argv[1:] if cli_args is None else cli_args)
    if not tokens or tokens[0] != "gen":
        return {}
    option_dest = _generation_option_dest_map()
    explicit_dests: set[str] = set()
    for token in tokens[1:]:
        if not token.startswith("-"):
            continue
        option = token.split("=", 1)[0]
        dest = option_dest.get(option)
        if dest is not None:
            explicit_dests.add(dest)
    return {dest: getattr(args, dest) for dest in explicit_dests}


"""Generation orchestration"""

def _pipeline_generation_base_overrides(args: Namespace) -> dict[str, Any]:
    overrides = dict(getattr(args, "_explicit_generation_overrides", {}))
    overrides["print_pipeline_disable"] = False
    return overrides

def _single_generation_row_from_args(args: Namespace) -> dict[str, Any]:
    return dict(getattr(args, "_explicit_generation_overrides", {}))

def generation_orchestration(
    args: Namespace,
) -> list[tuple[Namespace, ArgumentParser, tuple[list[str], list[str], list[str]], list[str]]]:
    if args.generation_set is None:
        rows = [_single_generation_row_from_args(args)]
        overrides = {"print_pipeline_disable": False}
    else:
        rows = expand_generation_run_specs(generation_args_specs[args.generation_set])
        overrides = _pipeline_generation_base_overrides(args)
    overrides["allow_model_execution"] = bool(
        getattr(args, "allow_model_execution", False)
    )
    overrides["dry_run"] = args.dry_run
    overrides["display_dry_run_report"] = False
    list_generation_args = []
    for row in rows:
        merged = dict(row)
        merged.update(overrides)
        list_generation_args.append(build_generation_stage_args_from_row(merged))
    build_generation_run_identities(list_generation_args)
    selected_run_indicies = get_selected_run_indicies(
        list_generation_args,
        getattr(args, "run_indicies", EMPTY),
    )
    if selected_run_indicies is None:
        selected_run_indicies = list(range(len(list_generation_args)))
    else:
        list_generation_args = [
            list_generation_args[index]
            for index in selected_run_indicies
        ]
    for run_id, (generation_args, *_rest) in zip(selected_run_indicies, list_generation_args):
        generation_args._pipeline_run_id = run_id
    return list_generation_args

"""Simulation orchestration"""

def validate_pipeline_stage_args(stage_args: Namespace, *, stage: str) -> None:
    agent_models = {
        getattr(stage_args, "user_model", None),
        getattr(stage_args, "assistant_model", None),
    }
    if "human" in agent_models: raise InvalidOption(f"human models cannot be run through run_pipeline {stage}")

def get_simulation_list_args(pipeline_args: Namespace, default_stage_args: Namespace, stage_args_spec: dict) -> list[Namespace]:
    """Returns a list of arguments based on the default arguments and the argument specification."""
    default_stage_args = copy.deepcopy(default_stage_args)
    for key, value in vars(pipeline_args).items():
        if hasattr(default_stage_args, key):
            setattr(default_stage_args, key, value)
    list_stage_args = get_stage_list_args(default_stage_args, stage_args_spec)
    for stage_args in list_stage_args: validate_pipeline_stage_args(stage_args, stage="sim")
    return list_stage_args

def apply_simulation_direct_file_access(
    list_sim_args: list[Namespace],
    parser: ArgumentParser,
    arg_groups: tuple[list[str], ...],
    *,
    display_progress: bool = False,
    rename_existing: bool = True,
) -> list[Namespace]:
    """Populate direct filename fields for all simulation jobs before dispatch."""
    important_arg_keys, _, _ = arg_groups
    generation_input_keys = ("domain", "num_tasks_in_single_sequence", "num_sequences")
    specs = [
        DirectFileAccessSpec(
            target_attr="direct_input_filename",
            stage_dir_fn=lambda item: Path(item.data_dir) / item.input_data_stage,
            target_args_fn=lambda item: namespace_attrs(item, generation_input_keys),
            run_type=SIM_KEYS.RUN_TYPE_TASKS,
            enable_verify=True,
        ),
        DirectFileAccessSpec(
            target_attr="direct_output_filename",
            stage_dir_fn=lambda item: Path(item.data_dir) / item.output_data_stage,
            target_args_fn=lambda item: namespace_attrs(item, important_arg_keys),
            allow_planned=True,
            rename_existing=rename_existing,
            enable_verify=True,
        ),
    ]
    return apply_direct_file_access(
        list_sim_args,
        specs,
        parser,
        arg_groups,
        display_progress=display_progress,
    )

def simulation_orchestration(
    args: Namespace,
) -> tuple[
    list[
        tuple[
            Namespace,
            tuple[list[str], ...],
            dict[str, str | dict[str, str]],
            dict[str, dict[str, str]]
        ]
    ],
    list[int] | None
]:
    """Returns a list of set of simulation arguments that represent the orchestration of a set of simulations."""
    parse_cli_args = ["--dry_run", "--disable_display_dry_run_report"] if args.dry_run else []
    default_sim_args, arg_groups, parser, api_keys, logins = simulation_parse_args(parse_cli_args)
    if args.experiment not in simulation_args_specs: raise InvalidOption(f"invalid experiment chosen: {args.experiment}")
    sim_args_spec: dict = simulation_args_specs[args.experiment]
    list_sim_args: list[Namespace] = get_simulation_list_args(args, default_sim_args, sim_args_spec)
    selected_run_indicies = get_selected_run_indicies(list_sim_args, getattr(args, "run_indicies", EMPTY))
    if selected_run_indicies is not None:
        list_sim_args = [list_sim_args[index] for index in selected_run_indicies]
    if args.direct_file_access:
        list_sim_args = apply_simulation_direct_file_access(
            list_sim_args,
            parser,
            arg_groups,
            display_progress=True,
            rename_existing=not args.dry_run,
        )
    return [(sim_args, arg_groups, api_keys, logins) for sim_args in list_sim_args], selected_run_indicies

def simulation_process_handler(
    args: Namespace,
    arg_groups: tuple[list[str], ...],
    api_keys: dict[str, str | dict[str, str]],
    logins: dict[str, dict[str, str]],
    *,
    run_id: int | None = None,
    lock_session: ProcessSession | None = None,
):
    parse_cli_args = ["--dry_run", "--disable_display_dry_run_report"] if args.dry_run else []
    _, _, parser, _, _ = simulation_parse_args(parse_cli_args)
    return simulation_handler(
        args,
        arg_groups,
        parser,
        api_keys,
        logins,
        run_id=run_id,
        lock_session=lock_session,
    )


"""Evaluation orchestration"""

def get_evaluation_list_args(pipeline_args: Namespace, default_stage_args: Namespace, stage_args_spec: dict) -> list[Namespace]:
    """Returns a list of arguments based on the default arguments and the argument specification."""
    default_stage_args = copy.deepcopy(default_stage_args)
    for key, value in vars(pipeline_args).items():
        if hasattr(default_stage_args, key):
            setattr(default_stage_args, key, value)
    list_stage_args = get_stage_list_args(default_stage_args, stage_args_spec)
    for stage_args in list_stage_args: validate_pipeline_stage_args(stage_args, stage="eval")
    return list_stage_args

def apply_evaluation_direct_file_access(
    list_eval_args: list[Namespace],
    parser: ArgumentParser,
    arg_groups: tuple[list[str], ...],
    *,
    display_progress: bool = False,
    rename_existing: bool = True,
) -> list[Namespace]:
    """Populate direct filename fields for all evaluation jobs before dispatch."""
    important_arg_keys, _, _ = arg_groups
    specs = [
        DirectFileAccessSpec(
            target_attr="direct_input_filename",
            stage_dir_fn=lambda item: Path(item.data_dir) / item.input_data_stage,
            target_args_fn=lambda item: namespace_attrs(item, important_arg_keys),
            enable_verify=True,
        ),
        DirectFileAccessSpec(
            target_attr="direct_output_filename",
            stage_dir_fn=lambda item: Path(item.data_dir) / item.output_data_stage,
            target_args_fn=lambda item: namespace_attrs(item, important_arg_keys),
            run_type=EVAL_KEYS.RUN_TYPE_DEV,
            strip_run_type_suffix=True,
            allow_planned=True,
            rename_existing=rename_existing,
            enable_verify=True,
        ),
        DirectFileAccessSpec(
            target_attr="direct_output_filename",
            stage_dir_fn=lambda item: Path(item.data_dir) / item.output_data_stage,
            target_args_fn=lambda item: namespace_attrs(item, important_arg_keys),
            run_type=EVAL_KEYS.RUN_TYPE_EVAL,
            strip_run_type_suffix=True,
            allow_planned=True,
            rename_existing=rename_existing,
            enable_verify=True,
        ),
    ]
    return apply_direct_file_access(
        list_eval_args,
        specs,
        parser,
        arg_groups,
        display_progress=display_progress,
    )

def evaluation_orchestration(args: Namespace) -> tuple[list[tuple[Namespace, tuple[list[str], ...]]], list[int] | None]:
    """Returns a list of set of evaluation arguments that represent the orchestration of a set of evaluations."""
    parse_cli_args = ["--dry_run", "--disable_display_dry_run_report"] if args.dry_run else []
    default_eval_args, arg_groups, parser = evaluation_parse_args(parse_cli_args)
    if args.use_experiment:
        if args.evaluation_set not in simulation_args_specs: raise InvalidOption(f"invalid experiment chosen: {args.experiment}")
        eval_args_spec: dict = simulation_args_specs[args.evaluation_set]
    else:
        if args.evaluation_set not in evaluation_args_specs: raise InvalidOption(f"invalid evaluation set chosen: {args.experiment}")
        eval_args_spec: dict = evaluation_args_specs[args.evaluation_set]
    list_eval_args: list[Namespace] = get_evaluation_list_args(args, default_eval_args, eval_args_spec)
    selected_run_indicies = get_selected_run_indicies(list_eval_args, getattr(args, "run_indicies", EMPTY))
    if selected_run_indicies is not None:
        list_eval_args = [list_eval_args[index] for index in selected_run_indicies]
    if args.direct_file_access:
        list_eval_args = apply_evaluation_direct_file_access(
            list_eval_args,
            parser,
            arg_groups,
            display_progress=True,
            rename_existing=not args.dry_run,
        )
    return [(eval_args, arg_groups) for eval_args in list_eval_args], selected_run_indicies

def evaluation_process_handler(
    args: Namespace,
    arg_groups: tuple[list[str], ...],
    *,
    run_id: int | None = None,
    lock_session: ProcessSession | None = None,
):
    parse_cli_args = ["--dry_run", "--disable_display_dry_run_report"] if args.dry_run else []
    _, _, parser = evaluation_parse_args(parse_cli_args)
    return evaluation_handler(
        args,
        arg_groups,
        parser,
        run_id=run_id,
        lock_session=lock_session,
    )

def get_evaluation_overarching_args(pipeline_args: Namespace, default_stage_args: Namespace) -> Namespace:
    """Returns a set of arguments for the overarching evaluation."""
    stage_args = copy.deepcopy(default_stage_args)
    stage_args.new_run = pipeline_args.new_run
    stage_args.display_progress = pipeline_args.display_progress
    stage_args.evaluation_set = pipeline_args.evaluation_set
    stage_args.use_experiment = pipeline_args.use_experiment
    return stage_args

def apply_evaluation_overarching_direct_file_access(
    eval_all_args: Namespace,
    parser: ArgumentParser,
    arg_groups: tuple[list[str], ...],
    *,
    display_progress: bool = False,
) -> Namespace:
    """Populate direct filename fields for the overarching evaluation job."""
    important_arg_keys, _, _ = arg_groups
    specs = [
        DirectFileAccessSpec(
            target_attr="direct_output_filename",
            stage_dir_fn=lambda item: Path(item.data_dir) / item.output_data_stage,
            target_args_fn=lambda item: namespace_attrs(item, important_arg_keys),
            run_type=EVAL_KEYS.RUN_TYPE_DEV,
            strip_run_type_suffix=True,
            allow_planned=True,
            rename_existing=True,
            enable_verify=True,
        ),
        DirectFileAccessSpec(
            target_attr="direct_output_filename",
            stage_dir_fn=lambda item: Path(item.data_dir) / item.output_data_stage,
            target_args_fn=lambda item: namespace_attrs(item, important_arg_keys),
            run_type=EVAL_KEYS.RUN_TYPE_EVAL,
            strip_run_type_suffix=True,
            allow_planned=True,
            rename_existing=True,
            enable_verify=True,
        ),
    ]
    return apply_direct_file_access(
        [eval_all_args],
        specs,
        parser,
        arg_groups,
        display_progress=display_progress,
    )[0]

def evaluation_overarching_orchestration(args: Namespace) -> tuple[Namespace, tuple[list[str], ...], ArgumentParser]:
    """Returns a a tuple of arguments needed for the overarching evaluation handler."""
    default_eval_all_args, arg_groups, parser = evaluation_overarching_parse_args([])
    eval_all_args = get_evaluation_overarching_args(args, default_eval_all_args)
    if args.direct_file_access:
        eval_all_args = apply_evaluation_overarching_direct_file_access(
            eval_all_args,
            parser,
            arg_groups,
            display_progress=True,
        )
    return eval_all_args, arg_groups, parser


"""Generation asynconous orchestration"""

async def _consume_generation_progress_events(
    progress_events: asyncio.Queue[Any],
    renderer: GenerationBulkProgressRenderer,
    renderer_lock: asyncio.Lock,
) -> None:
    while True:
        event = await progress_events.get()
        try:
            if event is None:
                return
            async with renderer_lock:
                if isinstance(event, tuple):
                    kind, job_id = event
                    if kind == "success":
                        renderer.mark_success(job_id)
                    elif kind == "failure":
                        renderer.mark_failure(job_id)
                    continue
                if isinstance(event, GenerationProgressUpdate):
                    if event.phase == "start":
                        renderer.start(event.job_id)
                    elif event.phase in {"update", "close"}:
                        renderer.update(event.job_id, event.completed, event.total)
        finally:
            progress_events.task_done()

async def generation_stage_handler(
    args: Namespace,
    parser: ArgumentParser,
    arg_groups: tuple[list[str], list[str], list[str]],
    sensitive_information: list[str],
    progress_sink: AsyncQueueGenerationProgressSink | None = None,
    *,
    run_id: int | None = None,
) -> Any:
    if progress_sink is not None:
        args.progress_sink = progress_sink
    return await async_dispatch_generation_handler(args, parser, arg_groups, sensitive_information)

async def run_generation_stage(
    list_generation_args: list[
        tuple[Namespace, ArgumentParser, tuple[list[str], list[str], list[str]], list[str]]
    ],
    args: Namespace,
) -> "StageRunResults":
    if getattr(args, "dry_run", False):
        return await run_stage(
            list_generation_args,
            generation_stage_handler,
            stage="gen",
            max_concurrent=args.max_concurrent,
            summarize_progress_reports=True,
            run_indicies=[
                getattr(generation_args, "_pipeline_run_id", index)
                for index, (generation_args, *_rest) in enumerate(list_generation_args)
            ],
        )
    if bool(getattr(args, "allow_model_execution", False)):
        batch_results = await async_dispatch_generation_batch_handlers(
            list_generation_args,
            max_concurrent=args.max_concurrent,
        )
        if isinstance(batch_results, StageRunResults):
            stage_results = batch_results
        else:
            stage_results = StageRunResults(
                list(batch_results),
                int(getattr(batch_results, "exit_code", 0)),
            )
        report_items = get_pipeline_progress_reports(
            list_generation_args, stage_results
        )
        if report_items:
            report = build_pipeline_progress_report(
                "gen",
                report_items,
                len(list_generation_args),
                run_ids=[
                    getattr(stage_args, "_pipeline_run_id", index)
                    for index, (stage_args, _report) in enumerate(report_items)
                ],
            )
            if report is not None: print_progress_report(report)
        return stage_results
    progress_events: asyncio.Queue[Any] = asyncio.Queue()
    renderer = GenerationBulkProgressRenderer(
        [
            build_generation_progress_job(generation_args)
            for generation_args, *_ in list_generation_args
        ]
    )
    renderer_lock = asyncio.Lock()
    progress_consumer_task = asyncio.create_task(
        _consume_generation_progress_events(progress_events, renderer, renderer_lock)
    )
    staged_args = [
        (
            generation_args,
            parser,
            arg_groups,
            sensitive_information,
            AsyncQueueGenerationProgressSink(progress_events),
        )
        for generation_args, parser, arg_groups, sensitive_information in list_generation_args
    ]
    async def mark_success(run_id: int | str, item: Any) -> None:
        generation_args = item[0]
        progress_events.put_nowait(("success", generation_progress_job_id(generation_args)))
    async def mark_failure(run_id: int | str, item: Any, _exc: Exception) -> None:
        generation_args = item[0]
        progress_events.put_nowait(("failure", generation_progress_job_id(generation_args)))
    exit_code: int | None = None
    run_stage_error: BaseException | None = None
    try:
        stage_results = await run_stage(
            staged_args,
            generation_stage_handler,
            stage="gen",
            max_concurrent=args.max_concurrent,
            summarize_progress_reports=True,
            run_indicies=[
                getattr(generation_args, "_pipeline_run_id", index)
                for index, (generation_args, *_rest) in enumerate(
                    list_generation_args
                )
            ],
            on_job_success=mark_success,
            on_job_failure=mark_failure,
        )
        exit_code = stage_results.exit_code
    except BaseException as exc:
        run_stage_error = exc
        raise
    finally:
        close_error: Exception | None = None
        progress_events.put_nowait(None)
        try: await progress_consumer_task
        finally:
            try: renderer.close()
            except Exception as exc: close_error = exc
        if close_error is not None and run_stage_error is None and exit_code == 0:
            raise close_error
    if exit_code is None:
        raise RuntimeError("generation stage did not produce an exit code")
    return stage_results


"""Asyncronous orchestration"""

def get_pipeline_progress_reports(
    list_args: Sequence[Any],
    results: Sequence[Any | None],
) -> list[tuple[Namespace, ProgressReport]]:
    reports: list[tuple[Namespace, ProgressReport]] = []
    for run_item, result in zip(list_args, results):
        if not isinstance(result, ProgressReport): continue
        stage_args = run_item[0] if isinstance(run_item, tuple) and run_item else run_item
        if not isinstance(stage_args, Namespace): continue
        reports.append((stage_args, result))
    return reports

def get_stage_args_from_run_item(run_item: Any) -> Namespace | None:
    stage_args = run_item[0] if isinstance(run_item, tuple) and run_item else run_item
    if not isinstance(stage_args, Namespace): return None
    return stage_args

def build_pipeline_error_report(stage: str, stage_args: Namespace, error: dict[str, Any]) -> ProgressReport:
    reason = error.get("error") or "Stage job failed."
    return ProgressReport(
        f"{stage} error progress report",
        f"{stage} error",
        vars(stage_args),
        [],
        [reason],
        "error",
        summary_reason=reason,
    )

class StageRunResults(list[Any | None]):
    def __init__(self, results: Sequence[Any | None], exit_code: int):
        super().__init__(results)
        self.exit_code = exit_code

    def __eq__(self, other: object) -> bool:
        if isinstance(other, int): return self.exit_code == other
        return super().__eq__(other)

async def _execute_stage_job(
    stage_handler: Callable[..., Any],
    handler_args: tuple[Any, ...],
    handler_kwargs: dict[str, Any],
    invocation: RunInvocationRef,
    parent_session: RunProcessSessionRef,
    *,
    project_root: str,
    role: str,
) -> Any:
    """
    Execute one stage job under a process-local session of the pipeline invocation.

    Only the pickleable invocation references cross the worker boundary. This
    function joins them inside the executing process, injects the resulting
    session into the stage handler, and keeps that session alive until a
    synchronous or asynchronous handler finishes.

    One invocation record, across multiple worker sessions.
    """
    with join_lock_invocation(
        invocation,
        parent_session,
        role=role,
        project_root=project_root,
    ) as lock_session:
        selected_kwargs = dict(handler_kwargs)
        selected_kwargs["lock_session"] = lock_session
        result = stage_handler(*handler_args, **selected_kwargs)
        return await result if inspect.isawaitable(result) else result

async def run_stage(
    list_args: Sequence[Any],
    stage_handler: Callable[..., Any],
    *,
    stage: str = "not selected",
    max_concurrent: int = 4,
    threaded_handlers: bool = False,
    process_handlers: bool = False,
    summarize_progress_reports: bool = False,
    run_indicies: Sequence[int] | None = None,
    on_job_success: Callable[[int | str, Any], Any] | None = None,
    on_job_failure: Callable[[int | str, Any, Exception], Any] | None = None,
    lock_owner: InvocationOwner | None = None,
) -> StageRunResults:
    """Run a pipeline stage handler over a list of pipeline argument sets."""
    # Inspect the handler signature so run ids are passed only where supported.
    params = inspect.signature(stage_handler).parameters
    accepts_lock_session = "lock_session" in params or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in params.values()
    )
    if lock_owner is not None:
        if not isinstance(lock_owner, InvocationOwner):
            raise TypeError("lock_owner must be an InvocationOwner")
        if lock_owner.is_closed or lock_owner.session.is_closed:
            raise RuntimeError("pipeline lock invocation is already closed")
        if not accepts_lock_session:
            raise TypeError("stage handler must accept a lock_session keyword argument")
    if run_indicies is not None and len(run_indicies) != len(list_args):
        raise ValueError("run_indicies must match the number of stage argument sets")
    jobs: list[JobSpec] = []
    # Convert each pipeline argument item into a schedulable job.
    for job_index, args in enumerate(list_args):
        run_id = run_indicies[job_index] if run_indicies is not None else job_index
        job_args = args if isinstance(args, tuple) else (args,)
        kwargs = {"run_id": run_id} if "run_id" in params else {}
        job_target = stage_handler
        if lock_owner is not None:
            job_target = _execute_stage_job
            job_args = (
                stage_handler,
                job_args,
                kwargs,
                lock_owner.ref,
                lock_owner.session_ref,
            )
            kwargs = {
                "project_root": str(lock_owner.store.layout.project_root),
                "role": f"pipeline-{stage}-worker",
            }
        jobs.append(JobSpec(
            job_target,
            job_args,
            kwargs,
            job_id=run_id,
            error_input=args,
        ))
    # Define cancellation cleanup for stages with process-level resources.
    def cancel_pipeline_stage() -> None:
        if stage != "sim": return
        try:
            from env.simulation import cleanup_handlers
            cleanup_handlers(abort_providers=True, reason="pipeline cancelled")
        except Exception: pass
    progress_reports: dict[int, tuple[Namespace, ProgressReport]] = {}
    callback_errors: list[dict[str, Any]] = []
    error_count = 0
    async def maybe_await(value: Any) -> None:
        if inspect.isawaitable(value):
            await value
    async def call_callback(callback: Callable[..., Any], *callback_args: Any) -> dict[str, Any] | None:
        try:
            await maybe_await(callback(*callback_args))
            return None
        except Exception as e:
            callback_name = getattr(callback, "__name__", callback.__class__.__name__)
            return {
                "error": str(e),
                "callback": callback_name,
                "run_id": callback_args[0] if callback_args else None,
                "input": _redact_error_input(callback_args[1]) if len(callback_args) > 1 else None,
                "traceback": traceback.format_exc(),
            }
    async def collect_progress_report(
        job_index: int,
        job: JobSpec,
        result: Any | None,
        error: dict[str, Any] | None,
    ) -> None:
        nonlocal error_count
        run_id = job.job_id if job.job_id is not None else job_index
        stage_args = get_stage_args_from_run_item(job.error_input)
        report_failure = (
            isinstance(result, ProgressReport)
            and result.status in {"unavailable", "error"}
            and not getattr(stage_args, "dry_run", False)
        )
        if error is None and not report_failure:
            if on_job_success is not None:
                callback_error = await call_callback(on_job_success, run_id, job.error_input)
                if callback_error is not None: callback_errors.append(callback_error)
        else:
            error_count += 1
            if on_job_failure is not None:
                reason = (
                    result.summary_reason
                    if report_failure and isinstance(result, ProgressReport)
                    else error.get("error") if error is not None else None
                ) or "Stage job failed."
                callback_error = await call_callback(on_job_failure, run_id, job.error_input, RuntimeError(reason))
                if callback_error is not None: callback_errors.append(callback_error)
        if stage_args is None: return
        if isinstance(result, ProgressReport):
            progress_reports[job_index] = (stage_args, result)
        elif error is not None:
            progress_reports[job_index] = (stage_args, build_pipeline_error_report(stage, stage_args, error))
        else: return
    # Execute all jobs and preserve ordered return values.
    results = await run_jobs(
        jobs,
        name=stage,
        max_concurrent=max_concurrent,
        threaded=threaded_handlers,
        process=process_handlers,
        cancel_callback=cancel_pipeline_stage,
        result_callback=collect_progress_report,
    )
    # Print one final pipeline summary from returned progress reports when requested.
    if summarize_progress_reports:
        for job_index, (run_item, result) in enumerate(zip(list_args, results)):
            if job_index in progress_reports or not isinstance(result, ProgressReport): continue
            stage_args = get_stage_args_from_run_item(run_item)
            if stage_args is not None: progress_reports[job_index] = (stage_args, result)
        ordered_report_items = [
            progress_reports[job_index]
            for job_index in sorted(progress_reports)
        ]
        ordered_run_ids = [
            jobs[job_index].job_id if jobs[job_index].job_id is not None else job_index
            for job_index in sorted(progress_reports)
        ]
        report = build_pipeline_progress_report(
            stage,
            ordered_report_items,
            len(list_args),
            run_ids=ordered_run_ids,
        )
        if report is not None: print_progress_report(report)
    if callback_errors:
        print("Callback errors:")
        for error in callback_errors: print(get_dict_str(error))
    return StageRunResults(results, 1 if error_count > 0 else 0)

async def _pipeline_handler(args: Namespace, lock_owner: InvocationOwner) -> int:
    match args.stage:
        case "gen":
            list_args = generation_orchestration(args)
            stage_results = await run_generation_stage(list_args, args)
            return stage_results.exit_code if isinstance(stage_results, StageRunResults) else stage_results
        case "sim":
            list_args, run_indicies = simulation_orchestration(args)
            stage_handler = simulation_process_handler
            stage_results = await run_stage(
                list_args,
                stage_handler,
                stage=args.stage,
                max_concurrent=args.max_concurrent,
                process_handlers=True,
                summarize_progress_reports=True,
                run_indicies=run_indicies,
                lock_owner=lock_owner,
            )
            return stage_results.exit_code
        case "eval":
            list_args, run_indicies = evaluation_orchestration(args)
            stage_handler = evaluation_process_handler
            exit_code = 0
            if check_options(args.options_chosen, 0):
                stage_results = await run_stage(
                    list_args,
                    stage_handler,
                    stage=args.stage,
                    max_concurrent=args.max_concurrent,
                    process_handlers=True,
                    summarize_progress_reports=True,
                    run_indicies=run_indicies,
                    lock_owner=lock_owner,
                )
                exit_code = stage_results.exit_code
            display_progress: bool = args.display_progress
            if check_options(args.options_chosen, 1) and not args.dry_run:
                args.display_progress = True
                await evaluation_overarching_handler(
                    *evaluation_overarching_orchestration(args),
                    list_args=list_args,
                    lock_session=lock_owner.session,
                )
            return exit_code
        case _: raise InvalidOption(f"invalid stage chosen: {args.stage}")
    return 0

async def pipeline_handler(
    args: Namespace,
    *,
    project_root: str | Path | None = None,
) -> int:
    """Run one complete pipeline under a single parent-owned lock invocation."""
    with own_lock_invocation(
        "pipeline",
        role="pipeline-handler",
        project_root=project_root,
    ) as lock_owner:
        return await _pipeline_handler(args, lock_owner)


"""Pipeline data"""

# basically experiments
simulation_args_specs = {
    # tests
    "test_cheap": {
        "domain": [
            "bank",
            "dmv",
            "healthcare",
            "library",
            "onlinemarket",
            "hotel",
            "university",
            "abcd"
        ],
        "user_model": "gpt-5.4-nano",
        "assistant_model": "gpt-5.4-nano",
        "num_tasks_in_single_sequence": 3,
        "num_interactions_per_task": 3,
        "conversation_mode": "one-round",
        "user_prompting_mode": "separate-tasks"
    },
    "test_cheapest_open_source": {
        "domain": ["bank", "dmv", "healthcare"],
        "user_model": "gpt-5.4-nano",
        "assistant_model": [
            "kimi-k2.5",
            "deepseek-v4-pro",
            "qwen3.6-plus",
            "glm-5.1",
            "minimax-m2.5"
        ],
        "num_tasks_in_single_sequence": 3,
        "num_interactions_per_task": 3,
        "conversation_mode": "one-round",
        "user_prompting_mode": "separate-tasks"
    },
    "test_strongest_gpt": {
        "domain": ["bank", "dmv", "healthcare", "abcd"],
        "user_model": "gpt-5.4-nano",
        "assistant_model": "gpt-5.4",
        "num_tasks_in_single_sequence": 5,
        "num_interactions_per_task": 3,
        "conversation_mode": "one-round",
        "user_prompting_mode": "separate-tasks"
    },
    "test_strongest": {
        "domain": ["bank", "dmv", "healthcare"],
        "user_model": "gpt-5.4-nano",
        "assistant_model": [
            "gpt-5.4",
            "claude-opus-4-7",
            "gemini-3.1-pro-preview"
        ],
        "num_tasks_in_single_sequence": 5,
        "num_interactions_per_task": 3,
        "conversation_mode": "one-round",
        "user_prompting_mode": "separate-tasks"
    },
    "test_strongest_open_source": {
        "domain": ["bank", "dmv", "healthcare"],
        "user_model": "gpt-5.4-nano",
        "assistant_model": [
            "kimi-k2.6",
            "deepseek-v4-pro",
            "qwen3.6-plus",
            "glm-5.1",
            "minimax-m2.7"
        ],
        "num_tasks_in_single_sequence": 5,
        "num_interactions_per_task": 3,
        "conversation_mode": "one-round",
        "user_prompting_mode": "separate-tasks"
    },
    # test cheap experiments
    "test_main_result_cheap": {
        "domain": [
            "bank",
            "dmv",
            "healthcare"
        ],
        "user_model": "gpt-5.4-nano",
        "assistant_model": [
            "gpt-5.4-nano",
            "claude-haiku-4-5-20251001",
            "gemini-3.1-flash-lite"
        ],
        "num_tasks_in_single_sequence": 3,
        "num_interactions_per_task": 3,
        "conversation_mode": "one-round",
        "user_prompting_mode": "separate-tasks"
    },
    "test_full_vs_oracle_cheap": {
        "domain": [
            "bank",
            "dmv",
            "healthcare"
        ],
        "user_model": "gpt-5.4-nano",
        "assistant_model": [
            "gpt-5.4-nano",
            "claude-haiku-4-5-20251001",
            "gemini-3.1-flash-lite",
            "kimi-k2.5",
            "deepseek-v4-pro",
            "qwen3.6-plus",
        ],
        "num_tasks_in_single_sequence": 3,
        "num_interactions_per_task": 3,
        "conversation_mode": "one-round",
        "user_prompting_mode": "separate-tasks",
        "tool_list": ["full", "oracle"]
    },
    "test_best_prompting_cheap": {
        "domain": ["bank", "dmv", "healthcare"],
        "user_model": "gpt-5.4-nano",
        "assistant_model": "gpt-5.4-nano",
        "num_tasks_in_single_sequence": 3,
        "num_interactions_per_task": 3,
        "conversation_mode": ["interactive", "one-round"],
        "user_prompting_mode": ["all-tasks", "separate-tasks"]
    },
    "test_adversarial_cheap": {
        "domain": [
            "bank",
            "dmv",
            "healthcare"
        ],
        "user_model": "gpt-5.4-nano",
        "assistant_model": "gpt-5.4-nano",
        "num_tasks_in_single_sequence": 3,
        "num_interactions_per_task": 3,
        "user_behavior": "adversarial",
        "conversation_mode": "interactive",
        "user_prompting_mode": ["all-tasks", "separate-tasks"]
    },
    # test experiments
    "test_main_result": {
        "domain": [
            "bank",
            "dmv",
            "healthcare"
        ],
        "user_model": "gpt-5.4-mini",
        "assistant_model": [
            "gpt-5.4-mini",
            "claude-sonnet-4-6",
            "gemini-3-flash-preview"
        ],
        "num_tasks_in_single_sequence": 5,
        "num_interactions_per_task": 3,
        "conversation_mode": "one-round",
        "user_prompting_mode": "separate-tasks"
    },
    "test_full_vs_oracle": {
        "domain": [
            "bank",
            "dmv",
            "healthcare"
        ],
        "user_model": "gpt-5.4-mini",
        "assistant_model": [
            "gpt-5.4-mini",
            "claude-sonnet-4-6",
            "gemini-3-flash-preview",
            "kimi-k2.5",
            "deepseek-v4-pro",
            "qwen3.6-plus",
        ],
        "num_tasks_in_single_sequence": 5,
        "num_interactions_per_task": 3,
        "conversation_mode": "one-round",
        "user_prompting_mode": "separate-tasks",
        "tool_list": ["full", "oracle"]
    },
    "test_conversation_types": {
        "domain": [
            "bank",
            "dmv",
            "healthcare"
        ],
        "user_model": "gpt-5.4-mini",
        "assistant_model": [
            "gpt-5.4-mini",
            "claude-sonnet-4-6",
            "gemini-3-flash-preview",
            "kimi-k2.5",
            "deepseek-v4-pro",
            "qwen3.6-plus",
        ],
        "num_tasks_in_single_sequence": 5,
        "num_interactions_per_task": 3,
        "conversation_mode": ["interactive", "one-round"],
        "user_prompting_mode": ["all-tasks", "separate-tasks"]
    },
    "test_adversarial": {
        "domain": [
            "bank",
            "dmv",
            "healthcare"
        ],
        "user_model": "gpt-5.4-mini",
        "assistant_model": [
            "gpt-5.4-mini",
            "claude-sonnet-4-6",
            "gemini-3-flash-preview",
            "kimi-k2.5",
            "deepseek-v4-pro",
            "qwen3.6-plus",
        ],
        "num_tasks_in_single_sequence": 5,
        "num_interactions_per_task": 3,
        "user_behavior": ["task-oriented", "adversarial"],
        "conversation_mode": "interactive",
        "user_prompting_mode": "separate-tasks"
    },
    # developer experiments
    "shuffled_func_vs_not": {
        "domain": ["bank", "dmv", "healthcare"],
        "user_model": "gpt-5.4-nano",
        "assistant_model": [
            "kimi-k2.5",
            "deepseek-v4-pro",
            "qwen3.6-plus",
            "glm-5.1",
            "minimax-m2.5"
        ],
        "num_tasks_in_single_sequence": 3,
        "num_interactions_per_task": 3,
        "conversation_mode": "one-round",
        "user_prompting_mode": "separate-tasks",
        "shuffle_func": [True, False]
    },
    "new_prompting": {
        "domain": ["bank", "hotel", "abcd"],
        "user_model": "qwen3.6-plus",
        "assistant_model": [
            "glm-5.1"
        ],
        "num_tasks_in_single_sequence": [1, 3],
        "num_interactions_per_task": 3,
        "conversation_mode": "one-round",
        "user_prompting_mode": "separate-tasks"
    },
    # full experiment parts
    
    # full experiments (some may overlap)
    "main_result": {
        "domain": [
            "bank",
            "dmv",
            "healthcare",
            "library",
            "onlinemarket",
            "hotel",
            "university",
            "abcd"
        ],
        "user_model": "qwen3.6-plus",
        "assistant_model": [
            "gpt-5.4",
            "gpt-5.4-mini",
            "gpt-5.4-nano",
            "claude-opus-4-7",
            "claude-sonnet-4-6",
            "claude-haiku-4-5-20251001",
            "gemini-3.1-pro-preview",
            "gemini-3-flash-preview",
            "gemini-3.1-flash-lite",
            "kimi-k2.6",
            "kimi-k2.5",
            "deepseek-v4-pro",
            "qwen3.6-plus",
            "glm-5.1",
            "minimax-m2.7",
            "minimax-m2.5"
        ],
        "num_tasks_in_single_sequence": [
            1,
            3,
            5,
            10
        ],
        "num_interactions_per_task": 3,
        "conversation_mode": "one-round",
        "user_prompting_mode": "separate-tasks",
        "tool_list": "full"
    },
    "full_vs_oracle": {
        "domain": [
            "bank",
            "dmv",
            "healthcare",
            "abcd"
        ],
        "user_model": "qwen3.6-plus",
        "assistant_model": [
            "gpt-5.4",
            "claude-opus-4-7",
            "gemini-3.1-pro-preview",
            "kimi-k2.6",
            "deepseek-v4-pro",
            "glm-5.1"
        ],
        "num_tasks_in_single_sequence": 5,
        "num_interactions_per_task": 3,
        "conversation_mode": "one-round",
        "user_prompting_mode": "separate-tasks",
        "tool_list": ["full", "oracle"]
    },
    "conversation_types": {
        "domain": [
            "bank",
            "dmv",
            "healthcare",
            "abcd"
        ],
        "user_model": "qwen3.6-plus",
        "assistant_model": [
            "gpt-5.4",
            "claude-opus-4-7",
            "gemini-3.1-pro-preview",
            "kimi-k2.6",
            "deepseek-v4-pro",
            "glm-5.1"
        ],
        "num_tasks_in_single_sequence": 5,
        "num_interactions_per_task": 3,
        "conversation_mode": ["interactive", "one-round"],
        "user_prompting_mode": ["all-tasks", "separate-tasks"]
    },
    "adversarial": {
        "domain": [
            "bank",
            "dmv",
            "healthcare",
            "abcd"
        ],
        "user_model": "qwen3.6-plus",
        "assistant_model": [
            "gpt-5.4",
            "claude-opus-4-7",
            "gemini-3.1-pro-preview",
            "kimi-k2.6",
            "deepseek-v4-pro",
            "glm-5.1"
        ],
        "num_tasks_in_single_sequence": 5,
        "num_interactions_per_task": 3,
        "user_behavior": ["task-oriented", "adversarial"],
        "conversation_mode": "interactive",
        "user_prompting_mode": "separate-tasks"
    },
}

# evaluation sets
evaluation_args_specs = {
    
}


"""Main"""

if __name__ == "__main__":
    try: raise SystemExit(asyncio.run(pipeline_handler(parse_args())))
    except argparse.ArgumentTypeError as exc: raise SystemExit(f"argument error: {exc}") from exc
    except KeyboardInterrupt: raise SystemExit(130)
