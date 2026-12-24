"""
Runs the task generation with variables

Example commands:
python run_generation.py --num_tasks_in_single_sequence 10 --num_sequences 3 --data_header 10s03t
"""

import argparse
import asyncio
import inspect
import os
import sys
import uuid
from argparse import ArgumentParser, Namespace

from env.misc_helpers.basic_read_and_write import read_keys
from env.variables import domain_keys
from llm.providers.model_specs import get_model_spec
from env.gen_helpers.generation_diagnostics import (
    GENERATION_RECOVERY_REQUIRED_REASON,
    GENERATION_RUN_UNAVAILABLE_REASON,
)
from env.gen_helpers.generation_model_policy import (
    ModelExecutionDisabled,
    require_model_execution_allowed,
)
from env.job_runner import _redact_error_input
from env.misc_helpers.pipeline_progress_display import ProgressReport


_GENERATION_RUN_UNAVAILABLE_REASON = GENERATION_RUN_UNAVAILABLE_REASON
_GENERATION_RECOVERY_REQUIRED_REASON = GENERATION_RECOVERY_REQUIRED_REASON


help = {
    "domain":                               "default domain to run the generation on",
    "dependency_option":                    "default dependencies of the other actions besides the target action",
    "num_tasks_in_single_sequence":         "number of goals in a single multi-goal task",
    "num_sequences":                        "total number of tasks generated for this domain",
    "prop_succ_goals":                      "proportion of successful goals",
    "goal_selection_exponent":              "Continuous goal selection exponent. 0=uniform, 1=current weighted, -1=inverse weighted, inf/-inf=uniform over hardest/easiest only. Note: pass -inf as --goal_selection_exponent=-inf.",
    "goal_selection_dep_weight":            "Blend weight a in w=a*w_dep+(1-a)*w_pg. a=1 uses dependency availability only; a=0 uses process-graph only.",
    "repla_goal_selection":                 "choosing actions with replacement or not from the bag, depends on distribution",
    "generation_limit_task":                "number of times the AI should regenerate a single task before raising an error",
    "generation_limit_taskseq":             "number of times the AI should regenerate a sequence before moving onto the next sequence",
    "failure_mode":                         "Determines how the generation algorithm should handle failures."
                                            + "\n\t0. Error out, full stop."
                                            + "\n\t1. Continously generate until the request is fullfilled."
                                            + "\n\t2. Automatic generation with manual fix. Upon generation failure, it logs the current state for future manual fixing.",
    "min_taskseq_gensuccprop":              "Minimum task sequence generation success rate before stopping the generation",
    "metadata_dir":                         "directory where metadata such as keys and cost are stored",
    "openai_api_key":                       "openai api key, if inputted, system will use this over the api key in the file",
    "key_file":                             "<filename>.txt with the api key that we want to use",
    "gpt_model":                            "GPT model of the generation model: gpt-4o gpt-4o-mini gpt-5 gpt-5-mini",
    "generation_model":                     "Provider-neutral model used for task generation.",
    "keys_dir":                             "Directory under metadata_dir where provider API keys are stored",
    "openai_key_file":                      "<filename>.txt with the OpenAI API key.",
    "anthropic_key_file":                   "<filename>.txt with the Anthropic API key.",
    "anthropic_api_key":                    "Anthropic API key, if inputted, system will use this over the api key in the file",
    "gemini_key_file":                      "<filename>.txt with the Gemini API key.",
    "gemini_api_key":                       "Gemini API key, if inputted, system will use this over the api key in the file",
    "fireworks_key_file":                   "<filename>.txt with the Fireworks API key.",
    "fireworks_api_key":                    "Fireworks API key, if inputted, system will use this over the api key in the file",
    "aws_access_key_file":                  "<filename>.txt with the AWS access key.",
    "aws_access_api_key":                   "AWS access key, if inputted, system will use this over the api key in the file",
    "aws_secret_key_file":                  "<filename>.txt with the AWS secret key.",
    "aws_secret_api_key":                   "AWS secret key, if inputted, system will use this over the api key in the file",
    "aws_region":                           "AWS region for Bedrock providers.",
    "temperature":                          "temperature of GPT, higher = more random",
    "top_p":                                "limiting the vocabulary of the LLM, high = more random",
    "max_completion_tokens":                "maximum number of completion tokens for any one generation",
    "cost_file":                            "filename of a record of current costs",
    "domains_dir":                          "directory where the domains are located",
    "diagnostics_dir":                      "directory where the diagnostic data of the generation is kept",
    "logs_dir":                             "directory where the logs of the generation is kept",
    "metrics_dir":                          "directory where the metrics of the generation is kept",
    "write_output_disable":                 "determines if the experiment will print to an output file or not",
    "data_dir":                             "directory where data is stored with the name <data_dir>",
    "data_stage":                           "stage where the data is from, data will be stored in <data_dir>/<data_stage>",
    "data_header":                          "generated data will be saved in the directory <data_dir>/<data_stage>/<data_header>",
    "manual_data_header":                   "opt out of automatic data header generation and use --data_header exactly as provided",
    "indent_amount":                        "controls the indent amount when writing to a file",
    "new_run":                              "Instead of continuing a previous generation run, start a brand new run, overriding the old existing run.",
    "manual_task_input":                    "enables the use of manual task inputs",
    "manual_task_dir":                      "directory within the data directory that contains the manual task enumeration file",
    "manual_task_file":                     "file with the manual task enumeration",
    "seed":                                 "The seed for the psuedo-random operations. Set the seed to 0 to not set any seed.",
    "print_pipeline_disable":               "determines if the pipeline progress steps are printed",
    "testing_options_chosen":               "Enables testing mode for task generation, printing information based on a set of hard-coded options."
                                            + " Left to right, first bit is testing mode, second bit is debug mode.",
    "generation_type":                      "Generation type: legacy, future_aware, or interactive.",
    "enforce_semantic_constraint_groups":   "enables semantic grouping enforcement so related constraints are jointly included across sampled actions",
    "planner_model":                        "Model used for sequence blueprint generation. Defaults to the primary generation model.",
    "critic_model":                         "Model used for blueprint admission review. Defaults to the primary generation model.",
    "planner_max_retries":                  "Maximum number of same-session planner repair retries after structural validation fails.",
    "allow_model_execution":                "Explicitly authorizes ordinary model-backed new or resumed generation.",
    "max_concurrent":                       "Maximum number of concurrent sequence workflows.",
    "dry_run":                             "Inspect one indexed generation run and exit without generation or writes.",
    "disable_display_dry_run_report":      "Disables the dry-run progress report display.",
}


def build_generation_parser() -> ArgumentParser:
    parser = argparse.ArgumentParser(description="Run task generation")
    domain_choices = [key for key in domain_keys if "_strict" not in key]
    parser.add_argument("--domain",                 type=str,   default="bank", choices=domain_choices, help=help["domain"])
    parser.add_argument("--dependency_option",      type=str,   default="random", choices=["required", "full", "random"], help=help["dependency_option"])
    parser.add_argument("--num_tasks_in_single_sequence", type=int, default=5,          help=help["num_tasks_in_single_sequence"])
    parser.add_argument("--num_sequences",          type=int,   default=20,            help=help["num_sequences"])
    parser.add_argument("--prop_succ_goals",        type=float, default=0.75,            help=help["prop_succ_goals"])
    parser.add_argument("--goal_selection_exponent", type=float, default=1.0,          help=help["goal_selection_exponent"])
    parser.add_argument("--goal_selection_dep_weight", type=float, default=0.5,       help=help["goal_selection_dep_weight"])
    parser.add_argument("--repla_goal_selection",   action="store_true",                help=help["repla_goal_selection"])
    parser.add_argument("--generation_limit_task",  type=int,   default=3,              help=help["generation_limit_task"])
    parser.add_argument("--generation_limit_taskseq",type=int,  default=3,              help=help["generation_limit_taskseq"])
    parser.add_argument("--failure_mode",           type=int,   default=1, choices=[0, 1, 2], help=help["failure_mode"])
    parser.add_argument("--min_taskseq_gensuccprop",type=float, default=0.1,            help=help["min_taskseq_gensuccprop"])
    parser.add_argument("--metadata_dir",           type=str,   default="metadata",     help=help["metadata_dir"])
    parser.add_argument("--keys_dir",               type=str,   default="keys",         help=help["keys_dir"])
    parser.add_argument("--openai_api_key",         type=str,   default="EMPTY",        help=help["openai_api_key"])
    parser.add_argument("--key_file",               type=str,   default=None,            help=help["key_file"])
    parser.add_argument("--openai_key_file",        type=str,   default=None,            help=help["openai_key_file"])
    parser.add_argument("--anthropic_api_key",      type=str,   default="EMPTY",        help=help["anthropic_api_key"])
    parser.add_argument("--anthropic_key_file",     type=str,   default=None,            help=help["anthropic_key_file"])
    parser.add_argument("--gemini_api_key",         type=str,   default="EMPTY",        help=help["gemini_api_key"])
    parser.add_argument("--gemini_key_file",        type=str,   default=None,            help=help["gemini_key_file"])
    parser.add_argument("--fireworks_api_key",      type=str,   default="EMPTY",        help=help["fireworks_api_key"])
    parser.add_argument("--fireworks_key_file",     type=str,   default=None,            help=help["fireworks_key_file"])
    parser.add_argument("--aws_access_api_key",     type=str,   default="EMPTY",        help=help["aws_access_api_key"])
    parser.add_argument("--aws_access_key_file",    type=str,   default=None,            help=help["aws_access_key_file"])
    parser.add_argument("--aws_secret_api_key",     type=str,   default="EMPTY",        help=help["aws_secret_api_key"])
    parser.add_argument("--aws_secret_key_file",    type=str,   default=None,            help=help["aws_secret_key_file"])
    parser.add_argument("--aws_region",             type=str,   default="us-west-2",    help=help["aws_region"])
    parser.add_argument("--generation_model",       type=str,   default=None,            help=help["generation_model"])
    parser.add_argument("--gpt_model",              type=str,   default="gpt-5-mini",   help=help["gpt_model"])
    parser.add_argument("--num_gpus",               type=int,   default=1,              help="Number of GPUs to use for local/vLLM models")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.95,           help="GPU memory utilization for local/vLLM models")
    parser.add_argument("--temperature",            type=float, default=0.4,            help=help["temperature"])
    parser.add_argument("--top_p",                  type=float, default=1.0,            help=help["top_p"])
    parser.add_argument("--max_completion_tokens",  type=int,   default=50000,           help=help["max_completion_tokens"])
    parser.add_argument("--cost_file",              type=str,   default="cost.txt",     help=help["cost_file"])
    parser.add_argument("--domains_dir",            type=str,   default=os.path.join("env", "domains"), help=help["domains_dir"])
    parser.add_argument("--diagnostics_dir",        type=str,   default="diagnostics",  help=help["diagnostics_dir"])
    parser.add_argument("--logs_dir",               type=str,   default="logs",         help=help["logs_dir"])
    parser.add_argument("--metrics_dir",            type=str,   default="metrics",      help=help["metrics_dir"])
    parser.add_argument("--write_output_disable",   action="store_false",               help=help["write_output_disable"])
    parser.add_argument("--data_dir",               type=str,   default="data",         help=help["data_dir"])
    parser.add_argument("--data_stage",             type=str,   default="gen",          help=help["data_stage"])
    parser.add_argument("--data_header",            type=str,   default="_default",     help=help["data_header"])
    parser.add_argument("--manual_data_header",     action="store_true",                help=help["manual_data_header"])
    parser.add_argument("--indent_amount",          type=int,   default=2,              help=help["indent_amount"])
    parser.add_argument("--new_run",                action="store_true",                help=help["new_run"])
    parser.add_argument("--manual_task_input",      action="store_true",                help=help["manual_task_input"])
    parser.add_argument("--manual_task_dir",        type=str,   default="manual",       help=help["manual_task_dir"])
    parser.add_argument("--manual_task_file",       type=str,   default="bank_sequences.json", help=help["manual_task_file"])
    parser.add_argument("--seed",                   type=int,   default=3,              help=help["seed"])
    parser.add_argument("--print_pipeline_disable", action="store_false",               help=help["print_pipeline_disable"])
    parser.add_argument("--testing_options_chosen", type=int,   default=0,              help=help["testing_options_chosen"])
    parser.add_argument(
        "--enforce_semantic_constraint_groups",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=help["enforce_semantic_constraint_groups"],
    )
    parser.add_argument("--generation_type",        type=str,   default="legacy", choices=["legacy", "future_aware", "interactive"], help=help["generation_type"])
    parser.add_argument("--planner_model",          type=str,   default=None,            help=help["planner_model"])
    parser.add_argument("--critic_model",           type=str,   default=None,            help=help["critic_model"])
    parser.add_argument("--planner_max_retries",    type=int,   default=None,            help=help["planner_max_retries"])
    parser.add_argument("--allow_model_execution", action="store_true",                 help=help["allow_model_execution"])
    parser.add_argument("--max_concurrent",       type=int, default=1,                  help=help["max_concurrent"])
    parser.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true", help=help["dry_run"])
    parser.add_argument(
        "--disable-display-dry-run-report",
        "--disable_display_dry_run_report",
        dest="display_dry_run_report",
        action="store_false",
        help=help["disable_display_dry_run_report"],
    )
    return parser


def get_generation_arg_groups() -> tuple[list[str], list[str], list[str]]:
    encoded_arg_keys = [
        "domain",
        "dependency_option",
        "num_tasks_in_single_sequence",
        "num_sequences",
        "prop_succ_goals",
        "goal_selection_exponent",
        "goal_selection_dep_weight",
        "repla_goal_selection",
        "generation_model",
        "manual_task_input",
        "manual_task_file",
        "generation_type",
        "enforce_semantic_constraint_groups",
        "planner_model",
        "critic_model",
    ]
    hidden_arg_keys = [
        "api_keys",
        "gpt_model",
        # Retired runtime-only fields kept hidden so persisted runs from the
        # previous generation CLI schema migrate without manual data edits.
        "interactive_verifier",
        "planning_mode",
        "progress_event_output",
        "openai_api_key",
        "key_file",
        "keys_dir",
        "openai_key_file",
        "anthropic_api_key",
        "anthropic_key_file",
        "gemini_api_key",
        "gemini_key_file",
        "fireworks_api_key",
        "fireworks_key_file",
        "aws_access_api_key",
        "aws_access_key_file",
        "aws_secret_api_key",
        "aws_secret_key_file",
        "aws_region",
        "allow_model_execution",
        "max_concurrent",
        "dry_run",
        "display_dry_run_report",
    ]
    exposed_arg_keys = [
        "domain",
        "num_tasks_in_single_sequence",
        "num_sequences",
    ]
    return encoded_arg_keys, hidden_arg_keys, exposed_arg_keys


def get_generation_sensitive_information() -> list[str]:
    return [
        "openai_api_key",
        "anthropic_api_key",
        "gemini_api_key",
        "fireworks_api_key",
        "aws_access_api_key",
        "aws_secret_api_key",
    ]


def build_auto_data_header(num_tasks_in_single_sequence: int, num_sequences: int) -> str:
    return f"l{num_tasks_in_single_sequence}-n{num_sequences}"


def _was_flag_supplied(cli_args: list[str] | None, flag: str) -> bool:
    tokens = sys.argv[1:] if cli_args is None else cli_args
    return any(token == flag or token.startswith(f"{flag}=") for token in tokens)


def _load_generation_provider_keys(args: Namespace, parser: ArgumentParser) -> dict[str, str | dict[str, str]]:
    keydir_path = os.path.join(args.metadata_dir, args.keys_dir)
    keys: dict[str, str] | None = None

    def read_key_file(flag_name: str, key_file: str | None) -> str | None:
        nonlocal keys
        if key_file is None:
            return None
        if keys is None:
            keys = read_keys(keydir_path)
        if key_file not in keys:
            parser.error(f"--{flag_name} {key_file!r} was not found in {keydir_path}")
        return keys[key_file]

    api_keys: dict[str, str | dict[str, str]] = {}
    openai_file_value = read_key_file("key_file", args.key_file) or read_key_file("openai_key_file", args.openai_key_file)
    if args.openai_api_key != "EMPTY":
        api_keys["OPENAI_API_KEY"] = args.openai_api_key
    elif openai_file_value is not None:
        args.openai_api_key = openai_file_value
        api_keys["OPENAI_API_KEY"] = openai_file_value
    elif get_model_spec(args.generation_model).provider == "openai":
        parser.error("--key_file or --openai_key_file is required when using an OpenAI generation model without --openai_api_key")

    provider_specs = [
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("gemini", "GEMINI_API_KEY"),
        ("fireworks", "FIREWORKS_API_KEY"),
    ]
    for arg_prefix, env_key in provider_specs:
        direct_value = getattr(args, f"{arg_prefix}_api_key")
        file_value = read_key_file(f"{arg_prefix}_key_file", getattr(args, f"{arg_prefix}_key_file"))
        if direct_value != "EMPTY":
            api_keys[env_key] = direct_value
        elif file_value is not None:
            setattr(args, f"{arg_prefix}_api_key", file_value)
            api_keys[env_key] = file_value

    aws_access_file = read_key_file("aws_access_key_file", args.aws_access_key_file)
    aws_secret_file = read_key_file("aws_secret_key_file", args.aws_secret_key_file)
    aws_access = args.aws_access_api_key if args.aws_access_api_key != "EMPTY" else aws_access_file
    aws_secret = args.aws_secret_api_key if args.aws_secret_api_key != "EMPTY" else aws_secret_file
    if aws_access or aws_secret:
        api_keys["BEDROCK_API_KEY"] = {
            "aws_access_key": aws_access or "",
            "aws_secret_key": aws_secret or "",
            "aws_region": args.aws_region,
        }
    return api_keys


def parse_generation_args(cli_args=None) -> tuple[Namespace, ArgumentParser, tuple[list[str], list[str], list[str]], list[str]]:
    parser = build_generation_parser()
    explicit_data_header = _was_flag_supplied(cli_args, "--data_header")
    args = parser.parse_args(cli_args)
    if type(args.max_concurrent) is not int or args.max_concurrent <= 0:
        raise ValueError("max_concurrent must be a positive integer")
    if not 0 < args.gpu_memory_utilization <= 1.0:
        raise ValueError("gpu_memory_utilization must be between 0 and 1")
    if args.generation_model is None:
        args.generation_model = args.gpt_model
    else:
        args.gpt_model = args.generation_model
    sensitive_information = get_generation_sensitive_information()
    auto_data_header = build_auto_data_header(args.num_tasks_in_single_sequence, args.num_sequences)
    if args.manual_data_header and not explicit_data_header:
        raise ValueError("--manual_data_header requires an explicit --data_header value")
    if explicit_data_header and not args.manual_data_header:
        print(
            "Warning: --data_header was provided but automatic data headers are enabled; "
            f"ignoring --data_header={args.data_header!r} and using {auto_data_header!r}. "
            "Pass --manual_data_header to use an explicit header.",
            file=sys.stderr,
        )
        args.data_header = auto_data_header
    elif not args.manual_data_header:
        args.data_header = auto_data_header
    if args.allow_model_execution and not args.dry_run:
        args.api_keys = _load_generation_provider_keys(args, parser)
    else:
        args.api_keys = {}
    planner_args_supplied = (
        args.planner_model is not None
        or args.critic_model is not None
        or args.planner_max_retries is not None
    )
    if args.generation_type != "future_aware" and planner_args_supplied:
        raise ValueError("--planner_model, --critic_model, and --planner_max_retries are only valid with --generation_type future_aware")
    if args.generation_type == "future_aware" and args.planner_model is None:
        args.planner_model = args.generation_model
    if args.generation_type == "future_aware" and args.critic_model is None:
        args.critic_model = args.generation_model
    if args.generation_type == "future_aware" and args.planner_max_retries is None:
        args.planner_max_retries = 3
    return args, parser, get_generation_arg_groups(), sensitive_information


async def async_generation_handler(
    args,
    parser: ArgumentParser,
    arg_groups: tuple[list[str], list[str], list[str]],
    sensitive_information:list[str],
):
    require_model_execution_allowed(args, purpose="ordinary generation")
    from env.generation import async_generation_handler as async_generation_handler_impl
    return await async_generation_handler_impl(args, parser, arg_groups, sensitive_information)


async def async_generation_handler_interactive(
    args,
    parser: ArgumentParser,
    arg_groups: tuple[list[str], list[str], list[str]],
    sensitive_information:list[str],
):
    require_model_execution_allowed(args, purpose="ordinary generation")
    import env.generation_interactive as generation_interactive_module

    return await generation_interactive_module.async_generation_handler_interactive(args, parser, arg_groups, sensitive_information)


def _routes_to_interactive_handler(args) -> bool:
    return getattr(args, "generation_type", None) == "interactive"


def run_generation_dry_run(
    args: Namespace,
    parser: ArgumentParser,
    arg_groups: tuple[list[str], list[str], list[str]],
):
    from env.gen_helpers.generation_dry_run import (
        GenerationRecoveryRequired,
        build_generation_dry_run_plan,
        load_generation_run_pair_snapshot,
    )
    from env.gen_helpers.generation_directory_handles import GenerationDirectoryHandles
    from env.misc_helpers.pipeline_progress_display import (
        build_generation_progress_report,
        print_progress_report,
    )

    important_args = {key: getattr(args, key) for key in arg_groups[0]}
    try:
        with GenerationDirectoryHandles.open(
            args.data_dir, args.data_stage, args.data_header
        ) as directory_handles:
            snapshot = load_generation_run_pair_snapshot(
                args,
                parser,
                arg_groups,
                directory_handles=directory_handles,
            )
    except GenerationRecoveryRequired:
        report = build_generation_progress_report(
            important_args,
            None,
            None,
            None,
            _GENERATION_RECOVERY_REQUIRED_REASON,
        )
    except Exception:
        report = build_generation_progress_report(
            important_args,
            None,
            None,
            None,
            _GENERATION_RUN_UNAVAILABLE_REASON,
        )
    else:
        plan = build_generation_dry_run_plan(args, snapshot)
        report = build_generation_progress_report(
            important_args,
            str(snapshot.pair.task_path),
            str(snapshot.pair.task_info_path),
            plan,
        )
    if getattr(args, "display_dry_run_report", True):
        print_progress_report(report)
    return report


async def run_generation_repair_pass(
    args: Namespace,
    parser: ArgumentParser,
    arg_groups: tuple[list[str], list[str], list[str]],
):
    from env.gen_helpers.generation_maintenance import (
        run_generation_maintenance_pass,
    )

    return await run_generation_maintenance_pass(
        args,
        parser,
        arg_groups,
        scenario_regenerator=None,
    )


async def run_generation_targeted_regeneration_pass(
    args: Namespace,
    parser: ArgumentParser,
    arg_groups: tuple[list[str], list[str], list[str]],
    *,
    max_concurrent: int,
):
    """Run the authorized normal maintenance pass, including targeted work."""
    from env.generation import run_generation_targeted_regeneration_batch

    require_model_execution_allowed(args, purpose="targeted regeneration")
    limiter = getattr(args, "_targeted_regeneration_global_limiter", None)
    if not isinstance(limiter, asyncio.Semaphore):
        limiter = asyncio.Semaphore(max_concurrent)
    results = await run_generation_targeted_regeneration_batch(
        ((args, parser, arg_groups, tuple(get_generation_sensitive_information())),),
        max_concurrent=max_concurrent,
        operation_id=f"targeted-{uuid.uuid4().hex}",
        limiter=limiter,
    )
    return results[0]


def _model_execution_disabled_report(
    args: Namespace,
    arg_groups: tuple[list[str], list[str], list[str]],
    error: ModelExecutionDisabled,
):
    from env.misc_helpers.pipeline_progress_display import (
        build_generation_progress_report,
        print_progress_report,
    )

    important_args = {
        key: getattr(args, key)
        for key in arg_groups[0]
        if hasattr(args, key)
    }
    report = build_generation_progress_report(
        important_args,
        None,
        None,
        None,
        str(error),
    )
    if getattr(args, "display_dry_run_report", True):
        print_progress_report(report)
    return report


async def _async_dispatch_ordinary_generation_handler(
    args,
    parser: ArgumentParser,
    arg_groups: tuple[list[str], list[str], list[str]],
    sensitive_information: list[str],
):
    try:
        require_model_execution_allowed(args, purpose="ordinary generation")
    except ModelExecutionDisabled as error:
        return _model_execution_disabled_report(args, arg_groups, error)
    if _routes_to_interactive_handler(args):
        handler = async_generation_handler_interactive
    else:
        handler = async_generation_handler
    shared_limiter = getattr(args, "_targeted_regeneration_global_limiter", None)
    if isinstance(shared_limiter, asyncio.Semaphore):
        async with shared_limiter:
            return await handler(args, parser, arg_groups, sensitive_information)
    return await handler(args, parser, arg_groups, sensitive_information)


async def async_dispatch_generation_handler(
    args,
    parser: ArgumentParser,
    arg_groups: tuple[list[str], list[str], list[str]],
    sensitive_information:list[str],
):
    if getattr(args, "dry_run", False):
        return run_generation_dry_run(args, parser, arg_groups)
    if (
        bool(getattr(args, "allow_model_execution", False))
        and getattr(args, "generation_type", None) == "future_aware"
    ):
        owns_limiter = not isinstance(
            getattr(args, "_targeted_regeneration_global_limiter", None),
            asyncio.Semaphore,
        )
        if owns_limiter:
            setattr(
                args,
                "_targeted_regeneration_global_limiter",
                asyncio.Semaphore(getattr(args, "max_concurrent", 1)),
            )
        try:
            targeted_report = await run_generation_targeted_regeneration_pass(
                args,
                parser,
                arg_groups,
                max_concurrent=getattr(args, "max_concurrent", 1),
            )
            if targeted_report is not None:
                return targeted_report
            return await _async_dispatch_ordinary_generation_handler(
                args, parser, arg_groups, sensitive_information
            )
        finally:
            if owns_limiter:
                delattr(args, "_targeted_regeneration_global_limiter")
    else:
        targeted_report = None
    if targeted_report is None and not (
        bool(getattr(args, "allow_model_execution", False))
        and getattr(args, "generation_type", None) == "future_aware"
    ):
        repair_result = run_generation_repair_pass(args, parser, arg_groups)
        repair_report = (
            await repair_result if inspect.isawaitable(repair_result) else repair_result
        )
        if repair_report is not None:
            return repair_report
    return await _async_dispatch_ordinary_generation_handler(
        args, parser, arg_groups, sensitive_information
    )


class GenerationBatchResults(list):
    def __init__(self, values, exit_code: int):
        super().__init__(values)
        self.exit_code = exit_code


def _generation_batch_error_report(row, error: Exception) -> ProgressReport:
    args, _parser, _arg_groups, sensitive_information = row
    important_args = _redact_error_input(vars(args))
    for field_name in sensitive_information:
        if field_name in important_args:
            important_args[field_name] = "<redacted>"
    run_id = getattr(args, "_pipeline_run_id", None)
    reason = f"{type(error).__name__}: {error}"
    identity = "selected row" if run_id is None else f"run ID {run_id}"
    return ProgressReport(
        "gen error progress report",
        "gen error",
        important_args,
        [],
        [f"{identity}: {reason}"],
        "error",
        summary_reason=reason,
    )


async def async_dispatch_generation_batch_handlers(
    rows,
    *,
    max_concurrent: int,
):
    """Dispatch selected normal generation jobs with one shared model limiter."""
    if type(max_concurrent) is not int or max_concurrent <= 0:
        raise ValueError("max_concurrent must be a positive integer")
    from env.generation import run_generation_targeted_regeneration_batch

    selected_rows = tuple(rows)
    limiter = asyncio.Semaphore(max_concurrent)
    operation_id = f"targeted-{uuid.uuid4().hex}"
    targeted_positions = [
        index
        for index, row in enumerate(selected_rows)
        if bool(getattr(row[0], "allow_model_execution", False))
        and getattr(row[0], "generation_type", None) == "future_aware"
    ]
    values: list[object] = [None] * len(selected_rows)
    if targeted_positions:
        targeted_results = await run_generation_targeted_regeneration_batch(
            tuple(
                (
                    selected_rows[index][0],
                    selected_rows[index][1],
                    selected_rows[index][2],
                    tuple(selected_rows[index][3]),
                )
                for index in targeted_positions
            ),
            max_concurrent=max_concurrent,
            operation_id=operation_id,
            limiter=limiter,
        )
        continuation_positions = []
        for index, result in zip(targeted_positions, targeted_results):
            if result is None:
                continuation_positions.append(index)
            else:
                values[index] = result
    else:
        continuation_positions = []

    async def dispatch(row):
        args, parser, arg_groups, sensitive_information = row
        setattr(args, "_targeted_regeneration_global_limiter", limiter)
        try:
            return await async_dispatch_generation_handler(
                args, parser, arg_groups, sensitive_information
            )
        finally:
            delattr(args, "_targeted_regeneration_global_limiter")

    async def dispatch_ordinary(row):
        args, parser, arg_groups, sensitive_information = row
        setattr(args, "_targeted_regeneration_global_limiter", limiter)
        try:
            return await _async_dispatch_ordinary_generation_handler(
                args, parser, arg_groups, sensitive_information
            )
        finally:
            delattr(args, "_targeted_regeneration_global_limiter")

    ordinary_positions = [
        index for index in range(len(selected_rows)) if index not in targeted_positions
    ]
    gathered = await asyncio.gather(
        *(dispatch(selected_rows[index]) for index in ordinary_positions),
        *(dispatch_ordinary(selected_rows[index]) for index in continuation_positions),
        return_exceptions=True,
    )
    gathered_positions = [*ordinary_positions, *continuation_positions]
    for index, result in zip(gathered_positions, gathered):
        values[index] = result
    failed = False
    normalized: list[object] = []
    process_control: BaseException | None = None
    for index, result in enumerate(values):
        if isinstance(result, Exception):
            normalized.append(
                _generation_batch_error_report(selected_rows[index], result)
            )
            failed = True
        elif isinstance(result, BaseException):
            if process_control is None:
                process_control = result
            else:
                process_control.add_note(
                    f"additional generation child control failure: {result!r}"
                )
            normalized.append(result)
        else:
            normalized.append(result)
            failed = failed or generation_result_exit_code(result) != 0
    if process_control is not None:
        raise process_control
    return GenerationBatchResults(normalized, int(failed))


def generation_result_exit_code(result) -> int:
    return int(
        getattr(result, "status", None) in {"unavailable", "error"}
    )


def main(cli_args=None) -> int:
    args, parser, arg_groups, sensitive_information = parse_generation_args(cli_args)
    result = asyncio.run(
        async_dispatch_generation_handler(
            args, parser, arg_groups, sensitive_information
        )
    )
    return generation_result_exit_code(result)


if __name__ == "__main__":
    raise SystemExit(main())
