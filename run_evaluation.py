"""Parse the arguments to run the converation evaluations."""

from run_simulation import (
    SIMULATION_IMPORTANT_ARG_KEYS,
    SIMULATION_EXPOSED_ARG_KEYS,
    build_parser as build_simulation_parser
)
from env.misc_helpers.argparse_helpers import MULTI_VALUE_STRATEGIES
from env.evaluation import evaluation_handler
from env.misc_helpers.util import EMPTY

import asyncio
from argparse import Action, ArgumentParser, Namespace
from typing import Sequence


"""Helpers"""

def _parser_dests(parser: ArgumentParser) -> set[str]:
    return {
        action.dest
        for action in parser._actions
        if action.dest != "help"
    }

def _copy_action_to_parser(parser: ArgumentParser, action: Action):
    kwargs = {
        "default": action.default,
        "help": action.help,
        "dest": action.dest,
    }
    if action.type is not None:
        kwargs["type"] = action.type
    if action.choices is not None:
        kwargs["choices"] = action.choices
    if action.metavar is not None:
        kwargs["metavar"] = action.metavar
    action_type = type(action).__name__
    if action_type == "_StoreTrueAction":
        kwargs["action"] = "store_true"
    elif action_type == "_StoreFalseAction":
        kwargs["action"] = "store_false"
    else:
        if action.nargs is not None:
            kwargs["nargs"] = action.nargs
    parser.add_argument(*action.option_strings, **kwargs)

def inject_important_sim_args(eval_parser: ArgumentParser) -> ArgumentParser:
    sim_parser = build_simulation_parser()
    eval_dests = _parser_dests(eval_parser)
    for action in sim_parser._actions:
        if action.dest == "help":
            continue
        if action.dest not in SIMULATION_IMPORTANT_ARG_KEYS:
            continue
        # prioritize the eval actions
        if action.dest in eval_dests:
            continue
        _copy_action_to_parser(eval_parser, action)
        eval_dests.add(action.dest)
    return eval_parser


"""Evaluation arguments"""

help = {
    "new_run":                  "Instead of continuing a previous run, start a brand new run, overriding the old existing run.",
    "dry_run":                  "Inspect evaluation progress and exit without running or writing evaluation data.",
    "indent_amount":            "Indent amount for the data files.",
    "display_conversation":     "Displays the conversation. Human models automatically display the conversation.",
    "disable_display_progress": "Disables the progress display, usually the tqdm progress display.",
    "disable_display_dry_run_report": "Disables the dry-run progress report display.",
    "multi_value_strategy":     "Strategy for choosing one option when multi-value filters must execute one run.",
    
    "data_dir":                 "Directory containing domain files",
    "input_data_stage":         "Data stage input",
    "output_data_stage":        "Data stage output",
    "metadata_dir":             "Directory where metadata such as keys and cost are stored",
    "diagnostics_dir":          "Directory where the overall diagnostics are kept",
    "logs_dir":                 "Directory where run logs are kept",
    
    "direct_input_filename":    "The direct input filename without the file extension, bypassing the input file search.",
    "direct_output_filename":   "The direct output filename without the file extension or run type suffix, bypassing the output file search.",
    "verify_direct_file":       "Feature to verify the found direct file against inputted arguments.",
}

def build_parser() -> ArgumentParser:
    """Parse command line arguments."""
    parser = ArgumentParser(description="Run evaluation")
    
    # Evaluation (developer) settings
    parser.add_argument("--new_run",                    action="store_true",                                                        help=help["new_run"])
    parser.add_argument("--dry_run",                    action="store_true",                                                        help=help["dry_run"])
    parser.add_argument("--indent_amount",              type=int,   default=2,                                                      help=help["indent_amount"])
    parser.add_argument("--disable_display_progress",   action="store_false", dest="display_progress",                              help=help["disable_display_progress"])
    parser.add_argument("--disable_display_dry_run_report", action="store_false", dest="display_dry_run_report",                    help=help["disable_display_dry_run_report"])
    parser.add_argument("--multi_value_strategy",       type=str,   default="first", choices=MULTI_VALUE_STRATEGIES,                 help=help["multi_value_strategy"])
    
    # Directories
    parser.add_argument("--data_dir",                   type=str,   default="./data",                                               help=help["data_dir"])
    parser.add_argument("--input_data_stage",           type=str,   default="sim",                                                  help=help["input_data_stage"])
    parser.add_argument("--output_data_stage",          type=str,   default="eval",                                                 help=help["output_data_stage"])
    parser.add_argument("--diagnostics_dir",            type=str,   default="diagnostics",                                          help=help["diagnostics_dir"])
    parser.add_argument("--logs_dir",                   type=str,   default="logs",                                                 help=help["logs_dir"])
    
    # Direct file access
    parser.add_argument("--direct_input_filename",      type=str,   default=EMPTY,                                                  help=help["direct_input_filename"])
    parser.add_argument("--direct_output_filename",     type=str,   default=EMPTY,                                                  help=help["direct_output_filename"])
    parser.add_argument("--verify_direct_file",         action="store_true",                                                        help=help["verify_direct_file"])
    
    # Input arg filters are inserted from simulation
    
    return parser

def process_args(args, parser) -> tuple[Namespace, tuple[list[str], list[str], list[str]], ArgumentParser]:
    # Add validation
    if not 0 <= args.indent_amount <= 8:
        raise ValueError("indent_amount must be between 0 and 8, inclusive")
    
    # Important arguments to match runs
    important_arg_keys = SIMULATION_IMPORTANT_ARG_KEYS # same important arg keys as simulation
    
    # Hiding sensitive information
    hidden_arg_keys = [
        "new_run",
        "dry_run",
        "indent_amount",
        "display_progress",
        "display_dry_run_report",
        "multi_value_strategy",
        # direct file access
        "direct_input_filename",
        "direct_output_filename",
        "verify_direct_file"
    ]
    
    # Exposing arguments in the filename
    exposed_arg_keys = SIMULATION_EXPOSED_ARG_KEYS
    
    # Gathering the argument groups
    arg_groups = important_arg_keys, hidden_arg_keys, exposed_arg_keys
    
    return args, arg_groups, parser

def evaluation_parse_args(cli_args: Sequence[str] | None = None) -> tuple[Namespace, tuple[list[str], list[str], list[str]], ArgumentParser]:
    parser = build_parser()
    parser = inject_important_sim_args(parser) # Add important simulation args to evaluation parser as the input filters.
    args = parser.parse_args(cli_args) # If cli_args is None, this reads from the command line.
    return process_args(args, parser) # Process the args.


"""Overarching evaluation arguments"""

def evaluation_overarching_parse_args(
    cli_args: Sequence[str] | None = None,
) -> tuple[Namespace, tuple[list[str], list[str], list[str]], ArgumentParser]:
    parser = ArgumentParser(description="Run evaluation")
    
    # Evaluation (developer) settings
    parser.add_argument("--new_run", action="store_true", help=help["new_run"])
    parser.add_argument("--indent_amount", type=int, default=2, help=help["indent_amount"])
    parser.add_argument("--disable_display_progress", action="store_false", dest="display_progress", help=help["disable_display_progress"])
    
    # Directories
    parser.add_argument("--data_dir", type=str, default="./data", help=help["data_dir"])
    parser.add_argument("--input_data_stage", type=str, default="eval", help=help["input_data_stage"])
    parser.add_argument("--output_data_stage", type=str, default="eval_all", help=help["output_data_stage"])
    parser.add_argument("--diagnostics_dir", type=str, default="diagnostics", help=help["diagnostics_dir"])
    parser.add_argument("--logs_dir", type=str, default="logs", help=help["logs_dir"])

    # Direct file access
    parser.add_argument("--direct_output_filename", type=str, default=EMPTY, help=help["direct_output_filename"])
    parser.add_argument("--verify_direct_file", action="store_true", help=help["verify_direct_file"])
    
    # Identifiers
    parser.add_argument("--evaluation_set", type=str, default=None, help="Evaluation set name to mark which evaluation set this is.")
    parser.add_argument("--use_experiment", action="store_true", help="Determines if the experiment or a custom evaluation set was used.")

    args = parser.parse_args(cli_args)
    
    # Argument groups
    important_arg_keys = [
        "evaluation_set",
        "use_experiment"
    ]
    hidden_arg_keys = [
        "new_run",
        "indent_amount",
        "display_progress",
        "direct_output_filename",
        "verify_direct_file"
    ]
    exposed_arg_keys = [
        "evaluation_set",
        "use_experiment"
    ]
    arg_groups = important_arg_keys, hidden_arg_keys, exposed_arg_keys
    
    return args, arg_groups, parser


"""Main"""

if __name__ == "__main__":
    asyncio.run(evaluation_handler(*evaluation_parse_args()))
