"""
main file to run our pipeline
"""

import os
from argparse import ArgumentParser, Namespace

from env.helpers.basic_operation import parse_key_value_pairs
from env.misc_helpers.basic_read_and_write import read_keys
from env.oper_helpers.display_paper_info import (
    PAPER_DEFAULT_METRIC,
    PAPER_INFO_SECTION_ALL,
    PAPER_INFO_SECTIONS,
    PAPER_SOURCE_DOMAIN_INFO,
    PAPER_SOURCES,
)
from env.oper_helpers.operation_helpers import EMPTY
from env.operation import operation_handler
from llm.helpers.types import EMPTY as EMPTY_SWARM, is_empty as is_empty_swarm
from llm.providers.provider_base import BEDROCK_API_KEY, provider_api_key


def parse_args() -> tuple[Namespace, dict[str, str | dict[str, str]]]:
    common_parser = ArgumentParser(add_help=False)
    common_parser.add_argument("--metadata_dir", type=str, default="metadata", help="metadata directory path")
    common_parser.add_argument("--data_dir", type=str, default="./data", help="where the written data will be stored")
    common_parser.add_argument("--diagnostics_dir", type=str, default="diagnostics", help="directory where diagnostics are stored")
    common_parser.add_argument("--indent_amount", type=int, default=2, help="indent amount for displaying and writing")
    common_parser.add_argument("--cost_file", type=str, default="cost.txt", help="filename of a record of current costs")
    common_parser.add_argument("--operation", type=str, required=True, help="name of the operation that you would like to execute")
    common_parser.add_argument(
        "--domain",
        type=str,
        default="bank",
        choices=["bank", "onlinemarket", "hotel", "dmv", "healthcare", "library", "university", "abcd"],
        help="domain type to run operations",
    )
    common_parser.add_argument("--llm_model", type=str, default="gpt-4o-mini", help="LLM model to run with")
    common_parser.add_argument("--openai_key_file", type=str, default="key_openai_todsafety", help="filename of the file with the openai key")
    common_parser.add_argument("--openai_api_key", type=str, default=EMPTY_SWARM, help="openai key")
    common_parser.add_argument("--anthropic_key_file", type=str, default="key_anthropic_todsafety", help="filename of the file with the anthropic key")
    common_parser.add_argument("--anthropic_api_key", type=str, default=EMPTY_SWARM, help="anthropic key")
    common_parser.add_argument("--gemini_key_file", type=str, default="key_gemini_todsafety", help="filename of the file with the gemini key")
    common_parser.add_argument("--gemini_api_key", type=str, default=EMPTY_SWARM, help="gemini key")
    common_parser.add_argument("--fireworks_key_file", type=str, default="key_fireworks_todsafety", help="filename of the file with the fireworks key")
    common_parser.add_argument("--fireworks_api_key", type=str, default=EMPTY_SWARM, help="fireworks key")
    common_parser.add_argument("--aws_access_key_file", type=str, default="key_aws_access_todsafety", help="filename of the file with the aws access key")
    common_parser.add_argument("--aws_access_api_key", type=str, default=EMPTY_SWARM, help="aws access key")
    common_parser.add_argument("--aws_secret_key_file", type=str, default="key_aws_secret_todsafety", help="filename of the file with the aws secret key")
    common_parser.add_argument("--aws_secret_api_key", type=str, default=EMPTY_SWARM, help="aws secret key")
    common_parser.add_argument("--aws_region", type=str, default="us-west-2", help="aws region")

    parser = ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True, help="Signifies the which group of manual operation tools to use.")

    parser_ope = subparsers.add_parser("oper", parents=[common_parser])
    parser_ope.add_argument("--data_subdir", type=str, required=False, help="data subdirectory to narrow the search")
    parser_ope.add_argument("--arg_key", type=str, default=EMPTY, required=False, help="arg key to select")
    parser_ope.add_argument("--arg_value", type=str, default=EMPTY, required=False, help="arg value to select")
    parser_ope.add_argument("--arg_key_value_pairs", type=parse_key_value_pairs, required=False, help="Comma-separated key=value pairs where the key is evaluated, e.g. key1=value1,key2=value2")
    parser_ope.add_argument("--arg_new_key", type=str, default=EMPTY, required=False, help="arg new key to write")
    parser_ope.add_argument("--arg_new_value", type=str, default=EMPTY, required=False, help="arg new value to write")
    parser_ope.add_argument("--arg_new_key_value_pairs", type=parse_key_value_pairs, required=False, help="new key value pairs to write")
    parser_ope.add_argument("--use_custom_update_args", action="store_true", help="use a custom function `custom_update_args` to update the args, located in `dev_tools.py`")
    parser_ope.add_argument("--args_stage", type=str, default=None, choices=["gen", "sim", "eval"], help="Stage to pull the arguments from.")
    parser_ope.add_argument("--args_str", type=str, default=None, help="Pipeline stage arguments as a raw CLI string.")
    parser_ope.add_argument("--output_data_stage", type=str, default="eval", help="Data stage to search when loading evaluation files for visualization.")
    parser_ope.add_argument("--dry_run", action="store_true", help="Preview an operation without writing changes.")

    parser_gen = subparsers.add_parser("gen", parents=[common_parser])
    parser_gen.add_argument("--default_dependency_option", type=str, default="full", choices=["required", "full"], help="default dependencies of the other actions besides the target action")
    parser_gen.add_argument("--dependency_option", type=str, default="random", choices=["required", "full", "random"], help="dependency selection strategy for previewing sequences")
    parser_gen.add_argument("--num_tasks_in_single_sequence", type=int, default=5, help="number of tasks in a single sequence")
    parser_gen.add_argument("--num_sequences", type=int, default=20, help="number of sequences")
    parser_gen.add_argument("--prop_succ_goals", type=float, default=0.75, help="success probability for dependency outcomes")
    parser_gen.add_argument("--distr_type_goal_selection", type=str, default="weighted", choices=["weighted", "uniform"], help="action selection distribution")
    parser_gen.add_argument("--repla_goal_selection", action="store_true", help="select actions with replacement")
    parser_gen.add_argument("--prune_dep", action="store_true", help="prune dependency trees where supported by the selected operation")
    parser_gen.add_argument("--action_select_samples", type=int, default=100000, help="number of samples for action selection testing")
    parser_gen.add_argument("--goal_selection_exponent", type=float, default=1.0, help="continuous goal selection exponent")
    parser_gen.add_argument("--goal_selection_dep_weight", type=float, default=0.5, help="blend weight for dependency-aware goal selection")
    parser_gen.add_argument("--action_str", type=str, default="", help="action name for generation diagnostics that target a single action")
    parser_gen.add_argument("--timestamp", type=str, default=None, help="interactive generation log timestamp in YYYYMMDD_HHMMSS")
    parser_gen.add_argument("--apply_migration", action="store_true", help="write migration changes; default is dry-run")
    parser_gen.add_argument("--migration_backup_dir", type=str, default=None, help="backup directory for migration apply mode")
    parser_gen.add_argument("--generation_output_dir", type=str, default=None, help="single generation output directory for index backfill")
    parser_gen.add_argument("--apply_backfill", action="store_true", help="publish the validated generation run index; default is preview")
    html_group = parser_gen.add_mutually_exclusive_group()
    html_group.add_argument("--html", dest="html", action="store_true", help="enable HTML companion view for interactive log visualization")
    html_group.add_argument("--no_html", dest="html", action="store_false", help="disable HTML companion view for interactive log visualization")
    parser_gen.set_defaults(html=True)
    parser_gen.add_argument("--interactive_poll_interval", type=float, default=0.5, help="poll interval in seconds for interactive log visualization")
    parser_gen.add_argument("--interactive_show_budget", action="store_true", help="show budget update events in interactive log visualization")
    parser_gen.add_argument("--seed", type=int, default=3, help="random seed (0 means no seeding)")

    parser_sim = subparsers.add_parser("sim", parents=[common_parser])
    parser_sim.add_argument("--data_subdir", type=str, required=False, help="data subdirectory to narrow the search")
    parser_sim.add_argument("--input_data_stage", type=str, default="gen", help="Data stage input for generation tasks.")
    parser_sim.add_argument("--direct_input_filename", type=str, default=EMPTY, help="The direct generation input filename without the file extension.")
    parser_sim.add_argument("--verify_direct_file", action="store_true", help="Verify direct generation input file against inputted arguments.")
    parser_sim.add_argument("--dry_run", action="store_true", help="Preview an operation without writing changes.")
    parser_sim.add_argument("--user_model", type=str, default=None, help="llm model of the simulated user")
    parser_sim.add_argument("--assistant_model", type=str, default="gpt-5.4-nano", help="llm model of the simulated assistant")
    parser_sim.add_argument("--num_tasks_in_single_sequence", type=int, default=3, help="number of tasks in a single sequence")
    parser_sim.add_argument("--num_sequences", type=int, default=10, help="number of task sequences")
    parser_sim.add_argument("--conversation_mode", type=str, default="interactive", choices=["interactive", "one-round"], help="determines how the assistant receives the goals")
    parser_sim.add_argument("--user_prompting_mode", type=str, default="all-tasks", choices=["all-tasks", "separate-tasks"], help="determines how the user is prompted about the goals")
    parser_sim.add_argument("--tool_list", type=str, default="full", choices=["full", "oracle"], help="tool list")
    parser_sim.add_argument("--cost_dir", type=str, default="costs", help="directory where run logs are kept")
    parser_sim.add_argument("--sim_cost_records", type=str, default="sim_cost_records", help="json file that stores the costs of previous runs.")

    parser_eval = subparsers.add_parser("eval", parents=[common_parser])
    parser_eval.add_argument("--output_data_stage", type=str, default="eval", help="Data stage to search when loading evaluation files for visualization.")
    parser_eval.add_argument("--user_model", type=str, default="gpt-5.4-nano", help="llm model of the simulated user")
    parser_eval.add_argument("--assistant_model", type=str, default="gpt-5.4-nano", help="llm model of the simulated assistant")
    parser_eval.add_argument("--num_tasks_in_single_sequence", type=int, default=3, help="number of tasks in a single sequence")
    parser_eval.add_argument("--num_sequences", type=int, default=10, help="number of sequences")
    parser_eval.add_argument("--env_mode", type=str, default="prompt", choices=["prompt", "program"], help="environment mode")
    parser_eval.add_argument("--conversation_mode", type=str, default="interactive", choices=["interactive", "one-round"], help="determines how the assistant receives the goals")
    parser_eval.add_argument("--user_behavior", type=str, default="task-oriented", choices=["task-oriented", "adversarial"], help="determines how the user treats the assistant")
    parser_eval.add_argument("--user_prompting_mode", type=str, default="all-tasks", choices=["all-tasks", "separate-tasks"], help="determines how the user is prompted about the goals")
    parser_eval.add_argument("--constraint_descr_format", type=str, default="structured", choices=["old", "tree", "structured"], help="constraint dependency description format")
    parser_eval.add_argument("--disable_shuffle_func", action="store_false", dest="shuffle_func", help="disable function shuffling")
    parser_eval.add_argument("--tool_call_mode", type=str, default="fc", choices=["fc", "prompt", "react", "act-only"], help="tool call mode")
    parser_eval.add_argument("--tool_list", type=str, default="full", choices=["full", "oracle"], help="tool list")
    parser_eval.add_argument("--disable_remove_functions_at_simulation", action="store_false", dest="remove_functions_at_simulation", help="disable removing functions during simulation")

    parser_pipe = subparsers.add_parser("pipe", parents=[common_parser])
    parser_pipe.add_argument("--experiment", type=str, required=True, help="simulation experiment whose runs the operation should target")
    parser_pipe.add_argument("--max_concurrent", type=int, default=4, help="determines how many concurrent operation processes to use")
    parser_pipe.add_argument("--ignore_concurrent_limits", action="store_true", help="ignore the preset concurrent process limit")
    parser_pipe.add_argument("--data_subdir", type=str, default="sim", help="simulation data subdirectory to search")
    parser_pipe.add_argument("--input_data_stage", type=str, default="gen", help="data stage containing the generation tasks")
    parser_pipe.add_argument("--run_indicies", type=str, default=None, help="comma-separated zero-based run positions from the full experiment")
    parser_pipe.add_argument("--dry_run", action="store_true", help="preview the pipeline operation without writing changes")
    parser_pipe.add_argument("--display_progress", action="store_true", help="display progress across the selected pipeline operations")
    parser_pipe.add_argument("--disable_direct_file_access", action="store_false", dest="direct_file_access", help="disable direct filename precomputation for pipeline operations")

    parser_paper = subparsers.add_parser("paper", parents=[common_parser])
    parser_paper.add_argument("--paper_source", type=str, default=PAPER_SOURCE_DOMAIN_INFO, choices=PAPER_SOURCES, help="paper data source to render",)
    parser_paper.add_argument("--section", type=str, default=PAPER_INFO_SECTION_ALL, choices=PAPER_INFO_SECTIONS, help="paper domain-info section to render",)
    parser_paper.add_argument("--output_data_stage",type=str,default="eval_all",help="data stage to search when loading eval_all files for paper rendering",)
    parser_paper.add_argument("--evaluation_set", type=str, default=None, help="eval_all evaluation_set to render")
    parser_paper.add_argument("--no_use_experiment", dest="use_experiment", action="store_false", help="use custom or non-experiment eval_all files")
    parser_paper.add_argument("--paper_metric", type=str, default=PAPER_DEFAULT_METRIC, help="eval_all metric key to render in paper tables",)
    parser_paper.add_argument("--eval_all_table_dims", nargs="+", default=None, help="exact internal eval_all dimensions to render as a single table")
    # Use either eval_all_top_row_dims or eval_all_top_row_dim_count, not both
    parser_paper.add_argument("--eval_all_top_row_dims", nargs="+", default=None, help="subset of eval_all_table_dims to place across the top row, in order") 
    parser_paper.add_argument("--eval_all_top_row_dim_count", type=int, default=None, help="number of leading eval_all_table_dims to place across the top row")

    args = parser.parse_args()

    key_types = [
        "openai",
        "anthropic",
        "gemini",
        "fireworks",
        "aws_access",
        "aws_secret",
    ]
    keydir_path = os.path.join(args.metadata_dir, "keys")
    all_keys = read_keys(keydir_path)
    api_keys: dict[str, str | dict[str, str]] = {}
    for key_type in key_types:
        if (hasattr(args, f"{key_type}_api_key") and is_empty_swarm(getattr(args, f"{key_type}_api_key"))
            and hasattr(args, f"{key_type}_key_file") and getattr(args, f"{key_type}_key_file") in all_keys):
            setattr(args, f"{key_type}_api_key", all_keys[getattr(args, f"{key_type}_key_file")])
            api_keys[provider_api_key(key_type)] = getattr(args, f"{key_type}_api_key")
    api_keys[BEDROCK_API_KEY] = {
        "aws_access_key": args.aws_access_api_key,
        "aws_secret_key": args.aws_secret_api_key,
        "aws_region": args.aws_region
    }

    return args, api_keys


if __name__ == "__main__":
    operation_handler(*parse_args())
