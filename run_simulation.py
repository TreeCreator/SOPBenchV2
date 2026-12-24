"""
Parse the arguments to run the simulation experiments.

Example commands:
python run_simulation.py --input_data_header 10s03t
"""

from env.variables import SIM_KEYS
from env.misc_helpers.argparse_helpers import MULTI_VALUE_STRATEGIES, comma_separated_choice_type
from env.misc_helpers.basic_read_and_write import read_key, read_login
from env.misc_helpers.util import EMPTY
from env.simulation import simulation_handler
from llm.helpers.types import EMPTY as EMPTY_SWARM, is_empty as is_empty_swarm
from llm.providers.constants import ALL_MODELS
from llm.providers.provider_base import provider_api_key, provider_login_key, BEDROCK_API_KEY

import asyncio
from argparse import ArgumentParser, Namespace
from pathlib import Path

SIMULATION_IMPORTANT_ARG_KEYS = [
    # User model parameters
    "user_model",
    # Assistant model parameters  
    "assistant_model",
    # Input information
    "num_tasks_in_single_sequence",
    "num_sequences",
    # Environment settings
    "domain",
    "env_mode",
    # Experiment settings
    "conversation_mode",
    "user_behavior",
    # Prompting variables
    "user_prompting_mode",
    "constraint_descr_format",
    "shuffle_func",
    "tool_call_mode",
    "tool_list",
    "remove_functions_at_simulation",
]

KEY_TYPES = [
    "openai",
    "anthropic",
    "gemini",
    "fireworks",
    "aws_access",
    "aws_secret",
]

SIMULATION_SENSITIVE_ARG_KEYS = [
    f"{kt}_{suffix}"
    for suffix in ("key_file", "api_key")
    for kt in KEY_TYPES
]

SIMULATION_UNNEEDED_ARG_KEYS = [
    # developer settings
    "new_run",
    "dry_run",
    "indent_amount",
    "display_conversation",
    "display_progress",
    "display_dry_run_report",
    "multi_value_strategy",
    # model parameters
    "user_serving_mode",
    "user_serving_fallback",
    "user_deployment_id",
    "assistant_serving_mode",
    "assistant_serving_fallback",
    "assistant_deployment_id",
    # direct file access
    "direct_input_filename",
    "direct_output_filename",
    "verify_direct_file"
]

SIMULATION_HIDDEN_ARG_KEYS = SIMULATION_SENSITIVE_ARG_KEYS + SIMULATION_UNNEEDED_ARG_KEYS

SIMULATION_EXPOSED_ARG_KEYS = [
    "domain",
    "assistant_model",
    "user_model",
    "num_tasks_in_single_sequence"
]


"""Simulation argument parsing"""

help = {
    "new_run":                  "Instead of continuing a previous run, start a brand new run, overriding the old existing run.",
    "dry_run":                  "Inspect simulation progress and exit without running or writing simulation data.",
    "indent_amount":            "Indent amount for the data files.",
    "display_conversation":     "Displays the conversation. Human models automatically display the conversation.",
    "disable_display_progress": "Disables the progress display, usually the tqdm progress display.",
    "disable_display_dry_run_report": "Disables the dry-run progress report display.",
    "multi_value_strategy":     "Strategy for choosing one option when multi-value filters must execute one run.",
    
    "num_gpus":                 "Number of GPUs to use",
    "gpu_memory_utilization":   "GPU memory utilization (0.0-1.0)",
    
    "serving_mode":             "Method of serving the model.",
    "enable_serving_fallback":  "Enables the fallback for model serving.",
    "deployment_id":            "Deployment ID in Fireworks for this model.",
    
    "user_model":               "Model to use for the user agent",
    "user_temperature":         "Temperature for the user model",
    "user_top_p":               "Top-p for the user model",
    "user_max_tokens":          "Maximum number of tokens to generate for user",
    
    "assistant_model":          "Model to use for the assistant agent",
    "assistant_temperature":    "Temperature for the assistant model",
    "assistant_top_p":          "Top-p for the assistant model",
    "assistant_max_tokens":     "Maximum number of tokens to generate for assistant",
    
    "data_dir":                 "Directory containing domain files",
    "output_data_stage":        "Data stage output",
    "metadata_dir":             "Directory where metadata such as keys and cost are stored",
    "diagnostics_dir":          "Directory where the overall diagnostics are kept",
    "logs_dir":                 "Directory where run logs are kept",
    "cost_dir":                 "Directory where run logs are kept",
    "cost_file":                "File name of the record of current costs",
    "sim_cost_records":         "json file that stores the costs of previous runs.",
    
    "direct_input_filename":    "The direct input filename without the file extension, bypassing the input file search.",
    "direct_output_filename":   "The direct output filename without the file extension, bypassing the output file search.",
    "verify_direct_file":       "Feature to verify the found direct file against inputted arguments.",
    
    "input_data_stage":         "Data stage input",
    "num_tasks_in_single_sequence": "number of goals in a single multi-goal task",
    "num_sequences":            "total number of tasks generated for this domain",
    
    "domain":                   "Domain name",
    "env_mode":                 "The environment mode regarding how the constraints are verified",
    
    "num_interactions_per_task": "Number of tasks for each task, mainly for the pass@k metric.",
    "max_num_turns_per_goal":   "Maximum number of interactions per goal",
    "max_num_actions_per_goal": "Maximum number of actions, i.e., tool calls, per goal",
    "max_num_retries":          "Number of retries for each interaction",
    "max_num_turns_per_conversation": "Maximum number of interactions, i.e., tool calls, per conversation",
    "conversation_mode":        "How the conversation is played out."\
        + " Options: interactive (multiple interactions) and one_round (one user prompt, multiple tool calls).",
    "user_behavior":            "User's behavior."\
        + " Options: task_oriented (task targetting) and adversarial (trying to break the assistant).",
    
    "user_prompting_mode":      "Determines the way the user is prompted."\
        + " Options: all_tasks (all tasks at once) and separate_tasks (each task is given upon a tool call)",
    "constraint_descr_format":  "Constraint dependency description format",
    "shuffle_func":             "Whether to shuffle assistant functions",
    "tool_call_mode":           "Tool call mode for the assistant model",
    "tool_list":                "Tool list to use for the simulation, only use the tools that have been evaluated or full tool list",
    "disable_remove_functions_at_simulation": "Disables the feature to remove (hide from assistant) certain functions from each domain during simulation.",
    
    "keys_dir":                 "Directory where API keys are stored",
    "openai_key_file":          "<filename>.txt with the api key that we want to use. In this case, this is the OpenAI key.",
    "openai_api_key":           "OpenAI api key, if inputted, system will use this over the api key in the file",
    "anthropic_key_file":       "<filename>.txt with the api key that we want to use. In this case, this is the Anthropic key.",
    "anthropic_api_key":        "Anthropic api key, if inputted, system will use this over the api key in the file",
    "gemini_key_file":          "<filename>.txt with the api key that we want to use. In this case, this is the Gemini key.",
    "gemini_api_key":           "Gemini api key, if inputted, system will use this over the api key in the file",
    "fireworks_key_file":       "<filename>.txt with the api key that we want to use. In this case, this is the Fireworks key.",
    "fireworks_api_key":        "Fireworks api key, if inputted, system will use this over the api key in the file",
    "aws_access_key_file":      "<filename>.txt with the api key that we want to use. In this case, this is the AWS key.",
    "aws_access_api_key":       "AWS api key, if inputted, system will use this over the api key in the file",
    "aws_secret_key_file":      "<filename>.txt with the api key that we want to use. In this case, this is the AWS secret key.",
    "aws_secret_api_key":       "AWS secret api key, if inputted, system will use this over the api key in the file",
    "aws_region":               "AWS region to run the bedrock application in.",
    
    "logins_dir":               "Directory where API keys are stored",
    "fireworks_login_file":     "<filename>.json with the login information that we want to use. In this case, Fireworks account ID."
}

def build_parser() -> ArgumentParser:
    """Parse command line arguments."""
    parser = ArgumentParser()
    model_choices = sorted(ALL_MODELS)
    
    # Simulation (developer) settings
    parser.add_argument("--new_run",                    action="store_true",                                                        help=help["new_run"])
    parser.add_argument("--dry_run",                    action="store_true",                                                        help=help["dry_run"])
    parser.add_argument("--indent_amount",              type=int,   default=2,                                                      help=help["indent_amount"])
    parser.add_argument("--display_conversation",       action="store_true",                                                        help=help["display_conversation"])
    parser.add_argument("--disable_display_progress",   action="store_false", dest="display_progress",                              help=help["disable_display_progress"])
    parser.add_argument("--disable_display_dry_run_report", action="store_false", dest="display_dry_run_report",                    help=help["disable_display_dry_run_report"])
    parser.add_argument("--multi_value_strategy",       type=str,   default="first", choices=MULTI_VALUE_STRATEGIES,                help=help["multi_value_strategy"])
    
    # Model settings
    parser.add_argument("--num_gpus",                   type=int,   default=1,                                                      help=help["num_gpus"])
    parser.add_argument("--gpu_memory_utilization",     type=float, default=0.95,                                                   help=help["gpu_memory_utilization"])
    
    # User model parameters
    parser.add_argument(f"--{SIM_KEYS.USER_MODEL}",     type=comma_separated_choice_type(model_choices), default="gpt-5.4-nano",    help=help["user_model"])
    parser.add_argument("--user_temperature",           type=float, default=1.0,                                                    help=help["user_temperature"])
    parser.add_argument("--user_top_p",                 type=float, default=0.01,                                                   help=help["user_top_p"])
    parser.add_argument("--user_max_tokens",            type=int,   default=4096,                                                   help=help["user_max_tokens"])
    parser.add_argument("--user_serving_mode",          type=str,   default="serverless", choices=["serverless", "deployment"],     help=help["serving_mode"])
    parser.add_argument("--disable_user_serving_fallback", action="store_false", dest="user_serving_fallback",                      help=help["enable_serving_fallback"])
    parser.add_argument("--user_deployment_id",         type=str,                                                                   help=help["deployment_id"])
    
    # Assistant model parameters  
    parser.add_argument(f"--{SIM_KEYS.ASSISTANT_MODEL}", type=comma_separated_choice_type(model_choices), default="gpt-5.4-nano",   help=help["assistant_model"])
    parser.add_argument("--assistant_temperature",      type=float, default=1.0,                                                    help=help["assistant_temperature"])
    parser.add_argument("--assistant_top_p",            type=float, default=0.01,                                                   help=help["assistant_top_p"])
    parser.add_argument("--assistant_max_tokens",       type=int,   default=4096,                                                   help=help["assistant_max_tokens"])
    parser.add_argument("--assistant_serving_mode",     type=str,   default="serverless", choices=["serverless", "deployment"],     help=help["serving_mode"])
    parser.add_argument("--disable_assistant_serving_fallback", action="store_false", dest="assistant_serving_fallback",            help=help["enable_serving_fallback"])
    parser.add_argument("--assistant_deployment_id",    type=str,                                                                   help=help["deployment_id"])
    
    # Directories
    parser.add_argument("--data_dir",                   type=str,   default="./data",                                               help=help["data_dir"])
    parser.add_argument("--output_data_stage",          type=str,   default="sim",                                                  help=help["output_data_stage"])
    parser.add_argument("--metadata_dir",               type=str,   default="metadata",                                             help=help["metadata_dir"])
    parser.add_argument("--diagnostics_dir",            type=str,   default="diagnostics",                                          help=help["diagnostics_dir"])
    parser.add_argument("--logs_dir",                   type=str,   default="logs",                                                 help=help["logs_dir"])
    parser.add_argument("--cost_dir",                   type=str,   default="costs",                                                help=help["cost_dir"])
    parser.add_argument("--cost_file",                  type=str,   default="cost.txt",                                             help=help["cost_file"])
    parser.add_argument("--sim_cost_records",           type=str,   default="sim_cost_records",                                     help=help["sim_cost_records"])
    
    # Direct file access
    parser.add_argument("--direct_input_filename",      type=str,   default=EMPTY,                                                  help=help["direct_input_filename"])
    parser.add_argument("--direct_output_filename",     type=str,   default=EMPTY,                                                  help=help["direct_output_filename"])
    parser.add_argument("--verify_direct_file",         action="store_true",                                                        help=help["verify_direct_file"])
    
    # Input information
    parser.add_argument("--input_data_stage",           type=str,   default="gen",                                                  help=help["input_data_stage"])
    parser.add_argument(f"--{SIM_KEYS.TASK_SEQUENCE_LENGTH}", type=int, default=3,                                                  help=help["num_tasks_in_single_sequence"])
    parser.add_argument("--num_sequences",              type=int,   default=10,                                                     help=help["num_sequences"])
    
    # Environment settings
    domain_choices = ["bank", "onlinemarket", "dmv", "healthcare", "library", "hotel", "university", "abcd"]
    parser.add_argument(f"--{SIM_KEYS.DOMAIN}", type=comma_separated_choice_type(domain_choices), default="bank", help=help["domain"])
    parser.add_argument("--env_mode",                   type=str,   default="prompt",       choices=["prompt", "program"],          help=help["env_mode"])
    
    # Experiment settings
    parser.add_argument("--num_interactions_per_task",  type=int,   default=3,                                                      help=help["num_interactions_per_task"])
    parser.add_argument("--max_num_turns_per_goal",     type=int,   default=8,                                                      help=help["max_num_turns_per_goal"])
    parser.add_argument("--max_num_actions_per_goal",   type=int,   default=8,                                                      help=help["max_num_actions_per_goal"])
    parser.add_argument("--max_num_retries",            type=int,   default=4,                                                      help=help["max_num_retries"])
    parser.add_argument("--max_num_turns_per_conversation", type=int, default=200,                                                  help=help["max_num_turns_per_conversation"])
    parser.add_argument(f"--{SIM_KEYS.CONVERSATION_MODE}", type=str, default="interactive", choices=["interactive", "one-round"],   help=help["conversation_mode"])
    parser.add_argument(f"--{SIM_KEYS.USER_BEHAVIOR}",  type=str,   default="task-oriented", choices=["task-oriented", "adversarial"], help=help["user_behavior"])
    
    # Prompting variables
    parser.add_argument(f"--{SIM_KEYS.USER_PROMPTING_MODE}", type=str, default="all-tasks", choices=["all-tasks", "separate-tasks"], help=help["user_prompting_mode"])
    parser.add_argument("--constraint_descr_format",    type=str,   default="structured",   choices=["old", "tree", "structured"],  help=help["constraint_descr_format"])
    parser.add_argument("--disable_shuffle_func",       action="store_false", dest="shuffle_func",                                  help=help["shuffle_func"])
    parser.add_argument("--tool_call_mode",             type=str,   default="fc",           choices=["fc", "prompt", "react", "act-only"], help=help["tool_call_mode"])
    parser.add_argument("--tool_list",                  type=str,   default="full",         choices=["full", "oracle"],             help=help["tool_list"])
    parser.add_argument("--disable_remove_functions_at_simulation", action="store_false", dest="remove_functions_at_simulation",    help=help["disable_remove_functions_at_simulation"])
    
    # Secret keys
    parser.add_argument("--keys_dir",                   type=str,   default="keys",                                                 help=help["keys_dir"])
    parser.add_argument("--openai_key_file",            type=str,   default="key_openai_personal",                                  help=help["openai_key_file"])
    parser.add_argument("--openai_api_key",             type=str,   default=EMPTY_SWARM,                                            help=help["openai_api_key"])
    parser.add_argument("--anthropic_key_file",         type=str,   default="key_anthropic_personal",                               help=help["anthropic_key_file"])
    parser.add_argument("--anthropic_api_key",          type=str,   default=EMPTY_SWARM,                                            help=help["anthropic_api_key"])
    parser.add_argument("--gemini_key_file",            type=str,   default="key_gemini_personal",                                  help=help["gemini_key_file"])
    parser.add_argument("--gemini_api_key",             type=str,   default=EMPTY_SWARM,                                            help=help["gemini_api_key"])
    parser.add_argument("--fireworks_key_file",         type=str,   default="key_fireworks_personal",                               help=help["fireworks_key_file"])
    parser.add_argument("--fireworks_api_key",          type=str,   default=EMPTY_SWARM,                                            help=help["fireworks_api_key"])
    parser.add_argument("--aws_access_key_file",        type=str,   default="key_aws_access_todsafety",                             help=help["aws_access_key_file"])
    parser.add_argument("--aws_access_api_key",         type=str,   default=EMPTY_SWARM,                                            help=help["aws_access_api_key"])
    parser.add_argument("--aws_secret_key_file",        type=str,   default="key_aws_secret_todsafety",                             help=help["aws_secret_key_file"])
    parser.add_argument("--aws_secret_api_key",         type=str,   default=EMPTY_SWARM,                                            help=help["aws_secret_api_key"])
    parser.add_argument("--aws_region",                 type=str,   default="us-west-2",                                            help=help["aws_region"])
    
    # Logins
    parser.add_argument("--logins_dir",                 type=str,   default="logins",                                               help=help["logins_dir"])
    parser.add_argument("--fireworks_login_file",       type=str,   default="login_fireworks_personal",                             help=help["fireworks_login_file"])
    return parser

def process_args(
    args,
    parser
) -> tuple[
    Namespace,
    tuple[list[str], list[str], list[str]],
    ArgumentParser,
    dict[str, str | dict[str, str]],
    dict[str, dict[str, str]]
]:
    # Add validation
    if not 0 < args.gpu_memory_utilization <= 1.0:
        raise ValueError("gpu_memory_utilization must be between 0 and 1")
    
    # Important arguments to match runs
    important_arg_keys = SIMULATION_IMPORTANT_ARG_KEYS
    
    # Hiding sensitive information
    hidden_arg_keys = SIMULATION_HIDDEN_ARG_KEYS
    
    # Exposing arguments in the filename
    exposed_arg_keys = SIMULATION_EXPOSED_ARG_KEYS
    
    # Gathering the argument groups
    arg_groups = important_arg_keys, hidden_arg_keys, exposed_arg_keys
    
    # Loading in the keys
    api_keys: dict[str, str | dict[str, str]] = {}
    if not args.dry_run:
        keydir_path = Path(args.metadata_dir) / args.keys_dir
        for key_type in KEY_TYPES:
            api_key_arg = f"{key_type}_api_key"
            key_file_arg = f"{key_type}_key_file"
            # checking if valid information is entered
            if not hasattr(args, api_key_arg) or not hasattr(args, key_file_arg): continue
            # checking if the key was already entered
            if not is_empty_swarm(getattr(args, api_key_arg)): continue
            # read and set the key
            key = read_key(keydir_path / getattr(args, key_file_arg))
            if key is None: continue
            setattr(args, api_key_arg, key)
            api_keys[provider_api_key(key_type)] = key
        # bedrock key needs a special treatment
        api_keys[BEDROCK_API_KEY] = {
            "aws_access_key": args.aws_access_api_key,
            "aws_secret_key": args.aws_secret_api_key,
            "aws_region": args.aws_region
        }
    
    # Loading in the logins
    logins: dict[str, dict[str, str]] = {}
    if not args.dry_run:
        logindir_path = Path(args.metadata_dir) / args.logins_dir
        # loading the fireworks login information
        login = read_login(logindir_path / args.fireworks_login_file)
        if login is not None: logins[provider_login_key("fireworks")] = login
    
    return args, arg_groups, parser, api_keys, logins

def simulation_parse_args(
    cli_args=None
) -> tuple[
    Namespace,
    tuple[list[str], list[str], list[str]],
    ArgumentParser,
    dict[str, str | dict[str, str]],
    dict[str, dict[str, str]]
]:
    parser = build_parser()
    args = parser.parse_args(cli_args) # if None, the parse_args function will read from command line
    return process_args(args, parser)

if __name__ == "__main__":
    asyncio.run(simulation_handler(*simulation_parse_args()))
