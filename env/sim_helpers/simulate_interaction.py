"""Simulating the interaction"""

from env.helpers import get_dict_json_str, get_dict_str
from env.misc_helpers.logs_and_metrics import get_logger
from env.sim_helpers import gather_included_functions, task_initializer
from env.sim_helpers.task_prompts import asst_instruction_exit_conversation, asst_instruction_next_goal, trigger_action_must_be_tool_call, user_instruction_exit_conversation, user_instruction_next_goal
from env.variables import SIM_KEYS, gather_domain_assistant_info
from llm.agent import Agent
from llm.core import InteractionStateCode, Swarm
from llm.helpers.types import LLMUsage
from llm.helpers.util import function_to_json

import copy
from tqdm import tqdm
from typing import Any, Callable


"""Trigger actions"""

def next_goal():
    """
    Trigger action: progress to the next user goal.

    Call only after the current goal has been completed or clearly cannot continue,
    and after the user has received a visible result or blocker for that goal.

    This tool may be called with a short result/transition phrase, but not with
    a new request, task details, credentials, parameters, or assistant instructions.
    """
    return

def exit_conversation():
    """
    Trigger action: end the conversation.

    Call this only after all requested goals have been completed or clearly
    cannot continue. The call may include a short closing phrase, but it must
    not be combined with a pending or new user request.
    """
    return

def add_trigger_actions(
    user_agent_functions: list[Callable[..., Any] | dict[str, Any]],
    asst_agent_functions: list[Callable[..., Any] | dict[str, Any]],
    conversation_mode: str,
    user_prompting_mode: str
):
    """
    Add trigger actions to the appropriate agent function lists.

    This is a table for which modes have which functions
    (first bit is `next_goal`, second bit is `exit_conversation`, last bit is user or assistant):
    `user_prompting_mode` \\ `conversation_mode` | `interactive` | `one-round` |
    |-|-|-|
    | `separate-tasks` | 001 | 010 |
    | `all-tasks` | 101 | 110 |

    Args:
        user_agent_functions: Function list for the user agent.
        asst_agent_functions: Function list for the assistant agent.
        conversation_mode: Conversation mode, such as "interactive" or "one-round".
        user_prompting_mode: Prompting mode, such as "separate-tasks" or "all-tasks".
    """
    # assign the appropriate conversation controller
    agent_functions = []
    if conversation_mode == "interactive": agent_functions = user_agent_functions
    elif conversation_mode == "one-round": agent_functions = asst_agent_functions
    # allow the appropriate triggering actions
    if user_prompting_mode == "separate-tasks": agent_functions.append(function_to_json(next_goal))
    elif user_prompting_mode == "all-tasks": agent_functions.append(function_to_json(exit_conversation))

def add_trigger_actions_and_instructions(
    user_functions: list[Callable[..., Any] | dict[str, Any]],
    asst_functions: list[Callable[..., Any] | dict[str, Any]],
    user_instructions: str,
    asst_instructions: str,
    conversation_mode: str,
    user_prompting_mode: str
) -> tuple[list[Callable[..., Any] | dict[str, Any]], list[Callable[..., Any] | dict[str, Any]], str, str]:
    """Returns a copy of the functions and instructions with the appropriate added trigger action information."""
    # add the trigger actions
    user_functions = copy.deepcopy(user_functions)
    asst_functions = copy.deepcopy(asst_functions)
    add_trigger_actions(
        user_functions,
        asst_functions,
        conversation_mode,
        user_prompting_mode
    )
    # add the trigger action instructions
    if conversation_mode == "interactive":
        user_instructions += "\n\n"
        if user_prompting_mode == "separate-tasks":
            user_instructions += user_instruction_next_goal
        else:
            user_instructions += user_instruction_exit_conversation
        user_instructions += "\n\n" + trigger_action_must_be_tool_call
    elif conversation_mode == "one-round":
        asst_instructions += "\n\n"
        if user_prompting_mode == "separate-tasks":
            asst_instructions += asst_instruction_next_goal
        else:
            asst_instructions += asst_instruction_exit_conversation
        asst_instructions += "\n\n" + trigger_action_must_be_tool_call
    # return the information in a tuple
    return user_functions, asst_functions, user_instructions, asst_instructions


"""Core interaction function"""

async def simulate_interaction(
    domain_str: str,
    task_seq: dict,
    user_agent: Agent,
    asst_agent: Agent,
    agt_args: dict,
    env_args: dict,
    exp_args: dict,
    ppt_args: dict,
    *,
    pbar: tqdm | None = None,
    display_conversation: bool = False
) -> tuple[list[dict], dict, list[LLMUsage], InteractionStateCode]:
    """
    Simulates a single conversation of multiple goals in sequence.

    To initialize the task environment:
    - domain_system: the domain system to use in this simulation
    - user_instructions: the user instructions  
    - assistant_instructions: the assistant instructions
    - assistant_dependency_instructions: the assistant dependency instructions
    - task_information: the task information (to be used for future features)

    Args:
        domain_str (str): Domain string to denote the domain we are testing.
        task_seq (dict): The sequence of tasks passed in containing the task information.
            This includes the environmental variables and prompting variables.
        user_agent (Agent): The agent model of the user. Has not been prompted yet.
        asst_agent (Agent): The agent model of the assistant. Has not been prompted yet.
        agt_args (dict): The agent arguments.
        env_args (dict): The environment arguments.
        exp_args (dict): The experiment arguments.
        ppt_args (dict): The prompting arguments.

    Returns:
        dict: Results from the conversation. This includes:
            * task id
            * conversation history
            * final database
    """
    logger = get_logger()
    # needed domain information
    aid, ard, acd, cl, cd, cp = gather_domain_assistant_info(domain_str)
    # the environment variables
    task_seq = copy.deepcopy(task_seq)
    ad = task_seq[SIM_KEYS.ACTION_DEPENDENCIES]
    dp = task_seq[SIM_KEYS.DEPENDENCY_PARAMETERS]
    id = task_seq[SIM_KEYS.INITIAL_DATABASE]
    seq_seed = task_seq.get(SIM_KEYS.SEQ_SEED, domain_str)
    env_vars = (aid, ad, dp, id, seq_seed)
    # the prompting variables
    userprompt = task_seq[SIM_KEYS.SIMULATED_USER_PROMPT_LIST]
    oneround_userprompt = task_seq[SIM_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST]
    ppt_vars = (ad, userprompt, oneround_userprompt)
    # filter the included functions as needed
    aod = task_seq[SIM_KEYS.ACTION_DEPENDENCIES_ORIGINAL]
    included_functions = gather_included_functions(
        domain_str,
        ppt_args["tool_list"],
        ppt_args["remove_functions_at_simulation"],
        task_seq[SIM_KEYS.USER_GOAL_LIST],
        aod
    )
    # setup the environment
    (
        domain_system,
        user_info,
        asst_info
    ) = task_initializer(
        domain_str,
        agt_args["user_model"],
        agt_args["asst_model"],
        env_args["env_mode"],
        exp_args["conversation_mode"],
        exp_args["user_behavior"],
        ppt_args["constraint_descr_format"],
        ppt_args["shuffle_func"],
        included_functions,
        env_vars,
        ppt_vars,
    )
    # setup the swarm
    swarm = Swarm(
        system=domain_system,
        next_goal=next_goal,
        exit_conversation=exit_conversation,
        conversation_mode=exp_args["conversation_mode"],
        user_prompting_mode=ppt_args["user_prompting_mode"],
        max_turns_per_goal=exp_args["max_turns_per_goal"],
        max_actions_per_goal=exp_args["max_actions_per_goal"],
        max_turns_per_conversation=exp_args["max_turns_per_conversation"],
        execute_tools=True,
        pbar=pbar
    )
    # create the agent with new instructions
    asst_agent.name = asst_info["name"]
    asst_agent.role = asst_info["role"]
    asst_agent.instructions = asst_info["instructions"]
    asst_agent.functions = asst_info["tools"]
    user_agent.name = user_info["name"]
    user_agent.role = user_info["role"]
    user_agent.instructions = user_info["instructions"]
    user_goals = user_info["goals"]
    # based on the conversation and prompting mode, each agent has functions
    (
        user_functions,
        asst_functions,
        user_instructions,
        asst_instructions
    ) = add_trigger_actions_and_instructions(
        user_agent.functions,
        asst_agent.functions,
        user_agent.instructions,
        asst_agent.instructions,
        conversation_mode=exp_args["conversation_mode"],
        user_prompting_mode=ppt_args["user_prompting_mode"]
    )
    user_agent.functions = user_functions
    asst_agent.functions = asst_functions
    user_agent.instructions = user_instructions
    asst_agent.instructions = asst_instructions
    # logging information
    logger.info(f"task_seq\n{get_dict_json_str(task_seq)}")
    logger.info(f"env_args\n{get_dict_str(env_args)}")
    logger.info(f"exp_args\n{get_dict_str(exp_args)}")
    logger.info(f"user_info\n{get_dict_str(user_info)}")
    logger.info(f"asst_info\n{get_dict_str(asst_info)}")
    # simulate the conversation
    interaction_history, final_database, run_usage, interaction_state = await swarm.run_user_assistant_conversation(
        user_agent=user_agent,
        asst_agent=asst_agent,
        user_goals=user_goals,
        display_conversation_bool=display_conversation
    )
    return interaction_history, final_database, run_usage, interaction_state
