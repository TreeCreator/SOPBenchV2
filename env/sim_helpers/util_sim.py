"""
Utility functions for the simulation stage
"""

from env.helpers import dfsgather_process_graph, get_action_parameters
from env.variables import (
    domain_keys,
    domain_assistant_keys,
    gather_domain_assistant_info,
    gather_simulation_assistant_info
)

from env.misc_helpers.util import InvalidOption

def gather_actions_needed_for_action(domain_str:str, act_orig_dep:dict, action:str)->list[str]:
    """
    Gathers all possible actions needed for an action in a domain.
    Does so by traversing the process graph, and gathering all actions.
    """
    (
        aid,
        ard,
        acd,
        cl,
        cd,
        cp
    ) = gather_domain_assistant_info(domain_str)
    ap = get_action_parameters(domain_keys[domain_str](), domain_assistant_keys[domain_str])
    ap_action = {p:p for p in sorted(list(ap[action]))}
    process_graph = dfsgather_process_graph(
        act_orig_dep[action],
        cl,
        cp,
        act_orig_dep,
        ap,
        (action, ap_action)
    )
    return [n[0] for n in process_graph.nodes if not isinstance(n, str)]

def gather_included_functions(
    domain_str: str,
    tool_list: str,
    remove_functions_at_simulation: bool,
    user_goal_list: list[str],
    action_dep_orig: dict
) -> list[str]:
    """
    Gathers the included functions for the assistant.
    Determines if only the needed functions are passed in or not.
    """
    # functions available to the assistant
    included_functions = []
    if tool_list == "oracle":
        for action in user_goal_list:
            included_functions.extend(gather_actions_needed_for_action(domain_str, action_dep_orig, action))
    elif tool_list == "full":
        included_functions = list(action_dep_orig.keys()) # do not provide the included functions for the simulation, use the full tool list instead
    else: raise InvalidOption(f"Invalid tool list: {tool_list}")
    # filter out the removed functions
    if remove_functions_at_simulation:
        sea = gather_simulation_assistant_info(domain_str)
        included_functions = [action for action in included_functions if not sea or action not in sea]
    return included_functions
