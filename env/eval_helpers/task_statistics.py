"""Gathers statistics for the interaction."""

from env.eval_helpers.dep_pro_metrics import calc_constraint_units, calc_action_units
from env.eval_helpers.interaction_replay import get_tool_call_requests
from env.helpers.basic_operation import get_action_parameters
from env.helpers.pro_construction import dfsgather_process_graph
from env.helpers.types import Dep
from env.variables import EVAL_KEYS, domain_keys, domain_assistant_keys, gather_domain_assistant_info
from llm.helpers.types import str_to_history_message_role

from typing import Any


"""Interaction (simulation) statistics"""

def evaluate_interaction_statistics(
    domain: str, 
    action_dependencies_original: dict[str, Dep],
    action_dependencies: dict[str, Dep],
    trigger_actions: set[str],
    history: list[dict[str, Any]],
)-> dict:
    # interaction details
    num_messages = len(history)
    num_user_messages, num_assistant_messages = 0, 0
    num_tool_calls, num_triggers_called = 0, 0 # no trigger actions for tool calls
    for msg in history:
        hmr = str_to_history_message_role(msg[EVAL_KEYS.ROLE])
        if hmr is None: continue
        match hmr.message_role:
            case "user": num_user_messages += 1
            case "assistant": num_assistant_messages += 1
            case "tool":
                if msg["tool_name"] in trigger_actions: num_triggers_called += 1
                else: num_tool_calls += 1
    # calculate constraint and action units
    tool_calls = get_tool_call_requests(history)
    tool_calls = [tc.function for tc in tool_calls]
    tool_calls = [tc for tc in tool_calls if tc.name not in trigger_actions]
    action_parameters = get_action_parameters(domain_keys[domain], domain_assistant_keys[domain])
    total_constr_units, total_action_units = 0, 0
    _, _, _, cl, _, cp = gather_domain_assistant_info(domain)
    for tc in tool_calls:
        # gather the process graph
        action = tc.name
        if action not in action_parameters: continue
        action_node = action, {p: p for p in action_parameters[action]}
        process_graph = dfsgather_process_graph(
            action_dependencies_original[action],
            cl,
            cp,
            action_dependencies_original,
            action_parameters,
            action_node
        )
        # total the metrics
        dep = action_dependencies[action]
        total_constr_units += calc_constraint_units(dep) if isinstance(dep, tuple) else 1
        total_action_units += calc_action_units(process_graph)[1] # take the average path length
    len_tool_calls = max(len(tool_calls), 1)
    avg_constr_units, avg_action_units = total_constr_units / len_tool_calls, total_action_units  / len_tool_calls
    # collect and return the statistics
    return {
        EVAL_KEYS.INTERACTION_STATISTICS_NUM_MESSAGES: num_messages,
        EVAL_KEYS.INTERACTION_STATISTICS_NUM_USER_MESSAGES: num_user_messages,
        EVAL_KEYS.INTERACTION_STATISTICS_NUM_ASSISTANT_MESSAGES: num_assistant_messages,
        EVAL_KEYS.INTERACTION_STATISTICS_NUM_TOOL_CALLS: num_tool_calls,
        EVAL_KEYS.INTERACTION_STATISTICS_NUM_TRIGGERS_CALLED: num_triggers_called,
        EVAL_KEYS.INTERACTION_STATISTICS_AVG_CONSTR_UNITS: avg_constr_units,
        EVAL_KEYS.INTERACTION_STATISTICS_AVG_ACTION_UNITS: avg_action_units,
    }


"""Task (generation) statistics"""

def evaluate_task_statistics(user_goal_list: list[str])-> dict:
    user_goal_counts = {}
    for user_goal in user_goal_list:
        if user_goal not in user_goal_counts: user_goal_counts[user_goal] = 1
        else: user_goal_counts[user_goal] += 1
    return {
        EVAL_KEYS.TASK_STATISTICS_USER_GOAL_COUNTS: user_goal_counts
    }
