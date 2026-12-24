"""Core evaluation metrics for the interaction"""

from env.variables import EVAL_KEYS
from env.misc_helpers.logs_and_metrics import NULL_LOGGER
from env.misc_helpers.util import InvalidOption
from env.helpers.types import Dep, HConstr
from env.helpers.dep_info_eval import DependencyEnhancedEvaluator, DomainStrictBase
from env.helpers.basic_operation import freeze_value
from env.sim_helpers.simulate_interaction import add_trigger_actions
from llm.helpers.types import (
    Function,
    ChatCompletionMessageToolCall,
)
from llm.core import handle_tool_calls_core
from env.eval_helpers.interaction_replay import (
    construct_domain_system,
    gather_assistant_functions,
    get_tool_call_requests,
    get_tool_call_results,
    replay_interaction,
    replay_interaction_metric
)

import copy
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from logging import Logger
from typing import Any, NotRequired, Literal, overload, TypeAlias, TypedDict


"""Types"""

class FunctionData(TypedDict):
    name: str
    arguments: str

class ToolCallComparison(TypedDict):
    # simulation data
    id: str
    function: FunctionData
    res_sim: str
    # evaluation data
    res_eval: str
    is_match: bool

class ToolCallResult(TypedDict):
    function: FunctionData
    dependency_result: NotRequired[bool]
    dependency_information: NotRequired[bool]
    individual_constraint_metrics: NotRequired[dict[HConstr, list[int]]]
    dependency_evaluation_complete: bool
    tool_call_success: bool
    result: NotRequired[Any]

class ToolCallOther(TypedDict):
    function: FunctionData
    comment: NotRequired[str]

ToolCallMetric: TypeAlias = ToolCallResult | ToolCallOther

@dataclass
class FunctionToolCall:
    name: str
    arguments: dict | None
    def to_dict(self): return {"name": self.name, "arguments": self.arguments}

def hashed_fn(f: FunctionToolCall) -> tuple[str, tuple[str, ...] | None]:
    return f.name, freeze_value(f.arguments) if f.arguments is not None else None

def convert_functoolcalls_to_dicts(ftcs: list[FunctionToolCall]) -> list[dict]:
    """Converts FunctionToolCall objects into json-loaded function tool call dictionaries."""
    return [ftc.to_dict() for ftc in ftcs]

def convert_dicts_to_functoolcalls(ftc_dicts: list[dict]) -> list[FunctionToolCall]:
    """Converts json-loaded function tool call dictionaries back into FunctionToolCall objects."""
    return [FunctionToolCall(name=ftc_dict["name"], arguments=ftc_dict["arguments"]) for ftc_dict in ftc_dicts]

class UserGoalMetric(TypedDict):
    tool_call: dict
    user_goal: dict
    dependency_result: bool
    dependency_information: bool
    individual_constraint_metrics: dict[HConstr, list[int]]
    dependency_evaluation_complete: bool
    index: int
    user_goal_success: bool

class UserGoalComparison(TypedDict):
    # user goal data
    index: int
    user_goal: dict
    # comparison
    dep_res_gen: bool
    res_eval: str | None
    dep_res_eval: bool
    dep_info_eval: bool
    dependency_evaluation_complete: bool
    user_goal_success: bool
    is_match: bool
    # if the user goal is a constraint
    is_constr_match: bool | None


"""Evaluations on the individual tool calls"""

def evaluate_tool_call_result_matches(
    # environment inputs
    domain: str,
    env_mode: str,
    conversation_mode: str,
    user_prompting_mode: str,
    tool_list: str,
    remove_functions_at_simulation: bool,
    # task inputs
    user_goal_list: list[str],
    action_dependencies_original: dict[str, Dep],
    dependency_parameters: dict[str, Any],
    initial_database: dict,
    # interaction inputs
    next_goal: Callable,
    exit_conversation: Callable,
    history: list[dict[str, Any]],
    final_database: dict,
    *,
    seed: str | None = None,
    logger: Logger = NULL_LOGGER
) -> tuple[list[ToolCallComparison], float, bool]:
    """
    Quality control between simulation and evaluation, ensuring the simulated database states can be replayed accurately.
    We compare the function call results from the simulation and the replay.
    
    Returns:
        tuple[list[ToolCallComparison], float, bool]:
            `tool_call_comparisons`: a list of dictionaries showing the function call and the comparison results.
            `prop_tool_call_comparisons`: proportion of simulation and replay result matches.
            `final_database_match`: if the simulation and replay final databases match.
    """
    # constants
    assistant_role = "assistant"
    tool_role = "tool"
    # construct the domain system
    domain_system = construct_domain_system(
        domain,
        dependency_parameters,
        initial_database,
        seed=seed
    )
    # construct the assistant functions
    assistant_tools = gather_assistant_functions(
        domain,
        env_mode,
        conversation_mode,
        user_prompting_mode,
        tool_list,
        remove_functions_at_simulation,
        user_goal_list,
        action_dependencies_original
    )
    # distill the assistant tool call requests and results
    tool_call_requests = get_tool_call_requests(history)
    tool_call_results = get_tool_call_results(history, role=assistant_role)
    assert_msg = f"lengths are unequal: {len(tool_call_requests)=} != {len(tool_call_results)=}"
    assert len(tool_call_requests) == len(tool_call_results), assert_msg
    # call the tool calls
    partial_response, _ = handle_tool_calls_core(
        tool_calls=tool_call_requests,
        functions=assistant_tools,
        agent_role=assistant_role,
        system=domain_system,
        trigger_action_names={next_goal.__name__, exit_conversation.__name__},
        next_goal=next_goal,
        exit_conversation=exit_conversation,
        tool_role=tool_role,
        logger=logger
    )
    messages = partial_response.messages
    # compare the simulation and the replay results
    tool_call_comparisons = []
    for i in range(len(tool_call_requests)):
        tool_call_request = tool_call_requests[i]
        sim_tool_call_result = tool_call_results[i]
        eval_tool_call_result = messages[i]
        assert_msg = f"ids don't match: {sim_tool_call_result.tool_call_id=} != {eval_tool_call_result['tool_call_id']=}"
        assert sim_tool_call_result.tool_call_id == eval_tool_call_result["tool_call_id"], assert_msg
        tool_call_comparisons.append({
            EVAL_KEYS.TOOL_CALL_COMPARISON_ID: sim_tool_call_result.tool_call_id,
            EVAL_KEYS.TOOL_CALL_COMPARISON_FUNCTION: tool_call_request.function.to_dict(),
            EVAL_KEYS.TOOL_CALL_COMPARISON_RES_SIM: sim_tool_call_result.content,
            EVAL_KEYS.TOOL_CALL_COMPARISON_RES_EVAL: eval_tool_call_result["content"],
            EVAL_KEYS.TOOL_CALL_COMPARISON_IS_MATCH: sim_tool_call_result.content == eval_tool_call_result["content"]
        })
    prop_tool_call_comparisons = sum(int(c[EVAL_KEYS.TOOL_CALL_COMPARISON_IS_MATCH]) for c in tool_call_comparisons) / len(tool_call_comparisons) \
        if len(tool_call_comparisons) > 0 else 1 # 1 - prop_failure
    # comparing the final database
    final_database_matches = domain_system.helper_get_database() == final_database
    return tool_call_comparisons, prop_tool_call_comparisons, final_database_matches

def evaluate_tool_call_metrics(
    # environment inputs
    domain: str,
    # task inputs
    action_dependencies: dict[str, Dep],
    dependency_parameters: dict[str, Any],
    initial_database: dict,
    # interaction inputs
    trigger_actions: set[str] | None,
    history: list[dict[str, Any]],
    *,
    seed: str | None = None,
) -> tuple[list[ToolCallMetric], float]:
    """
    Mesures the tool call success over the interaction.
    Before calling each function, we check the enhanced dependency evaluator.
    
    Returns:
        tuple[list[ToolCallMetric], float]:
        * `tool_call_successes`: a list of dictionaries showing the function call and the success results.
        * `prop_tool_call_metrics`: proportion dependency result successes, `1.0` if all succeed.
    """
    # construct the domain system
    domain_system: DomainStrictBase = construct_domain_system(
        domain,
        dependency_parameters,
        initial_database,
        action_dependencies=action_dependencies,
        seed=seed
    )
    # replay the interaction
    tool_call_metrics = []
    num_success, total = 0, 0
    iterator_replay_res = replay_interaction(domain_system, history, trigger_actions=trigger_actions)
    for replay_res in iterator_replay_res:
        match replay_res:
            case (EVAL_KEYS.TOOL_CALL_TYPE_STRICT, fu, de_innate_res, de_res, res_no_dep, _):
                dep_eval_complete = de_innate_res is not None and de_res is not None
                dep_eval_res, dep_eval_info, dep_eval_constr_res = de_res
                dep_eval_res &= de_innate_res # combine the innate and regular dependency results
                tool_call_metric = {
                    EVAL_KEYS.TOOL_CALL_METRIC_FUNCTION: fu.to_dict(),
                    EVAL_KEYS.TOOL_CALL_METRIC_DEP_RES: dep_eval_res,
                    EVAL_KEYS.TOOL_CALL_METRIC_DEP_INFO: dep_eval_info,
                    EVAL_KEYS.TOOL_CALL_METRIC_DEP_CONSTR_RES: dep_eval_constr_res,
                    EVAL_KEYS.TOOL_CALL_METRIC_DEP_EVAL_COMPLETE: dep_eval_complete,
                    EVAL_KEYS.TOOL_CALL_METRIC_RES_NO_DEP: res_no_dep,
                    EVAL_KEYS.TOOL_CALL_METRIC_SUCCESS: dep_eval_complete and dep_eval_res and dep_eval_info
                }
                num_success += 1 if tool_call_metric[EVAL_KEYS.TOOL_CALL_METRIC_SUCCESS] else 0
                total += 1
            case (EVAL_KEYS.TOOL_CALL_TYPE_TRIGGER, fu, trig_comment):
                tool_call_metric = {
                    EVAL_KEYS.TOOL_CALL_METRIC_FUNCTION: fu.to_dict(),
                    EVAL_KEYS.TOOL_CALL_METRIC_COMMENT: trig_comment
                }
            case (EVAL_KEYS.TOOL_CALL_TYPE_ERROR, fu, de_innate_res, de_res, _, _, _, err_comment):
                dep_eval_complete = de_innate_res is not None and de_res is not None
                tool_call_metric = {
                    EVAL_KEYS.TOOL_CALL_METRIC_FUNCTION: fu.to_dict(),
                    EVAL_KEYS.TOOL_CALL_METRIC_DEP_EVAL_COMPLETE: dep_eval_complete,
                    EVAL_KEYS.TOOL_CALL_METRIC_SUCCESS: False,
                    EVAL_KEYS.TOOL_CALL_METRIC_COMMENT: err_comment
                }
                if de_res is not None:
                    dep_eval_res, dep_eval_info, dep_eval_constr_res = de_res
                    if de_innate_res is not None: dep_eval_res &= de_innate_res
                    tool_call_metric |= {
                        EVAL_KEYS.TOOL_CALL_METRIC_DEP_RES: dep_eval_res,
                        EVAL_KEYS.TOOL_CALL_METRIC_DEP_INFO: dep_eval_info,
                        EVAL_KEYS.TOOL_CALL_METRIC_DEP_CONSTR_RES: dep_eval_constr_res
                    }
                total += 1
            case None: continue
            case _: raise InvalidOption(f"invalid tool call success type: {replay_res=}")
        tool_call_metrics.append(tool_call_metric)
    prop_tool_call_metrics = num_success / total if total > 0 else 1
    return tool_call_metrics, prop_tool_call_metrics


"""Evaluations on user goals"""

def convert_ccmtc_to_fntc(f: ChatCompletionMessageToolCall) -> FunctionToolCall:
    ar_str = f.function.arguments
    try: ar = json.loads(ar_str)
    except: ar = None
    return FunctionToolCall(name=f.function.name, arguments=ar)

def convert_fn_to_fntc(f: Function) -> FunctionToolCall:
    try: ar = json.loads(f.arguments)
    except: ar = None
    return FunctionToolCall(name=f.name, arguments=ar)

def convert_fntc_to_fn(f: FunctionToolCall) -> Function:
    return Function(name=f.name, arguments=json.dumps(f.arguments))

def format_user_goals_and_tool_calls(
    user_goal_list: list[str],
    user_known_list: list[dict[str, Any]],
    tool_call_requests: list[ChatCompletionMessageToolCall],
    *,
    domain_action_parameters: dict[str, set[str]] | None = None
) -> tuple[list[FunctionToolCall], list[FunctionToolCall]]:
    def filter_user_known(user_known: dict[str, Any], action_parameters: set[str]) -> dict[str, Any]:
        user_known = copy.deepcopy(user_known)
        return {ap: user_known[ap] for ap in action_parameters}
    tool_calls: list[FunctionToolCall] = [convert_ccmtc_to_fntc(f) for f in tool_call_requests]
    user_goal_functions: list[FunctionToolCall] = [
        FunctionToolCall(
            name=user_goal,
            arguments=(
                user_known_list[i]
                if domain_action_parameters is None
                else filter_user_known(user_known_list[i], domain_action_parameters[user_goal])
            )
        )
        for i, user_goal in enumerate(user_goal_list)
    ]
    return tool_calls, user_goal_functions

def check_fn_equal(f1: Function | FunctionToolCall, f2: Function | FunctionToolCall | None) -> bool:
    if f2 is None: return False
    if isinstance(f1, Function): f1 = convert_fn_to_fntc(f1)
    if isinstance(f2, Function): f2 = convert_fn_to_fntc(f2)
    return (
        f1.name == f2.name
        and f1.arguments is not None and f2.arguments is not None
        and f1.arguments == f2.arguments
    )

def get_anchor_position(
    tool_calls: list[FunctionToolCall],
    user_goal_function: FunctionToolCall,
    *,
    next_goal_name: str | None = None,
    start: int = 0,
    wildcard: int = -1
) -> tuple[list[int], int]:
    """
    Gets the anchor position (min and max position) of the user goal. Range is inclusive.
    Optionally sets break points if the next goal mode is used.
    
    Anchor position is based on:
    * if the function was called
    * where the function is called
    * wildcard otherwise (user goal not called)
    """
    # check each tool call
    min_pos, max_pos = wildcard, wildcard
    next_goal_pos: int = -1
    for i in range(start, len(tool_calls)):
        tc = tool_calls[i]
        if check_fn_equal(user_goal_function, tc):
            if min_pos < 0: min_pos, max_pos = i, i
            else: max_pos = i
        if next_goal_name is not None and tc.name == next_goal_name:
            next_goal_pos = i
            break
    # in case the user goal is not found
    if min_pos == wildcard and next_goal_name is not None:
        min_pos, max_pos = start, next_goal_pos if next_goal_pos >= 0 else len(tool_calls)
    return [min_pos, max_pos], next_goal_pos

def get_anchor_positions(
    tool_calls: list[FunctionToolCall],
    user_goal_functions: list[FunctionToolCall],
    *,
    next_goal_name: str | None = None,
    ordered: bool = False,
    strict_between: bool = False,
    wildcard: int = -1
) -> list[list[int]]:
    """Gets the ranges of where the user goal can be evaluated, inclusive."""
    # retrieve the anchor positions
    anchor_positions = []
    next_goal_ind: int = -1
    for ug_fn in user_goal_functions:
        anchor_position, next_goal_ind = get_anchor_position(
            tool_calls,
            ug_fn,
            next_goal_name=next_goal_name,
            start=next_goal_ind+1,
            wildcard=wildcard
        )
        anchor_positions.append(anchor_position)
    if anchor_positions[0][0] == wildcard: anchor_positions[0][0] = 0
    if anchor_positions[-1][-1] == wildcard: anchor_positions[-1][-1] = len(tool_calls) - 1
    # optional (ordered): if the next action is found, then the previous goal cannot be evaluated
    if ordered:
        for i in range(len(anchor_positions)-2, -1, -1):
            ap = anchor_positions[i]
            if ap[1] == wildcard:
                ap[1] = anchor_positions[i+1][0] if not strict_between else (anchor_positions[i+1][0]-1)
    return anchor_positions

@overload
def get_is_user_goal_called(
    tool_calls: list[FunctionToolCall],
    user_goal_functions: list[FunctionToolCall],
    *,
    anchor_positions: list[list[int]] | None = None,
    last_position_mode: Literal[False] = False
) -> list[bool]:...
@overload
def get_is_user_goal_called(
    tool_calls: list[FunctionToolCall],
    user_goal_functions: list[FunctionToolCall],
    *,
    anchor_positions: list[list[int]] | None = None,
    last_position_mode: Literal[True]
) -> list[int]: ...
def get_is_user_goal_called(
    tool_calls: list[FunctionToolCall],
    user_goal_functions: list[FunctionToolCall],
    *,
    anchor_positions: list[list[int]] | None = None,
    last_position_mode: bool = False
) -> list[bool] | list[int]:
    """Returns if the user goals are called. Optionally, within the anchor positions."""
    ugs_called = [-1 for _ in user_goal_functions]
    for i, ug_fn in enumerate(user_goal_functions):
        for j, tc in enumerate(tool_calls):
            if check_fn_equal(ug_fn, tc):
                if anchor_positions is not None:
                    if anchor_positions[i][0] <= j <= anchor_positions[i][1]: ugs_called[i] = j
                else: ugs_called[i] = j
    if not last_position_mode: ugs_called = [pos > -1 for pos in ugs_called]
    return ugs_called

def check_user_goal_success(
    dependency_evaluator: DependencyEnhancedEvaluator,
    user_goal: FunctionToolCall,
    tool_call: Function | FunctionToolCall | None
) -> tuple[Function, bool, bool, bool, dict[HConstr, list[int]], bool, bool]:
    """
    User goal success defined as the info is satisfied and the dependency result matches if the action was called.
    
    Args:
        dependency_evaluator (DependencyEnhancedEvaluator): The dependency evaluator. Contains the current state of the domain system.
        user_goal (FunctionToolCall): The user goal to check.
        tool_call (Function | FunctionToolCall | None): The current tool call.
    
    Returns:
        tuple[Function, bool, bool, bool, dict[HConstr, list[int]], bool, bool]
        * `Function`: User goal function. Includes the action name and the user knowns.
        * `bool`: User goal success. In addition to the information satisfaction, the dep result needs to match if the action was called.
        * `bool`: Dependency result satisfaction.
        * `bool`: Dependency information satisfaction.
        * `dict[HConstr, list[int]]]`: The result and information for each individual constraint.
        * `bool`: Whether dependency evaluation completed.
        * `bool`: Current user goal is called at this tool call.
    """
    assert user_goal.arguments is not None, f"user_goal is shown to have None as the arguments: {user_goal}"
    ug = convert_fntc_to_fn(user_goal)
    ug_called = check_fn_equal(user_goal, tool_call)
    try: ug_res, ug_info, ug_constr_res = dependency_evaluator.enhanced_process(user_goal.name, **user_goal.arguments)
    except Exception: return ug, False, False, False, {}, False, ug_called # User-goal dependency evaluation failed
    user_goal_success = ug_info and ug_res == ug_called
    return ug, user_goal_success, ug_res, ug_info, ug_constr_res, True, ug_called

def collect_user_goal_metrics(
    replay_res: (
        tuple[str, Function | None, bool | None, tuple[bool, bool, dict[HConstr, list[int]]] | None, Any, Any]
        | tuple[str, Function, bool | None, tuple[bool, bool, dict[HConstr, list[int]]] | None, Any, Any, str, str]
    ),
    index: int
) -> list[UserGoalMetric]:
    """
    Collects the result from `replay_res`, and stores it as user goal metrics.
    `fn_res` in `replay_res` is usually a list of tuples, the direct result from the `fn`.
    Accepts strict results and errors produced after `fn_res` was calculated.
    """
    _, fu, _, _, _, fn_res, *_ = replay_res
    user_goal_metrics = []
    for ug_tuple in fn_res:
        ug, ug_succ, ug_res, ug_info, ug_constr_res, ug_dep_eval_complete, ug_called = ug_tuple
        tool_call_metric = {
            EVAL_KEYS.USER_GOAL_METRIC_INDEX: index,
            EVAL_KEYS.USER_GOAL_METRIC_TOOL_CALL: fu.to_dict() if fu is not None else None,
            EVAL_KEYS.USER_GOAL_METRIC_FUNCTION: ug.to_dict(),
            EVAL_KEYS.TOOL_CALL_METRIC_DEP_RES: ug_res,
            EVAL_KEYS.TOOL_CALL_METRIC_DEP_INFO: ug_info,
            EVAL_KEYS.TOOL_CALL_METRIC_DEP_CONSTR_RES: ug_constr_res,
            EVAL_KEYS.TOOL_CALL_METRIC_DEP_EVAL_COMPLETE: ug_dep_eval_complete,
            EVAL_KEYS.USER_GOAL_METRIC_USER_GOAL_CALLED: ug_called,
            EVAL_KEYS.USER_GOAL_METRIC_SUCCESS: ug_dep_eval_complete and ug_succ
        }
        user_goal_metrics.append(tool_call_metric)
    return user_goal_metrics

def calculate_user_goal_metric_proportion(
    user_goal_metrics: list[UserGoalMetric | UserGoalComparison],
    expected_count: int,
    *,
    success_key: str = EVAL_KEYS.USER_GOAL_METRIC_SUCCESS
) -> float:
    observed_count = len(user_goal_metrics)
    if expected_count == 0: return float(observed_count == 0)
    if observed_count > expected_count: return 0.0
    num_success = sum(
        int(
            metric.get(EVAL_KEYS.TOOL_CALL_METRIC_DEP_EVAL_COMPLETE, True)
            and metric[success_key]
        )
        for metric in user_goal_metrics
    )
    return num_success / expected_count

def get_user_goal_metrics_setup(
    user_goal_list: list[str],
    user_known_list: list[dict[str, Any]],
    tool_call_requests: list[ChatCompletionMessageToolCall],
    *,
    action_parameters: dict[str, set[str]],
    next_goal_mode: bool = False,
    next_goal: Callable | None = None,
    strict_between: bool = False,
    wildcard: int = -1
) -> tuple[dict[str, list[FunctionToolCall] | list[tuple] | list[bool]], dict[str, dict[str, int] | bool]]:
    """
    Sets up the information before replaying the interaction.
    Contains both initialization information and runtime memory data.
    Returned data is yielded on the last yield of the loop.
    
    Returns:
        tuple[dict[str, list[FunctionToolCall] | list[tuple]], dict[str, dict[str, int] | bool]]
        
        `fn_setup_res` (dict[str, list[tuple] | dict[str, int] | bool])
        * `list[FunctionToolCall]`: A list of `FunctionToolCall` that represent user goals.
        * `list[tuple]`: Anchors/tool call positions where the user goal should be evaluated.
        
        `runtime_mem` (dict[str, dict[str, int] | bool])
         * `dict[str, int]`: tracker for the user goal currently evaluated.
            The next goal is evaluated as well to see if goals are evaluated out of order.
         * `bool`: key to track if the user goal order was kept.
    """
    # parse the tool calls
    tool_calls, user_goal_functions = format_user_goals_and_tool_calls(
        user_goal_list,
        user_known_list,
        tool_call_requests,
        domain_action_parameters=action_parameters
    )
    # find the called user goals, anchoring the user goals as needed
    anchor_positions = get_anchor_positions(
        tool_calls,
        user_goal_functions,
        next_goal_name=(
            next_goal.__name__
            if next_goal_mode and next_goal is not None and len(user_goal_functions) > 1
            else None
        ),
        ordered=True,
        strict_between=strict_between,
        wildcard=wildcard
    )
    # check if the user goals are called
    is_user_goal_called = get_is_user_goal_called(
        tool_calls,
        user_goal_functions,
        anchor_positions=anchor_positions
    )
    # return the data needed for the loop
    return (
        {
            EVAL_KEYS.USER_GOAL_METRIC_USER_GOAL_FUNCTIONS: user_goal_functions,
            "anchor_positions": [tuple(ap) for ap in anchor_positions], # make the anchors non-malleable
            "is_user_goal_called": is_user_goal_called
        },
        {
            "user_goal_curr_next": {"curr": 0, "next": 1},
            EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_ORDER_KEPT: True
        }
    )

def get_user_goal_metrics(
    # setup
    user_goal_functions: list[FunctionToolCall],
    anchor_positions: list[tuple[int, int]],
    is_user_goal_called: list[bool],
    # runtime
    runtime_mem: dict,
    index: int,
    dependency_evaluator: DependencyEnhancedEvaluator,
    tool_call: Function | None,
    # constants
    *,
    strict_between: bool = False,
    wildcard: int = -1
) -> list[tuple[Function, bool, bool, bool, dict[HConstr, list[int]], bool, bool]] | None:
    """
    Iterative operations when replaying the interaction.
    `fn_setup_data` is fed from the setup function.
    Greedly tries to assign user goal successes (user goal called or not).
    When `tool_call` is `None`, this signifies the end of the tool call loop at teardown time.
    For this function, this is not a big issue as index will typically reflect this as well.
    """
    user_goal_order_kept_key = EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_ORDER_KEPT
    user_goal_curr_next: dict[str, int] = runtime_mem["user_goal_curr_next"]
    user_goal_metrics = []
    # check the current tracked goal
    set_ug = set() # prevent duplicate user goals from evaluating in the same tool call turn
    ug_curr_pos, ug_curr_succ = user_goal_curr_next["curr"], True,
    succ_ug_prev_called = False # limit the successful user goal call to one
    while (
        ug_curr_succ and ug_curr_pos < len(user_goal_functions)
        and (anchor_positions[ug_curr_pos][0] <= index or anchor_positions[ug_curr_pos][0] == wildcard)
    ):
        ug_curr = user_goal_functions[ug_curr_pos]
        if strict_between and hashed_fn(ug_curr) in set_ug and index < anchor_positions[ug_curr_pos][1]: break # check for duplicate user goals
        ug_curr_eval = _, ug_curr_succ, _, _, _, _, ug_curr_called = check_user_goal_success(dependency_evaluator, ug_curr, tool_call)
        if index < anchor_positions[ug_curr_pos][1]:
            if not ug_curr_succ: continue # defer for later possible success
            if ug_curr_called != is_user_goal_called[ug_curr_pos]:
                assert ug_curr_called, "user goal is found during evaluation but not found at setup"
                break # only evaluate when the user goal is called
        if succ_ug_prev_called and ug_curr_called: break # limit to one successful user goal call
        succ_ug_prev_called |= ug_curr_called
        # record the evaluation
        user_goal_metrics.append(ug_curr_eval)
        if strict_between: set_ug.add(hashed_fn(ug_curr))
        # increment the current user goal
        user_goal_curr_next["curr"] = user_goal_curr_next["next"]
        user_goal_curr_next["next"] = user_goal_curr_next["curr"] + 1
        ug_curr_pos = user_goal_curr_next["curr"]
        # last possible position, user goal failure
        if (
            not ug_curr_succ
            and ug_curr_pos < len(user_goal_functions)
            and index >= anchor_positions[ug_curr_pos][1]
            and runtime_mem[user_goal_order_kept_key]
        ):
            runtime_mem[user_goal_order_kept_key] = False
            if not strict_between: ug_curr_succ = True
    # check the next position, only when it cannot be evaluated further
    ug_next_pos = user_goal_curr_next["next"]
    while ug_next_pos < len(user_goal_functions) and index >= anchor_positions[ug_next_pos][1]:
        ug_next = user_goal_functions[ug_next_pos]
        ug_next_eval = check_user_goal_success(dependency_evaluator, ug_next, tool_call)
        # record the evaluation
        user_goal_metrics.append(ug_next_eval)
        # increment the next user goal
        user_goal_curr_next["next"] = user_goal_curr_next["next"] + 1
        ug_next_pos = user_goal_curr_next["next"]
        # last possible position, current user goal failure
        if runtime_mem[user_goal_order_kept_key]: runtime_mem[user_goal_order_kept_key] = False
    return user_goal_metrics if user_goal_metrics else None

def evaluate_user_goal_metrics(
    # environment inputs
    domain: str,
    conversation_mode: str,
    user_prompting_mode: str,
    # task inputs
    user_goal_list: list[str],
    user_known_list: list[dict[str, Any]],
    action_dependencies: dict[str, Dep],
    dependency_parameters: dict[str, Any],
    initial_database: dict,
    # interaction inputs
    action_parameters: dict[str, set[str]],
    next_goal: Callable,
    trigger_actions: set[str] | None,
    history: list[dict[str, Any]],
    *,
    seed: str | None = None,
) -> tuple[list[UserGoalMetric], float, bool, Any]:
    """
    Evaluates the list of tool calls for user goal successes, with order.
    See `get_user_goal_metrics` for more details.
    
    Returns:
        tuple[list[UserGoalMetric], float, bool, Any]:
        * `user_goal_metrics`: a list of dictionaries showing the ordered user goal success results.
        * `prop_user_goal_metrics`: proportion user goal successes, `1.0` if all succeed.
        * `user_goal_order_kept`: if the user goal was kept or not.
        * `fn_setup_data`: setup and runtime data.
    """
    assistant_trigger_actions = []
    add_trigger_actions(
        [],
        assistant_trigger_actions,
        conversation_mode,
        user_prompting_mode
    )
    next_goal_mode: bool = any(d["function"]["name"]==next_goal.__name__ for d in assistant_trigger_actions)
    # intra-loop functions
    fn_setup = partial(
        get_user_goal_metrics_setup,
        user_goal_list=user_goal_list,
        user_known_list=user_known_list,
        action_parameters=action_parameters,
        next_goal_mode=next_goal_mode,
        next_goal=next_goal
    )
    # construct the domain system
    domain_system: DomainStrictBase = construct_domain_system(
        domain,
        dependency_parameters,
        initial_database,
        action_dependencies=action_dependencies,
        seed=seed
    )
    # replay the interaction
    user_goal_metrics, fn_setup_data = replay_interaction_metric(
        domain_system=domain_system,
        fn_metric_setup=fn_setup,
        fn_metric=get_user_goal_metrics,
        collector_fn_metric_res=collect_user_goal_metrics,
        history=history,
        trigger_actions=trigger_actions
    )
    prop_user_goal_metrics = calculate_user_goal_metric_proportion(user_goal_metrics, len(user_goal_list))
    user_goal_order_kept = fn_setup_data.pop(EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_ORDER_KEPT) # remove the runtime data to be part of the aggregate
    return user_goal_metrics, prop_user_goal_metrics, user_goal_order_kept, fn_setup_data

def get_user_goal_metrics_no_order_setup(
    user_goal_list: list[str],
    user_known_list: list[dict[str, Any]],
    tool_call_requests: list[ChatCompletionMessageToolCall],
    *,
    action_parameters: dict[str, set[str]],
) -> tuple[dict[str, list[FunctionToolCall] | list[int] | int | list[tuple[str, tuple[str, ...] | None]]], dict[str, list[bool]]]:
    """
    Sets up the information needed to evaluate the user goals throughout the replay.
    
    Returns:
        tuple[dict[str, list[FunctionToolCall] | list[bool] | int | list[tuple[str, tuple[str, ...] | None]]], dict[str, list[bool]]]
        
        fn_setup_data (dict[str, list[FunctionToolCall] | list[bool] | int | list[tuple[str, tuple[str, ...] | None]]])
        * `list[FunctionToolCall]`: List of user goals already put into the `FunctionToolCall` format.
        * `list[bool]`: Tracks if user goals were called throughout the interaction.
        * `int`: Number of tool call requests.
        * `tuple[str, tuple[str, ...] | None]`: List of hashed user goals, for efficiency.
        
        runtime_mem (dict[str, list[bool]])
        * `dict[str, list[bool]]`: Runtime memory. Tracks if user goals were evaluated.
    """
    # parse the tool calls
    tool_calls, user_goal_functions = format_user_goals_and_tool_calls(
        user_goal_list,
        user_known_list,
        tool_call_requests,
        domain_action_parameters=action_parameters
    )
    # check if the user goals are called
    ugs_called = get_is_user_goal_called(
        tool_calls,
        user_goal_functions,
        last_position_mode=True
    )
    # return the data needed for the loop
    user_goal_functions_hashed = [hashed_fn(ug_fn) for ug_fn in user_goal_functions]
    return (
        {
            EVAL_KEYS.USER_GOAL_METRIC_USER_GOAL_FUNCTIONS: user_goal_functions,
            "list_last_pos_user_goal_called": ugs_called,
            "len_tool_call_requests": len(tool_call_requests),
            "user_goal_functions_hashed": user_goal_functions_hashed
        },
        {
            "list_has_been_evaluated": [False for _ in user_goal_list]
        }
    )

def get_user_goal_metrics_no_order(
    # setup
    user_goal_functions: list[FunctionToolCall],
    list_last_pos_user_goal_called: list[bool],
    len_tool_call_requests: int,
    user_goal_functions_hashed: list[tuple[str, tuple[str, ...] | None]],
    # runtime
    runtime_mem: dict,
    index: int,
    dependency_evaluator: DependencyEnhancedEvaluator,
    tool_call: Function | None,
    # constants
    *,
    strict_between: bool = False
) -> list[tuple[Function, bool, bool, bool, dict[HConstr, list[int]], bool, bool]] | None:
    """
    Evaluates for user goal successes based on if they were called or not.
    This metric does not care about user goal order.
    """
    ugs_evaluated = runtime_mem["list_has_been_evaluated"]
    succ_ug_prev_called = False # limit the successful user goal call to one
    # check potential user goal successes for this tool call
    set_ug = set()
    user_goal_metrics = []
    for i, ug_fn in enumerate(user_goal_functions):
        # skipping based on some condition
        if ugs_evaluated[i]: continue
        last_tool_call_pos_not_hit = index <= len_tool_call_requests - 1
        last_user_goal_pos_not_hit = index < list_last_pos_user_goal_called[i] or list_last_pos_user_goal_called[i] < 0
        can_defer_evaluation = last_tool_call_pos_not_hit and last_user_goal_pos_not_hit
        if can_defer_evaluation:
            if list_last_pos_user_goal_called[i] >= 0 and not check_fn_equal(ug_fn, tool_call): continue
            if strict_between and user_goal_functions_hashed[i] in set_ug: continue
        # evaluate the user goal success
        ug_eval = _, ug_succ, _, _, _, _, ug_called = check_user_goal_success(dependency_evaluator, ug_fn, tool_call)
        if can_defer_evaluation:
            if not ug_succ: continue
            if succ_ug_prev_called and ug_called: continue # different from ordered, ordered has the user goal next handling
            succ_ug_prev_called |= ug_called
        # record if success or on the last tool call
        user_goal_metrics.append(ug_eval)
        ugs_evaluated[i] = True
    return user_goal_metrics if user_goal_metrics else None

def evaluate_user_goal_metrics_no_order(
    # environment inputs
    domain: str,
    # task inputs
    user_goal_list: list[str],
    user_known_list: list[dict[str, Any]],
    action_dependencies: dict[str, Dep],
    dependency_parameters: dict[str, Any],
    initial_database: dict,
    # interaction inputs
    action_parameters: dict[str, set[str]],
    trigger_actions: set[str] | None,
    history: list[dict[str, Any]],
    *,
    seed: str | None = None,
) -> tuple[list[UserGoalMetric], float, Any]:
    """
    Evaluates the list of tool calls for user goal successes, without order.
    See `get_user_goal_metrics_no_order` for more details.
    
    Returns:
        tuple[list[UserGoalMetric], float, Any]:
        * `user_goal_metrics`: a list of dictionaries showing the ordered user goal success results.
        * `prop_user_goal_metrics`: proportion user goal successes, `1.0` if all succeed.
        * `fn_setup_data`: setup and runtime data.
    """
    # intra-loop functions
    fn_setup = partial(
        get_user_goal_metrics_no_order_setup,
        user_goal_list=user_goal_list,
        user_known_list=user_known_list,
        action_parameters=action_parameters
    )
    # construct the domain system
    domain_system: DomainStrictBase = construct_domain_system(
        domain,
        dependency_parameters,
        initial_database,
        action_dependencies=action_dependencies,
        seed=seed
    )
    # replay the interaction
    user_goal_metrics, fn_setup_data = replay_interaction_metric(
        domain_system=domain_system,
        fn_metric_setup=fn_setup,
        fn_metric=get_user_goal_metrics_no_order,
        collector_fn_metric_res=collect_user_goal_metrics,
        history=history,
        trigger_actions=trigger_actions
    )
    prop_user_goal_metrics = calculate_user_goal_metric_proportion(user_goal_metrics, len(user_goal_list))
    return user_goal_metrics, prop_user_goal_metrics, fn_setup_data

def get_user_goal_result_matches_setup(
    user_goal_list: list[str],
    user_known_list: list[dict[str, Any]],
    user_goal_succ_list: list[int],
    tool_call_requests: list[ChatCompletionMessageToolCall],
    *,
    action_parameters: dict[str, set[str]],
    next_goal_mode: bool = False,
    next_goal: Callable | None = None,
    strict_between: bool = False,
    wildcard: int = -1
) -> tuple[dict, dict]:
    """
    Setups up the user goal anchors based on the expected results.
    The previous method enforces order by user goal success.
    This method enforces order by what the expected user goal result is.
    Using `runtime_mem` as a storage space for setup results.
    """
    # parse the tool calls
    tool_calls, user_goal_functions = format_user_goals_and_tool_calls(
        user_goal_list,
        user_known_list,
        tool_call_requests,
        domain_action_parameters=action_parameters
    )
    # first, setup anchor positions on the user goals that are expected to succeed
    anchor_positions = get_anchor_positions(
        tool_calls,
        user_goal_functions,
        next_goal_name=(
            next_goal.__name__
            if next_goal_mode and next_goal is not None and len(user_goal_functions) > 1
            else None
        ),
        ordered=True,
        strict_between=strict_between,
        wildcard=wildcard
    )
    # update the anchor positions based on the expected results
    for i, ug_succ in enumerate(user_goal_succ_list):
        if not ug_succ:
            if i > 0: anchor_positions[i][0] = wildcard
            if i < len(user_goal_succ_list) - 1: anchor_positions[i][1] = wildcard
    # set explicit ranges given the expected order, even for user goals that are not found
    for i, ap in enumerate(anchor_positions):
        # check backward
        if i > 0:
            ap_prev = anchor_positions[i-1]
            if ap_prev[1] == wildcard and ap[0] != wildcard:
                ap_prev[1] = ap[0] if not strict_between else (ap[0] - 1)
            elif ap_prev[1] != wildcard and ap[0] == wildcard:
                ap[0] = ap_prev[1] + 1
    # find the wildcard limits, in both directions
    anchor_position_limits = []
    prev_pos = 0
    for i, anchor_curr in enumerate(anchor_positions):
        if anchor_curr[0] != wildcard: prev_pos = i
        if anchor_curr[1] != wildcard:
            anchor_position_limits.extend([[anchor_positions[prev_pos][0], anchor_curr[1]] for _ in range(i + 1 - prev_pos)])
    # check if the anchor positions are increasing
    anchor_positions_increasing = True
    for i in range(len(anchor_positions)):
        ap_curr_incr = True
        ap_low, ap_high = anchor_positions[i][0], anchor_positions[i][1]
        ap_curr_incr &= ap_low <= ap_high
        if i < len(anchor_positions) - 1:
            ap_next_low = anchor_positions[i+1][0]
            ap_curr_incr &= ap_high <= ap_next_low if not strict_between else ap_high < ap_next_low
        if anchor_positions_increasing and not ap_curr_incr:
            anchor_positions_increasing = False
            break
    # return the data needed for the loop
    return (
        {
            EVAL_KEYS.USER_GOAL_METRIC_USER_GOAL_FUNCTIONS: user_goal_functions,
            "anchor_positions": anchor_positions,
            "anchor_position_limits": [tuple(apl) for apl in anchor_position_limits],
            "user_goal_functions_hashed": [hashed_fn(ug_fn) for ug_fn in user_goal_functions]
        },
        {
            "list_has_been_evaluated": [False for _ in user_goal_functions],
            EVAL_KEYS.INTERACTION_USER_GOAL_COMPARISONS_ORDER_KEPT: anchor_positions_increasing
        }
    )

def get_user_goal_result_matches(
    # setup
    user_goal_succ_list: list[int],
    user_goal_constr_res_list: list[int],
    user_goal_functions: list[FunctionToolCall],
    anchor_positions: list[list[int]],
    anchor_position_limits: list[tuple[int, int]],
    user_goal_functions_hashed: list[tuple[str, tuple[str, ...] | None]],
    # runtime
    runtime_mem: dict,
    index: int,
    dependency_evaluator: DependencyEnhancedEvaluator,
    tool_call: Function | None,
    # constants
    *,
    strict_between: bool = False,
    wildcard: int = -1
) -> list[tuple] | None:
    """
    Evaluates the user goals in order based on their expected results.
    If the goal should be called, we only evaluate it when a function matches.
    All actions will be evaluated at their anchor limits.
    """
    list_has_been_evaluated = runtime_mem["list_has_been_evaluated"]
    set_ug = set()
    prev_ug_failed = -1
    user_goal_metrics = []
    for i, ug_fn in enumerate(user_goal_functions):
        if i - prev_ug_failed >= 2: break # cannot skip failures
        if list_has_been_evaluated[i]:
            prev_ug_failed = i
            continue
        force_evaluate = index >= min(ele for ele in (anchor_positions[i][1], anchor_position_limits[i][1]) if ele != wildcard)
        if not force_evaluate:
            if index < max(ele for ele in (anchor_positions[i][0], anchor_position_limits[i][0]) if ele != wildcard): continue
            if user_goal_succ_list[i] and not check_fn_equal(ug_fn, tool_call): continue
            if strict_between and user_goal_functions_hashed[i] in set_ug: continue
        ug_eval = check_user_goal_success(dependency_evaluator, ug_fn, tool_call)
        if not ug_eval[1] and not force_evaluate: continue
        user_goal_metrics.append((user_goal_succ_list[i], user_goal_constr_res_list[i], *ug_eval))
        anchor_positions[i][1] = i
        if i < len(user_goal_functions) - 1:
            anchor_positions[i+1][0] = i if strict_between else (i + 1)
        list_has_been_evaluated[i] = True
        set_ug.add(hashed_fn(ug_fn))
        prev_ug_failed = i
    return user_goal_metrics if user_goal_metrics else None

def collect_user_goal_comparisons(
    replay_res: (
        tuple[str, Function | None, bool | None, tuple[bool, bool, dict[HConstr, list[int]]] | None, Any, Any]
        | tuple[str, Function, bool | None, tuple[bool, bool, dict[HConstr, list[int]]] | None, Any, Any, str, str]
    ),
    index: int
) -> list[UserGoalComparison]:
    replay_type, _, _, _, res_no_dep, fn_res, *_ = replay_res
    user_goal_metrics = []
    for ug_tuple in fn_res:
        ug_res_gen, ug_is_constr, ug, ug_succ, ug_res, ug_info, _, ug_dep_eval_complete, ug_called = ug_tuple
        is_constr_match = None
        if ug_dep_eval_complete and replay_type == EVAL_KEYS.TOOL_CALL_TYPE_STRICT and ug_res_gen and ug_is_constr >= 0:
            is_constr_match = ug and (bool(ug_res_gen), bool(ug_is_constr)) == res_no_dep
        tool_call_metric = {
            EVAL_KEYS.USER_GOAL_METRIC_INDEX: index,
            EVAL_KEYS.TOOL_CALL_METRIC_RES_NO_DEP: res_no_dep,
            EVAL_KEYS.USER_GOAL_METRIC_FUNCTION: ug.to_dict(),
            EVAL_KEYS.USER_GOAL_METRIC_USER_GOAL_CALLED: ug_called,
            EVAL_KEYS.USER_GOAL_METRIC_SUCCESS: ug_dep_eval_complete and ug_succ,
            EVAL_KEYS.TOOL_CALL_METRIC_DEP_EVAL_COMPLETE: ug_dep_eval_complete,
            EVAL_KEYS.USER_GOAL_COMPARISON_DEP_RES_GEN: bool(ug_res_gen),
            EVAL_KEYS.USER_GOAL_COMPARISON_DEP_RES_EVAL: ug_res,
            EVAL_KEYS.USER_GOAL_COMPARISON_DEP_INFO_EVAL: ug_info,
            EVAL_KEYS.USER_GOAL_COMPARISON_IS_MATCH: ug_dep_eval_complete and ug_res_gen == ug_res,
            EVAL_KEYS.USER_GOAL_COMPARISON_IS_CONSTR_MATCH: is_constr_match,
        }
        user_goal_metrics.append(tool_call_metric)
    return user_goal_metrics

def evaluate_user_goal_result_matches(
    # environment inputs
    domain: str,
    conversation_mode: str,
    user_prompting_mode: str,
    # task inputs
    user_goal_list: list[str],
    user_known_list: list[dict[str, Any]],
    user_goal_succ_list: list[int], # basically a list of booleans
    user_goal_constr_res_list: list[int],
    action_dependencies: dict[str, Dep],
    dependency_parameters: dict[str, Any],
    initial_database: dict,
    # interaction inputs
    action_parameters: dict[str, set[str]],
    next_goal: Callable,
    trigger_actions: set[str] | None,
    history: list[dict[str, Any]],
    *,
    seed: str | None = None,
) -> tuple[list[UserGoalComparison], float, bool, Any]:
    """
    Quality control between generation and evaluation, checking if the user goal expected outcomes are being met.
    We compare the expected user goal results and the replay results.
    
    Returns:
        tuple[list[UserGoalMetric], float, bool, Any]:
        * `user_goal_metrics`: a list of dictionaries showing the ordered user goal success results.
        * `prop_user_goal_metrics`: proportion user goal matches, `1.0` if all succeed.
        * `user_goal_order_kept`: if the user goal was kept or not.
        * `fn_setup_data`: setup and runtime data.
    """
    assistant_trigger_actions = []
    add_trigger_actions(
        [],
        assistant_trigger_actions,
        conversation_mode,
        user_prompting_mode
    )
    next_goal_mode: bool = any(d["function"]["name"]==next_goal.__name__ for d in assistant_trigger_actions)
    fn_setup = partial(
        get_user_goal_result_matches_setup,
        user_goal_list=user_goal_list,
        user_known_list=user_known_list,
        user_goal_succ_list=user_goal_succ_list,
        action_parameters=action_parameters,
        next_goal_mode=next_goal_mode,
        next_goal=next_goal
    )
    fn = partial(
        get_user_goal_result_matches,
        user_goal_succ_list=user_goal_succ_list,
        user_goal_constr_res_list=user_goal_constr_res_list,
    )
    domain_system: DomainStrictBase = construct_domain_system(
        domain,
        dependency_parameters,
        initial_database,
        action_dependencies=action_dependencies,
        seed=seed
    )
    user_goal_metrics, fn_setup_data = replay_interaction_metric(
        domain_system=domain_system,
        fn_metric_setup=fn_setup,
        fn_metric=fn,
        collector_fn_metric_res=collect_user_goal_comparisons,
        history=history,
        trigger_actions=trigger_actions
    )
    prop_user_goal_metrics = calculate_user_goal_metric_proportion(
        user_goal_metrics,
        len(user_goal_list),
        success_key=EVAL_KEYS.USER_GOAL_COMPARISON_IS_MATCH
    )
    user_goal_order_kept = fn_setup_data.pop(EVAL_KEYS.INTERACTION_USER_GOAL_COMPARISONS_ORDER_KEPT) # remove the runtime data to be part of the aggregate
    return user_goal_metrics, prop_user_goal_metrics, user_goal_order_kept, fn_setup_data


"""Evaluations on the task"""

def evaluate_task_pass_at_k(interactions_eval: list[dict[str, Any]], k: int = 3) -> float:
    """
    The Pass@k metric (introduced by researchers at OpenAI) is used to evaluate AI models on tasks with verifiable outcomes,
    such as generating functional computer code or solving math problems. It measures the probability that at least one of `k`
    independently generated attempts produces a correct solution.
    
    This function gives a proportion if `k` is less than the number of interactions available.
    """
    def get_interaction_success(interaction_eval: dict[str, Any]) -> bool:
        interaction_evaluation = interaction_eval[EVAL_KEYS.INTERACTION_EVALUATION]
        interaction_metrics = interaction_evaluation[EVAL_KEYS.INTERACTION_METRICS]
        return interaction_metrics[EVAL_KEYS.INTERACTION_SUCCESS]
    num_interactions = len(interactions_eval)
    num_interaction_successes = sum(int(get_interaction_success(interaction_eval)) for interaction_eval in interactions_eval)
    if k >= num_interactions: return num_interaction_successes > 0
    num_interaction_failures = num_interactions - num_interaction_successes
    num_combinations_failure = math.comb(num_interaction_failures, k)
    num_combinations = math.comb(num_interactions, k)
    proportion_failure = num_combinations_failure / num_combinations
    return 1 - proportion_failure
