"""Replays the simulation tool calls for evaluation."""

from env.variables import EVAL_KEYS, domain_keys
from env.misc_helpers.util import InvalidOption
from env.helpers.types import Dep, HConstr
from env.helpers.dep_info_eval import DomainBase, DependencyEnhancedEvaluator, DomainStrictBase
from env.helpers.basic_operation import call_safely
from env.sim_helpers.util_sim import gather_included_functions
from env.sim_helpers.task_prompting import create_assistant
from env.sim_helpers.simulate_interaction import add_trigger_actions
from llm.helpers.types import (
    Function,
    ChatCompletionMessageToolCall,
    HistoryToolMessage,
    str_to_history_message_role,
    dict_to_chat_completion_message_tool_call,
    dict_to_history_tool_message
)

import copy
import json
from collections.abc import Callable, Iterator
from typing import Any, Literal, overload, TypeAlias


"""Reconstructing the conversation states"""

def construct_domain_system(
    domain: str,
    dependency_parameters: dict,
    initial_database: Any,
    *,
    action_dependencies: dict[str, Dep] | None = None,
    seed: str | None = None
):
    """
    Constructs the domain system for the replay of the interaction.
    Default innate deps, constr pros, and constr links are used.
    Add the action dependencies to make a strict domain system.
    """
    # construct the domain system, action deps innate is automatically pulled from the assistant file
    domain_system_init_kwargs = {
        "data": copy.deepcopy(initial_database),
        "dep_params": dependency_parameters
    }
    if seed is not None: domain_system_init_kwargs["seed"] = seed
    # construct the domain strict, constr pros and constr links are automatically pulled from the assistant file
    if action_dependencies is not None:
        domain += "_strict"
        domain_system_init_kwargs["action_deps"] = action_dependencies
    return domain_keys[domain](**domain_system_init_kwargs)

def gather_assistant_functions(
    domain: str,
    env_mode: str,
    conversation_mode: str,
    user_prompting_mode: str,
    tool_list: str,
    remove_functions_at_simulation: bool,
    user_goal_list: list[str],
    action_dependencies_original: dict[str, Dep],
) -> list[Callable[..., Any] | dict[str, Any]]:
    included_functions = gather_included_functions(
        domain,
        tool_list,
        remove_functions_at_simulation,
        user_goal_list,
        action_dependencies_original
    )
    assistant_tools = create_assistant(domain, env_mode, included_functions)["tools"]
    add_trigger_actions(
        [],
        assistant_tools,
        conversation_mode,
        user_prompting_mode
    )
    return assistant_tools

def get_tool_call_requests(
    history: list[dict[str, Any]],
    agent_role: str = "assistant"
) -> list[ChatCompletionMessageToolCall]:
    tool_call_requests = []
    for msg in history:
        if EVAL_KEYS.TOOL_CALLS not in msg: continue
        hmr = str_to_history_message_role(msg[EVAL_KEYS.ROLE])
        if hmr is None or hmr.message_role != agent_role: continue
        msg_tool_call_requests = msg[EVAL_KEYS.TOOL_CALLS]
        if msg_tool_call_requests is None: continue
        msg_tool_call_requests = [dict_to_chat_completion_message_tool_call(tcr) for tcr in msg_tool_call_requests]
        tool_call_requests.extend(msg_tool_call_requests)
    return tool_call_requests

def get_tool_call_results(history: list[dict[str, Any]], *, role: str) -> list[HistoryToolMessage]:
    tool_call_requests = []
    for msg in history:
        hmr = str_to_history_message_role(msg[EVAL_KEYS.ROLE])
        if hmr is None or hmr.message_role != "tool" or not hmr.check_permissions(role): continue
        tool_call_requests.append(dict_to_history_tool_message(msg))
    return tool_call_requests

DependencyResult: TypeAlias = tuple[bool, bool, dict[HConstr, list[int]]]
BaseReplayResult: TypeAlias = tuple[Literal["base"], Function, Any]
StrictReplayResult: TypeAlias = tuple[
    Literal["strict"], Function, bool, DependencyResult, Any, Any
]
TriggerReplayResult: TypeAlias = tuple[Literal["trigger"], Function, str]
ErrorReplayResult: TypeAlias = tuple[
    Literal["error"], Function, bool | None, DependencyResult | None,
    Any, Any, str, str
]
TeardownReplayResult: TypeAlias = tuple[
    Literal["strict"], None, None, None, None, Any
]
CommonReplayResult: TypeAlias = TriggerReplayResult | ErrorReplayResult | dict | None

@overload
def replay_interaction(
    domain_system: DomainBase,
    history: list[dict[str, Any]],
    *,
    trigger_actions: set[str] | None = None,
    fn_setup: Callable | None = None,
    fn: Callable | None = None
) -> Iterator[BaseReplayResult | TeardownReplayResult | CommonReplayResult]: ...
@overload
def replay_interaction(
    domain_system: DomainStrictBase,
    history: list[dict[str, Any]],
    *,
    trigger_actions: set[str] | None = None,
    fn_setup: Callable | None = None,
    fn: None = None
) -> Iterator[StrictReplayResult | CommonReplayResult]: ...
@overload
def replay_interaction(
    domain_system: DomainStrictBase,
    history: list[dict[str, Any]],
    *,
    trigger_actions: set[str] | None = None,
    fn_setup: Callable | None = None,
    fn: Callable | None = None
) -> Iterator[StrictReplayResult | TeardownReplayResult | CommonReplayResult]: ...
def replay_interaction(
    domain_system: DomainBase | DomainStrictBase,
    history: list[dict[str, Any]],
    *,
    trigger_actions: set[str] | None = None,
    fn_setup: Callable[..., tuple[dict, dict]] | None = None,
    fn: Callable[..., Any] | None = None
) -> Iterator[
    BaseReplayResult | StrictReplayResult | TeardownReplayResult | CommonReplayResult
]:
    """
    Reconstructs the dependency results, tool calls, and database states during the conversation.
    Yields a non-zero integer and a string tuple for trigger actions.
    Yields a zero integer and a string tuple if there is a error of some sort.
    
    Includes functions `fn_setup` and `fn` to operate during the replay.
    * `fn_setup` inputs:
        `tool_call_requests` (`list[ChatCompletionMessageToolCall]`),
        outputs the tuple `fn_setup_data` (`dict`) and `runtime_mem` (`dict`).
    * `fn` inputs:
        `fn_setup_data` (inputted as `**kwargs`),
        `runtime_mem` (`dict`),
        `index` (`int`),
        `dependency_evaluator` (`DependencyEnhancedEvaluator`),
        `tool_call` (`Function` | `None`),
        outputs `fn_res` (list of tuples, each representing the dependency evaluator result).
    * Note that `tool_call` will be `None` at the end of the tool call requests loop at teardown time.
        Tool call details such as the tool call, dependency evaluator result, and domain result in `replay_res` will be `None`.
    * The last yield will be `fn_setup_data`. This will have the `runtime_mem` key value pairs added to it.
    """
    if trigger_actions is None: trigger_actions = set()
    tool_call_requests = get_tool_call_requests(history)
    fn_setup_data, runtime_mem = call_safely(fn_setup, tool_call_requests=tool_call_requests) if fn_setup is not None else (None, {})
    if isinstance(domain_system, DomainStrictBase):
        de_innate = (
            domain_system
            .evaluation_get_domain_system()
            .evaluation_get_dependency_evaluator()
        )
        de = domain_system.evaluation_get_dependency_evaluator()
    else:
        de_innate = None
        de: DependencyEnhancedEvaluator | None = None
    for i, tcr in enumerate(tool_call_requests):
        fu = tcr.function
        de_innate_res = None
        de_res = None
        res_no_dep = None
        fn_res = None
        # load the arguments and name
        error_stage = "argument_loading"
        try: args = json.loads(fu.arguments)
        except Exception as e:
            yield (
                EVAL_KEYS.TOOL_CALL_TYPE_ERROR,
                fu,
                de_innate_res,
                de_res,
                res_no_dep,
                fn_res,
                error_stage,
                f"Argument loading error.\n{e.__class__.__name__}: {str(e)}"
            )
            continue
        fu_name = fu.name
        # call the function
        if fu_name in trigger_actions:
            yield EVAL_KEYS.TOOL_CALL_TYPE_TRIGGER, fu, f"{fu_name} was invoked."
        elif isinstance(domain_system, DomainBase):
            error_stage = "base_function_call"
            try:
                res = getattr(domain_system, fu_name)(**args)
                yield EVAL_KEYS.TOOL_CALL_TYPE_BASE, fu, res
            except Exception as e:
                yield (
                    EVAL_KEYS.TOOL_CALL_TYPE_ERROR,
                    fu,
                    de_innate_res,
                    de_res,
                    res_no_dep,
                    fn_res,
                    error_stage,
                    f"Function call error.\n{e.__class__.__name__}: {str(e)}"
                )
        elif isinstance(domain_system, DomainStrictBase):
            assert de_innate is not None and de is not None
            try:
                error_stage = "innate_dependency_evaluation"
                de_innate_res = de_innate.process(fu_name, **args)
                error_stage = "dependency_evaluation"
                de_res = de.enhanced_process(fu_name, **args)
                fn_setup_data_input = fn_setup_data if fn_setup_data is not None else {}
                error_stage = "user_goal_evaluation"
                fn_res = call_safely(
                    fn,
                    **fn_setup_data_input,
                    runtime_mem=runtime_mem,
                    index=i,
                    dependency_evaluator=de,
                    tool_call=fu
                ) if fn is not None else None
                error_stage = "function_replay"
                args["disable_addons"] = 15
                res_no_dep = getattr(domain_system, fu_name)(**args)
                yield EVAL_KEYS.TOOL_CALL_TYPE_STRICT, fu, de_innate_res, de_res, res_no_dep, fn_res
            except Exception as e:
                yield (
                    EVAL_KEYS.TOOL_CALL_TYPE_ERROR,
                    fu,
                    de_innate_res,
                    de_res,
                    res_no_dep,
                    fn_res,
                    error_stage,
                    f"Function call error.\n{e.__class__.__name__}: {str(e)}"
                )
        else: raise InvalidOption(f"invalid domain_system type: {type(domain_system)}")
    fn_setup_data_input = fn_setup_data if fn_setup_data is not None else {}
    fn_res = call_safely(
        fn,
        **fn_setup_data_input,
        runtime_mem=runtime_mem,
        index=len(tool_call_requests),
        dependency_evaluator=de,
        tool_call=None
    ) if fn is not None and de is not None else None
    yield (EVAL_KEYS.TOOL_CALL_TYPE_STRICT, None, None, None, None, fn_res) if fn is not None else None
    if fn_setup_data is not None: fn_setup_data |= runtime_mem
    yield fn_setup_data

def replay_interaction_metric(
    # evaluation inputs
    domain_system: DomainStrictBase,
    fn_metric_setup: Callable,
    fn_metric: Callable,
    collector_fn_metric_res: Callable,
    # interaction inputs
    history: list[dict[str, Any]],
    *,
    trigger_actions: set[str] | None = None
) -> tuple[list[Any], Any]:
    """
    Orchestrates the interaction replay while collecting the funciton result metrics.
    Wraps the `replay_interaction` function.
    Note the fragile alignment of the `replay_interaction` yield index for `collector_fn_metric_res`
        and the index reported in `replay_interaction` for `fn_metric`.
    
    Args:
        domain_system (DomainStrictBase): Domain system used for the dependency evaluation.
        fn_metric_setup (Callable): Metric function that sets up the data needed for the metric function.
        fn_metric (Callable): Metric function that evaluates the tool calls. Needs to account for teardown, when `tool_call` is `None`.
        collector_fn_metric_res (Callable): Function that collects the results of the metric function.
            * skips when the metric function result `fn_metric_res` is `None`.
            * collects strict tool calls and errors produced after `fn_metric_res` was calculated.
            * `replay_res` (tool call type, `de_res`, `de_info`, `de_constr_info`, `fn_metric_res`) and `index` are fed in.
            * Needs to return a list of metrics to store primarily derived from `fn_metric_res`, which usually is a list of tuples.
            * Needs to account when the tool call details in `replay_res` are `None` after the end of the tool call loop.
    
    Returns:
        tuple[list[Any], Any]:
        * `list[Any]`: Returns the list of metrics collected.
        * `Any`: The final state of the setup data.
    """
    # replay the interaction
    metrics = []
    fn_setup_data = None
    iterator_replay_res = replay_interaction(
        domain_system,
        history,
        trigger_actions=trigger_actions,
        fn_setup=fn_metric_setup,
        fn=fn_metric,
    )
    for i, replay_res in enumerate(iterator_replay_res):
        if replay_res is None: continue
        if isinstance(replay_res, dict):
            fn_setup_data = replay_res
            continue
        match replay_res:
            case (EVAL_KEYS.TOOL_CALL_TYPE_STRICT, _, _, _, _, fn_res):
                if fn_res is None: continue
                metrics.extend(collector_fn_metric_res(replay_res=replay_res, index=i))
            case (EVAL_KEYS.TOOL_CALL_TYPE_TRIGGER, _, _): continue
            case (EVAL_KEYS.TOOL_CALL_TYPE_ERROR, _, _, _, _, fn_res, _, _):
                if fn_res is None: continue
                metrics.extend(collector_fn_metric_res(replay_res=replay_res, index=i))
            case _: raise InvalidOption(f"invalid tool call success type: {replay_res=}")
    # calculate the aggregate evaluation
    return metrics, fn_setup_data
