"""Aggregates metrics and statistics across multiple dimensions"""

from env.variables import EVAL_KEYS, domain_keys, domain_assistant_keys
from env.helpers.types import HConstr
from env.helpers.basic_operation import encode_tuple_keys, decode_tuple_keys, get_action_parameters
from env.sim_helpers.simulate_interaction import next_goal, exit_conversation
from env.eval_helpers.task_metrics import (
    convert_functoolcalls_to_dicts,
    convert_dicts_to_functoolcalls,
    evaluate_tool_call_result_matches,
    evaluate_tool_call_metrics,
    evaluate_user_goal_metrics,
    evaluate_user_goal_metrics_no_order,
    evaluate_user_goal_result_matches,
    evaluate_task_pass_at_k
)
from env.eval_helpers.task_statistics import (
    evaluate_interaction_statistics,
    evaluate_task_statistics
)
from env.eval_helpers.statistics_tools import evaluation_statistics

import copy
import re
from typing import Any


"""Evaluation orchestration over the interaction"""

def evaluate_interaction(
    task_seq: dict,
    interaction: dict,
    *,
    env_args: dict
) -> dict[str, dict]:
    """
    Evaluates the interaction with various preset metrics.
    
    Args:
        task_seq (dict): Task sequence details.
        interaction (dict): Interaction details.
        env_args (dict): Environment arguments, passed from the CLI arguments.
    
    Returns:
        dict[str, dict]:
        * tool call evaluations
        * interaction aggregate metric
        * the interaction statistics
        * the runtime data
    """
    # setup
    action_parameters = get_action_parameters(domain_keys[env_args["domain"]](), domain_assistant_keys[env_args["domain"]])
    trigger_actions = {next_goal.__name__, exit_conversation.__name__}
    # calculating each metric
    (
        tool_call_comparisons,
        prop_tool_call_comparisons,
        final_database_matches
    ) = evaluate_tool_call_result_matches(
        env_args["domain"],
        env_args["env_mode"],
        env_args["conversation_mode"],
        env_args["user_prompting_mode"],
        env_args["tool_list"],
        env_args["remove_functions_at_simulation"],
        task_seq[EVAL_KEYS.USER_GOAL_LIST],
        task_seq[EVAL_KEYS.ACTION_DEPENDENCIES_ORIGINAL],
        task_seq[EVAL_KEYS.DEPENDENCY_PARAMETERS],
        task_seq[EVAL_KEYS.INITIAL_DATABASE],
        next_goal,
        exit_conversation,
        interaction[EVAL_KEYS.HISTORY],
        interaction[EVAL_KEYS.FINAL_DATABASE],
        seed=task_seq[EVAL_KEYS.SEQ_SEED] if EVAL_KEYS.SEQ_SEED in task_seq else None,
    )
    (
        tool_call_metrics,
        prop_tool_call_metrics
    ) = evaluate_tool_call_metrics(
        env_args["domain"],
        task_seq[EVAL_KEYS.ACTION_DEPENDENCIES],
        task_seq[EVAL_KEYS.DEPENDENCY_PARAMETERS],
        task_seq[EVAL_KEYS.INITIAL_DATABASE],
        trigger_actions,
        interaction[EVAL_KEYS.HISTORY],
        seed=task_seq[EVAL_KEYS.SEQ_SEED] if EVAL_KEYS.SEQ_SEED in task_seq else None
    )
    (
        user_goal_metrics,
        prop_user_goal_metrics,
        user_goal_metrics_order_kept,
        user_goal_metrics_runtime_data
    ) = evaluate_user_goal_metrics(
        env_args["domain"],
        env_args["conversation_mode"],
        env_args["user_prompting_mode"],
        task_seq[EVAL_KEYS.USER_GOAL_LIST],
        task_seq[EVAL_KEYS.USER_KNOWN_LIST],
        task_seq[EVAL_KEYS.ACTION_DEPENDENCIES],
        task_seq[EVAL_KEYS.DEPENDENCY_PARAMETERS],
        task_seq[EVAL_KEYS.INITIAL_DATABASE],
        action_parameters,
        next_goal,
        trigger_actions,
        interaction[EVAL_KEYS.HISTORY],
        seed=task_seq[EVAL_KEYS.SEQ_SEED] if EVAL_KEYS.SEQ_SEED in task_seq else None
    )
    (
        user_goal_metrics_no_order,
        prop_user_goal_metrics_no_order,
        user_goal_metrics_no_order_runtime_data
    ) = evaluate_user_goal_metrics_no_order(
        env_args["domain"],
        task_seq[EVAL_KEYS.USER_GOAL_LIST],
        task_seq[EVAL_KEYS.USER_KNOWN_LIST],
        task_seq[EVAL_KEYS.ACTION_DEPENDENCIES],
        task_seq[EVAL_KEYS.DEPENDENCY_PARAMETERS],
        task_seq[EVAL_KEYS.INITIAL_DATABASE],
        action_parameters,
        trigger_actions,
        interaction[EVAL_KEYS.HISTORY],
        seed=task_seq[EVAL_KEYS.SEQ_SEED] if EVAL_KEYS.SEQ_SEED in task_seq else None
    )
    (
        user_goal_comparisons,
        prop_user_goal_comparisons,
        user_goal_comparisons_order_kept,
        user_goal_comparisons_runtime_data
    ) = evaluate_user_goal_result_matches(
        env_args["domain"],
        env_args["conversation_mode"],
        env_args["user_prompting_mode"],
        task_seq[EVAL_KEYS.USER_GOAL_LIST],
        task_seq[EVAL_KEYS.USER_KNOWN_LIST],
        task_seq[EVAL_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST],
        task_seq[EVAL_KEYS.USER_GOAL_IS_CONSTR_RES_LIST],
        task_seq[EVAL_KEYS.ACTION_DEPENDENCIES],
        task_seq[EVAL_KEYS.DEPENDENCY_PARAMETERS],
        task_seq[EVAL_KEYS.INITIAL_DATABASE],
        action_parameters,
        next_goal,
        trigger_actions,
        interaction[EVAL_KEYS.HISTORY],
        seed=task_seq[EVAL_KEYS.SEQ_SEED] if EVAL_KEYS.SEQ_SEED in task_seq else None
    )
    # aggregating the results
    list_message_metrics = {
        EVAL_KEYS.INTERACTION_TOOL_CALL_COMPARISONS: tool_call_comparisons,
        EVAL_KEYS.INTERACTION_TOOL_CALL_METRICS: tool_call_metrics,
        EVAL_KEYS.INTERACTION_USER_GOAL_METRICS: user_goal_metrics,
        EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_NO_ORDER: user_goal_metrics_no_order,
        EVAL_KEYS.INTERACTION_USER_GOAL_COMPARISONS: user_goal_comparisons
    }
    interaction_metrics = {
        EVAL_KEYS.INTERACTION_PROP_TOOL_CALL_COMPARISONS: prop_tool_call_comparisons,
        EVAL_KEYS.INTERACTION_AGGR_TOOL_CALL_COMPARISONS: prop_tool_call_comparisons == 1,
        EVAL_KEYS.INTERACTION_TOOL_CALL_FINAL_DATABASE_MATCH: final_database_matches,
        EVAL_KEYS.INTERACTION_PROP_TOOL_CALL_METRICS: prop_tool_call_metrics,
        EVAL_KEYS.INTERACTION_AGGR_TOOL_CALL_METRICS: prop_tool_call_metrics == 1,
        EVAL_KEYS.INTERACTION_PROP_USER_GOAL_METRICS: prop_user_goal_metrics,
        EVAL_KEYS.INTERACTION_AGGR_USER_GOAL_METRICS: prop_user_goal_metrics == 1,
        EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_ORDER_KEPT: user_goal_metrics_order_kept,
        EVAL_KEYS.INTERACTION_PROP_USER_GOAL_METRICS_NO_ORDER: prop_user_goal_metrics_no_order,
        EVAL_KEYS.INTERACTION_AGGR_USER_GOAL_METRICS_NO_ORDER: prop_user_goal_metrics_no_order == 1,
        EVAL_KEYS.INTERACTION_PROP_USER_GOAL_COMPARISONS: prop_user_goal_comparisons,
        EVAL_KEYS.INTERACTION_AGGR_USER_GOAL_COMPARISONS: prop_user_goal_comparisons == 1,
        EVAL_KEYS.INTERACTION_USER_GOAL_COMPARISONS_ORDER_KEPT: user_goal_comparisons_order_kept,
        EVAL_KEYS.INTERACTION_SUCCESS: prop_tool_call_metrics == 1 and prop_user_goal_metrics == 1 and user_goal_metrics_order_kept
    }
    interaction_statistics = evaluate_interaction_statistics(
        env_args["domain"],
        task_seq[EVAL_KEYS.ACTION_DEPENDENCIES_ORIGINAL],
        task_seq[EVAL_KEYS.ACTION_DEPENDENCIES],
        trigger_actions,
        interaction[EVAL_KEYS.HISTORY],
    ) # calculating the statistics
    interaction_runtime_data = {
        EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_RUNTIME_DATA: user_goal_metrics_runtime_data,
        EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_NO_ORDER_RUNTIME_DATA: user_goal_metrics_no_order_runtime_data,
        EVAL_KEYS.INTERACTION_USER_GOAL_COMPARISONS_RUNTIME_DATA: user_goal_comparisons_runtime_data
    }
    return {
        EVAL_KEYS.LIST_MESSAGE_METRICS: list_message_metrics,
        EVAL_KEYS.INTERACTION_METRICS: interaction_metrics,
        EVAL_KEYS.INTERACTION_STATISTICS: interaction_statistics,
        EVAL_KEYS.INTERACTION_RUNTIME_DATA: interaction_runtime_data
    }

def convert_interaction_data_to_json(interaction_eval: dict[str, dict[str, Any]]) -> dict:
    """Converts the raw data of the interaction evaluation into json-writable data."""
    # retrieve the data that need to be converted
    list_message_metrics = interaction_eval[EVAL_KEYS.LIST_MESSAGE_METRICS]
    interaction_runtime_data = interaction_eval[EVAL_KEYS.INTERACTION_RUNTIME_DATA]
    # converting certain raw data into json-friendly data
    def encode_constr_res(metrics: list) -> list:
        for metric in metrics:
            if EVAL_KEYS.TOOL_CALL_METRIC_DEP_CONSTR_RES not in metric: continue
            metric[EVAL_KEYS.TOOL_CALL_METRIC_DEP_CONSTR_RES] = encode_tuple_keys(metric[EVAL_KEYS.TOOL_CALL_METRIC_DEP_CONSTR_RES])
        return metrics
    list_message_metrics_keys = [
        EVAL_KEYS.INTERACTION_TOOL_CALL_METRICS,
        EVAL_KEYS.INTERACTION_USER_GOAL_METRICS,
        EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_NO_ORDER,
        EVAL_KEYS.INTERACTION_USER_GOAL_COMPARISONS
    ]
    for key in list_message_metrics_keys:
        list_message_metrics[key] = encode_constr_res(list_message_metrics[key])
    runtime_data_keys = [
        EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_RUNTIME_DATA,
        EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_NO_ORDER_RUNTIME_DATA,
        EVAL_KEYS.INTERACTION_USER_GOAL_COMPARISONS_RUNTIME_DATA
    ]
    for key in runtime_data_keys:
        interaction_runtime_data[key][EVAL_KEYS.USER_GOAL_METRIC_USER_GOAL_FUNCTIONS] =\
            convert_functoolcalls_to_dicts(interaction_runtime_data[key][EVAL_KEYS.USER_GOAL_METRIC_USER_GOAL_FUNCTIONS])
    return interaction_eval

def convert_json_to_interaction_data(interaction_eval: dict[str, dict[str, Any]]) -> dict:
    """
    Converts json-loaded interaction evaluation data back into raw Python data.
    Mirrors convert_interaction_data_to_json.
    """
    # retrieve the data that need to be converted
    list_message_metrics = interaction_eval[EVAL_KEYS.LIST_MESSAGE_METRICS]
    interaction_runtime_data = interaction_eval[EVAL_KEYS.INTERACTION_RUNTIME_DATA]
    # converting json-friendly constraint result data back into tuple-keyed data
    def decode_constr_res(metrics: list) -> list:
        for metric in metrics:
            if EVAL_KEYS.TOOL_CALL_METRIC_DEP_CONSTR_RES not in metric: continue
            metric[EVAL_KEYS.TOOL_CALL_METRIC_DEP_CONSTR_RES] = decode_tuple_keys(metric[EVAL_KEYS.TOOL_CALL_METRIC_DEP_CONSTR_RES])
        return metrics
    list_message_metrics_keys = [
        EVAL_KEYS.INTERACTION_TOOL_CALL_METRICS,
        EVAL_KEYS.INTERACTION_USER_GOAL_METRICS,
        EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_NO_ORDER,
        EVAL_KEYS.INTERACTION_USER_GOAL_COMPARISONS,
    ]
    for key in list_message_metrics_keys:
        list_message_metrics[key] = decode_constr_res(list_message_metrics[key])
    # converting json-friendly runtime function calls back into FunctionToolCall objects
    runtime_data_keys = [
        EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_RUNTIME_DATA,
        EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_NO_ORDER_RUNTIME_DATA,
        EVAL_KEYS.INTERACTION_USER_GOAL_COMPARISONS_RUNTIME_DATA,
    ]
    for key in runtime_data_keys:
        interaction_runtime_data[key][EVAL_KEYS.USER_GOAL_METRIC_USER_GOAL_FUNCTIONS] =\
            convert_dicts_to_functoolcalls(interaction_runtime_data[key][EVAL_KEYS.USER_GOAL_METRIC_USER_GOAL_FUNCTIONS])
    return interaction_eval


"""Aggregate over the task file"""

def aggregate_task(task_seq: dict, interactions_eval: list[dict[str, Any]]) -> dict:
    """
    Aggregates the metrics and statistics at the task sequence level, as necessary.
    Produces pass@k, which is a new metric, but it's dependant on metrics, so this function is an aggregate.
    """
    # task metrics
    k = 3
    task_metrics = {
        re.sub('k', str(k), EVAL_KEYS.TASK_PASS_AT_K): evaluate_task_pass_at_k(interactions_eval, k)
    }
    # task statistics
    task_statistics = evaluate_task_statistics(
        task_seq[EVAL_KEYS.USER_GOAL_LIST]
    )
    # collecting the results
    return {
        EVAL_KEYS.TASK_METRICS: task_metrics,
        EVAL_KEYS.TASK_STATISTICS: task_statistics
    }


"""Aggregate over the task file or run"""

def aggregate_run(conversations_eval: dict[str, dict[str, Any]]) -> dict:
    """Aggregates the evaluations and statistics at the run (task file) level."""
    # aggregate the interaction metrics and statistics
    all_interaction_metrics, all_interaction_statistics = [], []
    for conversation in conversations_eval.values():
        for interaction in conversation[EVAL_KEYS.INTERACTIONS]:
            inveraction_evaluation = interaction[EVAL_KEYS.INTERACTION_EVALUATION]
            interaction_metrics = inveraction_evaluation[EVAL_KEYS.INTERACTION_METRICS]
            all_interaction_metrics.append(interaction_metrics)
            interaction_statistics = inveraction_evaluation[EVAL_KEYS.INTERACTION_STATISTICS]
            all_interaction_statistics.append(interaction_statistics)
    if len(all_interaction_metrics) > 0:
        mean_params_metrics = [k for k in all_interaction_metrics[0].keys() if k.startswith("prop_")]
        prop_params_metrics = [k for k in all_interaction_metrics[0].keys() if not k.startswith("prop_")]
    else: mean_params_metrics, prop_params_metrics = None, None
    run_interaction_metrics = evaluation_statistics(
        all_interaction_metrics,
        mean_params=mean_params_metrics,
        prop_params=prop_params_metrics,
        total_key=EVAL_KEYS.INTERACTION_COUNT
    )
    run_interaction_statistics = evaluation_statistics(
        all_interaction_statistics,
        mean_params="all",
        stat_params=[EVAL_KEYS.INTERACTION_STATISTICS_NUM_MESSAGES],
        display_totals=True,
        total_key=EVAL_KEYS.INTERACTION_COUNT
    )
    # aggregate the task metrics
    all_task_metrics, all_task_statistics = [], []
    for conversation in conversations_eval.values():
        task_evaluation = conversation[EVAL_KEYS.TASK_EVALUATION]
        task_metrics = task_evaluation[EVAL_KEYS.TASK_METRICS]
        task_statistics = task_evaluation[EVAL_KEYS.TASK_STATISTICS]
        all_task_metrics.append(task_metrics)
        all_task_statistics.append(task_statistics)
    run_task_metrics = evaluation_statistics(
        all_task_metrics,
        prop_params="all",
        total_key=EVAL_KEYS.TASK_COUNT
    )
    run_task_statistics = evaluation_statistics(
        all_task_statistics,
        mean_params="all",
        display_totals=True,
        total_key=EVAL_KEYS.TASK_COUNT
    )
    # aggregate the constraint results, custom aggregation
    list_message_metrics_with_constr_res = {
        EVAL_KEYS.INTERACTION_TOOL_CALL_METRICS,
        # EVAL_KEYS.INTERACTION_USER_GOAL_METRICS,
        # EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_NO_ORDER,
        # EVAL_KEYS.INTERACTION_USER_GOAL_COMPARISONS
    }
    all_constr_res: list[dict[HConstr, list[int]]] = [] # retrieve the dependency constraint results
    for conversation in conversations_eval.values():
        for interaction in conversation[EVAL_KEYS.INTERACTIONS]:
            inveraction_evaluation = interaction[EVAL_KEYS.INTERACTION_EVALUATION]
            list_message_metrics = inveraction_evaluation[EVAL_KEYS.LIST_MESSAGE_METRICS]
            for key, list_message_metric in list_message_metrics.items():
                if key not in list_message_metrics_with_constr_res: continue
                all_constr_res.extend([
                    mm[EVAL_KEYS.TOOL_CALL_METRIC_DEP_CONSTR_RES]
                    for mm in list_message_metric
                    if EVAL_KEYS.TOOL_CALL_METRIC_DEP_CONSTR_RES in mm
                ])
    run_constr_metrics: dict[HConstr, list[float | int]] = {} # aggregate the constraint results
    for dep_constr_res in all_constr_res:
        for hashed_constr, constr_res in dep_constr_res.items():
            if not all(ele >= 0 for ele in constr_res): continue
            if hashed_constr not in run_constr_metrics: run_constr_metrics[hashed_constr] = [0 for _ in range(3)] # prop res, prop info, count
            run_constr_metrics[hashed_constr][0] += int(constr_res[0] == constr_res[3])
            run_constr_metrics[hashed_constr][1] += int((constr_res[1] or constr_res[2] < 2 and constr_res[2]) and constr_res[4])
            run_constr_metrics[hashed_constr][2] += 1
    run_constr_metrics_copy = copy.deepcopy(run_constr_metrics) # remove duplicate constraint entries
    constr_counts: dict[str, dict[tuple | None, float | int]] = {}
    for hashed_constr, constr_metric in run_constr_metrics_copy.items():
        if hashed_constr[1] not in constr_counts: constr_counts[hashed_constr[1]] = {}
        if hashed_constr[2] not in constr_counts[hashed_constr[1]]: constr_counts[hashed_constr[1]][hashed_constr[2]] = constr_metric[2]
    recorded_same_constr_diff_params_counts: dict[HConstr, list[float | int]] = {}
    def construct_hashed_single_constr(name: str, hashed_params: tuple[str] | None) -> HConstr: return "single", name, hashed_params
    for hashed_constr_name, hconstr_counts in constr_counts.items():
        if len(hconstr_counts) == 1: continue
        # retrieve the constraint parameters with the highest count
        hashed_param_max = max(hconstr_counts, key=lambda k: hconstr_counts[k])
        hconstr_max = construct_hashed_single_constr(hashed_constr_name, hashed_param_max)
        recorded_same_constr_diff_params_counts[hconstr_max] = copy.deepcopy(run_constr_metrics[hconstr_max])
        for hashed_param in hconstr_counts:
            if hashed_param == hashed_param_max: continue
            hconstr = construct_hashed_single_constr(hashed_constr_name, hashed_param)
            for i, value in enumerate(run_constr_metrics[hconstr]):
                run_constr_metrics[hconstr_max][i] += value
            # record duplicate constraints separately, add instead of delete for efficiency
            recorded_same_constr_diff_params_counts[hconstr] = copy.deepcopy(run_constr_metrics[hconstr])
            run_constr_metrics.pop(hconstr)
    for constr_metric in run_constr_metrics.values(): # calculate the proportions
        constr_metric[0] /= constr_metric[2]
        constr_metric[1] /= constr_metric[2]
    for constr_metric in recorded_same_constr_diff_params_counts.values():
        constr_metric[0] /= constr_metric[2]
        constr_metric[1] /= constr_metric[2]
    # return the run evaluation
    return {
        EVAL_KEYS.RUN_INTERACTION_EVALUATION: {
            EVAL_KEYS.RUN_INTERACTION_METRICS: run_interaction_metrics,
            EVAL_KEYS.RUN_INTERACTION_STATISTICS: run_interaction_statistics
        },
        EVAL_KEYS.RUN_TASK_EVALUATION: {
            EVAL_KEYS.RUN_TASK_METRICS: run_task_metrics,
            EVAL_KEYS.RUN_TASK_STATISTICS: run_task_statistics
        },
        EVAL_KEYS.RUN_CUSTOM_EVALUATION: {
            EVAL_KEYS.CONSTRAINT_RESULTS: run_constr_metrics,
            EVAL_KEYS.CONSTRAINT_DIFF_PARAM_RESULTS: recorded_same_constr_diff_params_counts
        }
    }

def convert_run_data_to_json(
    conversations_eval: dict[str, dict[str, Any]],
    run_evaluation: dict[str, dict[str, Any]]
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Converts the raw data of the run evaluation into json-writable data."""
    # converting the raw interaction data into json-friendly data
    for conversation_eval in conversations_eval.values():
        interactions_eval = conversation_eval[EVAL_KEYS.INTERACTIONS]
        for interaction_eval in interactions_eval:
            interaction_eval[EVAL_KEYS.INTERACTION_EVALUATION] =\
                convert_interaction_data_to_json(interaction_eval[EVAL_KEYS.INTERACTION_EVALUATION])
    # converting the raw run evaluation data into json-friendly data
    run_custom_evaluation = run_evaluation[EVAL_KEYS.RUN_CUSTOM_EVALUATION]
    run_custom_evaluation[EVAL_KEYS.CONSTRAINT_RESULTS] = encode_tuple_keys(run_custom_evaluation[EVAL_KEYS.CONSTRAINT_RESULTS])
    run_custom_evaluation[EVAL_KEYS.CONSTRAINT_DIFF_PARAM_RESULTS] = encode_tuple_keys(run_custom_evaluation[EVAL_KEYS.CONSTRAINT_DIFF_PARAM_RESULTS])
    # return the not copied data
    return conversations_eval, run_evaluation

def convert_json_to_run_data(
    conversations_eval: dict[str, dict[str, Any]],
    run_evaluation: dict[str, dict[str, Any]]
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Converts json-loaded run evaluation data back into raw Python data."""
    # converting the json-friendly interaction data back into raw interaction data
    for conversation_eval in conversations_eval.values():
        interactions_eval = conversation_eval[EVAL_KEYS.INTERACTIONS]
        for interaction_eval in interactions_eval:
            interaction_eval[EVAL_KEYS.INTERACTION_EVALUATION] =\
                convert_json_to_interaction_data(interaction_eval[EVAL_KEYS.INTERACTION_EVALUATION])
    # converting the json-friendly run evaluation data back into raw tuple-key data
    run_custom_evaluation = run_evaluation[EVAL_KEYS.RUN_CUSTOM_EVALUATION]
    run_custom_evaluation[EVAL_KEYS.CONSTRAINT_RESULTS] = decode_tuple_keys(run_custom_evaluation[EVAL_KEYS.CONSTRAINT_RESULTS])
    run_custom_evaluation[EVAL_KEYS.CONSTRAINT_DIFF_PARAM_RESULTS] = decode_tuple_keys(run_custom_evaluation[EVAL_KEYS.CONSTRAINT_DIFF_PARAM_RESULTS])
    # return the not copied data, mirroring convert_run_data_to_json
    return conversations_eval, run_evaluation