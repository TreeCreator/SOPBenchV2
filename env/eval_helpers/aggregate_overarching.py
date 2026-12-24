"""Aggregates the existing evaluations, metrics or statistics, across multiple dimensions"""

from env.variables import EVAL_KEYS
from env.helpers.basic_operation import freeze_value
from env.eval_helpers.statistics_tools import aggregate_statistics

import copy
from collections.abc import Iterator
from itertools import combinations
from tqdm import tqdm
from typing import Any


"""Overarching aggregation helpers"""

def collect_run_evaluations(
    eval_data_iterator: Iterator[tuple[Any, str | None]],
    *,
    display_progress: bool = False,
    num_runs: int | None = None
) -> tuple:
    """Gathers the run evaluation data, like the interaction evaluations."""
    list_run_args = []
    list_run_interaction_metrics, list_run_interaction_statistics = [], []
    list_run_task_metrics, list_run_task_statistics = [], []
    list_run_custom_evaluations = []
    for eval_data, _ in tqdm(
        eval_data_iterator,
        total=num_runs,
        desc="Gathering run evaluations",
        disable=not display_progress
    ):
        # retrieve the data
        run_args = eval_data[EVAL_KEYS.ARGS]
        run_evaluation = eval_data[EVAL_KEYS.RUN_EVALUATION]
        run_interaction_evaluation = run_evaluation[EVAL_KEYS.RUN_INTERACTION_EVALUATION]
        run_interaction_metrics = run_interaction_evaluation[EVAL_KEYS.RUN_INTERACTION_METRICS]
        run_interaction_statistics = run_interaction_evaluation[EVAL_KEYS.RUN_INTERACTION_STATISTICS]
        run_task_evaluation = run_evaluation[EVAL_KEYS.RUN_TASK_EVALUATION]
        run_task_metrics = run_task_evaluation[EVAL_KEYS.RUN_TASK_METRICS]
        run_task_statistics = run_task_evaluation[EVAL_KEYS.RUN_TASK_STATISTICS]
        run_custom_evaluation = run_evaluation[EVAL_KEYS.RUN_CUSTOM_EVALUATION]
        # store the data
        list_run_args.append(run_args)
        list_run_interaction_metrics.append(run_interaction_metrics)
        list_run_interaction_statistics.append(run_interaction_statistics)
        list_run_task_metrics.append(run_task_metrics)
        list_run_task_statistics.append(run_task_statistics)
        list_run_custom_evaluations.append(run_custom_evaluation)
    return (
        list_run_args,
        list_run_interaction_metrics,
        list_run_interaction_statistics,
        list_run_task_metrics,
        list_run_task_statistics,
        list_run_custom_evaluations
    )

def get_variable_arg_values(list_args: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """
    Returns variable arg keys mapped to their observed values in first-seen order.
    `dict` Python 3.7+ preserve the key order in the order they were added in the dictionary.
    """
    arg_values: dict[str, list[Any]] = {}
    arg_value_sets: dict[str, set[Any]] = {}
    for args in list_args:
        for key, value in args.items():
            frozen_value = freeze_value(value)
            if key not in arg_values:
                arg_values[key] = []
                arg_value_sets[key] = set()
            if frozen_value in arg_value_sets[key]: continue
            arg_value_sets[key].add(frozen_value)
            arg_values[key].append(value)
    return {
        key: values
        for key, values in arg_values.items()
        if len(values) > 1
    }

def get_group_key(args: dict[str, Any], kept_dimension_keys: tuple[str, ...]) -> tuple[Any, ...]:
    """
    Builds the hashable grouping key for the selected non-collapsed dimensions.
    Example: `(("value", "bar2"), ("value", "baz1"))`.
    """
    return tuple(freeze_value(args.get(key)) for key in kept_dimension_keys)

def get_group_labels(args: dict[str, Any], kept_dimension_keys: tuple[str, ...]) -> tuple[Any, ...]:
    """
    Builds the nested output labels for the selected non-collapsed dimensions.
    Example: `("bar2", "baz1")`.
    """
    return tuple(args.get(key) for key in kept_dimension_keys)

def add_run_constr_succ_res(d: dict[str, list[int | float]], d_part: dict[str, list[int | float]]) -> dict[str, list[int | float]]:
    """
    Adds the `d_part` of the constraint result successes to the aggregated `d`.
    Used for aggregating the aggregated constraint results.
    """
    def add_constr_succ_res(l: list[int | float], l_part: list[int | float]) -> list[int | float]:
        """Adds the incoming constraint result to the aggregated constraint result."""
        assert len(l) == len(l_part) and len(l) > 1
        l_total, l_part_total = l[-1], l_part[-1]
        for i in range(len(l) - 1): l[i] = l[i] * l_total + l_part[i] * l_part_total
        l[-1] = l_new_total = l_total + l_part_total
        for i in range(len(l) - 1): l[i] /= l_new_total
        return l
    for key, value in d_part.items():
        d[key] = copy.deepcopy(value) if key not in d else add_constr_succ_res(d[key], value)
    return d

def set_nested_evaluation(d: dict[Any, Any], labels: tuple[Any, ...], evaluation: dict[str, Any]) -> None:
    """Sets an aggregation result in the nested evaluation dictionary."""
    if len(labels) == 0: return
    d_curr = d
    for label in labels[:-1]:
        if label not in d_curr: d_curr[label] = {}
        d_curr = d_curr[label]
    d_curr[labels[-1]] = evaluation


"""Aggregates the evaluations over a set of runs"""

def aggregate_overarching(
    eval_data_iterator: Iterator[tuple[Any, str | None]],
    *,
    display_progress: bool = False,
    num_runs: int | None = None
) -> dict[str, Any]:
    """
    Aggregates the evaluations over a set of runs.

    In addition to aggregating over this set of runs, this function also gathers the results over all variable axes.
    Collapsed dimensions are written as the argument name, while uncollapsed dimensions are written as `by_<arg_name>`.
    """
    # gather the run evaluations
    (
        list_run_args,
        list_run_interaction_metrics,
        list_run_interaction_statistics,
        list_run_task_metrics,
        list_run_task_statistics,
        list_run_custom_evaluations
    ) = collect_run_evaluations(
        eval_data_iterator,
        display_progress=display_progress,
        num_runs=num_runs
    )
    if len(list_run_args) == 0: return {}
    # process the list of args to the arg_specs
    variable_arg_values = get_variable_arg_values(list_run_args)
    variable_arg_keys = list(variable_arg_values)
    def get_dimension_key(kept_dimension_keys: tuple[str, ...]) -> str:
        """Builds the top-level evaluation key from collapsed and uncollapsed dimensions."""
        kept_dimension_keys_set = set(kept_dimension_keys)
        dimension_key_parts = []
        for variable_arg_key in variable_arg_keys:
            if variable_arg_key in kept_dimension_keys_set:
                dimension_key_parts.append(f"by_{variable_arg_key}")
            else:
                dimension_key_parts.append(variable_arg_key)
        return "-".join(dimension_key_parts) if dimension_key_parts else EVAL_KEYS.DIMENSION_ALL
    # collect the results at the indicies
    def aggregate_run_indices(indices: list[int]) -> dict[str, Any]:
        """Aggregates all run-level evaluations for the selected run indices."""
        # aggregating the constraint results
        constraint_results, constraint_diff_param_results = {}, {}
        for i in indices:
            run_custom_evaluation = list_run_custom_evaluations[i]
            run_constraint_results = run_custom_evaluation[EVAL_KEYS.CONSTRAINT_RESULTS]
            run_constraint_diff_param_results = run_custom_evaluation[EVAL_KEYS.CONSTRAINT_DIFF_PARAM_RESULTS]
            constraint_results = add_run_constr_succ_res(constraint_results, run_constraint_results)
            constraint_diff_param_results = add_run_constr_succ_res(constraint_diff_param_results, run_constraint_diff_param_results)
        # aggregating the metrics and statistics
        return {
            EVAL_KEYS.OVERALL_INTERACTION_EVALUATION: {
                EVAL_KEYS.OVERALL_INTERACTION_METRICS: aggregate_statistics(
                    [list_run_interaction_metrics[i] for i in indices],
                    total_key=EVAL_KEYS.INTERACTION_COUNT
                ),
                EVAL_KEYS.OVERALL_INTERACTION_STATISTICS: aggregate_statistics(
                    [list_run_interaction_statistics[i] for i in indices],
                    total_key=EVAL_KEYS.INTERACTION_COUNT
                )
            },
            EVAL_KEYS.OVERALL_TASK_EVALUATION: {
                EVAL_KEYS.OVERALL_TASK_METRICS: aggregate_statistics(
                    [list_run_task_metrics[i] for i in indices],
                    total_key=EVAL_KEYS.TASK_COUNT
                ),
                EVAL_KEYS.OVERALL_TASK_STATISTICS: aggregate_statistics(
                    [list_run_task_statistics[i] for i in indices],
                    total_key=EVAL_KEYS.TASK_COUNT
                )
            },
            EVAL_KEYS.OVERALL_CUSTOM_EVALUATION: {
                EVAL_KEYS.OVERALL_CONSTRAINT_RESULTS: constraint_results,
                EVAL_KEYS.OVERALL_CONSTRAINT_DIFF_PARAM_RESULTS: constraint_diff_param_results
            }
        }
    # for each dimension specification, get the group keys (each a path to the aggregated evalaution)
    overarching_evaluation: dict[str, Any] = {}
    def add_aggregation(kept_dimension_keys: tuple[str, ...]) -> None:
        """Aggregates over the selected kept dimensions and adds the results to the overarching evaluation."""
        # derive the dimension key
        dimension_key = get_dimension_key(kept_dimension_keys)
        if len(kept_dimension_keys) == 0:
            overarching_evaluation[dimension_key] = aggregate_run_indices(list(range(len(list_run_args))))
            return
        # derives the group permutations based on the kept dimension keys
        groups: dict[tuple[Any, ...], list[int]] = {} # groups of runs
        group_labels: dict[tuple[Any, ...], tuple[str, ...]] = {} # nested path to the value
        for i, run_args in enumerate(list_run_args):
            group_key = get_group_key(run_args, kept_dimension_keys)
            if group_key not in groups:
                groups[group_key] = []
                group_labels[group_key] = get_group_labels(run_args, kept_dimension_keys)
            groups[group_key].append(i)
        # for each group, aggregate the evaluations accordingly based on the group key and indicies it represents
        dimension_evaluation: dict[str, Any] = {}
        for group_key, indices in groups.items():
            labels = group_labels[group_key]
            evaluation = aggregate_run_indices(indices)
            set_nested_evaluation(dimension_evaluation, labels, evaluation)
        # set the dimension evaluation at the dimension evaluation
        overarching_evaluation[dimension_key] = dimension_evaluation
    # Keep 0 dimensions, then 1 dimension, ..., up to n - 1 dimensions. Finest group collapses exactly one variable dimension.
    max_num_kept_dimensions = max(len(variable_arg_keys), 1)
    for num_kept_dimensions in range(max_num_kept_dimensions):
        for kept_dimension_keys in combinations(variable_arg_keys, num_kept_dimensions):
            add_aggregation(kept_dimension_keys)
    return overarching_evaluation


"""Aggregates evaluations in a custom way"""

def aggregate_overarching_custom(
    eval_data_iterator: Iterator[tuple[Any, str | None]],
    *,
    display_progress: bool = False,
    num_runs: int | None = None
) -> dict[str, Any]:
    
    return {}