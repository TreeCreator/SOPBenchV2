"""
Automatically gathers the statistics of a series of evaluations of various different metrics.
"""

from env.variables import KEYS
from env.helpers.basic_operation import as_type

import copy
import numpy as np
from collections import Counter
from collections.abc import Iterable
from typing import Any

PROPORTION_MARKER = "_prop"
MEAN_MARKER = "_mean"
TOTAL_MARKER = "_total"
DISTRIBUTION_MARKER = "_distr"


"""Helper functions"""

def key_prop(key: str): return f"{key}{PROPORTION_MARKER}"

def key_mean(key: str): return f"{key}{MEAN_MARKER}"

def key_total(key: str): return f"{key}{TOTAL_MARKER}"

def key_distr(key: str): return f"{key}{DISTRIBUTION_MARKER}"

def _py_scalar(x: Any) -> int | float | bool:
    """Convert NumPy scalar values into native Python scalar values."""
    if isinstance(x, np.generic): return x.item()
    return x

def simple_statistics(data: list[int | float | bool], data_name: str | None = None) -> dict[str, int | float]:
    """Calculates the mean, std, median, min and max of the data."""
    label = f"{data_name}_" if data_name else ""
    simple_statistics = {
        f"{label}mean": _py_scalar(np.mean(data)) if data else 0,
        f"{label}std": _py_scalar(np.std(data)) if data else 0,
        f"{label}median": _py_scalar(np.median(data)) if data else 0,
        f"{label}min": _py_scalar(np.min(data)) if data else 0,
        f"{label}max": _py_scalar(np.max(data)) if data else 0,
        f"{label}count": len(data) if data else 0,
    }
    return {key: round(value, 6) for key, value in simple_statistics.items()}


"""Statistics tools"""

def evaluation_statistics(
    evaluations: list[dict[str, Any]] | dict[str, Any],
    *,
    mean_params: str | list[str] | None = None,
    prop_params: str | list[str] | None = None,
    stat_params: str | list[str] | None = None,
    display_totals: bool = False,
    total_key: str = KEYS.STATISTICS_TOTAL
) -> dict[str, int | float | dict[str, int]]:
    """
    Calculates the statistics of all simulations of the same evaluation metrics.
    Calculates distributions of qualitative (string) results, calculates total for quantitative (numeric) results, and calculates averages, if specified.
    
    Args:
        evaluations (list[dict]): A list of evaluations to run statistics over.
        mean_params (str | list[str] | None): Parameters that need averages calculated, has no `prop_params` nor `stat_params` elements.
            Use the string `all` to use all keys in the evaluations.
        prop_params (str | list[str] | None): The same as `mean_params`, only the label will reported with `{label}_prop` instead of `{label}_mean`.
            Use the string `all` to use all keys in the evaluations. 
        stat_params (str | list[str] | None): parameters that need statistics (mean, std, etc.) calculated
            Use the string `all` to use all keys in the evaluations.
        display_totals (bool): Determines if the parameter totals should be added along with the non-proportion metrics.
        total_key (str): The key where the total count is stored.
    
    Returns:
        dict: a dictionary for the statistics of the inputted list of evaluations
    """
    if isinstance(evaluations, dict): evaluations = [evaluations]
    if not evaluations: return {}
    evaluation_param_keys = list(evaluations[0].keys()) if len(evaluations) > 0 else []
    def get_elements(param_keys: list[str] | str | None = None) -> list[str]:
        if param_keys is None: return []
        if isinstance(param_keys, str):
            if param_keys == "all": param_keys = evaluation_param_keys
            else: param_keys = []
        return param_keys
    stat_params_set = set(get_elements(stat_params))
    # calculating statistics one pass through
    param_totals: dict[str, int | float] = {}
    param_data: dict[str, list[int | float | bool]] = {}
    evaluation_count = len(evaluations)
    statistics: dict[str, int | float | dict[str, int]] = {total_key: evaluation_count}
    for evaluation in evaluations:
        # adding to totals
        for key, value in evaluation.items():
            # distribution of results for qualitative items
            if isinstance(value, str):
                stats_key = key_distr(key)
                if stats_key not in statistics: statistics[stats_key] = {value: 1}
                else:
                    distr = as_type(statistics[stats_key], dict)
                    if value not in distr: distr[value] = 1
                    else: distr[value] += 1
                continue
            # add the results together for a dictionary
            if isinstance(value, dict):
                stats_key = key_total(key)
                if any(not isinstance(v, (int, float)) for v in value.values()): continue # only accept numbers
                if stats_key not in statistics: statistics[stats_key] = copy.deepcopy(value)
                else:
                    aggr_stat = as_type(statistics[stats_key], dict)
                    for k, v in value.items():
                        if k not in aggr_stat: aggr_stat[k] = v
                        else: aggr_stat[k] += v
                continue
            # skip other types of outputs, no need to copy
            elif not isinstance(value, (bool, int, float)): continue
            # gather data for statistics results
            elif key in stat_params_set:
                if key not in param_data: param_data[key] = [value]
                else: param_data[key].append(value)
                continue
            # gather totals for quantitative results
            stats_key = key_total(key)
            if stats_key not in param_totals: param_totals[stats_key] = 0
            param_totals[stats_key] = as_type(param_totals[stats_key], (int, float)) + (int(value) if isinstance(value, bool) else value)
    # calculating the statistics, keep the same order of keys
    mean_params_set = set(get_elements(mean_params)) - stat_params_set
    prop_params_set = set(get_elements(prop_params)) - stat_params_set
    for param in evaluation_param_keys:
        if key_total(param) not in param_totals: continue
        if param in prop_params_set: stats_key = key_prop(param)
        elif param in mean_params_set: stats_key = key_mean(param)
        else: continue
        statistics[stats_key] = round(as_type(param_totals[key_total(param)], (int, float)) / evaluation_count, 6) # calculate mean or proportion
        if display_totals and param not in prop_params_set: statistics[key_total(param)] = param_totals[key_total(param)] # add the count if calculating mean
    for key, pd in param_data.items(): statistics |= simple_statistics(pd, key)
    return statistics

def aggregate_statistics(
    list_statistics: list[dict[str, Any]],
    *,
    allowed_statistic_types: list[tuple[str, type | tuple[type, ...]]] = [
        (TOTAL_MARKER, (int, float)),
        (DISTRIBUTION_MARKER, dict),
        (PROPORTION_MARKER, float),
        (MEAN_MARKER, float)
    ],
    total_key: str = KEYS.STATISTICS_TOTAL,
    total_marker: str = TOTAL_MARKER
) -> dict[str, int | float | dict]:
    """
    Calculates the statistics of all simulations of the same task. Statistics of the entire run.
    Calculates distributions of qualitative (string) results, calculates total for quantitative (numeric), averages if specified.
    Hard to calculate std, min, and max. This is because, at this stage, there is no access to the original data.
    
    Args:
        list_statistics (list[dict]):           a list of statistics results of the same evaluation metrics
        allowed_statistic_types (list[str]):    Endings of strings allowed in the aggregate stastistics.
            This is paired with the type(s) of data that exists at this key.
            Note that the allowed statistic types do not have to include `total_marker`.
        total_key (str):                        The key where the total count is located. Used to weight the different averages.
        total_marker (str):                     Marks with values are totals and not averages.
    
    Returns:
        dict: A dict of the aggregate statistics.
    """
    if not list_statistics: return {}
    # gather the aggregation attributes needed, gathering the totals
    aggr_stats: dict[str, int | float | dict] = {total_key: 0}
    for statistics in list_statistics:
        total = statistics[total_key]
        for key, value in statistics.items():
            if not isinstance(value, (int, float, dict)): continue
            if key == total_key: continue
            for stat_type, stat_data_type in allowed_statistic_types:
                if not key.endswith(stat_type): continue
                if not isinstance(value, stat_data_type): continue
                if key not in aggr_stats:
                    if isinstance(value, (int, float)):
                        aggr_stats[key] = value if stat_type == total_marker else value * total
                    elif isinstance(value, dict):
                        aggr_stats[key] = copy.deepcopy(value)
                else:
                    aggr_value = aggr_stats[key]
                    if isinstance(value, (int, float)) and isinstance(aggr_value, (int, float)):
                        aggr_value += value if stat_type == total_marker else value * total
                    elif isinstance(value, dict) and isinstance(aggr_value, dict): 
                        aggr_value = dict(Counter(aggr_value) + Counter(value))
                    aggr_stats[key] = aggr_value
                break
        aggr_stats[total_key] += total
    # calculating proportion and means
    def get_underlying_attribute(attribute: str, statistic_types: list[tuple[str, type | tuple[type, ...]]])-> str | None:
        for stat_type, _ in statistic_types:
            if attribute.endswith(stat_type): return attribute.removesuffix(stat_type)
        return None
    aggr_total = aggr_stats[total_key]
    assert isinstance(aggr_total, (int, float))
    for key, value in aggr_stats.items():
        if key == total_key or key.endswith(total_marker) or isinstance(value, dict): continue
        und_attr = get_underlying_attribute(key, allowed_statistic_types)
        if not und_attr: continue
        if not isinstance(value, (int, float)): continue
        aggr_stats[key] = round(value / aggr_total, 6)
    return aggr_stats