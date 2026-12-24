"""Domain-level evaluation helpers for overarching evaluation."""

from env.variables import EVAL_KEYS, domain_assistant_keys, domain_info_keys, domain_keys
from env.helpers import gather_action_default_dependencies, gather_action_default_process_graphs
from env.eval_helpers.aggregate_overarching import get_variable_arg_values
from env.eval_helpers.dep_pro_metrics import (
    calc_action_units,
    calc_constraint_units,
    domain_deppro_grapheditdistance,
)
from env.eval_helpers.statistics_tools import simple_statistics

import copy
from argparse import Namespace
from typing import Any


def _get_domains(
    list_args: list[tuple[Namespace, tuple[list[str], ...]]]
) -> list[str]:
    """Gets the domains to evaluate from the provided run argument list."""
    list_run_args = [vars(args) for args, _ in list_args]
    variable_arg_values = get_variable_arg_values(list_run_args)
    domains = variable_arg_values.get(EVAL_KEYS.DOMAIN, [])
    if not domains:
        domains = []
        seen_domains = set()
        for run_args in list_run_args:
            domain = run_args.get(EVAL_KEYS.DOMAIN)
            if domain in seen_domains:
                continue
            seen_domains.add(domain)
            domains.append(domain)
    return [
        domain for domain in domains
        if isinstance(domain, str) and domain in domain_keys
    ]


def _gather_domain_tasks(domain: str) -> dict[str, list[dict[str, Any]]]:
    """Builds the default dependency/process task payload for a domain."""
    domain_module = domain_info_keys[domain]
    assistant_module = domain_assistant_keys[domain]
    domain_system = domain_keys[domain](
        data=copy.deepcopy(domain_module.default_data),
        dep_params=copy.deepcopy(domain_module.default_dependency_parameters),
    )
    default_dependencies = gather_action_default_dependencies(
        assistant_module.action_required_dependencies,
        assistant_module.action_customizable_dependencies,
        default_dependency_option="required",
    )
    default_process_graphs = gather_action_default_process_graphs(
        domain_system,
        assistant_module,
        default_dependency_option="required",
    )
    return {
        action: [{
            "dependency": copy.deepcopy(default_dependencies[action]),
            "process": default_process_graphs[action].copy(),
        }]
        for action in default_dependencies
        if action in default_process_graphs
    }


def _evaluate_domain(domain: str) -> dict[str, Any]:
    """Evaluates a single domain's dependency/process statistics."""
    domain_tasks = _gather_domain_tasks(domain)
    constraint_units = []
    num_paths = []
    avg_path_lengths = []
    min_path_lengths = []
    max_path_lengths = []
    for task_list in domain_tasks.values():
        for task in task_list:
            constraint_units.append(calc_constraint_units(task["dependency"]))
            num_path, avg_path_length, min_path_length, max_path_length = calc_action_units(task["process"])
            num_paths.append(num_path)
            avg_path_lengths.append(avg_path_length)
            min_path_lengths.append(min_path_length)
            max_path_lengths.append(max_path_length)
    return {
        "num_actions": len(domain_tasks),
        "domain_statistics": domain_deppro_grapheditdistance(domain_tasks),
        "constraint_units": simple_statistics(constraint_units, "constraint_units"),
        "action_units": {
            **simple_statistics(num_paths, "num_paths"),
            **simple_statistics(avg_path_lengths, "avg_path_length"),
            **simple_statistics(min_path_lengths, "min_path_length"),
            **simple_statistics(max_path_lengths, "max_path_length"),
        },
    }


def domain_evaluation(
    list_args: list[tuple[Namespace, tuple[list[str], ...]]]
) -> dict[str, Any]:
    """Evaluates the domains implied by the overarching run arguments."""
    domains = _get_domains(list_args)
    return {
        domain: _evaluate_domain(domain)
        for domain in domains
    }
