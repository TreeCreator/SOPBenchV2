"""
Dependency construction
"""

from env.helpers.types import (
    EmptyConstr,
    Constr,
    CombConstr,
    Dep,
    EmptyAction,
    Action,
    CombAction,
    Pro,
    is_emptyconstr,
)
from env.helpers.basic_operation import (
    InvalidConstraintOption,
    InvalidDependency,
    inv_dep,
    dfsgather_constr_singles_dep_set,
    replace_param_mapping,
)
from env.helpers.pruning import dfsprune_dep_pro

import re
import copy
from typing import overload, Optional, Mapping, Callable, Any


def _constraint_name_and_polarity(name: str) -> tuple[str, bool]:
    is_negative = name.startswith("not ")
    return name.removeprefix("not ") if is_negative else name, is_negative


def dependency_values_equal(left: Any, right: Any) -> bool:
    """Compare dependency values while treating JSON lists like runtime tuples."""
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            dependency_values_equal(left_part, right_part)
            for left_part, right_part in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            dependency_values_equal(left[key], right[key]) for key in left
        )
    return left == right


def dependency_contains_selection_unit(dependency: Dep, selection_unit: Dep) -> bool:
    """Return whether an authored dependency selects one exact top-level unit."""
    if dependency_values_equal(dependency, selection_unit):
        return True
    if is_emptyconstr(dependency) or dependency[0] != "and":
        return False
    return any(
        dependency_contains_selection_unit(part, selection_unit)
        for part in dependency[1]
    )


"""inserts additional dependencies into a given dependency"""

# dfs replaces param keys found in dep parameter values with the param values
def dfsplace_dep_param_names(dep: Dep, params: Optional[dict[str, str]]) -> Dep:
    if is_emptyconstr(dep) or not params:
        return dep
    if dep[0] == "single":
        return dep[0], dep[1], replace_param_mapping(dep[2], params)
    list_dep: list[Dep] = []
    for dep_ele in dep[1]:
        list_dep.append(dfsplace_dep_param_names(dep_ele, params))
    return dep[0], list_dep
# incorporates the constraint dependencies into the action dependency
@overload
def dfsins_constr_deps(dep: EmptyConstr, constr_deps: dict[str, Dep], prune_dep: bool = True) -> EmptyConstr: ...
@overload
def dfsins_constr_deps(dep: Constr, constr_deps: dict[str, Dep], prune_dep: bool = True) -> Constr | CombConstr: ...
@overload
def dfsins_constr_deps(dep: CombConstr, constr_deps: dict[str, Dep], prune_dep: bool = True) -> CombConstr: ...
def dfsins_constr_deps(dep: Dep, constr_deps: dict[str, Dep], prune_dep: bool = True) -> Dep:
    if is_emptyconstr(dep): return dep
    dep_new = None
    match dep[0]:
        case "single":
            constr_str, is_negative = _constraint_name_and_polarity(dep[1])
            if not (constr_str in constr_deps and constr_deps[constr_str]): return dep
            constr_dep = dfsins_constr_deps(constr_deps[constr_str], constr_deps, prune_dep)
            constr_dep = dfsplace_dep_param_names(constr_dep, dep[2])
            dep_new = (
                ("gate", [inv_dep(constr_dep), dep])
                if is_negative
                else ("chain", [constr_dep, dep])
            )
        case "and" | "or" | "chain" | "gate" :
            dep_new = (dep[0], [dfsins_constr_deps(dep_part, constr_deps, prune_dep) for dep_part in dep[1]])
        case _: raise InvalidConstraintOption(f"invalid dependency option selected: {dep[0]}")
    return dfsprune_dep_pro(dep_new) if prune_dep else dep_new


def expand_action_dependencies_for_persistence(
    action_dependencies_original_full: Mapping[str, Dep],
    constraint_links: Mapping[str, tuple[str, dict[str, str]] | str],
    constraint_dependencies: Mapping[str, Dep],
    action_parameters: dict[str, set[str]],
    *,
    prune_dep: bool = True,
) -> dict[str, Dep]:
    """
    Expand persisted action dependencies with constraint-link prerequisites and
    constraint dependencies, without inserting action innate dependencies.
    """
    action_deps = copy.deepcopy(dict(action_dependencies_original_full))
    expanded: dict[str, Dep] = {}
    for action, dep in action_deps.items():
        expanded[action] = _dfsexpand_persisted_action_dep(
            dep,
            action_deps,
            constraint_links,
            action_parameters,
            constraint_dependencies,
            prune_dep=prune_dep,
            action_stack={action},
            constraint_stack=set(),
            constr_str_seen={},
        )
    return expanded


def _dfsexpand_persisted_action_dep(
    dep: Dep,
    action_deps: Mapping[str, Dep],
    constraint_links: Mapping[str, tuple[str, dict[str, str]] | str],
    action_parameters: dict[str, set[str]],
    constraint_dependencies: Mapping[str, Dep],
    *,
    prune_dep: bool,
    action_stack: set[str],
    constraint_stack: set[str],
    constr_str_seen: dict[str, dict[tuple, dict[str, str]]],
) -> Dep:
    if is_emptyconstr(dep):
        return dep
    match dep[0]:
        case "single":
            constr_name, is_negative = _constraint_name_and_polarity(dep[1])
            if constr_name in constraint_stack:
                raise InvalidDependency(
                    f"circular persisted dependency expansion at constraint {constr_name!r}"
                )

            if constr_name in constraint_links and constraint_links[constr_name]:
                linked_action, linked_mapping = get_cl_param_mapping(
                    (constr_name, dep[2]),
                    constraint_links,
                    action_parameters,
                    constr_str_seen,
                )
                if linked_action in action_stack:
                    raise InvalidDependency(
                        f"circular persisted dependency expansion through action {linked_action!r}"
                    )
                linked_dep = copy.deepcopy(action_deps.get(linked_action))
                if is_emptyconstr(linked_dep):
                    return dep
                linked_dep = dfsplace_dep_param_names(linked_dep, linked_mapping)
                linked_dep = _dfsexpand_persisted_action_dep(
                    linked_dep,
                    action_deps,
                    constraint_links,
                    action_parameters,
                    constraint_dependencies,
                    prune_dep=prune_dep,
                    action_stack=action_stack | {linked_action},
                    constraint_stack=constraint_stack | {constr_name},
                    constr_str_seen=constr_str_seen,
                )
                dep_new = ("gate", [inv_dep(linked_dep), dep]) if is_negative else ("chain", [linked_dep, dep])
                return dfsprune_dep_pro(dep_new) if prune_dep else dep_new

            if constr_name in constraint_dependencies and constraint_dependencies[constr_name]:
                constr_dep = copy.deepcopy(constraint_dependencies[constr_name])
                constr_dep = dfsplace_dep_param_names(constr_dep, dep[2])
                constr_dep = _dfsexpand_persisted_action_dep(
                    constr_dep,
                    action_deps,
                    constraint_links,
                    action_parameters,
                    constraint_dependencies,
                    prune_dep=prune_dep,
                    action_stack=action_stack,
                    constraint_stack=constraint_stack | {constr_name},
                    constr_str_seen=constr_str_seen,
                )
                dep_new = ("gate", [inv_dep(constr_dep), dep]) if is_negative else ("chain", [constr_dep, dep])
                return dfsprune_dep_pro(dep_new) if prune_dep else dep_new

            return dep
        case "and" | "or" | "chain" | "gate":
            dep_new = (
                dep[0],
                [
                    _dfsexpand_persisted_action_dep(
                        dep_part,
                        action_deps,
                        constraint_links,
                        action_parameters,
                        constraint_dependencies,
                        prune_dep=prune_dep,
                        action_stack=action_stack,
                        constraint_stack=constraint_stack,
                        constr_str_seen=constr_str_seen,
                    )
                    for dep_part in dep[1]
                ],
            )
            return dfsprune_dep_pro(dep_new) if prune_dep else dep_new
        case _:
            raise InvalidConstraintOption(f"invalid dependency option selected: {dep[0]}")

"""gathers the action dependency with contraint links and constraint dependencies"""

# given the constraint and the constr_str_seen, the function gives the proper function call (parameters previously found or brand new)
def get_cl_param_mapping(
    constr: tuple[str, Optional[dict[str, str]]],
    constr_links: Mapping[str, tuple[str, dict[str, str]] | str],
    action_parameters: dict[str, set],
    constr_str_seen: dict[str, dict[tuple, dict[str, str]]] | None = None
):
    if constr_str_seen is None: constr_str_seen = {}
    constr_str, constr_param_mapping = constr
    # parse the contraint link action and parameter mapping
    cl_tuple = constr_links[constr_str]
    cl_action, cl_param_mapping = copy.deepcopy(cl_tuple) if isinstance(cl_tuple, tuple) else\
        (copy.deepcopy(cl_tuple), {})
    cl_param_mapping = cl_param_mapping if cl_param_mapping else {}
    for key in cl_param_mapping:
        if constr_param_mapping and cl_param_mapping[key] in constr_param_mapping: cl_param_mapping[key] = constr_param_mapping[cl_param_mapping[key]]
    # find the parameters of the current dependency and the linked action depedency
    constr_param_values = set(constr_param_mapping.values()) if constr_param_mapping else set()
    depnew_param_values_new = copy.deepcopy(action_parameters[cl_action])
    for key in cl_param_mapping: depnew_param_values_new.remove(key)
    # load and/or record the correct parameter mapping
    key_param = tuple(sorted(list(constr_param_values)))
    if constr_str not in constr_str_seen:
        value_param_mapping = {key:key for key in depnew_param_values_new}
        constr_str_seen[constr_str] = {key_param: value_param_mapping}
    elif key_param not in constr_str_seen[constr_str]:
        # new mapping determined by count, could also do it by the constr params
        dpvn_param_mapping = {}
        for param_value in depnew_param_values_new:
            param_value_variations = [constr_str_seen[constr_str][kp_other][param_value] for kp_other in constr_str_seen[constr_str]]
            pvv_counts = [int(re.sub(param_value, "", pvv)) for pvv in param_value_variations if pvv != param_value]
            new_count = (max(pvv_counts) + 1) if pvv_counts else 0
            dpvn_param_mapping[param_value] = param_value + str(new_count)
        constr_str_seen[constr_str][key_param] = dpvn_param_mapping
    cl_param_mapping |= constr_str_seen[constr_str][key_param]
    # return the action
    return cl_action, cl_param_mapping

# recursively inserts constraint links, constraint dependencies, and action innate dependencies
# default deps already has constraint dependencies, inversing a chain is only inverting the last element
def dfsins_cl_cd_aid(
    dep: Dep,
    act_deps: dict[str, Dep],
    constr_links: dict[str, tuple[str, dict[str, str]]],
    act_innate_deps: dict[str, Dep],
    constr_deps: dict[str, Dep],
    action_parameters: dict[str, set[str]],
    prune_dep: bool = True,
    constr_str_seen: dict[str, dict[tuple, dict]] | None = None # default argument values are created once at function definition time, not every function call
) -> Dep:
    """
    Adds the constraint information for task generation.

    Args:
        dep (tuple): target dependency to insert additional information into
        act_deps (dict): full set of the action dependencies (for constraint links)
        constr_links (dict): constraint to action links (for constraint links)
        act_innate_deps (dict): innate dependencies for each action (for constriant links)
        constr_deps (dict): constraint dependencies for each constraint
        action_parameters (dict): parameters of each action
        prune_dep (bool, optional): prune the dependency at the end
        constr_str_seen (dict, optional): Not inputted by the user, used to keep track of constraint link additional parameters

    Returns:
        tuple: New dependency tuple with the aid, cl, and cd inserted.

    Raises:
        InvalidConstraintOption: Invalid constraint option was chosen.
    """
    if constr_str_seen is None: constr_str_seen = {}
    if is_emptyconstr(dep): return None
    dep_new = None
    ad, cl, aid, cd = act_deps, constr_links, act_innate_deps, constr_deps
    match dep[0]:
        case "single":
            constr_str, is_negative = _constraint_name_and_polarity(dep[1])
            # constraint is in constraint links
            if constr_str in cl and cl[constr_str]:
                cl_action, cl_action_params = get_cl_param_mapping((constr_str, dep[2]), constr_links, action_parameters, constr_str_seen)
                constr_single = (
                    "single",
                    ("not " + cl_action) if is_negative else cl_action,
                    cl_action_params,
                )
                dep_new = dfsins_cl_cd_aid(constr_single, ad, cl, aid, cd, action_parameters, prune_dep, constr_str_seen)
            # constraint (is an action) seen in action innate dependencies or seen in constraint processes
            else:
                constr_locs = [aid, ad, cd]
                dep_new_chain = []
                for constr_loc in constr_locs:
                    if not(constr_str in constr_loc and constr_loc[constr_str]): continue
                    dep_new_prev = dfsplace_dep_param_names(constr_loc[constr_str], dep[2])
                    dep_new_prev = dfsins_cl_cd_aid(dep_new_prev, ad, cl, aid, cd, action_parameters, prune_dep, constr_str_seen)
                    if dep_new_prev:
                        dep_new_chain.append(
                            inv_dep(dep_new_prev)
                            if is_negative
                            else dep_new_prev
                        )
                dep_new_chain.append(dep)
                dep_new = (
                    ("gate" if is_negative else "chain", dep_new_chain)
                    if len(dep_new_chain) > 1
                    else dep_new_chain[0]
                )
        case "and" | "or" | "chain" | "gate":
            dep_new = (dep[0], [dfsins_cl_cd_aid(dep_part, ad, cl, aid, cd, action_parameters, prune_dep, constr_str_seen) for dep_part in dep[1]])
        case _: raise InvalidConstraintOption(f"invalid dependency option selected: {dep[0]}")        
    return dfsprune_dep_pro(dep_new) if prune_dep else dep_new


"""retrieves the action dependencies for the domain"""

def gather_action_deps_with_additional_info(
    action_dependencies_original_full: dict[str, Dep],
    prune_dep: bool = True,
    **kwargs,
) -> dict[str, Dep]:
    """
    From the original action dependencies for a domain, the contraint dependencies are inserted in order,
    constructing the domain's full action dependencies.
    
    Use these keys to construct domain dependencies with constraint dependencies:
    * constr_deps
    
    Use these keys to construct domain dependencies with everything for task enumeration:
    * constr_links
    * act_innate_deps
    * constr_deps
    * action_parameters
    """
    adof = action_dependencies_original_full
    # select the correct insertion function
    keys_dfsins_cl_cd_aid = ["constr_links", "act_innate_deps", "constr_deps", "action_parameters"]
    dfsins_additional_info:Optional[Callable] = None
    additional_info:Optional[dict] = None
    if not all(k in kwargs for k in keys_dfsins_cl_cd_aid):
        dfsins_additional_info = dfsins_constr_deps
        additional_info = {"constr_deps": kwargs["constr_deps"]}
    else:
        dfsins_additional_info = dfsins_cl_cd_aid
        additional_info = {k: kwargs[k] for k in keys_dfsins_cl_cd_aid}
        additional_info["act_deps"] = action_dependencies_original_full
    # naive construct dependency full with constraint dependencies to reveal action dependencies
    naive_action_dependencies_full = {action: dfsins_additional_info(dep=adof[action], prune_dep=prune_dep, **additional_info) for action in adof}
    # retrieve the action on action dependencies
    constr_dependencies_actions = {}
    for action in naive_action_dependencies_full:
        action_constr_singles = dfsgather_constr_singles_dep_set(naive_action_dependencies_full[action])
        constr_dependencies_actions[action] = set(ele[1] for ele in action_constr_singles if ele[1] in naive_action_dependencies_full) if action_constr_singles else set()
    # establish the order of actions dependency construction based on the constraint dependencies
    action_dependency_construction_order = adco = {} # mapping from the action to the order
    while len(action_dependency_construction_order) < len(constr_dependencies_actions):
        for action in constr_dependencies_actions:
            # order already determined
            if action in adco: continue
            # no needed action, order is 0
            if not constr_dependencies_actions[action]: adco[action] = 0
            # order is 1 + max of the dependent actions
            elif constr_dependencies_actions[action].issubset(adco):
                adco[action] = 1 + max(adco[action] for action in constr_dependencies_actions[action])
    # insert the constraint dependencies based on the order
    action_dependencies_full = {}
    for order in range(max(adco.values())+1):
        for action in action_dependency_construction_order:
            if adco[action] != order: continue
            action_dependencies_full[action] = dfsins_additional_info(dep=adof[action], prune_dep=prune_dep, **additional_info)
    return action_dependencies_full

# gathers the default dependencies for each action
def gather_action_default_dependencies(
    action_required_dependencies: dict[str, Dep],
    action_customizable_dependencies: dict[str, Dep | list[Dep]],
    constraint_dependencies: Optional[dict[str, Dep]] = None,
    default_dependency_option: str = "required",
    prune_dep: bool = True
) -> dict[str, Dep]:
    default_dep_full: dict[str, Dep] = copy.deepcopy(action_required_dependencies)
    if default_dependency_option == "full":
        for action in default_dep_full:
            action_cust_dep_raw = copy.deepcopy(action_customizable_dependencies[action])
            action_cust_dep: Dep = ("and", action_cust_dep_raw) if isinstance(action_cust_dep_raw, list) else action_cust_dep_raw
            if default_dep_full[action] and action_cust_dep:
                default_dep_full[action] = ("and", [default_dep_full[action], action_cust_dep])
            elif action_cust_dep: default_dep_full[action] = action_cust_dep
    if constraint_dependencies:
        default_dep_full = gather_action_deps_with_additional_info(default_dep_full, prune_dep=prune_dep, constr_deps=constraint_dependencies)
    return {action: dfsprune_dep_pro(default_dep_full[action]) for action in default_dep_full} if prune_dep else default_dep_full


def insert_top_level_aid_into_action_deps(
    action_dependencies_full: Mapping[str, Dep],
    act_innate_deps: Mapping[str, Dep],
    prune_dep:bool=True,
)->dict[str, Dep]:
    """
    Prepends each action's innate dependency as a top-level prerequisite for the
    shared permutation tree used by prompting and verifier reporting.
    """
    action_dependencies_new: dict[str, Dep] = {}
    for action, dep in action_dependencies_full.items():
        dep_new: Dep = copy.deepcopy(dep)
        aid_dep: Dep = copy.deepcopy(act_innate_deps.get(action))
        if aid_dep and dep_new:
            dep_new = ("chain", [aid_dep, dep_new])
        elif aid_dep:
            dep_new = aid_dep
        action_dependencies_new[action] = dfsprune_dep_pro(dep_new) if prune_dep and dep_new else dep_new
    return action_dependencies_new


def reconstruct_enriched_action_dependencies(
    action_dependencies_original_full: Mapping[str, Dep],
    *,
    constraint_links: Mapping[str, Any],
    action_innate_dependencies: Mapping[str, Dep],
    constraint_dependencies: Mapping[str, Dep],
    action_parameters: Mapping[str, set[str]],
    prune_dep: bool = True,
) -> dict[str, Dep]:
    """Rebuild the canonical dependency tree used for generated task-info."""
    enriched = gather_action_deps_with_additional_info(
        dict(action_dependencies_original_full),
        prune_dep=prune_dep,
        constr_links=dict(constraint_links),
        act_innate_deps=dict(action_innate_dependencies),
        constr_deps=dict(constraint_dependencies),
        action_parameters=dict(action_parameters),
    )
    return insert_top_level_aid_into_action_deps(
        enriched,
        action_innate_dependencies,
        prune_dep=prune_dep,
    )
