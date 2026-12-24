"""
Permutation of the dependencies and their results to produce different tasks
"""

from env.helpers import (
    CombConstr,
    Constr,
    Dep,
    InvalidConstraintOption,
    is_combconstr,
    is_constr,
    is_emptyconstr,
    orig_dep,
    dfsprune_dep_pro,
    dfsgather_constr_singles_dep_set,
    dfsins_constr_deps,
    gather_action_default_dependencies,
    dfsins_cl_cd_aid,
    ProGraph,
    calc_action_avg_dist_from_root,
)

import copy
import random, bisect
from itertools import chain, combinations, product, accumulate
from typing import Optional, TypeVar, Mapping, TypeGuard
from env.helpers.types import CombinationType
from env.gen_helpers.sequence_identity import (
    CanonicalDep,
    canonical_dependency_identity,
    canonical_hconstr_key,
    constraint_name_is_negated,
)

K = TypeVar("K")


def _is_dep_like(dep: object) -> TypeGuard[Dep]:
    if dep is None or dep is True or dep is False or dep == ():
        return True
    if not isinstance(dep, tuple) or len(dep) < 2 or not isinstance(dep[0], str):
        return False
    if dep[0] == "single":
        return len(dep) == 3 and (dep[2] is None or isinstance(dep[2], (dict, list, tuple)))
    return dep[0] in {"and", "or", "chain", "gate"} and len(dep) == 2 and isinstance(dep[1], (list, tuple))


def _single_dep_polarity_identity(dep: Constr) -> tuple[tuple, bool]:
    return canonical_hconstr_key(dep), constraint_name_is_negated(dep[1])


"""Dependency permutations for tasks"""

# specifically checks for xor or xnor cases, where we need to allow for k = max
def check_xor_xnor(dep: Dep)->bool:
    if not is_combconstr(dep) or dep[0] != "or" or len(dep[1]) != 2: return False
    and0_dep, and1_dep = dep[1]
    if not is_combconstr(and0_dep) or not is_combconstr(and1_dep): return False
    if and0_dep[0] != "and" or and1_dep[0] != "and" or len(and0_dep[1]) != 2 or len(and1_dep[1]) != 2: return False
    and0_unit0, and0_unit1 = and0_dep[1]
    and1_unit0, and1_unit1 = and1_dep[1]
    if (
        not is_constr(and0_unit0)
        or not is_constr(and0_unit1)
        or not is_constr(and1_unit0)
        or not is_constr(and1_unit1)
    ):
        return False
    and0_dep0 = _single_dep_polarity_identity(and0_unit0)
    and0_dep1 = _single_dep_polarity_identity(and0_unit1)
    and1_dep0_key, and1_dep0_negated = _single_dep_polarity_identity(and1_unit0)
    and1_dep1_key, and1_dep1_negated = _single_dep_polarity_identity(and1_unit1)
    and1_invdep0 = and1_dep0_key, not and1_dep0_negated
    and1_invdep1 = and1_dep1_key, not and1_dep1_negated
    return and0_dep0 == and1_invdep0 and and0_dep1 == and1_invdep1 or and0_dep0 == and1_invdep1 and and0_dep1 == and1_invdep0

# finds the number of permutations in a permutation dictionary
def num_permutations(perm_dict:dict)->int: return len(perm_dict[list(perm_dict.keys())[0]]) if perm_dict else 0

def get_dep_combs(
    dep: CombConstr,
    list_dep_perms_part:list,
    set_dep_perms_part_constr:set,
    ind_fail:tuple,
    ind_skip:tuple=tuple(),
    skip_outcome:Optional[bool]=None,
)->dict[tuple,list]:
    """
    Given the True/False of each dep in the list and the ind_perm denoting which is T/F, we construct the constraint permutation.
    
    Params:
        skip_outcome (bool | None): forced outcome for skipped indicies in relations where order matters (chain and gate)
    """
    # making sure ind_fail and ind_skip are mutually exclusive, prioritizing ind_fail
    ind_skip = tuple([item for item in ind_skip if item not in ind_fail])
    # add the appropriate permutation for these indicies
    list_dep_part = []
    ind_fail_counter, ind_skip_counter = 0, 0
    for i in range(len(dep[1])):
        # True case: not in fail nor skip
        if not (ind_fail_counter < len(ind_fail) and i == ind_fail[ind_fail_counter]
            or ind_skip_counter < len(ind_skip) and i == ind_skip[ind_skip_counter]):
            list_dep_part.append(copy.deepcopy(list_dep_perms_part[i][True]))
        # False case: in fail
        elif ind_fail_counter < len(ind_fail) and i == ind_fail[ind_fail_counter]:
            list_dep_part.append(copy.deepcopy(list_dep_perms_part[i][False]))
            ind_fail_counter += 1
        # Skip case: in skip
        else:
            list_dep_part.append(copy.deepcopy(list_dep_perms_part[i][skip_outcome]))
            ind_skip_counter += 1
    # find the lengths of the sets for each dep in this list, index combinations
    list_dep_part_length_range = [list(range(num_permutations(ele_dep_part))) for ele_dep_part in list_dep_part]
    list_dep_ind_comb = list(product(*list_dep_part_length_range))
    # combine the constraints, detecting conflicts
    list_dep_comb = {key:[] for key in set_dep_perms_part_constr}
    for dep_ind_comb in list_dep_ind_comb:
        dep_comb = {}
        conflict_bool = False
        for i in range(len(list_dep_part)):
            for key in list_dep_part[i]:
                if key not in dep_comb or dep_comb[key] < 0: dep_comb[key] = list_dep_part[i][key][dep_ind_comb[i]]
                else: conflict_bool = list_dep_part[i][key][dep_ind_comb[i]] >= 0 and dep_comb[key] != list_dep_part[i][key][dep_ind_comb[i]]
                if conflict_bool: break
            if conflict_bool: break
        if conflict_bool: continue
        for key in list_dep_comb: list_dep_comb[key].append(dep_comb[key])
    # return the result
    return list_dep_comb

# given a dependency, returns a dictionary of success and failure cases of all possible permutations of of the constraints in this dependency
# p choose k failures in "and" (one success case) and successes in "or" (one failure case), -1 means maximum permutation
# rang denotes only k specifically, or in a range [0, k], False / True
def get_dep_perms(dep: Dep, k:int=-1, range_bool:bool=True)->dict[bool,dict]:
    if k <= -1: range_bool = True
    # base case None and single
    if is_emptyconstr(dep): return {True:{}, False:{}}
    if is_constr(dep):
        is_negated = constraint_name_is_negated(dep[1])
        key = canonical_hconstr_key(dep)
        return {
            not is_negated: {key: [1]},
            is_negated: {key: [0]},
        }
    if not is_combconstr(dep):
        raise InvalidConstraintOption(f"invalid dependency option selected: {dep}")
    # process sub-permutations
    xor_or_xnor_bool = check_xor_xnor(dep)
    if xor_or_xnor_bool: k = -1
    list_dep_perms_part = [get_dep_perms(dep=ele_dep, k=k, range_bool=range_bool) for ele_dep in dep[1]]
    set_dep_perms_part_constr = set()
    for dep_perms_part in list_dep_perms_part:
        if dep_perms_part: set_dep_perms_part_constr.update(dep_perms_part[True].keys())
    # recursive case of all types of permutations    
    dep_perms = {True: {key:[] for key in set_dep_perms_part_constr}, False: {key:[] for key in set_dep_perms_part_constr}}
    match dep[0]:
        # both cases need permutations of success and failure
        case "and" | "or":
            and_bool = dep[0] == "and"
            # control the range of k needed for the appropriate cases
            def n_choose_k_indices(n, k): return list(combinations(range(n), k))
            max_k = len(dep[1]) if k <= -1 or len(dep[1]) <= k else min(len(dep[1]), k)
            min_k = 0 if range_bool else max_k
            k_values = list(range(min_k, max_k+1))
            if min_k != 0 and range_bool: k_values.insert(0, 0) # add the success case of "and" and the failure case of "or" if we have not already
            if xor_or_xnor_bool: k_values.append(len(dep[1])) # add the all fail (and) and all success (or) case, for xor calculations
            # process the permutations, for each k chosen elements, "and" k failures, "or" k successes
            for k_i in k_values:
                k_fails = k_i if and_bool else len(dep[1]) - k_i
                list_index_permutation = n_choose_k_indices(len(dep[1]), k_fails) # indicies of the constraints to fail
                for ind_fail in list_index_permutation:
                    # get the constraint combinations based on the T/F of each dependency in the list, and the ind_perm
                    list_dep_comb = get_dep_combs(dep, list_dep_perms_part, set_dep_perms_part_constr, ind_fail)
                    # this is a success or failure case based on if this is "and" or "or"
                    succ_or_fail = and_bool ^ (k_i != 0)
                    for key in list_dep_comb: dep_perms[succ_or_fail][key].extend(list_dep_comb[key])
        case "chain" | "gate":
            chain_bool = dep[0] == "chain"
            def ith_pos_chosen(i:int, not_flip_bool:bool)->tuple: return (i,) if not_flip_bool else tuple(range(i))
            list_index_permutation = [ith_pos_chosen(i, chain_bool) for i in range(len(dep[1])+1)] # index of failure for "chain" or success for "gate"
            list_skip_permutation = [tuple([j for j in range(i+1, len(dep[1]))]) for i in range(len(dep[1])+1)]
            for i in range(len(list_index_permutation)):
                ind_fail = list_index_permutation[i]
                ind_skip = list_skip_permutation[i]
                list_dep_comb = get_dep_combs(dep, list_dep_perms_part, set_dep_perms_part_constr, ind_fail, ind_skip, skip_outcome=not chain_bool)
                succ_or_fail = chain_bool == (i == len(list_index_permutation) - 1)
                for key in list_dep_comb: dep_perms[succ_or_fail][key].extend(list_dep_comb[key])
        case _: raise InvalidConstraintOption(f"invalid dependency option selected: {dep[0]}")
    return dep_perms


def _single_dep_truth_from_task_perm(dep: Constr, task_perm: dict[tuple, int]) -> bool:
    hashed_constr = _single_dep_task_key(dep)
    base_result = task_perm[hashed_constr]
    return (not constraint_name_is_negated(dep[1])) == bool(base_result)


def _evaluate_dep_from_task_perm(dep: Dep, task_perm: dict[tuple, int]) -> bool:
    if is_emptyconstr(dep):
        return not (isinstance(dep, bool) and not dep)
    if is_constr(dep):
        return _single_dep_truth_from_task_perm(dep, task_perm)
    match dep[0]:
        case "and" | "chain":
            return all(_evaluate_dep_from_task_perm(ele, task_perm) for ele in dep[1])
        case "or" | "gate":
            return any(_evaluate_dep_from_task_perm(ele, task_perm) for ele in dep[1])
        case _:
            raise InvalidConstraintOption(f"invalid dependency option selected: {dep[0]}")


def _normalize_failed_subtree(comb_type: CombinationType, child_subtrees: list[Dep]) -> Dep:
    if len(child_subtrees) == 1:
        return child_subtrees[0]
    return (comb_type, child_subtrees)


def get_failed_subtree(dep: Dep, task_perm: dict[tuple, int]) -> Dep | None:
    """
    Return the minimal failed witness subtree for a dependency under a sampled task permutation.
    """
    if is_emptyconstr(dep):
        return dep if isinstance(dep, bool) and not dep else None
    if is_constr(dep):
        return None if _single_dep_truth_from_task_perm(dep, task_perm) else dep
    match dep[0]:
        case "and":
            failed_children = []
            for ele in dep[1]:
                failed_subtree = get_failed_subtree(ele, task_perm)
                if failed_subtree is not None:
                    failed_children.append(failed_subtree)
            return _normalize_failed_subtree("and", failed_children) if failed_children else None
        case "or":
            if _evaluate_dep_from_task_perm(dep, task_perm):
                return None
            failed_children = [get_failed_subtree(ele, task_perm) for ele in dep[1]]
            return _normalize_failed_subtree("or", [ele for ele in failed_children if ele is not None])
        case "chain":
            for ele in dep[1]:
                failed_subtree = get_failed_subtree(ele, task_perm)
                if failed_subtree is not None:
                    return failed_subtree
            return None
        case "gate":
            if _evaluate_dep_from_task_perm(dep, task_perm):
                return None
            failed_children = [get_failed_subtree(ele, task_perm) for ele in dep[1]]
            return _normalize_failed_subtree("gate", [ele for ele in failed_children if ele is not None])
        case _:
            raise InvalidConstraintOption(f"invalid dependency option selected: {dep[0]}")


def _single_dep_task_key(dep: Constr) -> tuple:
    return canonical_hconstr_key(dep)


def get_generation_facing_task_perm(dep: Dep, task_perm: dict[tuple, int]) -> dict[tuple, int]:
    """
    Return the subset of a concrete task permutation that should be shown to generators.

    Chain and gate permutations still force concrete values for skipped descendants.
    This helper does not alter those permutation semantics; it only omits descendants
    that are unreachable after a chain false or gate true short-circuit.
    """
    if is_emptyconstr(dep):
        return {}
    if is_constr(dep):
        key = _single_dep_task_key(dep)
        return {key: task_perm[key]} if key in task_perm else {}
    if not is_combconstr(dep):
        raise InvalidConstraintOption(f"invalid dependency option selected: {dep}")

    generation_task: dict[tuple, int] = {}
    match dep[0]:
        case "and" | "or":
            for ele in dep[1]:
                generation_task.update(get_generation_facing_task_perm(ele, task_perm))
        case "chain" | "gate":
            short_circuit_truth = dep[0] == "gate"
            for ele in dep[1]:
                generation_task.update(get_generation_facing_task_perm(ele, task_perm))
                if _evaluate_dep_from_task_perm(ele, task_perm) == short_circuit_truth:
                    break
        case _:
            raise InvalidConstraintOption(f"invalid dependency option selected: {dep[0]}")
    return generation_task

# limits the number of tasks to at most some constant, the keys of adt at this point are the hashed constraints
def limit_num_tasks(action_dep_tasks:dict, n:int=4)->dict:
    adt = action_dep_tasks.copy()
    if num_permutations(action_dep_tasks) <= n: return adt
    rand_inds = set(random.sample(range(0, num_permutations(action_dep_tasks)), n))
    return {hashed_constr: [adt[hashed_constr][i] for i in range(len(adt[hashed_constr])) if i in rand_inds] for hashed_constr in adt}

# determines if the values at the common keys are the same
def check_dict_common_values(d1:dict, d2:dict)->bool:
    common_keys = set(d1.keys()) & set(d2.keys())
    num_matches = 0
    for key in common_keys: num_matches += d1[key] == d2[key] or d1[key] < 0 or d2[key] < 0
    return len(common_keys) == num_matches

# finds a suitable constraint combination that works with the other constraint combination
def find_suitable_constr_comb(acdt:dict, action_req_dep_tasks_succ:dict)->dict|None:
    # tries to find a match among the other successful req_dep
    num_perms = num_permutations(action_req_dep_tasks_succ)
    for ind in range(num_perms):
        ardt = {key: action_req_dep_tasks_succ[key][ind] for key in action_req_dep_tasks_succ}
        if check_dict_common_values(acdt, ardt): return ardt
    # cannot find a match
    return None

# combines the constraint values of the action_req_dep_tasks and action_cus_dep_tasks, chain relation between req and cus
def combine_req_cus_dep_tasks(action_req_dep_tasks_succ:dict, action_cus_dep_tasks:dict)->dict:
    action_dep_tasks = {}
    added_task_bool = False
    for succ_fail in action_cus_dep_tasks:
        action_dep_tasks[succ_fail] = {key:[] for key in set(action_req_dep_tasks_succ.keys()) | set(action_cus_dep_tasks[succ_fail].keys())}
        num_perms = num_permutations(action_cus_dep_tasks[succ_fail])
        for i in range(num_perms):
            acdt = {key: action_cus_dep_tasks[succ_fail][key][i] for key in action_cus_dep_tasks[succ_fail]}
            ardt_succ = find_suitable_constr_comb(acdt, action_req_dep_tasks_succ)
            if not ardt_succ: continue
            added_task_bool = True
            action_dep_task = {key: ardt_succ[key] if key not in acdt or key in ardt_succ and ardt_succ[key] > -1 else acdt[key]
                for key in set(ardt_succ.keys()) | set(acdt.keys())}
            for key in action_dep_tasks[succ_fail]: action_dep_tasks[succ_fail][key].append(action_dep_task[key])
    return action_dep_tasks if added_task_bool else {False:{}, True:{}}

def gather_dependency_original_permutation(
    single_ard: Dep,
    single_acd: Dep | list[Dep],
    prune_dep: bool = True,
)->list[Dep]:
    """
    For a single action, this function gathers the original dependency permutations based on the required and customizable dependencies.
    """
    single_ard, single_acd = copy.deepcopy(single_ard), copy.deepcopy(single_acd)
    # simple cases
    has_acd_list = isinstance(single_acd, list)
    if is_emptyconstr(single_ard) and ((has_acd_list and not single_acd) or (not has_acd_list and is_emptyconstr(single_acd))): return [None]
    if (has_acd_list and not single_acd) or (not has_acd_list and is_emptyconstr(single_acd)): return [single_ard]
    # complex cases: permutate through the customizable dependencies
    if isinstance(single_acd, tuple): single_acd = [single_acd]
    list_dep_orig = []
    def all_subsets(ss): return chain(*map(lambda x: combinations(ss, x), range(0, len(ss)+1)))
    for subset in all_subsets(single_acd):
        # subset with not elements
        if len(subset) == 0:
            list_dep_orig.append(single_ard)
            continue
        # determine the correct dep_part_cust
        dep_part_cust = ("and", list(subset)) if len(subset) > 1 else subset[0]
        # determine correct dependency based on the required dependency
        if single_ard: list_dep_orig.append(("and", [single_ard, dep_part_cust]))
        else: list_dep_orig.append(dep_part_cust)
    return [dfsprune_dep_pro(dep_orig) for dep_orig in list_dep_orig] if prune_dep else list_dep_orig

def gather_dependency_original_permutations(
    ard:dict[str,Dep],
    acd:dict[str,Dep | list[Dep]],
    dependency_option:str="random",
    prune_dep:bool=True
)->dict[str,list[Dep]]:
    """
    For each action, this function gathers the original dependency permutations based on the required and customizable dependencies.
    Each action will have a list of dependencies, each a permutation of the full dependency.
    """
    if dependency_option in ["required", "full"]:
        dep_orig_perms = gather_action_default_dependencies(ard, acd, default_dependency_option=dependency_option, prune_dep=prune_dep)
        return {action: [dep_orig_perms[action]] for action in dep_orig_perms}
    return {action: gather_dependency_original_permutation(ard[action], acd[action], prune_dep) for action in ard}


def gather_action_selection_units(
    ard:dict[str, Dep],
    acd:dict[str, Dep | list[Dep]],
) -> dict[str, list[Dep]]:
    """
    Gather the authored top-level dependency selection units for each action.
    """
    action_selection_units: dict[str, list[Dep]] = {}
    for action in ard:
        action_units: list[Dep] = []
        if not is_emptyconstr(ard[action]):
            action_units.append(copy.deepcopy(ard[action]))
        action_custom_dep = acd[action]
        if isinstance(action_custom_dep, list):
            action_units.extend(
                copy.deepcopy(dep)
                for dep in action_custom_dep
                if not is_emptyconstr(dep)
            )
        elif not is_emptyconstr(action_custom_dep):
            action_units.append(copy.deepcopy(action_custom_dep))
        action_selection_units[action] = action_units
    return action_selection_units


"""Task sequence selection"""
    
class ActionSequenceSelector:
    """
    Used to track and randomly select from actions with replacement, weighted by the number of unused dependencies.
    For each multi-goal task, the same action's dependency remains the same.
    For the process graphs, we need to calculate the default graphs first to avoid a circular dependency on the actions chosen, which influences the action dependencies.
    For each action probability, we multiply it by a weight to penalize leaf nodes and reward root nodes in the process graphs, linearly by distance from the root.
    To preemptively normalize the final weight distribution, the average of the process graph action weights will need to be 1.
    
    In consideration with the action filters, there should be a number of resets threshold before the bag is automatically reset.
    """
    def __init__(
        self,
        action_list_dependencies:dict[str,list[Dep]],
        action_process_graphs_full:Optional[dict[str,ProGraph]],
        goal_selection_exponent:float=1.0,
        goal_selection_dep_weight:float=0.5,
        action_selection_repla:bool=False,
        semantic_constraint_groups:Optional[dict[str, dict[str, Dep | list[Dep] | tuple[Dep, ...]]]]=None,
        action_selection_units:Optional[dict[str, list[Dep]]]=None,
        semantic_group_dependency_views:Optional[dict[str, list[Dep]]]=None,
        enforce_semantic_constraint_groups:bool=True,
        excluded_actions:list[str]=[],
    ):
        # parsing inputs
        if not (0.0 <= goal_selection_dep_weight <= 1.0):
            raise ValueError(f"goal_selection_dep_weight must be within [0, 1], got {goal_selection_dep_weight}")
        self.action_list_dependencies = copy.deepcopy(action_list_dependencies)
        for action in excluded_actions: self.action_list_dependencies.pop(action, None)
        self.actions_sorted = sorted(list(self.action_list_dependencies.keys()))
        num_actions = len(self.action_list_dependencies)
        self.process_graph_weights = {action: 1/num_actions for action in self.action_list_dependencies}
        if action_process_graphs_full:
            actions_avg_dist_from_root = calc_action_avg_dist_from_root(action_process_graphs_full)
            actions_avg_dist_from_root = {action: actions_avg_dist_from_root[action] for action in self.action_list_dependencies}
            # inverting the max and min so closer distances to the root have a higher distance, making the minimum score 1
            action_dists = actions_avg_dist_from_root.values()
            min_dist, max_dist = min(action_dists), max(action_dists) # minimum distance should be 0 as the there should be root actions, max should be 1
            action_pro_graph_scores = {action: max_dist - actions_avg_dist_from_root[action] + min_dist + 0.2 for action in actions_avg_dist_from_root}
            self.process_graph_weights = self._normalize_distribution(action_pro_graph_scores)
        self.goal_selection_exponent = goal_selection_exponent
        self.goal_selection_dep_weight = goal_selection_dep_weight
        self.action_selection_repla = action_selection_repla
        self.enforce_semantic_constraint_groups = enforce_semantic_constraint_groups
        self.action_selection_units = self._normalize_action_selection_units(action_selection_units, excluded_actions)
        self.semantic_group_dependency_views = self._normalize_semantic_group_dependency_views(
            semantic_group_dependency_views,
            excluded_actions,
        )
        self.semantic_constraint_groups = self._normalize_semantic_constraint_groups(semantic_constraint_groups)
        # constructing the bag
        self.full_bag = {}
        self.full_bag_total = 0
        for action in self.action_list_dependencies:
            self.full_bag[action] = list(range(len(self.action_list_dependencies[action])))
            self.full_bag_total += len(self.action_list_dependencies[action])
        self.bag: dict[str, list] = copy.deepcopy(self.full_bag)
        self.bag_total = self.full_bag_total
        self.action_dependency_group_presence = self._build_action_dependency_group_presence()
        # deriving the probabilities
        self.cumulative_weights: list[float] = []
        self.calc_action_selection_distribution()
    # helper functions
    def _normalize_distribution(self, d:dict[str,float], cumulative:bool=False) -> dict[str,float]:
        total = sum(d.values()) if not cumulative else d[self.actions_sorted[-1]]
        if total == 0: raise ValueError("Cannot normalize — sum of probabilities is zero.")
        return {k: d[k] / total for k in d}
    def _normalize_distribution_list(self, l:list[float], cumulative:bool=False) -> list[float]:
        total = sum(l) if not cumulative else l[-1]
        if total == 0: raise ValueError("Cannot normalize — sum of probabilities is zero.")
        return [v / total for v in l]

    def _calc_base_weights_w(self) -> dict[str, float]:
        """
        Calculates the per-action base weight w_i used for action selection.
        w_i is a convex blend of:
        * dependency-availability weight (proportional to remaining unused permutations), and
        * process-graph weight (favoring actions closer to process roots).
        """
        if not self.bag: return {}
        a = self.goal_selection_dep_weight

        # Dependency-availability distribution over selectable actions.
        w_dep = {action: (len(self.bag[action]) / self.bag_total) for action in self.bag}

        # Process-graph distribution over selectable actions.
        w_pg = {action: self.process_graph_weights[action] for action in self.bag}
        w_pg = self._normalize_distribution(w_pg)

        return {action: (a * w_dep[action] + (1.0 - a) * w_pg[action]) for action in self.bag}

    def _scores_to_cdf(self, action_scores: dict[str, float]) -> list[float]:
        cumulative = list(accumulate(action_scores.get(action, 0.0) for action in self.actions_sorted))
        if not cumulative or cumulative[-1] <= 0:
            raise ValueError("Cannot normalize — sum of action scores is zero.")
        return self._normalize_distribution_list(cumulative, True)

    def calc_action_selection_distribution(self):
        """
        Updates the CDF used by select_action() based on goal_selection_exponent.

        goal_selection_exponent semantics:
        *  0: uniform over currently selectable actions
        *  1: original weighted behavior (favor harder/more complex actions)
        * -1: inverse weighting (favor easier actions)
        * +inf/-inf: uniform over argmax/argmin base-score actions
        """
        if not self.bag:
            self.cumulative_weights = [1.0 for _ in self.actions_sorted]
            return

        import math

        w = self._calc_base_weights_w()
        n = self.goal_selection_exponent

        weights: dict[str, float] = {}
        if n == 0: weights = {action: 1.0 for action in self.bag}
        elif math.isinf(n):
            # Select only the extreme set; compare with tolerance to avoid float tie issues.
            vals = list(w.values())
            extreme = max(vals) if n > 0 else min(vals)
            tol = 1e-12 * max(1.0, abs(extreme))
            chosen = {a for a, v in w.items() if abs(v - extreme) <= tol}
            weights = {action: (1.0 if action in chosen else 0.0) for action in self.bag}
        else:
            # Softmax over log(w) scaled by exponent n (max-shifted for numerical stability).
            logw = {a: (n * math.log(max(w[a], 1e-300))) for a in self.bag}
            m = max(logw.values())
            weights = {a: math.exp(logw[a] - m) for a in self.bag}

        self.cumulative_weights = self._scores_to_cdf(weights)
    def select_action(self):
        import math
        r = random.random()
        # Avoid the r==0 corner case when the CDF has an initial 0 plateau.
        if r == 0.0:
            r = math.nextafter(0.0, 1.0)
        idx = bisect.bisect_left(self.cumulative_weights, r)
        return self.actions_sorted[idx]
    def _normalize_semantic_constraint_groups(
        self,
        semantic_constraint_groups:Optional[dict[str, dict[str, Dep | list[Dep] | tuple[Dep, ...]]]],
    ) -> dict[str, dict[str, tuple[CanonicalDep, ...]]]:
        normalized_groups: dict[str, dict[str, tuple[CanonicalDep, ...]]] = {}
        if not semantic_constraint_groups:
            return normalized_groups
        for group_name, action_map in semantic_constraint_groups.items():
            if not isinstance(action_map, Mapping):
                continue
            normalized_action_map: dict[str, tuple[CanonicalDep, ...]] = {}
            for action, group_entry in action_map.items():
                if action not in self.action_list_dependencies:
                    continue
                normalized_units = tuple(
                    canonical_dependency_identity(unit)
                    for unit in self._coerce_semantic_group_units(group_entry)
                )
                allowed_units = self.action_selection_units.get(action)
                if allowed_units is not None:
                    normalized_units = tuple(unit for unit in normalized_units if unit in allowed_units)
                if not normalized_units:
                    continue
                normalized_action_map[action] = normalized_units
            if normalized_action_map:
                normalized_groups[group_name] = normalized_action_map
        return normalized_groups
    def _normalize_action_selection_units(
        self,
        action_selection_units:Optional[dict[str, list[Dep]]],
        excluded_actions:list[str],
    ) -> dict[str, set[CanonicalDep]]:
        if action_selection_units is None:
            return {}
        normalized_units: dict[str, set[CanonicalDep]] = {}
        for action, units in copy.deepcopy(action_selection_units).items():
            if action in excluded_actions or action not in self.action_list_dependencies:
                continue
            normalized_units[action] = {
                canonical_dependency_identity(unit)
                for unit in units
                if _is_dep_like(unit)
            }
        return normalized_units
    def _normalize_semantic_group_dependency_views(
        self,
        semantic_group_dependency_views:Optional[dict[str, list[Dep]]],
        excluded_actions:list[str],
    ) -> dict[str, list[Dep]]:
        if semantic_group_dependency_views is None:
            return copy.deepcopy(self.action_list_dependencies)
        normalized_views = copy.deepcopy(semantic_group_dependency_views)
        for action in excluded_actions:
            normalized_views.pop(action, None)
        return {
            action: deps
            for action, deps in normalized_views.items()
            if action in self.action_list_dependencies
        }
    def _coerce_semantic_group_units(
        self,
        group_entry:Dep | list[Dep] | tuple[Dep, ...],
    ) -> tuple[Dep, ...]:
        if _is_dep_like(group_entry):
            copied_group_entry: Dep = copy.deepcopy(group_entry)
            return (copied_group_entry,)
        if not isinstance(group_entry, (list, tuple)):
            return tuple()
        units: list[Dep] = []
        for unit in group_entry:
            if _is_dep_like(unit):
                copied_unit: Dep = copy.deepcopy(unit)
                units.append(copied_unit)
        return tuple(units)
    def _dep_contains_exact_unit(self, dep:Dep, unit:CanonicalDep) -> bool:
        if is_emptyconstr(dep):
            return False
        if canonical_dependency_identity(dep) == unit:
            return True
        if not is_combconstr(dep):
            return False
        return any(self._dep_contains_exact_unit(dep_part, unit) for dep_part in dep[1])
    def _build_action_dependency_group_presence(self) -> dict[str, dict[int, dict[str, bool]]]:
        action_group_presence: dict[str, dict[int, dict[str, bool]]] = {}
        if not self.semantic_constraint_groups:
            return action_group_presence
        for action, deps in self.action_list_dependencies.items():
            dep_presence: dict[int, dict[str, bool]] = {}
            semantic_view_deps = self.semantic_group_dependency_views.get(action, deps)
            for dep_ind, dep in enumerate(semantic_view_deps):
                group_presence: dict[str, bool] = {}
                for group_name, action_map in self.semantic_constraint_groups.items():
                    if action not in action_map:
                        continue
                    group_presence[group_name] = all(
                        self._dep_contains_exact_unit(dep, unit)
                        for unit in action_map[action]
                    )
                dep_presence[dep_ind] = group_presence
            action_group_presence[action] = dep_presence
        return action_group_presence
    def _sample_actions(self, k:int)->list[str]:
        return [self.select_action() for _ in range(k)]
    def _available_dep_indices(self, action:str)->list[int]:
        return list(self.bag[action]) if action in self.bag else []
    def _relevant_semantic_groups(self, actions:list[str]) -> dict[str, dict[str, tuple[CanonicalDep, ...]]]:
        if not self.semantic_constraint_groups:
            return {}
        unique_actions = set(actions)
        return {
            group_name: {
                action: constraint_names
                for action, constraint_names in action_map.items()
                if action in unique_actions
            }
            for group_name, action_map in self.semantic_constraint_groups.items()
            if len(set(action_map.keys()) & unique_actions) >= 2
        }
    def _choose_independent_dep_indices(self, unique_actions:list[str]) -> dict[str, int] | None:
        chosen_dep_inds: dict[str, int] = {}
        for action in unique_actions:
            available_dep_inds = self._available_dep_indices(action)
            if not available_dep_inds:
                return None
            chosen_dep_inds[action] = random.choice(available_dep_inds)
        return chosen_dep_inds
    def _choose_semantic_group_compatible_dep_indices(self, actions:list[str]) -> dict[str, int] | None:
        unique_actions = list(dict.fromkeys(actions))
        relevant_groups = self._relevant_semantic_groups(unique_actions)
        if not relevant_groups:
            return self._choose_independent_dep_indices(unique_actions)
        available_dep_inds_by_action = {
            action: self._available_dep_indices(action)
            for action in unique_actions
        }
        if any(not dep_inds for dep_inds in available_dep_inds_by_action.values()):
            return None
        action_order = sorted(
            unique_actions,
            key=lambda action: (
                len(available_dep_inds_by_action[action]),
                -sum(1 for group_actions in relevant_groups.values() if action in group_actions),
                action,
            ),
        )
        candidate_dep_inds_by_action = {
            action: random.sample(available_dep_inds_by_action[action], len(available_dep_inds_by_action[action]))
            for action in unique_actions
        }
        chosen_dep_inds: dict[str, int] = {}
        group_decisions: dict[str, bool] = {}
        def backtrack(action_pos:int)->bool:
            if action_pos >= len(action_order):
                return True
            action = action_order[action_pos]
            action_groups = {
                group_name
                for group_name, group_actions in relevant_groups.items()
                if action in group_actions
            }
            for dep_ind in candidate_dep_inds_by_action[action]:
                group_presence = self.action_dependency_group_presence.get(action, {}).get(dep_ind, {})
                if any(
                    group_name in group_decisions and group_decisions[group_name] != group_presence.get(group_name, False)
                    for group_name in action_groups
                ):
                    continue
                chosen_dep_inds[action] = dep_ind
                added_group_names = {
                    group_name
                    for group_name in action_groups
                    if group_name not in group_decisions
                }
                for group_name in added_group_names:
                    group_decisions[group_name] = group_presence.get(group_name, False)
                if backtrack(action_pos + 1):
                    return True
                for group_name in added_group_names:
                    group_decisions.pop(group_name, None)
                chosen_dep_inds.pop(action, None)
            return False
        return chosen_dep_inds if backtrack(0) else None
    def _finalize_selected_dependencies(
        self,
        actions:list[str],
        chosen_dep_inds:dict[str, int],
    )->tuple[list[str], dict[str, Dep], dict[str, int]]:
        action_dependencies_part = {
            action: self.action_list_dependencies[action][chosen_dep_inds[action]]
            for action in dict.fromkeys(actions)
        }
        return actions, action_dependencies_part, {}

    # service functions
    def get_task_sequence(self, k:int=1) -> tuple[list[str],dict[str,Dep],dict[str,int]]:
        """retrieves the k actions, their dependencies, and the tasks for each action"""
        max_sequence_attempts = max(self.full_bag_total * max(k, 1), 50)
        for _ in range(max_sequence_attempts):
            actions = self._sample_actions(k)
            unique_actions = list(dict.fromkeys(actions))
            if self.enforce_semantic_constraint_groups:
                chosen_dep_inds = self._choose_semantic_group_compatible_dep_indices(unique_actions)
            else:
                chosen_dep_inds = self._choose_independent_dep_indices(unique_actions)
            if chosen_dep_inds is None:
                continue
            return self._finalize_selected_dependencies(actions, chosen_dep_inds)
        raise RuntimeError("ActionSequenceSelector - unable to find a compatible dependency assignment")
    
def get_action_task_sequence_details(
    actions:list[str],
    action_dependencies_permutation:dict[str,Dep],
    action_innate_dependencies:dict[str,Dep],
    list_dep_fail_or_succ:Optional[list[bool]|list[int]],
    p_succ:float=0.5
)->tuple[list[dict[tuple,int]],list[int]]:
    """
    From the permutation dependency, it chooses a successful or failure task of that action based on a probability.
    
    Returns:
        tuple[list[dict],list[int]]:
        * list[dict]: list of dictionaries where the keys are hashed constraints and the values are integer results
        * list[int]:  list of aggregate dependency results, represented as integers
    """
    # filtering certain tasks out
    action_task_perms = {action: get_dep_perms(action_dependencies_permutation[action], k=1) for action in action_dependencies_permutation}
    for action in action_task_perms:
        # remove the tasks with the action innate dependencies set to false
        aid_false = get_dep_perms(action_innate_dependencies[action])[False]
        action_task_perms[action], _ = remove_constr_true_tasks(action_task_perms[action], aid_false)
        # remove the tasks with call constraints set to false
        dep_constrs = dfsgather_constr_singles_dep_set(action_dependencies_permutation[action])
        call_constrs = set(dep_constr for dep_constr in dep_constrs if dep_constr[1].startswith("call_"))
        call_dep_parts: list[Dep] = [orig_dep(call_constr) for call_constr in call_constrs]
        and_call_constrs: Dep = ("and", call_dep_parts)
        call_false = get_dep_perms(and_call_constrs)[False]
        action_task_perms[action], _ = remove_constr_true_tasks(action_task_perms[action], call_false)
    # choose a random task from the pool of tasks based on if the action dependency should succeed or fail
    if not list_dep_fail_or_succ: list_dep_fail_or_succ = [bool(random.random() <= p_succ) for _ in actions]
    action_tasks:list[dict] = []
    action_task_results:list[int] = []
    for i in range(len(actions)):
        action:str = actions[i]
        bool_succ:bool = bool(list_dep_fail_or_succ[i]) if not is_emptyconstr(action_dependencies_permutation[action]) else True
        action_task_perms_succ = action_task_perms[action][bool_succ]
        # check for possible tasks
        chosen_task = -1
        if not action_task_perms_succ or num_permutations(action_task_perms_succ) == 0:
            action_task_perms_succ = action_task_perms[action][not bool_succ]
            if not action_task_perms_succ or num_permutations(action_task_perms_succ) == 0:
                bool_succ = True
            else: bool_succ = not bool_succ
        action_task_results.append(1 if bool_succ else 0)
        # there is a task to choose from
        if action_task_perms_succ and num_permutations(action_task_perms_succ) > 0:
            chosen_task = random.randrange(num_permutations(action_task_perms_succ))
        # save the task selected
        action_task = {hashed_constr: action_task_perms_succ[hashed_constr][chosen_task] for hashed_constr in action_task_perms_succ}
        action_tasks.append(action_task)
    return action_tasks, action_task_results


"""Miscellaneous helper functions"""

def remove_constr_true_tasks(task:dict[bool,dict[tuple,list]], task_remove:dict[tuple,list])->tuple[dict[bool,dict],bool]:
    """
    Removes the task_remove constraint permutations from task.
    One example of this is to remove call_ constraints from task where call_ constraints are set to false.
    A task is defined as a set of single constraints and their associated result.
    """
    # base cases: empty task, irrelevant task_remove
    if not (num_permutations(task[True]) + num_permutations(task[False])): return task, False
    if set(task_remove.keys()) - set(task[True].keys()): return task, True
    # create the set of constraint permutations to remove
    task_remove_keys = sorted(list(task_remove.keys()))
    set_task_remove = set()
    num_perms_task_remove = num_permutations(task_remove)
    for i in range(num_perms_task_remove): set_task_remove.add(tuple(task_remove[hc][i] for hc in task_remove_keys))
    # remove the task permutations we need to remove
    task = copy.deepcopy(task)
    dep_has_task_bool:bool = False
    for succ_or_fail in task:
        # gather the indicies with constraint permutations that match task_remove
        num_perms_task = num_permutations(task[succ_or_fail])
        pos_call_fails = set()
        for i in range(num_perms_task):
            task_perm = tuple(task[succ_or_fail][hc][i] for hc in task_remove_keys)
            if task_perm in set_task_remove: pos_call_fails.add(i)
        # remove the tasks with those
        for hashed_constr in task[succ_or_fail]:
            task[succ_or_fail][hashed_constr] = [task[succ_or_fail][hashed_constr][i]
                for i in range(len(task[succ_or_fail][hashed_constr])) if i not in pos_call_fails]
        # record if the dependency still has tasks
        if not dep_has_task_bool and task[succ_or_fail] and num_permutations(task[succ_or_fail]) > 0: dep_has_task_bool = True
    return task, dep_has_task_bool
