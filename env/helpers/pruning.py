"""
Pruning the dependency and process
"""

from env.helpers.types import (
    EmptyConstr,
    Constr,
    CombinationType,
    CombConstr,
    Dep,
    HDep,
    is_emptyconstr,
    is_constr,
    is_combconstr,
    ActionNode,
    Node,
    ProGraph,
)
from env.helpers.basic_operation import InvalidConstraintOption, inv_dep, hashable_dep, orig_dep

import copy
import functools
import itertools
from collections import deque
from typing import overload, Literal, TypeAlias, TypeGuard


"""pruning the dependency or process tree"""

def dfscollapse_dep(dep: Dep, deepcopy: bool = True) -> Dep:
    """
    Collapses dependencies if there is only one dependency left in the multi-relation.
    Removes the nesting structure if the same multi-relation dependency types is found.
    Removes duplicate constraints in the same level.
    """
    if deepcopy: dep = copy.deepcopy(dep)
    if not is_combconstr(dep): return dep
    seen_dep = set()
    dep_list_new = []
    for dep_part in dep[1]:
        dep_part = dfscollapse_dep(dep_part)
        if not dep_part: continue
        # Remove nesting
        dep_part_list = None
        if is_combconstr(dep_part) and dep[0] == dep_part[0]: dep_part_list = dep_part[1]
        else: dep_part_list = [dep_part]
        # Remove duplicate constraints
        for dep_part_part in dep_part_list:
            if hashable_dep(dep_part_part) in seen_dep: continue
            dep_list_new.append(dep_part_part)
            seen_dep.add(hashable_dep(dep_part_part))
    # Collpase dependency
    return (dep[0], dep_list_new) if len(dep_list_new) > 1 else dep_list_new[0] if len(dep_list_new) == 1 else None

def _is_and_single_or(dep_type: str) -> int:
    """returns -1 if the dep type is "and", 0 if the dep type is "single", 1 if the dep type is "or", and errors otherwise"""
    if dep_type == "single": return 0
    if dep_type in ["and", "chain"]: return -1
    elif dep_type in ["or", "gate"]: return 1
    raise InvalidConstraintOption(f"invalid dependency type {dep_type} found in the function _is_or")

def get_set_dep_part(dep: Dep) -> tuple[set[HDep], set[HDep]]:
    """returns a set of the dep_part and a set of the inverse dep_part"""
    if is_emptyconstr(dep): return set(), set()
    invdep = inv_dep(dep)
    set_dep_part: set[HDep] = {hashable_dep(dep)} if is_constr(dep) else {hashable_dep(dep_part) for dep_part in dep[1]}
    inv_set_dep_part: set[HDep] = {hashable_dep(invdep)} if is_constr(invdep) else {hashable_dep(dep_part) for dep_part in invdep[1]}
    return set_dep_part, inv_set_dep_part

# key hashed dep, value is a tuple with (the projected boolean result, a list of dep parts, set of hashed dep parts, and a list of references (list of the wider dep parts, position))
SeenDepsType: TypeAlias = dict[HDep, tuple[bool, list[Dep], set[HDep], list[tuple[list[Dep], int]]]]

def get_encapsulation_result(
    hashed_seen_dep: HDep,
    seen_deps: SeenDepsType,
    dep_type: Literal["single", "and", "or", "chain", "gate"],
    list_dep_part: list[Dep],
    set_dep_part: set[HDep],
    inv_set_dep_part: set[HDep]
) -> int:
    """
    Encapsulation results and logic shown in the docstring of `find_encapsulation`.
    
    Args:
        hashed_seen_dep (HDep): previously seen dep, hashed
        seen_deps (SeenDepsType): Dictionary of seen deps and their projected results.
            Key is the hashed dependency.
            Value is a tuple of the projected result, a list of the dep parts, set of the hashed dep parts, and a list of (list, pos) pointing to where this dep resides.
        set_dep_part (set[HDep]): set of dep_part to compare against
        inv_set_dep_part (set[HDep]): set of inverse dep_part
    
    Returns:
        int: returns are shown in the larger function description, -1 to continue searching
    """
    # checking for empty dependency
    if is_emptyconstr(hashed_seen_dep): return -1
    # retrieving the hashed dependency result
    seen_dep_res, list_seen_dep_part, set_seen_dep_part, _ = seen_deps[hashed_seen_dep]
    seen_dep_res = int(seen_dep_res)
    # check relation
    dep_type_num = _is_and_single_or(dep_type)
    seen_dep_type_num = _is_and_single_or(hashed_seen_dep[0])
    seen_dep_res_num = 2 * seen_dep_res - 1
    # chain and gate cannot encapsulate each other if they have different input spaces
    def same_relative_order_deps(l1: list[Dep], l2: list[Dep]) -> bool:
        """Return True if the elements that appear in both lists have the same relative order in each list."""
        if not l1 or not l2: return True # impossible case
        if len(l1) > len(l2): l1, l2 = l2, l1 # swap to have the smaller list
        pos = {hashable_dep(dep): i for i, dep in enumerate(l1)}
        prev = -1
        for dep in l2:
            hdep = hashable_dep(dep)
            if hdep in pos:
                if pos[hdep] < prev: return False
                prev = pos[hdep]
        return True
    if all(dt in {"chain", "gate"} for dt in [dep_type, hashed_seen_dep[0]]):
        l0, l1 = [], []
        # same relation: chain [a, b] compared with chain [a, b] and chain [not b, not a]
        if dep_type_num == seen_dep_type_num:
            l0 = list_dep_part # original
            l1 = [inv_dep(dep_part) for dep_part in reversed(list_dep_part)] # inversed and reversed
        # different relation: chain [a, b] compared with gate [not a, not b] and gate [b, a]
        else:
            l0 = list_dep_part[::-1] # reversed, use reversed(l) for an iterator
            l1 = [inv_dep(dep_part) for dep_part in list_dep_part] # inversed
        # check the ordering
        if not same_relative_order_deps(l0, list_seen_dep_part) or not same_relative_order_deps(l1, list_seen_dep_part):
            return -1
    # are all elements in the seen_dep the same result?
    if seen_dep_type_num != seen_dep_res_num:
        # check for subset or at least one element? (same relation)
        if seen_dep_type_num * dep_type_num >= 0:
            if set_seen_dep_part >= set_dep_part: return seen_dep_res
        else:
            if set_seen_dep_part & set_dep_part: return seen_dep_res
    else:
        # check for same dep type and superset
        if seen_dep_type_num * dep_type_num >= 0 and set_seen_dep_part <= set_dep_part: return seen_dep_res
    # check for the inverse set of dep_part
    if seen_dep_type_num != seen_dep_res_num:
        if seen_dep_type_num * dep_type_num <= 0:
            if set_seen_dep_part >= inv_set_dep_part: return 1 - seen_dep_res
        else:
            if set_seen_dep_part & inv_set_dep_part: return 1 - seen_dep_res
    elif seen_dep_type_num * dep_type_num <= 0 and set_seen_dep_part <= inv_set_dep_part: return 1 - seen_dep_res
    return -1

def find_encapsulation(dep: Dep, seen_deps: SeenDepsType) -> int:
    """
    The key idea is that the result of an "and" or "or" has implications for other constraints. For example, a true "and" constraint
    foo means other "and" constraint bar with a subset of constraints or an "or" constraint bar with at least one element in the foo
    list of constraints is true.
    
    Below is a table of the possible conditions and their encapsulation outcomes. Based on the seen dependency type and seen result,
    we determine if the result of the inputted dependency can be determined. If none of these cases are hit, then no encapsulation
    is found, and the inputted dependency result cannot be determined. In the unique case that the inputted dependency matches a
    seen dependency, then the direct seen dependency result is returned.
    
    The seen_dep needs to have a "condition" relation with the dep for the dep result to be determined (seen_dep "condition" dep). These
    relations are all one directional, so flipping the order in which we compare does not matter. Identical or duplicate dependencies are
    collapsed beforehand. For two of these relation conditions, the results are inconclusive when the dep result normally follows the
    seen_dep result.
    
    Note that for relations with different input spaces cannot used for encapsulation. For example, all results from `chain` can imply results
    from `and`, but not vice versa. Furthermore, the input spaces for `chain` and `gate` are different, so they cannot be used for encapsulation
    of each other. We consider both the success cases and the failure cases of all dependencies. We account for the first input space mismatch
    by preventing contextual dependencies across `chain` or `gate` to preserve ordering and the retroactive dependency edits. We account for
    the second mismatch directly in the encapsulation calculation.
    
    There is a key distinction between the implications of a dependency's success or failure and the discrepancies in the input spaces.
    
    Table of results:
    | seen_dep dep_type | seen_dep result | dep dep_type | condition |
    |-------------------|-----------------|--------------|-----------|
    | `and` | `True` | `and` | superset |
    | `or` | `False` | `or` | superset |
    | `and` | `True` | `or` | intersection |
    | `or` | `False` | `and` | intersection |
    | `and` | `False` | `and` | subset |
    | `or` | `True` | `or` | subset |
    | `and` | `False` | `or` | any (result inconclusive) |
    | `or` | `True` | `and` | any (result inconclusive) |
    
    When accounting for inverse dependencies from the inputted dependency, this table shifts. The inputted dependency result flips.
    We consider the relation of sets of the dep_part of the seen_dep and the inverse dep.
    
    Table of results:
    | seen_dep dep_type | seen_dep result | dep dep_type (before inverse) | condition (after inverse) |
    |-------------------|-----------------|-------------------------------|---------------------------|
    | `and` | `True` | `or` | superset |
    | `or` | `False` | `and` | superset |
    | `and` | `True` | `and` | intersection |
    | `or` | `False` | `or` | intersection |
    | `and` | `False` | `or` | subset |
    | `or` | `True` | `and` | subset |
    | `and` | `False` | `and` | any (result inconclusive) |
    | `or` | `True` | `or` | any (result inconclusive) |
    
    To preserve DeMorgan's law, `not (chain, [a, b]) = (gate, [not a, not b])`, which has a different input space as `(gate, [a, b])`.
    Below is a table with which `chain` and `gate` dependencies are equivalent, and which have a different input space.
    
    Table of `chain` and `gate` dependencies to determine input space. Dependencies 1 and 2 are direct inverses of each other:
    | input space | dependency 1 | dependency 2 |
    |-|-|-|
    | `1` | `chain [a, b, c]` | `gate [not a, not b, not c]` |
    | `1` | `chain [not c, not b, not a]` | `gate [c, b, a]` |
    | `0` | `chain [c, b, a]` | `gate [not c, not b, not a]` |
    | `0` | `chain [not a, not b, not c]` | `gate [a, b, c]` |
    
    Args:
        dep (Dep): Current dependency to evaluate.
        seen_deps (SeenDepsType): Previously seen dependencies.
            Key is the hashed dependency.
            Value is a tuple of the projected result, a list of the dep parts, set of the hashed dep parts, and a list of (list, pos) pointing to where this dep resides.
        
    Returns:
        int: Specific value -1, 0, or 1.
            -1: encapsulation nor match found.
            0: encapsulation found and the dep result is False.
            1: encapsulation found and the dep result is True.
    """
    if is_emptyconstr(dep):
        if isinstance(dep, bool): return int(dep)
        return -1
    invdep = inv_dep(dep)
    # check for direct matches (equality)
    hashed_dep = hashable_dep(dep)
    if hashed_dep in seen_deps: return int(seen_deps[hashed_dep][0])
    inv_hashed_dep = hashable_dep(invdep)
    if inv_hashed_dep in seen_deps: return 1 - int(seen_deps[inv_hashed_dep][0])
    # construct the set of dependencies to compare
    set_dep_part, inv_set_dep_part = get_set_dep_part(dep)
    # search for the encapsulation
    for hashed_seen_dep in seen_deps:
        encap_res = get_encapsulation_result(
            hashed_seen_dep,
            seen_deps,
            dep[0],
            dep[1] if is_combconstr(dep) else [dep],
            set_dep_part,
            inv_set_dep_part)
        if encap_res >= 0: return encap_res
    # inputted dependency is not encapsulated by previously seen dependencies
    return -1

def dfssimplify_dep_recur(
    dep: Dep,
    and_chain_same: bool = False,
    seen_deps: SeenDepsType | None = None,
    deepcopy: bool = True
) -> Dep:
    """
    Implements the simplification pruning. Note that the dep and references in seen_deps need to stay consistent.
    
    Args:
        dep (Dep): Dependency tuple. This function makes edits to the original dependency.
        and_chain_same (int, optional): Boolean to dictate if the output space of the "and" and "chain" relation are the same.
            Note that "and" and "or" will be upgraded to "chain" and "gate", respectively. Constructed action graphs from dependencies
            pruned with this setting may be wrong. Use the original dependency, convert it into a graph, then prune the graph.
        seen_deps (SeenDepsType, optional): Previously seen dependencies.
            Key is the hashed dependency.
            Value is a tuple of the projected result, a list of the dep parts, set of the hashed dep parts, and a list of (list, pos) pointing to where this dep resides.

    Returns:
        dep_new (tuple, bool): the new simplified dependency or a boolean if the dependency resolves to a constraint constant

    Example:
        ```python
        dep = ("and", [("single", "a", None), ("or", [("single", "a", None), ("single", "b", None)])])
        # dependency "a" is assumed to be true
        simplified_dep = ("single", "a", None)
        ```
    """
    if deepcopy: dep = copy.deepcopy(dep)
    if is_emptyconstr(dep) or is_constr(dep): return dep
    # seen dependencies in this level, no need to remove currently checked dep_part because it cannot find itself
    if not seen_deps: seen_deps = {}
    is_or: bool = dep[0] in ["or", "gate"]
    def can_context_prune(dep_type:str) -> bool: return and_chain_same or dep_type in ["and", "or"] # "single" case does not matter
    def is_dep_added_currcontext(hdep: HDep, old_context: SeenDepsType, curr_context: SeenDepsType) -> bool:
        """determines if the hashed dep was added in the current context, determines if the hashed dep part can be removed from the current dep"""
        return hdep not in old_context and hdep in curr_context
    def get_currseendeps(dep_part: Dep, seen_deps: SeenDepsType, all_seen_deps: SeenDepsType) -> SeenDepsType:
        """Returns a copy and removes the current dep_part from the current context all_seen_deps."""
        all_seen_deps_used = copy.deepcopy(all_seen_deps)
        hashed_dep_part = hashable_dep(dep_part)
        if is_dep_added_currcontext(hashed_dep_part, seen_deps, all_seen_deps):
            all_seen_deps_used.pop(hashed_dep_part)
        return all_seen_deps_used
    def get_encapsulating_deps(dep: Dep, seen_deps: SeenDepsType, encap_res: int) -> set[HDep]:
        """Returns all hashed dep keys that encompass the inputted dep. The goal is then to upgrade each of these deps to the more restrictive version."""
        if is_emptyconstr(dep): return set()
        set_dep_part, inv_set_dep_part = get_set_dep_part(dep)
        set_encap_hdep = set()
        for hdep in seen_deps:
            encomp_res_curr = get_encapsulation_result(
                hdep,
                seen_deps,
                dep[0],
                dep[1] if is_combconstr(dep) else [dep],
                set_dep_part,
                inv_set_dep_part
            )
            if encomp_res_curr == encap_res: set_encap_hdep.add(hdep)
        return set_encap_hdep
    # construct the current level constraint assumptions, bidirectional
    all_seen_deps: SeenDepsType = {} # pass as context for the nested deps
    if can_context_prune(dep[0]):
        for i in range(len(dep[1])):
            dep_part = dep[1][i]
            hashed_dep_part = hashable_dep(dep_part)
            if hashed_dep_part not in all_seen_deps:
                set_dep_part_parts = {hashable_dep(dpp) for dpp in dep_part[1]} if is_combconstr(dep_part) else {hashed_dep_part}
                list_dep_ref = [(dep[1], i)] # list of tuples of the list and the position, for later reassignment
                all_seen_deps[hashed_dep_part] = (
                    not is_or,
                    dep_part[1] if is_combconstr(dep_part) else [dep_part],
                    set_dep_part_parts,
                    list_dep_ref
                ) # assume True for "and" and False for "or", seen_deps construction
            else: all_seen_deps[hashed_dep_part][3].append((dep[1], i))
        all_seen_deps |= seen_deps
    # check to see if any hits of the previously assumed constraint value, find the encapsulations to properly build the seen deps context
    def upgrade_andor_seendeps(all_seen_deps: SeenDepsType, set_encap_hdep: set[HDep]):
        """Updates all dep references in all_seen_deps to upgrade the restrictiveness of `and` and `or` to `chain` and `gate`, respectively."""
        upgrade_dict: dict[CombinationType, Literal["chain", "gate"]] = {"and": "chain", "or": "gate"}
        for encap_hdep in set_encap_hdep:
            _, _, _, list_dep_ref = all_seen_deps[encap_hdep]
            if not is_combconstr(encap_hdep) or encap_hdep[0] not in upgrade_dict: continue
            # update the reference in the seen_deps
            dep = orig_dep(encap_hdep)
            dep_new = (upgrade_dict[dep[0]], dep[1])
            all_seen_deps[hashable_dep(dep_new)] = all_seen_deps[encap_hdep]
            all_seen_deps.pop(encap_hdep)
            # update the underlying dependencies
            for dep_container, pos in list_dep_ref:
                dep = dep_container[pos]
                if is_emptyconstr(dep) or is_constr(dep): continue
                dep_container[pos] = (upgrade_dict[dep[0]], dep[1])
    encapsulated_inds = set()
    for i in range(len(dep[1])-1, -1, -1):
        dep_part = dep[1][i] # backwards to remove later elements first
        all_seen_deps_used = get_currseendeps(dep_part, seen_deps, all_seen_deps)
        # find if the current dep_part result is previously seen
        encap_res = find_encapsulation(dep_part, all_seen_deps_used)
        if encap_res >= 0:
            if encap_res == int(is_or): return bool(encap_res) # none of the current context is kept
            else:
                hashed_dep_part = hashable_dep(dep_part)
                if is_dep_added_currcontext(hashed_dep_part, seen_deps, all_seen_deps):
                    all_seen_deps.pop(hashed_dep_part) # remove from the current context
                encapsulated_inds.add(i)
                if is_combconstr(dep_part) and dep_part[0] in ["chain", "gate"]:
                    # upgrade all encapsulating deps
                    set_encap_hdep = get_encapsulating_deps(dep_part, all_seen_deps_used, encap_res)
                    upgrade_andor_seendeps(all_seen_deps, set_encap_hdep)
    # dfs simplify, construct the new dep
    dep_list_new = []
    for i in range(len(dep[1])-1, -1, -1):
        if i in encapsulated_inds: continue # skipping the indicies that are already encapsulated (one directional, duplicates already removed)
        dep_part = dep[1][i] # backwards to remove later elements first
        if is_emptyconstr(dep_part):
            if isinstance(dep_part, bool) and dep_part == is_or: return dep_part
            continue
        # make a copy without the current dep_part if dep_part was added at this level
        all_seen_deps_used = get_currseendeps(dep_part, seen_deps, all_seen_deps)
        # simplify this current dep_part
        dep_part_new = dfssimplify_dep_recur(dep_part, and_chain_same, all_seen_deps_used if can_context_prune(dep_part[0]) else {})
        if isinstance(dep_part_new, bool):
            if dep_part_new == is_or: return dep_part_new
        elif dep_part_new: dep_list_new.insert(0, copy.deepcopy(dep_part_new)) # copying done after the function, keep dep and seen_dep references consistent
    # returns the new constraint
    dep_type = dep[0]
    if dep_list_new != dep[1] and and_chain_same: dep_type = "chain" if not is_or else "gate" # upgrade just in case
    dep_new = (dep_type, dep_list_new) if len(dep_list_new) > 1 else dep_list_new[0] if len(dep_list_new) == 1 else None
    return dfscollapse_dep(dep_new, deepcopy)

@functools.wraps(dfssimplify_dep_recur)
def dfssimplify_dep(dep: Dep, and_chain_same: bool = False, seen_deps: SeenDepsType | None = None, deepcopy: bool = True) -> Dep:
    if not seen_deps: seen_deps = {}
    return dfssimplify_dep_recur(copy.deepcopy(dep), and_chain_same, seen_deps, deepcopy)

@overload
def dfsprune_dep_pro(dep: EmptyConstr, and_chain_same: bool = False, deepcopy: bool = True)->EmptyConstr: ...
@overload
def dfsprune_dep_pro(dep: Constr, and_chain_same: bool = False, deepcopy: bool = True) -> Constr: ...
@overload
def dfsprune_dep_pro(dep: CombConstr, and_chain_same: bool = False, deepcopy: bool = True) -> CombConstr: ...
def dfsprune_dep_pro(dep: Dep, and_chain_same: bool = False, deepcopy: bool = True) -> Dep:
    """
    Prunes the dependency to have less constraints and relations, but still have the same output table.
    Pruning does so by executing each pruning type. Pruning stops when the dependency did not change due to pruning. Impossible for inifinite loop.
    
    Pruning sub types:
    * redundant multi-relation: Multi-relation constraint that is empty or has only one constraint. Removes the multi-relation.
    * repitition: Identical constraints are detected in the same level. Removes the repeated constraint.
    * nesting: Same multi-relation type is nested. Removes the nested structure.
    * simplification: Details explained in the next section.
    
    Simplification:
    * The key idea is that we make assumptions of the results of various constraints based on earlier instances of the constraint.
    * We actively remove constraints whereever they are irrelevant to the result of the dependency.
    * The same constraint method with different parameters are treated as different constraints entirely.
    * For example, the following dependencies resolve resolve to the same outcome. We assume constraint "a" to be True in the
    or statement because the entire dependency resolves to False if "a" is False, irrespective of the rest of the dependency. Given
    that "a" is True in the "or" statement, the entire "or" statement resolves to True.
      * ("and", [("single", a, None), ("or", [("single", a, None), ("single", b, None)])])
      * ("and", [("single", a, None), ("or", [True, ("single", b, None)])])
      * ("and", [("single", a, None), True])
      * ("single", a, None)
    * Dependency types "single", "chain", and "gate" are considered as units in this pruning method. "Single" is the smallest unit
    of dependency. "Chain" and "gate" are considered as units because their output space is different from "and" and "or", respectively.
    While simplification within "chain" and "gate" are allowed, simplification cannot occur across different levels of hierarchies.
    * Constraint constants such as "True" and "False" are also used, though they are quickly resolved within the process and do not
    appear in the final pruned dependency.
    * Encapsulation: When a multi-relation is a subset or superset of another constraint, and this has implications for the other constraint.
    """
    # base cases
    if not is_combconstr(dep): return dep
    # pruning
    dep_new = dfscollapse_dep(dep, deepcopy)
    dep_new = dfssimplify_dep(dep_new, and_chain_same, deepcopy=deepcopy)
    # return the new dependency, prune again for unseen corner cases
    if hashable_dep(dep) != hashable_dep(dep_new):
        dep_new = dfsprune_dep_pro(dep_new, and_chain_same, deepcopy)
    return dep_new


"""pruning the graph"""

# checks if two nodes are identical, checks nodes in a relation with every node of the other relation, connections need to be in set form
def dfscheck_same_process_graph_node(
    process_graph: ProGraph,
    process_graph_part: ProGraph,
    pg_node_ind: int,
    pgp_node_ind: int,
    seen_inds: list[set[int]] | None = None
) -> bool:
    # updating seen indicies to not loop
    if seen_inds is None: seen_inds = [set(), set()]
    seen_inds = copy.deepcopy(seen_inds)
    seen_inds[0].add(pg_node_ind)
    seen_inds[1].add(pgp_node_ind)
    # parsing the parameters
    pg_node = process_graph.nodes[pg_node_ind]
    pgp_node = process_graph_part.nodes[pgp_node_ind]
    pg_node_conns = process_graph.conns[pg_node_ind]
    pgp_node_conns = process_graph_part.conns[pgp_node_ind]
    # check for node type
    if isinstance(pg_node, str) != isinstance(pgp_node, str): return False
    # check function nodes, no node connections
    if not isinstance(pg_node, str) and not pg_node_conns and not pgp_node_conns:
        return pg_node[0] == pgp_node[0] and pg_node[1] == pgp_node[1]
    # check both are "and", "or", or actions with connections
    if pg_node != pgp_node: return False
    if len(pg_node_conns) != len(pgp_node_conns): return False
    # check their connections
    conn_pairs = set(itertools.product(pg_node_conns, pgp_node_conns))
    pg_pgp_mapping = {}
    for pg_conn, pgp_conn in conn_pairs:
        if pg_conn in seen_inds[0] or pgp_conn in seen_inds[1]: continue
        same_andornode = dfscheck_same_process_graph_node(process_graph, process_graph_part, pg_conn, pgp_conn, seen_inds)
        if pg_conn not in pg_pgp_mapping and same_andornode: pg_pgp_mapping[pg_conn] = pgp_conn
    return pg_node_conns == set(pg_pgp_mapping.keys()) and pgp_node_conns == set(pg_pgp_mapping.values())

# renumbering the indicies for better readability, prioritizing the longest distance from the start
class InvalidGraphSelfLoop(Exception): pass
def _require_root_ind(process_graph: ProGraph) -> int:
    root_ind = process_graph.root_ind
    if root_ind is None: raise ValueError("process graph root index is not set")
    return root_ind

def change_process_graph_node_order(process_graph: ProGraph, root_ind: int) -> ProGraph:
    process_graph = process_graph.copy(root_ind=root_ind)
    # renumbering the indicies for better readability, prioritizing the longest distance from the start
    dir_graph_branches = process_graph.conns
    renumber_mapping = [-1 for _ in range(len(process_graph.nodes))]
    queue_ind = deque([(root_ind, 0)]) # insert right because stack
    branches = [set()] # each path through the graph has a chain, tracks visited node indicies
    counter_dist = 0
    while queue_ind:
        ind, branch_num = queue_ind.popleft()
        # cycle prevention
        if ind in branches[branch_num]: continue
        branches[branch_num].add(ind)
        # pushes "and" and "or" nodes towards the end of the numbering
        neighbor_inds = []
        neighbors_andor_startpos = 0
        for neighbor_ind in dir_graph_branches[ind]:
            if not isinstance(process_graph.nodes[neighbor_ind], str):
                neighbor_inds.insert(neighbors_andor_startpos, neighbor_ind)
                neighbors_andor_startpos += 1
            else: neighbor_inds.append(neighbor_ind)
        # extend the queue with the neighboring indexes, keep track of visited nodes
        if neighbor_inds:
            neighbors_ind_branchnum = [(neighbor_inds[0], branch_num)]
            for i in range(1, len(neighbor_inds)):
                branches.append(branches[branch_num].copy())
                neighbors_ind_branchnum.append((neighbor_inds[i], len(branches)-1))
            queue_ind.extend(neighbors_ind_branchnum)
        # recording the distance in the chain from the start
        renumber_mapping[ind] = counter_dist
        counter_dist += 1
    renumber_mapping_sorted_dest = sorted([(renumber_mapping[ind], ind) for ind in range(len(renumber_mapping))])
    mapping_new_to_old = [old_ind for _, old_ind in renumber_mapping_sorted_dest]
    mapping_old_to_new = [-1 for _ in range(len(mapping_new_to_old))]
    for i in range(len(mapping_new_to_old)): mapping_old_to_new[mapping_new_to_old[i]] = i
    # mapping from old indicies to new indicies
    graph_old = process_graph
    nodes_new = [graph_old.nodes[old_ind] for old_ind in mapping_new_to_old]
    conns_new = [
        {mapping_old_to_new[old_ind2] for old_ind2 in graph_old.conns[old_ind1]}
        for old_ind1 in mapping_new_to_old
    ]
    process_graph = ProGraph(nodes=nodes_new, conns=conns_new, root_ind=mapping_old_to_new[root_ind])
    # small sanity check: self loops
    for ind_sour, conn in enumerate(process_graph.conns):
        if ind_sour in conn: raise InvalidGraphSelfLoop("node self-loop detected in the process graph")
    # return the graph
    return process_graph

# renumber nodes, some nodes are "removed" because their node index has None
def renumber_nodes(
    nodes: list[Node | None],
    conns: list[set[int] | None],
    root_ind: int,
    node_mapping: list[int],
) -> ProGraph:
    nodes_new: list[Node] = []
    conns_new: list[set[int]] = []
    offset = 0
    offsets = [] # records how much the node index needs to be offset based on which nodes were removed
    for node in nodes:
        if not node:
            offset += 1
            offsets.append(-1)
        else: offsets.append(offset)
    for node_ind in range(len(nodes)):
        node = nodes[node_ind]
        if not node: continue
        nodes_new.append(node)
        conns_new_node = set()
        for node_ind_to in conns[node_ind] or set():
            node_ind_to = node_mapping[node_ind_to]
            conns_new_node.add(node_ind_to - offsets[node_ind_to])
        conns_new.append(conns_new_node)
    root_ind = node_mapping[root_ind] - offsets[node_mapping[root_ind]]
    return ProGraph(nodes=nodes_new, conns=conns_new, root_ind=root_ind)

# compare every node with every other node, pruning the graph of duplicate nodes
def prune_process_graph(process_graph: ProGraph, root_ind: int = 0) -> ProGraph:
    if root_ind == 0 and process_graph.root_ind is not None and process_graph.root_ind >= 0:
        root_ind = process_graph.root_ind
    process_graph = process_graph.copy(root_ind=root_ind)
    nodes: list[Node | None] = list(process_graph.nodes)
    conns: list[set[int] | None] = [set(conn) for conn in process_graph.conns]
    if not conns: conns = [set() for _ in nodes]
    process_graph_compare = ProGraph(
        nodes=list(process_graph.nodes),
        conns=[set(conn) if conn is not None else set() for conn in conns],
        root_ind=root_ind,
    )
    # bfs start from root, check for node duplicates (duplicate function name, even with different parameters)
    seen_nodes = set()
    node_mapping = [i for i in range(len(nodes))] # maps the duplicates to their original
    q = deque([root_ind])
    while q:
        node = q.popleft()
        if node in seen_nodes: continue
        seen_nodes.add(node)
        for i in range(len(nodes)):
            if i in seen_nodes: continue
            if not dfscheck_same_process_graph_node(process_graph_compare, process_graph_compare, node, i): continue
            node_mapping[i] = node
            nodes[i], conns[i] = None, set()
            seen_nodes.add(i)
        q.extend(conns[node] or set())
    # renumber nodes
    process_graph = renumber_nodes(nodes, conns, root_ind, node_mapping)
    nodes = list(process_graph.nodes)
    conns = [set(conn) for conn in process_graph.conns]
    root_ind = _require_root_ind(process_graph)
    # prune relation nodes with only one node
    node_mapping = [i for i in range(len(nodes))]
    q = deque([root_ind])
    while q:
        node = q.popleft()
        node_data = nodes[node]
        node_conns = conns[node]
        if not node_data: continue
        if isinstance(node_data, str) and node_conns is not None and len(node_conns)==1:
            # should reassign the connections and root_ind during renumbering with this mapping
            node_mapping[node] = next(iter(node_conns))
            nodes[node], conns[node] = None, None
            q.append(node_mapping[node])
        else:
            for node_next in node_conns or set(): q.append(node_next)
    # renumber nodes
    process_graph = renumber_nodes(nodes, conns, root_ind, node_mapping)
    root_ind = _require_root_ind(process_graph)
    return change_process_graph_node_order(process_graph, root_ind)

"""conversion of tree to graph, and vice versa"""

def process_graph_to_process_tree(process_graph: ProGraph | None) -> tuple | None:
    """assumes root position is in the first element of the first connection, most likely 0"""
    if process_graph is None or not process_graph.nodes: return None
    process_graph = process_graph.copy()
    nodes = process_graph.nodes
    if len(nodes) == 1: return tuple()
    connections = [set(conn) for conn in process_graph.conns]
    for _ in range(len(nodes)-len(connections)): connections.append(set())
    def get_node_pointer(nodes:list, node_pos:int)->tuple:
        """constructs the process from the node in the graph"""
        return (nodes[node_pos], []) if isinstance(nodes[node_pos], str) else ("single", *nodes[node_pos])
    def get_pro_pos(current_position:str|list, relative_position:list)->list:
        """based on the current position within the process, returns the proper next position"""
        if isinstance(current_position, str): return relative_position
        next_position = current_position.copy()
        next_position.extend(relative_position)
        return next_position
    def get_nested_value(data, indices):
        """gets the nested value in a list based on the list of indicies"""
        current = data
        for index in indices:
            try: current = current[index]
            except (IndexError, TypeError): return None
        return current
    def set_nested_value(data, indices, data_part):
        """sets the nested value"""
        current = data
        for i in range(len(indices)-1):
            index = indices[i]
            try: current = current[index]
            except (IndexError, TypeError): return
        try: current[indices[-1]] = data_part
        except (IndexError, TypeError): pass
    # bfs traversing the graph to construct the tree
    root_ind = _require_root_ind(process_graph)
    root_rel_pos = next(iter(connections[root_ind])) # skipping the target function
    root_node = get_node_pointer(nodes, root_rel_pos)
    root_node_pro_pos = "root"
    process = (root_node)
    # keeping track of three things: process construction, current process location, and position within the graph nodes
    queue_ind:deque[tuple] = deque([(root_node_pro_pos, root_rel_pos)]) # insert right because stack
    while queue_ind:
        node_pro_pos, node_pos = queue_ind.popleft() # pointer (position in the process), node index (position in the graph)
        node_pointer = process if isinstance(node_pro_pos, str) else get_nested_value(process, node_pro_pos)
        if not node_pointer: continue
        # insert the current node's connections
        if isinstance(nodes[node_pos], str):
            counter = 0
            for node_part_pos in connections[node_pos]:
                node_part_pointer = get_node_pointer(nodes, node_part_pos)
                node_pointer[1].append(node_part_pointer)
                node_part_pro_pos = get_pro_pos(node_pro_pos, [1, counter])
                queue_ind.append((node_part_pro_pos, node_part_pos))
                counter += 1
        else:
            if connections[node_pos]:
                node_part_pos = next(iter(connections[node_pos]))
                node_part_pointer = get_node_pointer(nodes, node_part_pos)
                # functions reversed to better match the meaning of chain
                if isinstance(node_pro_pos, str): process = ("chain", [node_part_pointer, node_pointer])
                else: set_nested_value(process, node_pro_pos, ("chain", [node_part_pointer, node_pointer]))
                node_part_pro_pos = get_pro_pos(node_pro_pos, [1, 0])
                queue_ind.append((node_part_pro_pos, node_part_pos))
    return dfsprune_dep_pro(process)

# converts the dependency into a graph, like a inverse function call graph, no gate
def process_tree_to_process_graph(dep: Dep, action_root_node: ActionNode | None = None) -> ProGraph:
    # finds the leaves of the graph, returns a list of indicies
    def gather_process_graph_leaves(process_graph: ProGraph)->list[int]:
        return [i for i in range(len(process_graph.nodes)) if not process_graph.conns[i]]
    # integrates the chain stucture into the process graph
    def integrate_chain_into_process_graph(process_graph: ProGraph, node_prev: int, dep_part: CombConstr):
        prev_forw_conns = [node_prev]
        for i in range(len(dep_part[1])-1, -1, -1):
            # gather the chain link tree
            dep_part_part = dep_part[1][i]
            process_graph_part = process_tree_to_process_graph(dep_part_part)
            pgp_leaves = gather_process_graph_leaves(process_graph_part) if i > 0 else []
            # add the respective nodes and connections
            offset = len(process_graph.nodes)
            process_graph.nodes.extend(process_graph_part.nodes)
            process_graph.conns.extend({node_to + offset for node_to in node_conns} for node_conns in process_graph_part.conns)
            if not (i == len(dep_part[1])-1 and node_prev < 0):
                for node_prev_forw in prev_forw_conns:
                    process_graph.conns[node_prev_forw].add(offset)
            if i > 0: prev_forw_conns = [node_leaf+offset for node_leaf in pgp_leaves]
    # construct the process graph with no regard for duplicates
    if is_emptyconstr(dep): return ProGraph()
    process_graph = ProGraph(
        nodes=[action_root_node] if action_root_node else [],
        conns=[set()] if action_root_node else [],
    )
    q: deque[tuple[int, Dep]] = deque()
    if dep: q = deque([(0 if action_root_node else -1, dep)])
    while q:
        node_prev, dep_part = q.popleft()
        if is_emptyconstr(dep_part): continue
        match dep_part[0]:
            case "single":
                if not is_constr(dep_part):
                    raise InvalidConstraintOption(f"invalid single node in tree when constructing the graph: {dep_part}")
                process_graph.nodes.append((dep_part[1], dep_part[2] if dep_part[2] is not None else {}))
                process_graph.conns.append(set())
                if node_prev >= 0: process_graph.conns[node_prev].add(len(process_graph.nodes)-1)
            case "and" | "or" | "gate":
                if dep_part[0] == "gate": process_graph.nodes.append("or")
                else: process_graph.nodes.append(dep_part[0])
                process_graph.conns.append(set())
                if node_prev >= 0: process_graph.conns[node_prev].add(len(process_graph.nodes)-1)
                for dep_part_part in dep_part[1]: q.append((len(process_graph.nodes)-1, dep_part_part))
            case "chain":
                integrate_chain_into_process_graph(process_graph, node_prev, dep_part)
            case _: raise InvalidConstraintOption(f"invalid option in tree when constructing the graph: {dep_part}")
    # prune, change the node order, and return
    return prune_process_graph(process_graph)
