"""
Process graph construction.
"""

from env.helpers.types import Dep, is_emptyconstr, is_constr, Pro, is_emptyaction, is_action, ActionNode, HActionNode, ProGraph
from env.helpers.basic_operation import (
    InvalidConstraintOption,
    dict_to_tuple,
    get_action_parameters,
    hashable_node,
    replace_param_mapping,
    strip_leading_not,
)
from env.helpers.pruning import (
    dfscheck_same_process_graph_node,
    change_process_graph_node_order,
)
from env.helpers.dep_construction import (
    dfsplace_dep_param_names,
    get_cl_param_mapping,
    gather_action_default_dependencies,
)

import re
import copy
from collections import deque
from difflib import SequenceMatcher


"""retrieves the actions required for a dependency"""
def dfsplace_pro_param_names(pro: Pro, params: dict[str, str] | None) -> Pro:
    if is_emptyaction(pro) or not params:
        return pro
    if is_action(pro):
        return pro[0], pro[1], replace_param_mapping(pro[2], params)
    list_pro: list[Pro] = []
    for pro_ele in pro[1]:
        list_pro.append(dfsplace_pro_param_names(pro_ele, params))
    return pro[0], list_pro

# merges two lists, keeping the relative order
def merge_sequences(seq1, seq2)->list:
    sm = SequenceMatcher(a=seq1, b=seq2)
    res = []
    for (op, start1, end1, start2, end2) in sm.get_opcodes():
        # This range appears in both sequences, or only in the first one.
        if op == 'equal' or op == 'delete': res += seq1[start1:end1]
        # This range appears in only the second sequence.
        elif op == 'insert': res += seq2[start2:end2]
        # There are different ranges in each sequence - add both.
        elif op == 'replace':
            res += seq1[start1:end1]
            res += seq2[start2:end2]
    return res

# dfs gathers actions required to be called
def dfsgather_actions_required(dep_perm: Dep, hashed_cl_funcs: set[HActionNode]) -> list[tuple]:
    if is_emptyconstr(dep_perm): return []
    deps_to_loop = []
    actions_required = []
    if dep_perm[0] == "single":
        func_str = strip_leading_not(dep_perm[1])
        func_params_to_find = {key: key for key in dep_perm[2]} if dep_perm[2] else None
        if (func_str, dict_to_tuple(func_params_to_find)) in hashed_cl_funcs:
            actions_required = [(func_str, dict_to_tuple(dep_perm[2]))]
    else: deps_to_loop = dep_perm[1]
    for dep_perm_part in deps_to_loop:
        actions_required = merge_sequences(actions_required, dfsgather_actions_required(dep_perm_part, hashed_cl_funcs))
    return actions_required


"""gather the process graph"""


def _new_process_graph_state() -> dict:
    return {"nodes": [], "conns": [], "inv_nodes": {}, "root_ind": -1}

def _process_graph_from_state(process_graph: dict) -> ProGraph:
    return ProGraph(nodes=process_graph["nodes"], conns=process_graph["conns"])

# gathers all functions called later down the graph
def dfsgather_setfunccall_process_graph(process_graph:ProGraph, ind:int, set_func_call:set | None=None)->set:
    if set_func_call is None: set_func_call = set()
    if not isinstance(process_graph.nodes[ind], str): return {process_graph.nodes[ind][0]}
    process_graph_conns = set((ind1, ind2) for ind1 in range(len(process_graph.conns)) for ind2 in process_graph.conns[ind1])
    for ind_from, ind_to in process_graph_conns:
        if ind_from != ind or ind_to in set_func_call: continue
        set_func_call |= dfsgather_setfunccall_process_graph(process_graph, ind_to, set_func_call)
    return set_func_call

# updates the graph state for a singular function call
def _update_process_graph_single(process_graph: dict, func_str: str, func_params: dict | None, link_to_prev_root: bool) -> dict:
    hashable_func = (func_str, dict_to_tuple(func_params))
    if hashable_func in process_graph["inv_nodes"]: return process_graph
    process_graph["nodes"].append((func_str, func_params if func_params else {}))
    process_graph["conns"].append(set())
    node_index = len(process_graph["nodes"]) - 1
    process_graph["inv_nodes"][hashable_func] = node_index
    if link_to_prev_root: process_graph["conns"][node_index].add(process_graph["root_ind"])
    process_graph["root_ind"] = node_index
    return process_graph

# hashes the node
def hash_node(node:tuple|str): return (node[0], dict_to_tuple(node[1])) if not isinstance(node, str) else node

# returns the position of the process_graph_part node in the process_graph
def _process_graph_pos_of_node(process_graph:dict, process_graph_part:dict, pgp_node_ind:int)->int:
    pgp_node = process_graph_part["nodes"][pgp_node_ind]
    if not isinstance(pgp_node, str):
        hashed_node = hash_node(pgp_node)
        return process_graph["inv_nodes"][hashed_node] if hashed_node in process_graph["inv_nodes"] else -1
    else:
        for i in range(len(process_graph["nodes"])):
            process_graph_node = process_graph["nodes"][i]
            if (isinstance(process_graph_node, str)
                and dfscheck_same_process_graph_node(
                    _process_graph_from_state(process_graph),
                    _process_graph_from_state(process_graph_part),
                    i,
                    pgp_node_ind,
                )):
                return i
        return -1

# updating the process_graph state with a part, connecting A nodes to B nodes
def _update_process_graph(process_graph:dict, process_graph_part:dict)->dict:
    # find the mapping of indicies from process_graph_part to process_graph, inserting nodes and inv_nodes
    pgp_to_pg_mapping = []
    for pgp_node_ind in range(len(process_graph_part["nodes"])):
        node = process_graph_part["nodes"][pgp_node_ind]
        pg_node_ind = _process_graph_pos_of_node(process_graph, process_graph_part, pgp_node_ind)
        if pg_node_ind >= 0: pgp_to_pg_mapping.append(pg_node_ind)
        else:
            process_graph["nodes"].append(node)
            process_graph["conns"].append(set())
            if not isinstance(node, str): process_graph["inv_nodes"][hash_node(node)] = len(process_graph["nodes"]) - 1
            pgp_to_pg_mapping.append(len(process_graph["nodes"]) - 1)
    # inserting the new connections
    for ind_from in range(len(process_graph_part["conns"])):
        process_graph["conns"][pgp_to_pg_mapping[ind_from]] |=\
            set(pgp_to_pg_mapping[ind_dest] for ind_dest in process_graph_part["conns"][ind_from])   
    # if the entire tree part is not seen before, connect it to the overarching node
    # else, set a new root node with a new overarching node (old overarching node guaranteed to be "and" or "or")
    pg_to_pgp_mapping = [-1 for _ in range(len(process_graph["nodes"]))] # will contain more or equal to the number of nodes pgp has
    for i in range(len(pgp_to_pg_mapping)): pg_to_pgp_mapping[pgp_to_pg_mapping[i]] = i
    if pg_to_pgp_mapping[process_graph["root_ind"]] < 0:
        process_graph["conns"][process_graph["root_ind"]].add(pgp_to_pg_mapping[process_graph_part["root_ind"]])
    else:
        prev_root_ind = process_graph["root_ind"]
        process_graph["root_ind"] = pgp_to_pg_mapping[process_graph_part["root_ind"]]
        # new parent is not the same overarching node
        if process_graph["nodes"][prev_root_ind] != process_graph["nodes"][process_graph["root_ind"]]:
            process_graph["nodes"].append(process_graph["nodes"][prev_root_ind]) # should be an immutable string
            process_graph["conns"].append({process_graph["root_ind"]})
            process_graph["root_ind"] = len(process_graph["nodes"]) - 1
        # add the connection if it wasn't there before, duplicates will not be added to the set
        if process_graph["root_ind"] != prev_root_ind: process_graph["conns"][process_graph["root_ind"]].add(prev_root_ind)
    # returning the result
    return process_graph

# gathers the process graph state represented by the process, constraint processes, and default dependency
def _dfsgather_process_graph_process_state(
    pro: Pro,
    constr_links: dict[str, tuple[str, dict[str, str]]],
    constr_pros: dict[str, Pro],
    act_def_deps: dict[str, Dep],
    action_parameters: dict[str, set[str]],
    constr_str_seen: dict[str, dict[tuple, dict]] | None = None,
    prev_func_call: tuple | None = None
):
    if constr_str_seen is None: constr_str_seen = {}
    process_graph = _new_process_graph_state()
    if is_emptyaction(pro): return process_graph
    # singular action
    if is_action(pro):
        if act_def_deps[pro[1]]:
            action_dep = dfsplace_dep_param_names(act_def_deps[pro[1]], pro[2])
            # action is guaranteed to be in action dependencies
            process_graph = _dfsgather_process_graph_dependency_state(action_dep, constr_links, constr_pros,
                act_def_deps, action_parameters, constr_str_seen)
        # chain the previous graph to this action if need be
        process_graph = _update_process_graph_single(process_graph, pro[1], pro[2], bool(act_def_deps[pro[1]]))
        return process_graph
    # "and" or "or"
    process_graph["nodes"].append(pro[0])
    process_graph["conns"].append(set())
    process_graph["root_ind"] = len(process_graph["nodes"]) - 1 # guaranteed to be 0
    for pro_part in pro[1]:
        process_graph_part = _dfsgather_process_graph_process_state(pro_part, constr_links, constr_pros,
            act_def_deps, action_parameters, constr_str_seen, prev_func_call)
        if process_graph_part["nodes"]: process_graph = _update_process_graph(process_graph, process_graph_part)
    return process_graph

def dfsgather_process_graph_process(
    pro: Pro,
    constr_links: dict[str, tuple[str, dict[str, str]]],
    constr_pros: dict[str, Pro],
    act_def_deps: dict[str, Dep],
    action_parameters: dict[str, set[str]],
    constr_str_seen: dict[str, dict[tuple, dict]] | None = None,
    prev_func_call: tuple | None = None
) -> ProGraph:
    return _process_graph_from_state(_dfsgather_process_graph_process_state(
        pro, constr_links, constr_pros, act_def_deps, action_parameters, constr_str_seen, prev_func_call
    ))

# helper function that returns the connections between functions, may have loops
# processing actions in a chain, need actions from both ends
# "nodes" with functions or "and" or "or", "conns" with indexed adjacency sets, private inv_nodes/root_ind construction metadata
# connecting nodes backwards and forwards
def _dfsgather_process_graph_dependency_state(
    dep_orig: Dep,
    constr_links: dict[str, tuple[str, dict[str, str]]],
    constr_pros: dict[str, Pro],
    action_default_deps_orig: dict[str, Dep],
    action_parameters: dict[str, set[str]],
    constr_str_seen: dict[str, dict[tuple, dict]] | None = None
)->dict:
    if constr_str_seen is None: constr_str_seen = {}
    process_graph = _new_process_graph_state()
    # single case, constraints are guaranteed to be in constraint links or constraint processes
    if is_emptyconstr(dep_orig): return process_graph
    elif is_constr(dep_orig):
        constr_str = re.sub("not ", "", dep_orig[1])
        if constr_str in constr_links:
            action_name, action_params = get_cl_param_mapping((constr_str, dep_orig[2]), constr_links, action_parameters, constr_str_seen)
            action = ("single", action_name, action_params)
            process_graph = _dfsgather_process_graph_process_state(action, constr_links, constr_pros,
                action_default_deps_orig, action_parameters, constr_str_seen)
        else:
            constr_pro_templ = constr_pros[constr_str]
            if is_emptyaction(constr_pro_templ): return process_graph
            constr_pro = dfsplace_pro_param_names(constr_pro_templ, dep_orig[2])
            action = ("single", dep_orig[1], dep_orig[2])
            process_graph = _dfsgather_process_graph_process_state(constr_pro, constr_links, constr_pros,
                action_default_deps_orig, action_parameters, constr_str_seen, action)
        return process_graph
    # initialize the multiple function call
    inds = None
    node_type = None
    match dep_orig[0]:
        case "and" | "or": node_type = dep_orig[0]
        case "chain" | "gate": node_type = "and" if dep_orig[0] == "chain" else "or"
        case _: raise InvalidConstraintOption(f"invalid dependency option selected: {dep_orig[0]}")
    process_graph["nodes"].append(node_type)
    process_graph["conns"].append(set())
    process_graph["root_ind"] = len(process_graph["nodes"]) - 1 # should be 0
    inds = range(len(dep_orig[1]))
    # loop through all indicies
    for i in inds:
        dep_perm_part = dep_orig[1][i]
        # process the sub part
        process_graph_part = _dfsgather_process_graph_dependency_state(dep_perm_part, constr_links, constr_pros,
            action_default_deps_orig, action_parameters, constr_str_seen)
        # update the graph accordingly, connecting the functions accordingly, guaranteed to be "and" or "or"
        if process_graph_part["nodes"]: process_graph = _update_process_graph(process_graph, process_graph_part)
        # does not account for ("or", [None, ("single", "ActionB", None)]), maybe a leaves key?
        # this is not an issue with the new evaluator structure, checking constraint results and information retrieval in tandem
    # removing a node if there is only one action in the "and" or "or", subtracting one from all indicies
    root_old_ind = process_graph["root_ind"]
    if isinstance(process_graph["nodes"][root_old_ind], str) and len(process_graph["conns"][root_old_ind]) == 1:
        # update the new root
        process_graph["root_ind"] = list(process_graph["conns"][root_old_ind])[0]
        if process_graph["root_ind"] > root_old_ind: process_graph["root_ind"] -= 1
        # edit the node list
        process_graph["nodes"].pop(root_old_ind)
        process_graph_conns = process_graph["conns"]
        process_graph_conns.pop(root_old_ind)
        process_graph["conns"] = [set(ind_dest-1 if ind_dest > root_old_ind else ind_dest for ind_dest in process_graph_conns[ind_sour]) for ind_sour in range(len(process_graph_conns))]
        process_graph["inv_nodes"] = {key: (process_graph["inv_nodes"][key]-1) if process_graph["inv_nodes"][key] > root_old_ind else process_graph["inv_nodes"][key]
            for key in process_graph["inv_nodes"]
            if process_graph["inv_nodes"][key] != root_old_ind}
    # return the graph
    return process_graph

def dfsgather_process_graph_dependency(
    dep_orig: Dep,
    constr_links: dict[str, tuple[str, dict[str, str]]],
    constr_pros: dict[str, Pro],
    action_default_deps_orig: dict[str, Dep],
    action_parameters: dict[str, set[str]],
    constr_str_seen: dict[str, dict[tuple, dict]] | None = None
)->ProGraph:
    return _process_graph_from_state(_dfsgather_process_graph_dependency_state(
        dep_orig, constr_links, constr_pros, action_default_deps_orig, action_parameters, constr_str_seen
    ))

def dfsgather_process_graph(
    dep_orig: Dep,
    constr_links: dict[str, tuple[str, dict[str, str]]],
    constr_pros: dict[str, Pro],
    action_default_deps_orig: dict[str, Dep],
    action_parameters: dict[str, set[str]],
    action_user_goal: ActionNode
)->ProGraph:
    """
    DFS gathers the process graph for an action dependency.
    """
    if not dep_orig: return ProGraph(nodes=[action_user_goal], conns=[set()])
    # find the connections that make up the process graph
    connections = _dfsgather_process_graph_dependency_state(dep_orig, constr_links, constr_pros, action_default_deps_orig, action_parameters)
    # adding the user_goal into the front
    process_graph = copy.deepcopy(connections)
    if not process_graph["nodes"] or action_user_goal[0] != process_graph["nodes"][process_graph["root_ind"]][0]:
        process_graph["nodes"].append(action_user_goal)
        if process_graph["root_ind"] >= 0: process_graph["conns"].append({process_graph["root_ind"]})
        else: process_graph["conns"].append(set())
    del process_graph["inv_nodes"]
    del process_graph["root_ind"]
    # renumbering the indicies for better readability, prioritizing the longest distance from the start
    process_graph_ordered = change_process_graph_node_order(
        ProGraph(nodes=process_graph["nodes"], conns=process_graph["conns"]),
        len(process_graph["nodes"])-1,
    )
    return process_graph_ordered

def gather_action_default_process_graphs(
    domain_system,
    domain_assistant,
    default_dependency_option:str="required"
)->dict[str, ProGraph]:
    """Returns the default processes as process graphs for the actions in the domain."""
    # constructing the default dependencies
    ard = domain_assistant.action_required_dependencies
    acd = domain_assistant.action_customizable_dependencies
    cl = domain_assistant.constraint_links
    cp = domain_assistant.constraint_processes
    default_deps = gather_action_default_dependencies(ard, acd, default_dependency_option=default_dependency_option)
    action_parameters = get_action_parameters(domain_system, domain_assistant)
    # constructing the default processes
    default_pro_graphs = {}
    for action in default_deps:
        root_action_node = (action, {key: key for key in action_parameters[action]})
        default_pro_graphs[action] = dfsgather_process_graph(
            default_deps[action],
            cl,
            cp,
            default_deps,
            action_parameters,
            root_action_node,
        )
    return default_pro_graphs


"""not needed for process graph construction, but are highly relevant"""

class InvalidProcessGraph(Exception): pass
def bfsgather_dist_shortest_path_to_root(pro_graph: ProGraph)->dict[tuple,int]:
    """Finds the distance of the shortest path to the root for each node, ignoring 'and' and 'or'."""
    nodes, conns = pro_graph.nodes, pro_graph.conns
    dist = {hashable_node(node): -1 for node in nodes if not isinstance(node, str)}
    # BFS setup
    root_index = 0
    root_node = nodes[root_index]
    if isinstance(root_node, str): raise InvalidProcessGraph("Invalid process graph found, string at the root.")
    dist[hashable_node(root_node)] = 0
    q = deque([(root_index, 0)])
    # BFS traversal
    while q:
        curr_index, curr_dist = q.popleft()
        for next_node_index in conns[curr_index]:
            next_node = nodes[next_node_index]
            # skip "and" and "or" nodes
            if isinstance(next_node, str):
                q.append((next_node_index, curr_dist))
                continue
            # action node
            hashed_next_node = hashable_node(next_node)
            if dist[hashed_next_node] == -1: dist[hashed_next_node] = curr_dist+1
            q.append((next_node_index, curr_dist+1))
    return dist

def calc_action_avg_dist_from_root(pro_graphs:dict[str,ProGraph])->dict[str,float]:
    """
    For each action in the process graphs, it gathers the average distance to the root.
    Distance is measured as a proportion to the longest shortest path to the root from some node.
    The connections in the graph are processed, so <index from> to <value to>, each number a reference to a node in the node list.
    """
    # gather the distances from root and number of appearances
    total_dists, total_counts = {action: 0.0 for action in pro_graphs}, {action: 0 for action in pro_graphs}
    for action in pro_graphs:
        pro_graph = pro_graphs[action]
        pro_graph_dists = bfsgather_dist_shortest_path_to_root(pro_graph)
        max_pro_graph_dist = max(max(pro_graph_dists[key] for key in pro_graph_dists), 1)
        for key in pro_graph_dists:
            subaction = key[0]
            total_dists[subaction] += pro_graph_dists[key]/max_pro_graph_dist
            total_counts[subaction] += 1
    # return the average
    return {action: total_dists[action]/total_counts[action] for action in pro_graphs}


"""functions that are not used for task_generation, but are highly relevant and are used elsewhere"""

def dfsgather_process_graph_func(
    domain_system,
    domain_assistant,
    action: str,
    default_dependency_option: str,
) -> ProGraph | None:
    if action not in domain_assistant.action_descriptions: return None
    # variable loading
    ard = domain_assistant.action_required_dependencies
    acd = domain_assistant.action_customizable_dependencies
    cl = domain_assistant.constraint_links
    cp = domain_assistant.constraint_processes
    action_default_dep_orig = gather_action_default_dependencies(ard, acd, default_dependency_option=default_dependency_option)
    action_parameters = get_action_parameters(domain_system, domain_assistant)
    # process the graph
    dep_orig = action_default_dep_orig[action]
    user_goal_node = (action, {key: key for key in action_parameters[action]})
    return dfsgather_process_graph(dep_orig, cl, cp, action_default_dep_orig, action_parameters, user_goal_node)
