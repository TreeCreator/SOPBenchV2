"""
Gathers metrics on the dependencies and processes of the action.
"""


from env.helpers.types import ProGraph
from env.helpers.pruning import (
    process_graph_to_process_tree,
    process_tree_to_process_graph,
)
from env.gen_helpers.task_permutation import get_dep_perms, num_permutations
from env.eval_helpers.statistics_tools import simple_statistics

import copy
import itertools
import networkx as nx
import multiprocessing
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from networkx.classes import Graph, DiGraph
from collections.abc import Iterable

class Placeholder:
    """this is shared across multiple processes"""
    def __init__(self, value=None): self.value = value
tqdm_print = Placeholder(False)
def set_tqdm_print(value): tqdm_print.value = value
def get_tqdm_print(): return tqdm_print.value


"""Calculating the number of constraint and action units in a dependency and process, respectively"""

def calc_constraint_units(dependency:tuple)->int:
    """
    Count the number of constraint units in a dependency structure.
    A constraint unit is a 'single' condition that represents a basic constraint.
    Args:
        dependency: A nested list representing the dependency structure
    Returns:
        int: Number of constraint units found
    """
    if not dependency: return 0
    if not (isinstance(dependency, Iterable) and len(dependency) >= 2): return 0
    # If it's a single constraint
    if dependency[0] == "single": return 1
    # If it's a logical operator (and/or/chain/gate)
    count = 0
    for branch in dependency[1]: count += calc_constraint_units(branch)
    return count

def dfscalc_graph_path_statistics(pro_graph: ProGraph, root_ind:int)->tuple:
    """
    Keeps track of:
    \nnumber of paths
    \ntotal sum length of all paths
    \nshortest path length
    \nlongest path length
    """
    nodes, conns = pro_graph.nodes, pro_graph.conns
    if not nodes or (nodes and conns and not conns[root_ind]): return 1, 0, 0, 0
    num_paths, total_sum_path_length, shortest_path_length, longest_path_length = 0, 0, -1, -1
    for node_ind_next in conns[root_ind]:
        np_next, tspl_next, spl_next, lpl_next = dfscalc_graph_path_statistics(pro_graph, node_ind_next)
        num_paths += np_next
        total_sum_path_length += np_next + tspl_next # one extension of every path + total path length
        if shortest_path_length < 0 or spl_next < shortest_path_length: shortest_path_length = spl_next
        if longest_path_length < 0 or longest_path_length < lpl_next: longest_path_length = lpl_next
    return num_paths, total_sum_path_length, shortest_path_length+1, longest_path_length+1
    
def calc_action_units(process_graph: ProGraph)->tuple:
    """
    Calculate the graph metrics.
    Args:
        process_graph: A process graph.
    Returns:
        tuple: number of paths, average path length, shortest path length, longest path length
    """
    # dfs, keep a running number of paths and total sum length of all those paths
    num_paths, total_sum_path_length, spl, lpl = dfscalc_graph_path_statistics(process_graph, 0)
    return num_paths, total_sum_path_length/num_paths if num_paths > 0 else 0, spl, lpl

def calc_graph_actionset_statistics(pro_graph: ProGraph, filterout_getdatabase:bool=False)->tuple:
    """
    Calculates the statistics of the action sets that satisfy the process.
    Each action set of this set has the property that if all actions of the set are called, this will satisfy the process.
    Convert into a tree, then use the permutation algorithm for success cases, where true is action called.
    
    Returns:
        tuple: number of action sets, mean size of action set, std, median, min, max
    """
    pro_tree = process_graph_to_process_tree(pro_graph)
    actionset_success = get_dep_perms(pro_tree)[True]
    # filter out get_database if needed
    if filterout_getdatabase:
        node_getdatabase = ("single", "internal_get_database", None)
        if node_getdatabase in actionset_success:
            positions_to_delete = set([i for i in range(len(actionset_success[node_getdatabase])) if actionset_success[node_getdatabase][i]])
            actionset_success.pop(node_getdatabase)
            actionset_success = {action:
                [actionset_success[action][i] for i in range(len(actionset_success[action])) if i not in positions_to_delete]
                for action in actionset_success}
    # retrieve the number of actions in each action set
    action_set_counts = []
    for i in range(num_permutations(actionset_success)):
        action_set_counts.append(sum([actionset_success[key][i] for key in actionset_success]))
    # return the statistics of these action sets
    actionset_statistics = simple_statistics(action_set_counts)
    return (len(action_set_counts),
        actionset_statistics["mean"],
        actionset_statistics["std"],
        actionset_statistics["median"],
        actionset_statistics["min"],
        actionset_statistics["max"])


"""Graph Edit Distance helpers"""

def graph_fingerprint(G:Graph)->tuple[int,int,tuple]:
    """Create a fast fingerprint/hash for a graph to quickly identify potential duplicates."""
    # Basic structural features
    num_nodes, num_edges = G.number_of_nodes(), G.number_of_edges()
    # Create edge fingerprint based on node types
    edges = [(str(u), str(v)) for u, v in G.edges()]
    edges = tuple(sorted(edges))
    # Create a hash tuple
    fingerprint = (num_nodes, num_edges, edges)
    return fingerprint

def are_graphs_identical(G1:Graph, G2:Graph)->bool:
    """Fast check if two graphs are identical (for uniqueness checking)."""
    # Quick structural checks - if different structure, definitely not identical
    if (G1.number_of_nodes() != G2.number_of_nodes() or 
        G1.number_of_edges() != G2.number_of_edges()):
        return False
    # Check if they have the same actions
    actions1 = sorted(list(str(ele) for ele in G1.nodes()))
    actions2 = sorted(list(str(ele) for ele in G2.nodes()))
    if actions1 != actions2: return False
    # Check if they have the same edges
    def get_edges(G): return sorted((str(u), str(v)) for u, v in G.edges())
    edges1 = get_edges(G1)
    edges2 = get_edges(G2)
    return edges1 == edges2

def calculate_simple_graph_edit_distance(G1:Graph, G2:Graph)->float:
    """
    Simple graph edit distance based on the diff of nodes and edges.
    Distance calculated by adding the number of (intersection - union) nodes and edges for each graph.
    """
    nodes1 = set(G1.nodes())
    nodes1 = set(G2.nodes())
    edges1 = set(G1.edges())
    edges2 = set(G2.edges())
    action_intersection = len(nodes1.intersection(nodes1))
    action_union = len(nodes1.union(nodes1))
    edge_intersection = len(edges1.intersection(edges2))
    edge_union = len(edges1.union(edges2))
    distance = (action_union - action_intersection) + (edge_union - edge_intersection)
    return float(distance)

def calculate_graph_edit_distance(G1:Graph, G2:Graph)->float:
    """
    Calculate Graph Edit Distance between two NetworkX graphs.
    Using the simple graph distance as a fallback.
    Distance is calculated on the structure, shape of the graph of node and edge positioning.
    Does not care about the node identity.
    """
    try:
        # Use NetworkX's graph_edit_distance function with reasonable timeout
        ged = nx.graph_edit_distance(G1, G2, timeout=15)
        return ged if ged is not None else calculate_simple_graph_edit_distance(G1, G2)
    except:
        # Fallback: use a simpler distance metric based on structural differences
        return calculate_simple_graph_edit_distance(G1, G2)

distance_functions = {
    "simple_ged": calculate_simple_graph_edit_distance,
    "ged": calculate_graph_edit_distance
}

def calculate_ged_for_pair(args):
    """Helper function for parallel GED calculation."""
    global distance_functions
    i, j, graphs, check_identical, dist_func_key = args
    calculate_distance = distance_functions[dist_func_key] # selecting the distance function
    try:
        G1, G2 = graphs[i], graphs[j]
        if check_identical:
            # For uniqueness checking, use the faster identical check
            is_identical = are_graphs_identical(G1, G2)
            distance = 0 if is_identical else calculate_distance(G1, G2)
            return (i, j, distance, is_identical)
        else:
            distance = calculate_distance(G1, G2)
            return (i, j, distance)
    except Exception as e:
        print(f"Error calculating GED for pair ({i}, {j}): {e}")
        if check_identical: return (i, j, float('inf'), False)
        else: return (i, j, float('inf'))
        
def calculate_pairwise_distances_parallel(unique_graphs, pairs_to_analyze, max_workers=None, dist_func_key="ged")->list[int | float | bool]:
    """Calculate pairwise distances using parallel processing."""
    if max_workers is None: max_workers = min(multiprocessing.cpu_count(), 8)
    # Prepare arguments for parallel processing
    comparison_args = [(idx1, idx2, unique_graphs, False, dist_func_key) for idx1, idx2 in pairs_to_analyze]
    # Initialize distances array with correct size to preserve order
    distances:list[int | float | bool] = [float('inf')] * len(pairs_to_analyze)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks and map future to original index
        future_to_index = {}
        for i, args in enumerate(comparison_args):
            future = executor.submit(calculate_ged_for_pair, args)
            future_to_index[future] = i
        # Collect results as they complete and store in correct order
        with tqdm(total=len(pairs_to_analyze), desc="  Calculating distances", unit="pair", disable=not get_tqdm_print()) as pbar:
            for future in as_completed(future_to_index.keys()):
                original_index = future_to_index[future]
                try:
                    _, _, distance = future.result()
                    distances[original_index] = distance
                    pbar.update(1)
                except Exception as e:
                    print(f"Error in parallel distance calculation: {e}")
                    distances[original_index] = float('inf')
                    pbar.update(1)
    return distances

def find_unique_graphs_parallel(graphs, max_workers:int | None=None)->list[Graph]:
    """Find unique graphs using fast fingerprinting approach."""
    if max_workers is None: max_workers = min(cpu_count(), 8)
    # compute fingerprints in parallel
    with Pool(processes=max_workers) as pool:
        fingerprints = list(
            tqdm(
                pool.imap(graph_fingerprint, graphs),
                total=len(graphs),
                desc="Computing fingerprints",
                unit="graph",
                disable=not get_tqdm_print()
            )
        )
    # sequential uniqueness logic
    unique_graphs = []
    seen_fingerprints = {} # fingerprint -> list of graph indices
    with tqdm(total=len(graphs), desc="Finding unique graphs", unit="graph", disable=not get_tqdm_print()) as pbar:
        for G, fingerprint in zip(graphs, fingerprints):
            # Create fingerprint
            fingerprint = graph_fingerprint(G)
            # Check if we've seen this fingerprint before
            if fingerprint in seen_fingerprints:
                # Only do detailed comparison with graphs that have the same fingerprint
                is_unique = True
                for existing_idx in seen_fingerprints[fingerprint]:
                    existing_G = unique_graphs[existing_idx]
                    if are_graphs_identical(G, existing_G):
                        is_unique = False
                        break
                if is_unique:
                    unique_idx = len(unique_graphs)
                    unique_graphs.append(G)
                    seen_fingerprints[fingerprint].append(unique_idx)
            else:
                # First time seeing this fingerprint
                unique_idx = len(unique_graphs)
                unique_graphs.append(G)
                seen_fingerprints[fingerprint] = [unique_idx]
            pbar.update(1)
    return unique_graphs


"""Graph edit distance over a domain"""

def parse_process_graph_nodes_into_funccallsparams(graph_nodes:list)->dict:
    """
    Parses ProGraph nodes into function calls and unique parameter mappings.
    We are garanteed that the parameter values in a ProGraph is correct.
    Same value across function calls are the same value.
    """
    task_func_calls, task_func_params, task_func_param_inds = {}, [], {}
    for node in graph_nodes:
        if isinstance(node, str): continue
        func_name = node[0]
        sorted_pairs = sorted(node[1].items())
        func_params = tuple(k for k, _ in sorted_pairs)
        func_param_values = tuple(v for _, v in sorted_pairs)
        # recording function calls
        if func_name not in task_func_calls: task_func_calls[func_name] = {}
        if func_params not in task_func_calls[func_name]: task_func_calls[func_name][func_params] = set()
        if func_param_values not in task_func_calls[func_name][func_params]: task_func_calls[func_name][func_params].add(func_param_values)
        # recording function parameters
        for func_param in func_params:
            if func_param in task_func_param_inds: continue
            task_func_params.append(func_param)
            task_func_param_inds[func_param] = len(task_func_params)-1
    return task_func_calls

def sort_paramvalues_by_occurance(task_func_calls:dict)->dict:
    """
    Ordering the parameter values in the task influences parameter discovery and matching.
    Influencing parameter discover and matching influences the total sum of matched functions over a series of directed action graphs.
    We cannot accurately chose the correct parameter discover order to minimize the sum total number of function-parameter over
    a series of function without directly calculating this sum at each instance of same signature and different parameter values.
    
    Currently, the number of parameter occurances over the task is our heuristic, which is not entirely accurate as shown in the examples.
    The ✓ and ✗ indicates the matchability of this task function with the larger pool of domain functions.
    Example 1 (ideal, three extra functions):
    task functions that use v1: f1(v1, v2) ✗, f2(v1) ✓, f3(v1) ✓
    task functions that use v2: f1(v1, v2) ✗, f4(v2) ✗
    Example 2 (not ideal, four extra functions):
    task functions that use v1: f1(v1, v2) ✗, f2(v1) ✗, f3(v1) ✗
    task functions that use v2: f1(v1, v2) ✗, f4(v2) ✓
    This heuristic cannot differentiate between these two examples, hence, not accurate.
    
    An example is the transfer_funds function in the bank domain.
    Depending on which variable "username" matches with between "username" and "destination_username",
    a different number of functions will be found.
    """
    # heuristic to minimize function calls: parameter value occurance
    task_paramvalue_count = {}
    for func_name in task_func_calls:
        for paramkey in task_func_calls[func_name]:
            for paramvalue in task_func_calls[func_name][paramkey]:
                if paramvalue not in task_paramvalue_count: task_paramvalue_count[paramvalue] = 1
                else: task_paramvalue_count[paramvalue] += 1
    # sort the paramvalues by the heuristic
    for func_name in task_func_calls:
        for paramkey in task_func_calls[func_name]:
            if len(task_func_calls[func_name][paramkey]) <= 1: continue
            task_func_calls[func_name][paramkey] = sorted(list(task_func_calls[func_name][paramkey]), key=lambda v: task_paramvalue_count[v])
    return task_func_calls

def combine_funccallsparams_task_into_domain(domain_func_calls:dict, task_func_calls:dict)->tuple:
    """
    Remaps the signatures of each action calls in actions to be consistent with the action calls of the domain.
    Sets the parameter mapping upon the first function parameter sighting.
    We update the domain function calls and parameters with the task functions.
    """
    task_to_domain_parammapping = {} # should be one to one within this function
    domain_paramvalues_seen = set() # used to track which domain parameter values we have seen, used to maintain one to one
    domain_paramkey_inds = {} # maintain global max
    def construct_domainparamvalue(domain_paramkey:tuple, domain_paramvalue:tuple)->tuple[tuple, ...]:
        return tuple((domain_paramkey[i], domain_paramvalue[i]) for i in range(len(domain_paramkey)))
    def check_one_to_one(task_to_domain_parammapping:dict, domain_paramvalues_seen:set, task_paramvalue, domain_paramvalue)->bool:
        """checks if the one to one property is preserved in the mapping"""
        return not (task_paramvalue in task_to_domain_parammapping and task_to_domain_parammapping[task_paramvalue] != domain_paramvalue\
            or domain_paramvalue in domain_paramvalues_seen and task_paramvalue not in task_to_domain_parammapping)
    def find_num_matches(
        task_to_domain_parammapping:dict,
        domain_paramvalues_seen:set,
        task_paramvalues:tuple,
        domain_paramvalues:tuple
    )->int:
        """
        Finds the number of matching parameters between the task substituted to the domain parameter values.
        Four cases of comparison between each parameter value:
        (1) (a) case: task and domain not seen      (b) result: nothing happens
        (2) (a) case: task seen and domain not seen (b) result: one to one is violated
        (3) (a) case: task not seen and domain seen (b) result: one to one is violated
        (4) (a) case: task seen and domain seen     (b) result: match found.
        Note that "task seen" means task parameter value is substituted and the result is compared against the current domain parameter value.
        """
        num_of_matches = 0
        for i in range(len(task_paramvalues)):
            onetoone_preserved:bool = check_one_to_one(task_to_domain_parammapping, domain_paramvalues_seen, task_paramvalues[i], domain_paramvalues[i])
            if not onetoone_preserved: return -1
            if task_paramvalues[i] in task_to_domain_parammapping and task_to_domain_parammapping[task_paramvalues[i]] == domain_paramvalues[i]:
                num_of_matches += 1
        return num_of_matches
    def add_singleparamvalues_task_to_domain(task_to_domain_parammapping:dict, domain_paramvalues_seen:set, domain_paramkey_inds:dict,
        domain_paramkey:tuple, set_domain_paramvalue:set[tuple], task_paramvalue:tuple):
        """
        Adds a single task parameter value into the domain.
        Paramkeys have counters as paramvalues.
        """
        # keeps the best match
        best_num_of_matches = 0
        best_matched_domain_paramvalues = None
        dict_domainparamvalues_to_nummatches:dict = {}
        for domain_paramvalue in set_domain_paramvalue:
            domain_paramvalue = construct_domainparamvalue(domain_paramkey, domain_paramvalue)
            temp_num_of_matches = find_num_matches(task_to_domain_parammapping, domain_paramvalues_seen, task_paramvalue, domain_paramvalue)
            dict_domainparamvalues_to_nummatches[domain_paramvalue] = temp_num_of_matches
            if temp_num_of_matches > best_num_of_matches:
                best_num_of_matches = temp_num_of_matches
                best_matched_domain_paramvalues = domain_paramvalue
        # complete match
        if best_num_of_matches == len(task_paramvalue):
            return task_to_domain_parammapping, domain_paramvalues_seen, domain_paramkey_inds, set_domain_paramvalue 
        # no matches were found, skipping one to one violations, either match with a pattern or adding entire pattern
        if not best_matched_domain_paramvalues: 
            for domain_paramvalue in dict_domainparamvalues_to_nummatches:
                temp_num_of_matches = dict_domainparamvalues_to_nummatches[domain_paramvalue]
                if temp_num_of_matches < 0: continue # one to one violated
                # check one to one
                onetoone_preserved:bool = True
                temp_paramvalue_mapping:dict = {}
                temp_domain_paramvalue_seen:set = set()
                for i in range(len(task_paramvalue)):
                    onetoone_preserved:bool = check_one_to_one(temp_paramvalue_mapping, temp_domain_paramvalue_seen,
                        task_paramvalue[i], domain_paramvalue[i])
                    if not onetoone_preserved: break
                    temp_paramvalue_mapping[task_paramvalue[i]] = domain_paramvalue[i]
                    temp_domain_paramvalue_seen.add(domain_paramvalue[i])
                # if one to one is found, then record the mapping
                if onetoone_preserved:
                    best_matched_domain_paramvalues = domain_paramvalue
                    break
            # not a single suitable match found
            if not best_matched_domain_paramvalues:
                substituted_task_paramvalues = [-1 for _ in range(len(task_paramvalue))]
                for i in range(len(task_paramvalue)):
                    if task_paramvalue[i] in task_to_domain_parammapping:
                        substituted_task_paramvalues[i] = task_to_domain_parammapping[task_paramvalue[i]][1]
                    else:
                        if domain_paramkey[i] in domain_paramkey_inds:
                            substituted_task_paramvalues[i] = domain_paramkey_inds[domain_paramkey[i]] + 1
                            domain_paramkey_inds[domain_paramkey[i]] += 1
                        else:
                            substituted_task_paramvalues[i] = 0
                            domain_paramkey_inds[domain_paramkey[i]] = 0
                substituted_task_paramvalues = tuple(substituted_task_paramvalues)
                set_domain_paramvalue.add(substituted_task_paramvalues) # still need to substitute
                best_matched_domain_paramvalues = construct_domainparamvalue(domain_paramkey, substituted_task_paramvalues)
        # we update the mappings
        for i in range(len(best_matched_domain_paramvalues)):
            if task_paramvalue[i] in task_to_domain_parammapping: continue
            task_to_domain_parammapping[task_paramvalue[i]] = best_matched_domain_paramvalues[i]
            domain_paramvalues_seen.add(task_to_domain_parammapping[task_paramvalue[i]])
            paramkey, paramvalue = task_to_domain_parammapping[task_paramvalue[i]]
            domain_paramkey_inds[paramkey] = paramvalue
        return task_to_domain_parammapping, domain_paramvalues_seen, domain_paramkey_inds, set_domain_paramvalue
    def combine_paramvalues_task_to_domain(
        task_to_domain_parammapping:dict,
        domain_paramvalues_seen:set,
        domain_paramkey_inds:dict,
        domain_function_params:dict[tuple,set],
        task_function_params:dict[tuple,set|list]
    ):
        """
        Combines the task mapping into the current domain mapping.
        domain_function_params records the parameter keys and their value counters.
        """
        for paramkey in task_function_params:
            domain_function_paramvalues = domain_function_params[paramkey]
            task_function_paramvalues = task_function_params[paramkey]
            # add the rest
            for paramvalue in task_function_paramvalues:
                task_to_domain_parammapping, domain_paramvalues_seen, domain_paramkey_inds, domain_function_paramvalues =\
                    add_singleparamvalues_task_to_domain(task_to_domain_parammapping, domain_paramvalues_seen, domain_paramkey_inds,
                        paramkey, domain_function_paramvalues, paramvalue)
        return task_to_domain_parammapping, domain_paramvalues_seen, domain_paramkey_inds, domain_function_params
    # map the seen functions and relative parameters
    for func_name in task_func_calls:
        # action not seen in domain yet, skipping for now
        if func_name not in domain_func_calls: continue
        # action seen, adding new parameter keys
        for paramkeys in task_func_calls[func_name]:
            if paramkeys in domain_func_calls[func_name]: continue
            domain_func_calls[func_name][paramkeys] = set() # TODO []
        # adding the task to domain mappings, if any are found
        task_to_domain_parammapping, domain_paramvalues_seen, domain_paramkey_inds, domain_func_calls[func_name] = combine_paramvalues_task_to_domain(
            task_to_domain_parammapping, domain_paramvalues_seen, domain_paramkey_inds, domain_func_calls[func_name], task_func_calls[func_name])
    # adding the rest with respect to previous mappings, skipping seen mappings
    for func_name in task_func_calls:
        if func_name in domain_func_calls: continue
        domain_func_calls[func_name] = {paramkeys: set() for paramkeys in task_func_calls[func_name]}
        task_to_domain_parammapping, domain_paramvalues_seen, domain_paramkey_inds, domain_func_calls[func_name] = combine_paramvalues_task_to_domain(
            task_to_domain_parammapping, domain_paramvalues_seen, domain_paramkey_inds, domain_func_calls[func_name], task_func_calls[func_name])
    # returning only the mapping, should be one to one: f(x)=y, f^{-1}(y)=x, both f and f^{-1} should be functions
    return task_to_domain_parammapping, domain_func_calls

def convert_process_graphs_to_nxdigraphs(list_task_graph:list[ProGraph])->tuple[list[DiGraph], dict]:
    """
    Converts a list of ProGraphs into networkx DiGraph objects.
    Cognizant of function (node) and parameter mapping.
    """
    def normalize_connections(conns:list)->list[tuple[int, int]]:
        """Accept either adjacency sets/lists or explicit edge tuples."""
        if not conns:
            return []
        first_conn = conns[0]
        if isinstance(first_conn, tuple):
            return conns
        normalized_conns = []
        for ind_from, node_conns in enumerate(conns):
            for ind_to in node_conns:
                normalized_conns.append((ind_from, ind_to))
        return normalized_conns
    # pre-processing the process graphs, mainly for unique parameters
    domain_func_calls = {}
    list_parammapping_task_to_domain = []
    for task_graph in list_task_graph:
        task_nodes = task_graph.nodes
        task_func_calls = parse_process_graph_nodes_into_funccallsparams(task_nodes)
        task_func_calls = sort_paramvalues_by_occurance(task_func_calls)
        parammapping_task_to_domain, domain_func_calls = combine_funccallsparams_task_into_domain(domain_func_calls, task_func_calls)
        if len(parammapping_task_to_domain) != len(set(parammapping_task_to_domain.values())):
            raise Exception("parameter mapping in custom_evaluation is not one to one")
        list_parammapping_task_to_domain.append(parammapping_task_to_domain)
    # process each ProGraph to be a networkx graph with as similar as possible nodes
    dict_node_ids = {}
    node_id = 0
    for action in domain_func_calls:
        for paramkeys in domain_func_calls[action]:
            if not paramkeys:
                dict_node_ids[(action, (), ())] = node_id
                node_id += 1
                break
            for paramvalues in domain_func_calls[action][paramkeys]:
                dict_node_ids[(action, paramkeys, paramvalues)] = node_id
                node_id += 1
    list_task_graph_edges:list[list[tuple]] = []
    for i in range(len(list_task_graph)):
        task_graph = list_task_graph[i]
        task_nodes, task_conns = task_graph.nodes, task_graph.conns
        parammapping_tasktodomain = list_parammapping_task_to_domain[i]
        temp_nodes = []
        andcounter, orcounter = 0, 0
        for temp_node in task_nodes:
            if isinstance(temp_node, str):
                temp_nodes.append(temp_node + str(andcounter if temp_node == "and" else orcounter))
                if temp_node == "and": andcounter += 1
                else: orcounter += 1
            else:
                sorted_pairs = sorted(temp_node[1].items())
                func_params = tuple(k for k, _ in sorted_pairs)
                func_param_values = tuple(parammapping_tasktodomain[v][1] for _, v in sorted_pairs)
                temp_nodes.append(dict_node_ids[(temp_node[0], func_params, func_param_values)])
        temp_conns = [
            (temp_nodes[conn[0]], temp_nodes[conn[1]])
            for conn in normalize_connections(task_conns)
        ]
        list_task_graph_edges.append(temp_conns)
    # turn into networkx DiGraphs
    list_task_nxdigraph = [nx.DiGraph(incoming_graph_data=task_graph_edges) for task_graph_edges in list_task_graph_edges]
    return list_task_nxdigraph, dict_node_ids

def graph_distance_statistics(
    list_task_digraph:list[DiGraph],
    dict_node_ids:dict[tuple,int],
    max_workers:int | None=None
)->dict:
    """
    Calculates the graph distance statistics
    Args:
        list_task_digraph (list):   a list of network DiGraph graphs
        dict_node_ids (dict):       a mapping of the function call nodes to their identification numbers
        max_workers (int):          maximum number of workers at once
    Returns:
        dict: A dictionary of the graph distance statistics.
    """
    # start calculating the distances and collecting the statistics
    unique_graphs = find_unique_graphs_parallel(list_task_digraph)
    pairs_to_analyze = list(itertools.combinations(range(len(unique_graphs)), 2))
    global distance_functions
    distance_calculations: dict[str, list[int | float | bool]] = {key: calculate_pairwise_distances_parallel(unique_graphs, pairs_to_analyze, max_workers, key)
        for key in distance_functions}
    # gather statistics of these graphs
    node_counts: list[int | float | bool] = [task_digraph.number_of_nodes() for task_digraph in list_task_digraph]
    edge_counts: list[int | float | bool] = [task_digraph.number_of_edges() for task_digraph in list_task_digraph]
    densities: list[int | float | bool] = [nx.density(task_digraph) for task_digraph in list_task_digraph]
    all_actions = set(func_name for func_name, _, _ in dict_node_ids)
    # calculate the statistics
    attr_names_to_data: dict[str, list[int | float | bool]] = {
        "density": densities,
        "node_count": node_counts,
        "edge_count": edge_counts
    }
    attr_names_to_data.update(distance_calculations)
    graph_distance_statistics: dict[str, int|float] = {
        'num_graphs': len(list_task_digraph),
        'unique_actions': len(all_actions),             # identified by function names only
        'unique_function_calls': len(dict_node_ids),    # identified by (function name, parameter keys, parameter values)
        'unique_graphs': len(unique_graphs),
        'pairs_analyzed': len(pairs_to_analyze),
    }
    for attr_name in attr_names_to_data:
        graph_distance_statistics.update(simple_statistics(attr_names_to_data[attr_name], attr_name))
    for stat_name in graph_distance_statistics: graph_distance_statistics[stat_name] = float(graph_distance_statistics[stat_name])
    return graph_distance_statistics

def domain_deppro_grapheditdistance(domain_tasks:dict[str,list[dict]], max_workers:int | None=None, tqdm_print:bool=False)->dict:
    """
    custom evaluations on the tasks of each domain, no simulation data is used
    Args:
        domain_tasks (dict):    Tasks from the domain, organized in this hierarchy: domain -> action -> list of task info (dep and pro)
        max_workers (int):      Number of maximum workers, up to 8.
    Returns:
        dict: A dictionary of the custom evaluations. This includes the graph edit distance.
    Raises:
        Exception: resulting parameter mapping is not one to one.
    """
    set_tqdm_print(tqdm_print)
    if max_workers is None: max_workers = min(multiprocessing.cpu_count(), 8)
    list_task_info = [copy.deepcopy(task_info) for target_action in domain_tasks for task_info in domain_tasks[target_action]]
    # loading the process graphs
    list_task_graph = [task["process"] for task in list_task_info]
    list_task_dep = [process_tree_to_process_graph(task["dependency"], task["process"].nodes[0]) for task in list_task_info]
    for task_dep in list_task_dep:
        for i in range(len(task_dep.nodes)):
            task_dep_node = task_dep.nodes[i]
            if isinstance(task_dep_node, str): continue
            task_dep.nodes[i] = (task_dep_node[0], {} if not task_dep_node[1] else task_dep_node[1])
    # calculating the graph edit statistics, note that converting the dependency into a graph may cause misinterpretted statistics
    graph_sets_to_evaluate = {"process_statistics": list_task_graph, "dependency_statistics": list_task_dep}
    custom_evaluation = {}
    for attr_statistics_key in graph_sets_to_evaluate:
        # convert into networkx DiGraphs
        list_task_digraph, dict_node_ids = convert_process_graphs_to_nxdigraphs(graph_sets_to_evaluate[attr_statistics_key])
        # calculate the graph statistics
        custom_evaluation[attr_statistics_key] = graph_distance_statistics(list_task_digraph, dict_node_ids, max_workers)
    return custom_evaluation
