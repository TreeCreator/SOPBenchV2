"""
Displaying information
"""

from env.helpers.types import is_emptyconstr, HConstr, Dep, ProGraph

import re
import json
import math
import pprint
from collections import deque
from colorama import Fore, Style
from functools import wraps
from typing import overload, Any, Iterable, Mapping, Sequence, TypeAlias, TypeGuard


"""printing helpers"""

# usage: print(RED + "Red text" + RESET)
RESET   = "\033[0m"
BLACK   = "\033[30m"
RED     = "\033[31m"
GREEN   = "\033[32m"
YELLOW  = "\033[33m"
BLUE    = "\033[34m"
MAGENTA = "\033[35m"
CYAN    = "\033[36m"
WHITE   = "\033[37m"

RESET   = Style.RESET_ALL
BLACK   = Fore.BLACK
RED     = Fore.RED
GREEN   = Fore.GREEN
YELLOW  = Fore.YELLOW
BLUE    = Fore.BLUE
MAGENTA = Fore.MAGENTA
CYAN    = Fore.CYAN
WHITE   = Fore.WHITE
all_ansi_escape_codes = {RESET, BLACK, RED, GREEN, YELLOW, BLUE, MAGENTA, CYAN, WHITE}


"""basic output string formatting"""

# strips the string text of the ansi escape codes
ANSI_ESCAPE = re.compile(r'\x1B\[[0-?]*[ -/]*[@-~]')
def strip_ansi(text: str)->str: return ANSI_ESCAPE.sub('', text)

def pad_key(key: str | None, max_key_len: int = 0, align: str = '<') -> str:
    if key is None: key = ""
    raw_key = strip_ansi(key)
    padding = max_key_len - len(raw_key) if max_key_len >= len(raw_key) else 0
    if align == '<': return f"{key}{' ' * padding}" # left align
    elif align == '>': return f"{' ' * padding}{key}" # right align
    raise ValueError("align must be '<' or '>'")

# formats the string to align the key, ignoring ansi escape codes
def ansi_format(key: str | None, value_str: str, max_key_len: int = 0, align: str = '<') -> str:
    return f"{pad_key(key, max_key_len, align)} {value_str}"

# formats the title to have a constant length
def get_title_str(title: str | None, title_length: int = 64) -> str:
    if title is None: title = ""
    len_title = len(strip_ansi(title))
    if len_title > title_length-2-2: return f"- {title} -"
    side_length = (title_length - len_title - 2) // 2
    return ('-' * side_length) + f" {title} " + ('-' * (title_length - (len_title+2) - side_length))

def pad_number(n: int, max_value: int) -> str: return f"{n:0{len(str(max_value))}d}"

def get_data_str_recur(d: Any) -> list[str]:
    # base case
    if d is None: return []
    # find the keys
    if isinstance(d, dict):
        if not d: return []
        keys = sorted(d, key=lambda key: str(key))
        max_key_len = max([len(strip_ansi(str(key))) for key in d])
    elif isinstance(d, Sequence) and not isinstance(d, (str, bytes, bytearray)):
        d = list(d)
        keys = list(range(len(d)))
        max_i = len(d) - 1
        max_key_len = 1 if max_i < 0 else math.floor(math.log10(max(1, max_i))) + 1
    else:
        keys = None
        max_key_len = None
    if keys is None or max_key_len is None: return [str(d)]
    # find the string representation of each line
    lines = []
    for key in keys:
        key_str = pad_key(str(key), max_key_len, '<')
        sub_lines = get_data_str_recur(d[key])
        n_sub_lines = len(sub_lines)
        if n_sub_lines <= 1:
            line = key_str
            if n_sub_lines == 1: line += f" {sub_lines[0]}"
            lines.append(line)
        else:
            sub_lines[0] = f"{key_str} {sub_lines[0]}"
            for i in range(1, n_sub_lines):
                sub_lines[i] = f"{' ' * len(key_str)} {sub_lines[i]}"
            lines.extend(sub_lines)
    return lines
def get_data_str(d: Any) -> str: return '\n'.join(get_data_str_recur(d))

# prints the dictionary in a pretty format, excludes keys on the very top level
def get_dict_str(d: dict | None, separate_out_keys: Iterable[Any] | None = None) -> str:
    if d is None:
        return ""
    if separate_out_keys is None:
        return get_data_str(d)
    excluded_keys = set(separate_out_keys)
    return get_data_str({key: d[key] for key in d if key not in excluded_keys})

# prints the dictionary in a pretty json format, excludes keys on the very top level
def get_dict_json_str(d: dict | None, *, indent_amount: int = 2) -> str:
    if not d: return ""
    keys = sorted([(key, str(key)) for key in d], key=lambda x: x[1])
    max_key_len = max([len(strip_ansi(str(key))) for key in d])
    indent_str = '\n' + ' ' * (max_key_len+1)
    dict_str = ""
    for key, _ in keys:
        value_str = json.dumps(d[key], indent=indent_amount)
        value_str = re.sub('\n', indent_str, value_str)
        dict_str += f"{ansi_format(str(key), value_str, max_key_len, '<')}\n"
    return dict_str[:-1]

# returns the iterable object as a list of elements separated by new lines
def get_iterable_str(l: Iterable) -> str: return '\n'.join(l)

# returns the json string
def get_json_str(d: Any, indent_amount: int = 2) -> str: return json.dumps(d, indent=indent_amount)

def get_equal_length_strs(l: list[str]) -> list[str]:
    """takes in a list of strings, and appends white spaces until they are all the same length"""
    if not l: return l
    max_str_len = max([len(strip_ansi(ele)) for ele in l])
    return [ele + (max_str_len-len(strip_ansi(ele))) * ' ' for ele in l]

def get_table_from_columns_str(columns: Sequence[Sequence], headers: Sequence[str] | None = None) -> str:
    """
    Format a table where data is stored column-wise (each sublist is a column)
    and return it as a string.

    Args:
        columns: A sequence of columns (each a list of values of equal length).
        headers: Optional list of strings for column headers.
                 If None, defaults to Col0, Col1, ...

    Returns:
        A string containing a formatted table.
    """
    if not columns: return "(empty table)"
    num_rows = len(columns[0])
    num_cols = len(columns)
    # Validate column lengths
    for col in columns:
        if len(col) != num_rows: raise ValueError("All columns must have the same number of rows.")
    # Default headers if none given
    if headers is None: headers = [f"Col{i}" for i in range(num_cols)]
    # Compute column widths
    col_widths = [
        max(len(str(headers[i])), max(len(str(val)) for val in columns[i]))
        for i in range(num_cols)
    ]
    index_width = max(len(str(num_rows - 1)), len('Idx'))
    # Header line
    lines = []
    header_line = f"{'Idx':>{index_width}}  " + "  ".join(f"{headers[i]:<{col_widths[i]}}" for i in range(num_cols))
    lines.append(header_line)
    # Separator line
    total_width = index_width + sum(col_widths) + 2 * num_cols
    lines.append("-" * total_width)
    # Data rows
    for row_idx in range(num_rows):
        row_line = f"{row_idx:>{index_width}}  "\
            + "  ".join(f"{str(columns[col_idx][row_idx]):<{col_widths[col_idx]}}" for col_idx in range(num_cols))
        lines.append(row_line)
    return "\n".join(lines)

def dict_diff(d1: Mapping[str, Any], d2: Mapping[str, Any]) -> dict[str, Any]:
    "Returns the diff between `d1` and `d2`."
    diff: dict[str, Any] = {}
    for key, new_val in d2.items(): # more efficient because no need for lookup d[k]
        if key not in d1:
            diff[key] = {"type": "new_key", "value": new_val}
            continue
        old_val = d1[key]
        if isinstance(old_val, Mapping) and isinstance(new_val, Mapping):
            nested = dict_diff(old_val, new_val)
            if nested:
                diff[key] = {"type": "nested", "value": nested}
        elif isinstance(old_val, set) and isinstance(new_val, set):
            added = new_val - old_val
            if added:
                diff[key] = {"type": "set_added", "value": added}
        elif isinstance(old_val, (list, tuple)) and isinstance(new_val, (list, tuple)):
            added = [x for x in new_val if x not in old_val]
            if added:
                diff[key] = {"type": "sequence_added", "value": added}
        elif old_val != new_val:
            diff[key] = {"type": "changed", "old": old_val, "new": new_val}
    # keys removed from d1
    for key, old_val in d1.items():
        if key not in d2:
            diff[key] = {"type": "removed_key", "value": old_val}
    return diff

def get_dict_diff_str_recur(diff: Mapping[str, Any], prefix: str = "") -> str:
    "Returns the string of the dictionary diff."
    dict_diff_ele_str: dict[str, str] = {}
    for key, change in diff.items():
        path = f"{prefix}.{key}" if prefix else key
        change_type = change["type"]
        if change_type == "new_key":
            dict_diff_ele_str[path] = f"NEW KEY -> {pprint.pformat(change['value'])}"
        elif change_type == "removed_key":
            dict_diff_ele_str[path] = f"REMOVED KEY -> {pprint.pformat(change['value'])}"
        elif change_type == "nested":
            dict_diff_ele_str[path] = get_dict_diff_str_recur(change["value"], path)
        elif change_type == "set_added":
            dict_diff_ele_str[path] = f"ADDED TO SET -> {pprint.pformat(change['value'])}"
        elif change_type == "sequence_added":
            dict_diff_ele_str[path] = f"ADDED TO SEQUENCE -> {pprint.pformat(change['value'])}"
        elif change_type == "changed":
            dict_diff_ele_str[path] = f"{pprint.pformat(change['old'])} -> {pprint.pformat(change['new'])}"
        else:
            dict_diff_ele_str[path] = f"UNKNOWN CHANGE -> {pprint.pformat(change)}"
    return get_dict_str(dict_diff_ele_str)
@wraps(get_dict_diff_str_recur)
def get_dict_diff_str(d1: Mapping[str, Any], d2: Mapping[str, Any], prefix: str = "") -> str:
    return get_dict_diff_str_recur(dict_diff(d1, d2), prefix)


"""gathers the string representations of the tree and graphs"""

# visualizes the dependency or process by dfs gathering  all needed action dependencies
def dfsgather_dep_tree_vis(
    dependency: Dep,
    user_goal: str = "",
    constr_links: dict[str, tuple[str, dict[str, str] | str]] = {},
    action_deps: dict[str, Dep] = {},
    constr_deps: dict[str, Dep] = {},
    indent_amount: int = 4
) -> str:
    indent_amount = max(indent_amount, 1)
    indent = ' ' * indent_amount
    direct_indent = '+' + '-' * (indent_amount-1)
    # none case
    if is_emptyconstr(dependency): return "None"
    # single and recursive case
    single_constraint = dependency[0] == "single"
    action_dep_tree = ""
    deps_to_loop = []
    if single_constraint:
        dependency_not = re.sub("not ", "", dependency[1])
        if dependency_not in constr_deps and constr_deps[dependency_not]: deps_to_loop.append((constr_deps[dependency_not], user_goal))
        if dependency_not in constr_links and constr_links[dependency_not]:
            cl_action = constr_links[dependency_not]
            user_goal_new = cl_action[0] if isinstance(cl_action, tuple) else cl_action
            # assumes only gathering required dependencies, should be action_dependencies during simulation time
            deps_to_loop.append((action_deps[user_goal_new], user_goal_new))
    else: deps_to_loop.extend((dep, user_goal) for dep in dependency[1])
    for i in range(len(deps_to_loop)-1,-1,-1):
        dep, ug = deps_to_loop[i]
        action_dep_tree_part = dfsgather_dep_tree_vis(dep, ug, constr_links, action_deps, constr_deps)
        # constructing the tree
        action_dep_tree_part = re.sub('\n', f"\n{indent}", action_dep_tree_part)\
            if i==len(deps_to_loop)-1 else re.sub('\n', f"\n|{indent[:-1]}", action_dep_tree_part)
        action_dep_tree = f"\n{direct_indent}" + action_dep_tree_part + action_dep_tree
    action_dep_tree_beg = dependency[0] if not single_constraint\
        else f"{dependency[1]} {dependency[2]}"\
            if not action_dep_tree else f"{dependency[1]} {dependency[2]} (prereq)"
    action_dep_tree = action_dep_tree_beg + action_dep_tree
    # returns dependency tree string
    return action_dep_tree

# gets the string of a dependency and its tasks, a structure during generation
DepSubTask: TypeAlias = dict[HConstr, list[int]]
DepTask: TypeAlias = dict[bool, DepSubTask]
def is_depsubtask(dep_task: DepTask | DepSubTask) -> TypeGuard[DepSubTask]:
    return not is_deptask(dep_task)
def is_deptask(dep_task: DepTask | DepSubTask) -> TypeGuard[DepTask]:
    return True in dep_task and False in dep_task
def get_dep_task_str(dep_task: DepTask | DepSubTask) -> str:
    keys = None
    if is_deptask(dep_task): keys = sorted(list(dep_task[True].keys()))
    elif is_depsubtask(dep_task): keys = sorted(list(dep_task.keys()))
    else: return ""
    dep_task_str = "keys"
    for key in keys: dep_task_str += f"\n{key}"
    if is_deptask(dep_task):
        dep_task_str += f"\nsuccesses"
        for key in keys: dep_task_str += f"\n{dep_task[True][key]}"
        dep_task_str += f"\nfailures"
        for key in keys: dep_task_str += f"\n{dep_task[False][key]}"
    elif is_depsubtask(dep_task):
        dep_task_str += f"\nvalues"
        for key in keys: dep_task_str += f"\n{dep_task[key]}"
    return dep_task_str

# string representation of the process graph
def get_process_graph_str(process_graph: ProGraph)->str:
    if not process_graph: return ""
    process_graph_nodes_str = '\n'.join([f"{i} {process_graph.nodes[i]}" for i in range(len(process_graph.nodes))])
    process_graph_connections_str = '\n'.join([str(conn) for conn in process_graph.conns])
    process_graph_str = f"nodes\n{process_graph_nodes_str}\nconnections\n{process_graph_connections_str}"
    return process_graph_str

"""
Visualization Toolset:
Horizontal Line         ─   \u2500
Vertical Line           │   \u2502
Right Branching         ├   \u251C
Left Branching          ┤   \u2524
Down Branching          ┬   \u252C
Up Branching            ┴   \u2534
Top-Left Corner         ┌   \u250C
Top-Right Corner        ┐   \u2510
Bottom-Left Corner      └   \u2514
Bottom-Right Corner     ┘   \u2518
All Branching           ┼   \u253C
"""
def gather_process_graph_vis(process_graph: ProGraph, transpose_bool:bool=False)->str:
    """
    Visualizes the inputted process graph.
    """
    if not process_graph: return ""
    nodes = process_graph.nodes # index to node
    conns = [set(conn) for conn in process_graph.conns] # node from to node to
    for _ in range(len(nodes)-len(conns)): conns.append(set())
    # Section: bfs calculate the levels of the graph, with the base level at the leaves
    # each level determined by distance to root or leaves, whichever is closer
    inv_conns = [set() for _ in range(len(conns))]
    for node_ind_from in range(len(conns)):
        node_conns = conns[node_ind_from]
        for node_ind_to in node_conns: inv_conns[node_ind_to].add(node_ind_from)
    node_to_level = [-1 for _ in nodes] # denotes the level that each node is on, with 0 at the leaves
    leaf_inds = [node_ind for node_ind in range(len(conns)) if not conns[node_ind]]
    for leaf_ind in leaf_inds: node_to_level[leaf_ind] = 0
    queue_ind = deque(leaf_inds) # adding the leaves
    while queue_ind:
        node_ind = queue_ind.popleft()
        for node_ind_from in inv_conns[node_ind]:
            node_to_level[node_ind_from] = node_to_level[node_ind]+1 if node_to_level[node_ind] >= 0 else 0
        queue_ind.extend(inv_conns[node_ind])
    queue_ind = deque([0]) # adding the root
    node_to_level[0] = -1
    pref_leaves = 3 # bigger the value, the "midpoint" will be closer to the leaves, preferring leaves
    while queue_ind:
        node_ind = queue_ind.popleft()
        for node_ind_from in conns[node_ind]:
            if -(node_to_level[node_ind]-1) < node_to_level[node_ind_from]+pref_leaves: node_to_level[node_ind_from] = node_to_level[node_ind]-1
        queue_ind.extend(conns[node_ind])
    max_level = max(0, *node_to_level) # longest distance from the leaves
    min_level = min(node_to_level) # longest distance from the root
    node_to_level = [level if level >= 0 else (level - min_level + max_level + 1) for level in node_to_level]
    max_level = max(node_to_level) # longest distance from the leaves
    # Section: lightly sorting the nodes of the same level, putting the boolean relations ahead of the actions
    level_to_order_to_node = [[] for _ in range(max_level+1)]
    for node_ind in range(len(node_to_level)): level_to_order_to_node[node_to_level[node_ind]].append(node_ind)
    def sort_tuples(tuple_list, index=0, reverse=False):
        if not tuple_list: return tuple_list
        return sorted(tuple_list, key=lambda x: x[index], reverse=reverse)
    def sort_nodes_rel_first(nodes:list, node_inds:list[int])->list[int]:
        # put the relations ahead
        pos_first_non_rel = -1
        i = 0
        while i < len(node_inds):
            if isinstance(nodes[node_inds[i]], str):
                if pos_first_non_rel >= 0:
                    ele = node_inds.pop(i)
                    node_inds.insert(pos_first_non_rel, ele)
                    pos_first_non_rel += 1
            else:
                if pos_first_non_rel < 0: pos_first_non_rel = i
            i += 1
        # sorted the relations based on alphabetical order
        if pos_first_non_rel < 0: pos_first_non_rel = len(node_inds)
        tuple_list = [(node_ind, nodes[node_ind]) for node_ind in node_inds[:pos_first_non_rel]]
        node_inds[:pos_first_non_rel] = [a for a, _ in sort_tuples(tuple_list, 1)]
        # sorting the other nodes based on alphabetical action name
        tuple_list = [(node_ind, nodes[node_ind][0]) for node_ind in node_inds[pos_first_non_rel:]]
        node_inds[pos_first_non_rel:] = [a for a, _ in sort_tuples(tuple_list, 1)]
        return node_inds 
    for i in range(len(level_to_order_to_node)): level_to_order_to_node[i] = sort_nodes_rel_first(nodes, level_to_order_to_node[i])
    node_to_y = [-1 for _ in nodes]
    for order_to_node in level_to_order_to_node:
        for order in range(len(order_to_node)): node_to_y[order_to_node[order]] = order
    # Section: calculating at which y (position top to bottom) should each node connection reside
    # nodes at each level are shifted to the top, connections do not cross nodes nor other connections
    # the offeset progenitor characters (point in the graph where each node receives and outputs all connections) are already considered
    connsorig_to_y = {
        (node_from, node_to): -1
        for node_from, node_conns in enumerate(conns)
        for node_to in node_conns
    }
    levelnc_to_setyblocked = [] # level_to_y_to_nc: level 0 is root, maps the level to y to node/connection
    for i in range(max_level*2+1):
        level_appended = set(list(range(len(level_to_order_to_node[len(level_to_order_to_node)-1-i//2])))) if i % 2 == 0 else set()
        levelnc_to_setyblocked.append(level_appended)
    levelnc_to_nextavaispot = [len(ele) for ele in levelnc_to_setyblocked]
    # finds a suitable y for this connection to reside across these levels given these nodes and connections at various values of y
    def find_levelnc_ideal(levelnc_to_setyblocked:list, levelnc_fromto:tuple, levelnc_to_nextavaispot:list, levelncfrom_tempblocked:set, y_to:int)->int:
        set_y_blocked = set.union(levelncfrom_tempblocked, *levelnc_to_setyblocked[levelnc_fromto[0]:levelnc_fromto[1]+1])
        y_ideal = max(y_to, *levelnc_to_nextavaispot[levelnc_fromto[0]:levelnc_fromto[1]+1]) if levelnc_fromto[1]-levelnc_fromto[0] > 0 else y_to
        while y_ideal in set_y_blocked: y_ideal += 1 # guaranteed to stop
        return y_ideal
    # returns the filled levels with the new connection y
    def fill_with_connection(levelnc_to_setyblocked:list, levelnc_fromto:tuple, levelnc_to_nextavaispot:list, y_ideal:int)->tuple[list,list]:
        for levelnc in range(levelnc_fromto[0], levelnc_fromto[1]+1):
            levelnc_to_setyblocked[levelnc].add(y_ideal)
            while levelnc_to_nextavaispot[levelnc] in levelnc_to_setyblocked[levelnc]: levelnc_to_nextavaispot[levelnc] += 1
        return levelnc_to_setyblocked, levelnc_to_nextavaispot
    # each level with nodes and connections
    for level in range(len(level_to_order_to_node)-1, 0, -1):
        levelnc = (max_level - level) * 2 # levelnc of node_from
        levelncfrom_tempblocked = set([order for order in range(len(level_to_order_to_node[level])) if conns[level_to_order_to_node[level][order]]])
        # each node of the level
        for order in range(len(level_to_order_to_node[level])):
            node_from = level_to_order_to_node[level][order]
            levelncfrom_tempblocked.discard(order)
            # each connection of the node
            for node_to in conns[node_from]:
                levelnc_nt = (max_level - node_to_level[node_to]) * 2 # levelnc of node_to
                y_ideal = find_levelnc_ideal(levelnc_to_setyblocked, (levelnc+1, levelnc_nt-1), levelnc_to_nextavaispot, set(levelncfrom_tempblocked), node_to_y[node_to])
                levelnc_to_setyblocked, levelnc_to_nextavaispot = fill_with_connection(levelnc_to_setyblocked, (levelnc+1, levelnc_nt-1), levelnc_to_nextavaispot, y_ideal)
                connsorig_to_y[(node_from, node_to)] = y_ideal
    max_y = max(list(connsorig_to_y.values()), default=0)
    # Section: calculating the x +/- offset relative to the node layer of each progenitor node based on if it needs connections below its y position
    # checks if the progenitor node has a connection down, returns True if true
    def check_proge_connoverlap(connsorig_to_y:dict, prev_node:int, prev_node_conns:set|list, prev_y:int, curr_node:int, curr_node_conns:set|list, curr_y:int, from_to_bool:bool)->bool:
        prev_node_conn_tuple = [(prev_node, node_to) if from_to_bool else (node_to, prev_node) for node_to in prev_node_conns]
        curr_node_conn_tuple = [(curr_node, node_to) if from_to_bool else (node_to, curr_node) for node_to in curr_node_conns]
        prev_node_conn_range = [prev_y, *[connsorig_to_y[conn] for conn in prev_node_conn_tuple]]
        curr_node_conn_range = [curr_y, *[connsorig_to_y[conn] for conn in curr_node_conn_tuple]]
        prev_min_y, prev_max_y = min(prev_node_conn_range), max(prev_node_conn_range)
        curr_min_y, curr_max_y = min(curr_node_conn_range), max(curr_node_conn_range)
        return not (prev_max_y < curr_min_y or curr_max_y < prev_min_y) # second condition should be theoretically impossible
    levelp_to_proge_to_offset = [[] for _ in range(len(levelnc_to_setyblocked)-1)] # levelnc % 2 == 0 True (from progenitor) False (to progenitor), -1 means no proge node
    for levelnc in range(len(levelp_to_proge_to_offset)):
        from_to_bool:bool = levelnc % 2 == 0 # True for from, False for to
        levelp = max_level-(levelnc+1)//2
        for proge in range(0, len(level_to_order_to_node[levelp])):
            curr_node = level_to_order_to_node[levelp][proge]
            curr_node_conns = conns[curr_node] if from_to_bool else inv_conns[curr_node]
            if not curr_node_conns:
                levelp_to_proge_to_offset[levelnc].append(-1)
                continue
            elif proge == 0:
                levelp_to_proge_to_offset[levelnc].append(0)
                continue
            prev_node = level_to_order_to_node[levelp][proge-1]
            prev_node_conns = conns[prev_node] if from_to_bool else inv_conns[prev_node]
            proge_offset = 0
            if check_proge_connoverlap(connsorig_to_y, prev_node, prev_node_conns, proge-1, curr_node, curr_node_conns, proge, from_to_bool): proge_offset = 1
            levelp_to_proge_to_offset[levelnc].append(max(levelp_to_proge_to_offset[levelnc][:proge]) + proge_offset)
    # Section: calculate the max width and height of each string block
    # calculating the max width and height for each column and row of nodes, each node block will have the action followed by a list of the parameter mapping
    space = ' '
    levelr_to_order_to_node = list(reversed(level_to_order_to_node)) # reversed for convenience
    @overload
    def transpose_blockstr(blockstr:str)->str: ...
    @overload
    def transpose_blockstr(blockstr:list)->list: ...
    def transpose_blockstr(blockstr:str|list)->str|list:
        list_line = blockstr.split('\n') if isinstance(blockstr, str) else blockstr
        list_line_transposed = []
        for x in range(len(list_line[0])):
            line_transposed = ""
            for y in range(len(list_line)): line_transposed += list_line[y][x]
            list_line_transposed.append(line_transposed)
        return '\n'.join(list_line_transposed) if isinstance(blockstr, str) else list_line_transposed
    def get_block_str(action:tuple|str)->str:
        if isinstance(action, str): return f"{action}\n{space * len(action)}" if not transpose_bool else f"{transpose_blockstr(action)}\n{space}"
        if not action[1]: return f"{action[0]}\n{space * len(action[0])}" if not transpose_bool else f"{transpose_blockstr(action[0])}\n{space}"
        list_line = [action[0], *(str(action[1])[1:-1].split(", "))]
        max_line_len = max([len(line) for line in list_line])
        list_line = [line + space * (max_line_len-len(line)) for line in list_line]
        if transpose_bool:
            list_line = transpose_blockstr(list_line)
            max_line_len = len(list_line[0])
        list_line.append(space * max_line_len) # a line of space for readability
        return '\n'.join(list_line)
    node_to_blockstr = [get_block_str(node) for node in nodes]
    levelr_to_maxwidth = [1 for _ in levelr_to_order_to_node]
    y_to_maxheight = [1 for _ in range(max_y+1)]
    def calc_block_size(blockstr:str)->tuple:
        list_line = blockstr.split('\n')
        return len(list_line[0]), len(list_line)
    for levelr in range(len(levelr_to_order_to_node)):
        for order in range(len(levelr_to_order_to_node[levelr])):
            width, height = calc_block_size(node_to_blockstr[levelr_to_order_to_node[levelr][order]])
            if width > levelr_to_maxwidth[levelr]: levelr_to_maxwidth[levelr] = width
            if height > y_to_maxheight[order]: y_to_maxheight[order] = height
    # calculating the max widths of each progenitor block
    levelp_to_maxwidth = [(max([offset for offset in proge_to_offset])+1) if proge_to_offset else 0 for proge_to_offset in levelp_to_proge_to_offset]
    # Section: prettily display the graph using the previously calculated information: level_to_order_to_node, connsorig_to_y, levelp_to_proge_to_offset
    # fill with nodes, progenitor nodes, and blank blocks (everything but connections)
    graph_grid = [["" for _ in range((len(levelr_to_order_to_node) - 1) * 4 + 1)] for _ in range(max_y+1)]
    def get_blank_blockstr(dim:tuple)->str: return '\n'.join([space * dim[0] for _ in range(dim[1])])
    def pad_with_spaces(blockstr:str, dim:tuple)->str:
        list_line = blockstr.split('\n')
        for y in range(len(list_line)): list_line[y] = list_line[y] + (space * (dim[0]-len(list_line[y])))
        for _ in range(dim[1] - len(list_line)): list_line.append(space * dim[0])
        return '\n'.join(list_line)
    for levelr in range(len(levelr_to_order_to_node)): # adding nodes
        for order in range(len(levelr_to_order_to_node[levelr])):
            graph_grid[order][4*levelr] = pad_with_spaces(node_to_blockstr[levelr_to_order_to_node[levelr][order]], (levelr_to_maxwidth[levelr], y_to_maxheight[order]))
    for levelp in range(len(levelp_to_proge_to_offset)): # adding progenitor nodes
        for proge in range(len(levelp_to_proge_to_offset[levelp])):
            blockstr = get_blank_blockstr((levelp_to_maxwidth[levelp], y_to_maxheight[proge]))
            graph_grid[proge][2*levelp + 1] = blockstr
    for y in range(len(graph_grid)): # adding blank spaces in between
        for x in range(len(graph_grid[y])):
            if graph_grid[y][x]: continue
            height = y_to_maxheight[y]
            width = 0
            if x % 4 == 0: width = levelr_to_maxwidth[x//4]
            elif x % 2 == 1: width = levelp_to_maxwidth[(x-1)//2]
            else: width = 1 # one space between progenitor blocks
            graph_grid[y][x] = get_blank_blockstr((width, height))
    # adding the connections, finding the connections of each progenitor
    levelp_to_pind_to_cind_to_y = [] # pind is progenitor index, cind is connection index
    for levelp in range(len(levelp_to_proge_to_offset)):
        pind_to_cind_to_y = []
        for proge in range(len(levelp_to_proge_to_offset[levelp])):
            node = levelr_to_order_to_node[(levelp+1)//2][proge]
            from_to_bool:bool = levelp % 2 == 0
            node_conns = conns[node] if from_to_bool else inv_conns[node]
            cind_to_y = sorted([connsorig_to_y[(node, node_to) if from_to_bool else (node_to, node)] for node_to in node_conns])
            pind_to_cind_to_y.append(cind_to_y)
        levelp_to_pind_to_cind_to_y.append(pind_to_cind_to_y)
    # inserts the vertical (branching) connector
    def insert_vertb_into_blockstr(blockstr:str,
        offset:int, proge_top_mid_bot_not:int, from_to_bool:bool, first_line_addconn:bool=False)->str:
        list_lines = blockstr.split('\n')
        connecting_char = None
        match proge_top_mid_bot_not:
            case 0: connecting_char = '+' if from_to_bool else '-'  # progenitor
            case 1: connecting_char = '┌' if from_to_bool else '┐'  # top
            case 2: connecting_char = '├' if from_to_bool else '┤'  # middle
            case 3: connecting_char = '└' if from_to_bool else '┘'  # bottom
            case 4: connecting_char = '│'                           # not a branching connector
        list_lines[0] = f"{list_lines[0][:offset]}{connecting_char}{list_lines[0][offset+1:]}"
        if proge_top_mid_bot_not == 0 and not first_line_addconn or proge_top_mid_bot_not == 3: return '\n'.join(list_lines)
        for line_ind in range(1, len(list_lines)):
            list_lines[line_ind] = f"{list_lines[line_ind][:offset]}│{list_lines[line_ind][offset+1:]}"
        return '\n'.join(list_lines)
    # loop through every connection of every progenitor node to insert vertical connectors
    for levelp in range(len(levelp_to_pind_to_cind_to_y)):
        pind_to_cind_to_y = levelp_to_pind_to_cind_to_y[levelp]
        from_to_bool:bool = levelp % 2 == 0
        for pind in range(len(pind_to_cind_to_y)):
            cind_to_y = pind_to_cind_to_y[pind]
            offset = levelp_to_proge_to_offset[levelp][pind]
            if not cind_to_y: continue # no connections at this progenitor node
            # adding the vertical connections
            cind = 0
            beg_y = min(pind, cind_to_y[0])
            end_y = max(pind, cind_to_y[-1])
            for y in range(beg_y, end_y+1):
                top_mid_bot_not = 4
                if cind < len(cind_to_y) and y == cind_to_y[cind]:
                    if y == pind: top_mid_bot_not = 0
                    elif y == beg_y: top_mid_bot_not = 1
                    elif cind == len(cind_to_y)-1: top_mid_bot_not = 3
                    else: top_mid_bot_not = 2
                    cind += 1
                elif y == pind: top_mid_bot_not = 0
                first_line_addconn:bool = (top_mid_bot_not == 0)\
                    and (cind < len(cind_to_y) and y <= cind_to_y[cind])\
                    and not (cind == len(cind_to_y)-1 and y == cind_to_y[cind])
                graph_grid[y][2*levelp+1] = insert_vertb_into_blockstr(graph_grid[y][2*levelp+1],
                    offset, top_mid_bot_not, from_to_bool, first_line_addconn)
    # inserts the horizonatal connector
    def insert_hori_into_blockstr(blockstr:str, offset:int=-1, start_end:bool=False)->str:
        list_lines = blockstr.split('\n')
        block_width = len(list_lines[0])
        start_line = list_lines[0]
        if offset > -1:
            if start_end: start_line = start_line[:offset+1] + ('─' * (block_width - offset - 1))
            else: start_line = ('─' * offset) + start_line[offset:]
        else: start_line = '─' * block_width
        list_lines[0] = start_line
        return '\n'.join(list_lines)
    # loop through the connections to add the horizontal connectors, only the "from" progenitor nodes
    progefrom_to_offset = [-2 for _ in nodes]
    progeto_to_offset = [-2 for _ in nodes]
    for levelr in range(len(levelr_to_order_to_node)):
        for order in range(len(levelr_to_order_to_node[levelr])):
            node = levelr_to_order_to_node[levelr][order]
            if levelr < len(levelr_to_order_to_node)-1:
                offset = levelp_to_proge_to_offset[2 * levelr][order]
                progefrom_to_offset[node] = offset
            if 0 < levelr:
                offset = levelp_to_proge_to_offset[2 * levelr - 1][order]
                progeto_to_offset[node] = offset
    for levelp in range(0, len(levelp_to_pind_to_cind_to_y), 2):
        pind_to_cind_to_y = levelp_to_pind_to_cind_to_y[levelp]
        for pind in range(len(pind_to_cind_to_y)):
            node_from = levelr_to_order_to_node[levelp//2][pind]
            pf_x = 2 * levelp + 1 # x coordinate of the progenitor node in the grid
            pf_offset = progefrom_to_offset[node_from]
            for node_to in conns[node_from]:
                y = connsorig_to_y[(node_from, node_to)]
                pt_levelp = 2 * (max_level - node_to_level[node_to]) - 1
                pt_x = 2 * pt_levelp + 1
                pt_offset = progeto_to_offset[node_to]
                graph_grid[y][pf_x] = insert_hori_into_blockstr(graph_grid[y][pf_x], pf_offset, True) # beginning block
                graph_grid[y][pt_x] = insert_hori_into_blockstr(graph_grid[y][pt_x], pt_offset, False) # ending block
                for x in range(pf_x + 1, pt_x): graph_grid[y][x] = insert_hori_into_blockstr(graph_grid[y][x])
    # Section: assembling the grid and returning the string
    @overload
    def transpose_grid_str(graph_grid_str:str)->str: ...
    @overload
    def transpose_grid_str(graph_grid_str:list)->list: ...
    def transpose_grid_str(graph_grid_str:str|list)->str|list:
        list_line = graph_grid_str.split('\n') if isinstance(graph_grid_str, str) else graph_grid_str
        list_line_transposed = []
        for x in range(len(list_line[0])):
            line_transposed = ""
            for y in range(len(list_line)):
                char_t = list_line[y][x]
                match char_t:
                    case '─': char_t = '│'
                    case '│': char_t = '─'
                    case '├': char_t = '┬'
                    case '┤': char_t = '┴'
                    case '┌': char_t = '┌'
                    case '┐': char_t = '└'
                    case '└': char_t = '┐'
                    case '┘': char_t = '┘'
                    case _: pass
                line_transposed += char_t
            list_line_transposed.append(line_transposed)
        return '\n'.join(list_line_transposed) if isinstance(graph_grid_str, str) else list_line_transposed
    def assemble_graph_grid(graph_grid:list[list[str]])->str:
        grid_lines = []
        for y in range(len(graph_grid)):
            grid_y = ["" for _ in range(len(graph_grid[y][0].split('\n')))]
            for x in range(len(graph_grid[y])):
                grid_yx = graph_grid[y][x].split('\n')
                for line_ind in range(len(grid_yx)): grid_y[line_ind] += grid_yx[line_ind]
            grid_lines.extend(grid_y)
        return '\n'.join(grid_lines)
    graph_grid_str = assemble_graph_grid(graph_grid)
    if transpose_bool: graph_grid_str = transpose_grid_str(graph_grid_str)
    return graph_grid_str
