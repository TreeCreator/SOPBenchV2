"""
Tests common properties that constitute a domain.
"""

from env.variables import (
    domain_keys,
    gather_domain_assistant_info,
    gather_assistant_description_info,
    gather_generation_description_info,
    gather_semantic_constraint_groups,
)
from env.helpers import (
    dfsgather_constr_singles_dep_list,
    gather_action_default_dependencies,
    hashable_dep,
    GREEN,
    RED,
    RESET,
)
from env.gen_helpers.task_permutation import gather_action_selection_units

from env.helpers.basic_operation import dfsgather_constr_singles_dep_list

import inspect
import pytest
from typing import Callable

DOMAIN_NAMES = ["bank", "onlinemarket", "dmv", "healthcare", "library", "hotel", "university", "abcd"]


"""domain property tests"""

@pytest.mark.parametrize("domain_str", DOMAIN_NAMES)
def test_parameters_match_json_implementation(domain_str: str):
    """
    Test 1: Check if parameters in code implementation match JSON definitions in assistant file

    Args:
        domain_str: Name of the domain to test

    Returns:
        Tuple of (success: bool, errors: List[str])
    """
    errors = []
    type_map = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
        type(None): "null",
    }
    try:
        _, _, assistant_actions = gather_assistant_description_info(domain_str)
        domain_class = domain_keys[domain_str]
        for action in assistant_actions:
            action_name = action["name"]
            # checking that the action exists in the domain
            if not hasattr(domain_class, action_name):
                errors.append(f"Action '{action_name}' exists in assistant but not in domain implementation")
                continue
            # checking the json definitions of each action is properly defined
            method = getattr(domain_class, action_name)
            method_sig = inspect.signature(method)
            json_params = set(action["parameters"].get("required", []))
            if "properties" in action["parameters"]:
                json_params.update(action["parameters"]["properties"].keys())
            method_params = set(method_sig.parameters.keys()) - {"self"}
            missing_in_method = json_params - method_params
            extra_in_method = method_params - json_params
            extra_allowed_in_method = not action.get("strict", False) and action.get("parameters", {}).get("additionalProperties", True)
            if missing_in_method:
                errors.append(f"Action '{action_name}': Parameters {missing_in_method} in JSON but missing in method")
            if extra_in_method and not extra_allowed_in_method:
                errors.append(f"Action '{action_name}': Parameters {extra_in_method} in method but missing in JSON")
            # checking the parameters of the actions
            if "properties" in action["parameters"]:
                json_props = action["parameters"]["properties"]
                for param_name, param_info in json_props.items():
                    if param_name not in method_sig.parameters: continue  
                    annotation = method_sig.parameters[param_name].annotation
                    if annotation == inspect._empty: continue  
                    expected_json_type = type_map.get(annotation)
                    if expected_json_type is None:
                        origin = getattr(annotation, "__origin__", None)
                        if origin in type_map: expected_json_type = type_map[origin]
                    json_type = param_info.get("type")
                    if expected_json_type and json_type and expected_json_type != json_type:
                        errors.append(
                            f"Action '{action_name}', parameter '{param_name}': "
                            f"Type mismatch (method={expected_json_type}, JSON={json_type})"
                        )
    except ImportError as e: errors.append(f"Import error: {e}")
    except Exception as e: errors.append(f"Unexpected error: {e}")
    assert len(errors) == 0, errors

@pytest.mark.parametrize("domain_str", DOMAIN_NAMES)
def test_action_metadata_completeness(domain_str: str):
    """
    Test 2: Check that every action has complete metadata in assistant file

    Args:
        domain_name: Name of the domain to test

    Returns:
        Tuple of (success: bool, errors: List[str])
    """
    errors = []
    try:
        (
            action_innate_dependencies,
            action_required_dependencies,
            action_customizable_dependencies,
            _,
            _,
            _
        ) = gather_domain_assistant_info(domain_str)
        (
            action_descriptions,
            action_returns,
            _,
            _,
            _,
            _,
            _
        ) = gather_generation_description_info(domain_str)
        (
            _,
            _,
            actions
        ) = gather_assistant_description_info(domain_str)
        action_names = {action["name"] for action in actions}
        # check that all actions are accounted for
        for action_name in action_names:
            if action_name not in action_descriptions:
                errors.append(f"Action '{action_name}' missing in action_descriptions")
            if action_name not in action_returns:
                errors.append(f"Action '{action_name}' missing in action_returns")
            if action_name not in action_innate_dependencies:
                errors.append(f"Action '{action_name}' missing in action_innate_dependencies")
            if action_name not in action_required_dependencies:
                errors.append(f"Action '{action_name}' missing in action_required_dependencies")
            if action_name not in action_customizable_dependencies:
                errors.append(f"Action '{action_name}' missing in action_customizable_dependencies")
        all_metadata_keys = (
            set(action_descriptions.keys()) |
            set(action_returns.keys()) |
            set(action_innate_dependencies.keys()) |
            set(action_required_dependencies.keys()) |
            set(action_customizable_dependencies.keys())
        )
        extra_keys = all_metadata_keys - action_names
        if extra_keys: errors.append(f"Metadata dictionaries contain keys for non-existent actions: {extra_keys}")
    except ImportError as e: errors.append(f"Import error: {e}")
    except Exception as e: errors.append(f"Unexpected error: {e}")
    assert len(errors) == 0, errors


def _is_dep_like(dep) -> bool:
    if dep is None or dep is True or dep is False or dep == ():
        return True
    if not isinstance(dep, tuple) or len(dep) < 2 or not isinstance(dep[0], str):
        return False
    if dep[0] == "single":
        return len(dep) == 3 and (dep[2] is None or isinstance(dep[2], (dict, tuple)))
    return dep[0] in {"and", "or", "chain", "gate"} and len(dep) == 2 and isinstance(dep[1], (list, tuple))


def _semantic_group_units(group_entry):
    if _is_dep_like(group_entry):
        return (group_entry,)
    assert isinstance(group_entry, (list, tuple))
    assert all(_is_dep_like(unit) for unit in group_entry)
    return tuple(group_entry)


@pytest.mark.parametrize("domain_str", DOMAIN_NAMES)
def test_semantic_constraint_groups_reference_valid_action_units(domain_str: str):
    semantic_groups = gather_semantic_constraint_groups(domain_str)
    if not semantic_groups:
        return

    _, action_required_dependencies, action_customizable_dependencies, _, _, _ = gather_domain_assistant_info(domain_str)
    _, _, actions = gather_assistant_description_info(domain_str)
    action_names = {action["name"] for action in actions}
    action_selection_units = gather_action_selection_units(
        action_required_dependencies,
        action_customizable_dependencies,
    )

    for action_map in semantic_groups.values():
        for action_name, group_entry in action_map.items():
            assert action_name in action_names
            allowed_units = {
                hashable_dep(unit)
                for unit in action_selection_units[action_name]
            }
            for unit in _semantic_group_units(group_entry):
                assert hashable_dep(unit) in allowed_units

def extract_dependencies_from_action_structure(dep, cpros, default_deps,cl):
    """
    Extract dependencies from action dependency structures
    Actions can depend on both constraints and other actions
    """
    dependencies = set()
    if dep is None: return dependencies
    if isinstance(dep, tuple):
        if dep[0] == "single":
            dep_name = dep[1]
            if dep_name in cpros:
                dependencies.add(("constraint", dep_name))
            elif dep_name in default_deps:
                dependencies.add(("action", dep_name))
            elif dep_name in cl:
                dependencies.add(("constraint", dep_name))
            else:
                dependencies.add(("action", dep_name))
        elif dep[0] in ["and", "or"]:
            for sub_dep in dep[1]:
                dependencies.update(extract_dependencies_from_action_structure(sub_dep, cpros, default_deps, cl))
        elif dep[0] in ["chain", "gate"]:
            for chain_dep in dep[1]:
                dependencies.update(extract_dependencies_from_action_structure(chain_dep, cpros, default_deps, cl))
    elif isinstance(dep, list):
        for item in dep:
            dependencies.update(extract_dependencies_from_action_structure(item, cpros, default_deps, cl))
    return dependencies

def extract_actions_from_process(process, default_deps):
    """
    Extract action dependencies from constraint processes
    Constraint processes can ONLY depend on actions, never on other constraints
    """
    actions = set()
    if process is None: return actions
    if isinstance(process, tuple):
        if process[0] == "single":
            action_name = process[1]
            actions.add(("action", action_name))
        elif process[0] in ["and", "or"]:
            for sub_process in process[1]:
                actions.update(extract_actions_from_process(sub_process, default_deps))
    elif isinstance(process, list):
        for item in process:
            actions.update(extract_actions_from_process(item, default_deps))
    return actions

def build_graph(default_deps, cpros, cl, ard):
    """
    Build a dependency graph that correctly handles constraint_processes where:
    - Key is always a constraint
    - Value is always an action (or process that resolves to actions)
    """
    graph = {}
    # store the actions of the default dependencies
    for action in default_deps.keys():
        node_id = ("action", action)
        if node_id not in graph:
            graph[node_id] = set()
    # store the constraints in the constraint processes
    for constraint in cpros.keys():
        node_id = ("constraint", constraint)
        if node_id not in graph:
            graph[node_id] = set()
    # store the constraints and actions in the constraint links
    for constraint, (linked_action, params) in cl.items():
        constraint_node = ("constraint", constraint)
        action_node = ("action", linked_action)
        if constraint_node not in graph:
            graph[constraint_node] = set()
        graph[constraint_node].add(action_node)
    # update the graph with the dependencies of each action
    for action, dep in default_deps.items():
        if dep is not None:
            action_node = ("action", action)
            dependencies = extract_dependencies_from_action_structure(dep, cpros, default_deps, cl)
            graph[action_node].update(dependencies)
    # update the graph with the processes of each constraint
    for constraint, process in cpros.items():
        if process is not None:
            constraint_node = ("constraint", constraint)
            dependencies = extract_actions_from_process(process, default_deps)
            graph[constraint_node].update(dependencies)
    return graph

def detect_cycles(graph):
    """
    Detect all cycles in a typed directed graph using iterative DFS
    """
    cycles = []
    visited = set()
    recursion_stack = set()
    path = []
    def iterative_dfs(start_node):
        nonlocal cycles, visited, recursion_stack, path
        stack = [(start_node, "start")]
        while stack:
            current_node, state = stack.pop()
            if state == "start":
                if current_node in recursion_stack:
                    cycle_start = path.index(current_node)
                    cycle = path[cycle_start:] + [current_node]
                    if cycle not in cycles: cycles.append(cycle)
                    continue
                if current_node in visited: continue
                visited.add(current_node)
                recursion_stack.add(current_node)
                path.append(current_node)
                stack.append((current_node, "process_children"))
                if current_node in graph:
                    for child in sorted(graph[current_node], reverse=True):
                        stack.append((child, "start"))
            elif state == "process_children":
                recursion_stack.remove(current_node)
                path.pop()
    all_nodes = list(graph.keys())
    for node in all_nodes:
        if node not in visited:
            iterative_dfs(node)
    return cycles

def print_typed_dependency_graph(graph, title="Dependency Graph"):
    """
    Print the typed dependency graph structure
    """
    print(f"\n{title}:")
    print("-" * 60)
    for node in sorted(graph.keys()):
        node_type, node_name = node
        dependencies = graph[node]
        if dependencies:
            deps_str = ", ".join([f"{dep_type}:{dep_name}" for dep_type, dep_name in sorted(dependencies)])
            print(f"  {node_type}:{node_name} -> {deps_str}")
        else:
            print(f"  {node_type}:{node_name} -> (no dependencies)")
    print("-" * 60)

@pytest.mark.parametrize("domain_str", DOMAIN_NAMES)
def test_detect_cycles_in_dependencies(domain_str: str):
    """
    Test 3: Detect cycles in action and constraint dependencies

    Args:
        domain_name: Name of the domain to test

    Returns:
        Tuple of (success: bool, cycles_found: List[str])
    """
    cycles_found = []
    try:
        (
            _,
            ard,
            acd,
            cl,
            cd,
            cp
        ) = gather_domain_assistant_info(domain_str)
        default_deps = gather_action_default_dependencies(ard, acd, cd, "full")
        dependency_graph = build_graph(default_deps, cp, cl, ard)
        all_cycles = detect_cycles(dependency_graph)
        for cycle in all_cycles:
            cycle_str = " -> ".join([f"{node_type}:{node_name}" for node_type, node_name in cycle])
            cycles_found.append(f"Circular dependency: {cycle_str}")
    except Exception as e:
        cycles_found.append(f"Unexpected error: {e}")
        import traceback
        cycles_found.append(f"Traceback: {traceback.format_exc()}")
    assert len(cycles_found) == 0, cycles_found

@pytest.mark.parametrize("domain_str", DOMAIN_NAMES)
def test_constraint_completeness(domain_str: str):
    """
    Test 4: Detect constraint completeness, every constraint is referenced in the constraint processes

    Args:
        domain_name: Name of the domain to test

    Returns:
        Tuple of (success: bool, missing constraints in constr_pros)
    """
    (
        action_innate_dependencies,
        action_required_dependencies,
        action_customizable_dependencies,
        clinks,
        constraint_dependencies,
        cpros
    ) = gather_domain_assistant_info(domain_str)
    default_deps = gather_action_default_dependencies(
        action_required_dependencies,
        action_customizable_dependencies,
        constraint_dependencies,
        "full",
    )
    constraint_set = set()
    # gather the constraints from innate deps plus the transitive default deps
    for action_name in action_innate_dependencies:
        for constraints in (
            action_innate_dependencies[action_name],
            default_deps[action_name],
        ):
            x = dfsgather_constr_singles_dep_list(constraints)
            constraint_set.update([c[1] for c in x])
    # remove the constraint link constriants
    constraints = constraint_set
    for link in clinks.keys():
        if link in constraints: constraints.remove(link)
    # check that every constraint is referenced in constraint processes
    if set(cpros.keys()) == constraints: assert True
    else:
        missing = constraints - set(cpros.keys())
        extra = set(cpros.keys()) - constraints
        assert False, f"Missing and extra constraints from constr_pro: {missing=} {extra=}"

@pytest.mark.parametrize("domain_str", DOMAIN_NAMES)
def test_circular_dependencies(domain_str: str):
    (
        _,
        _,
        _,
        _,
        constraint_dependencies,
        _
    ) = gather_domain_assistant_info(domain_str)
    constraint_graph = {}
    for constraint, dep in constraint_dependencies.items():
        x = dfsgather_constr_singles_dep_list(dep)
        constraint_graph[constraint] = {c[1] for c in x}
    cycles_found = []
    def detect_constraint_cycles():
        """Detect cycles within constraint dependencies"""
        visited = set()
        recursion_stack = set()
        path = []
        def dfs(constraint):
            if constraint in recursion_stack:
                cycle_start = path.index(constraint)
                cycle = path[cycle_start:] + [constraint]
                if cycle not in cycles_found:
                    cycles_found.append(cycle)
                return True
            if constraint in visited:
                return False
            visited.add(constraint)
            recursion_stack.add(constraint)
            path.append(constraint)
            if constraint in constraint_graph:
                for dependent_constraint in constraint_graph[constraint]:
                    dfs(dependent_constraint)
            recursion_stack.remove(constraint)
            path.pop()
            return False
        for constraint in constraint_dependencies.keys():
            if constraint not in visited:
                dfs(constraint)
    detect_constraint_cycles()
    if cycles_found:
        cycle_descriptions = []
        for cycle in cycles_found:
            cycle_str = " -> ".join(cycle)
            cycle_descriptions.append(f"Circular constraint dependency: {cycle_str}")
        assert False, cycle_descriptions
    else: assert True


"""main for testing"""

def run_all_tests(domain_name: str):
    """
    Run all tests for a domain

    Args:
        domain_name: Name of the domain to test

    Returns:
        Dictionary with test results
    """
    print(f"Running tests for domain: {domain_name}")
    print("=" * 50)
    
    def get_str_with_color(s:str, color:str) -> str: return f"{color}{s}{RESET}"
    def print_and_run_test(test_func: Callable, domain_str: str):
        res = get_str_with_color("PASS", GREEN)
        try: test_func(domain_str)
        except AssertionError as e:
            res = get_str_with_color("FAIL", RED)
            res += ' ' + str(e)
        print(f"Result: {res}")

    print("Test 1: Checking parameter matching between JSON and implementation...")
    print_and_run_test(test_parameters_match_json_implementation, domain_name)

    print("Test 2: Checking action metadata completeness...")
    print_and_run_test(test_action_metadata_completeness, domain_name)

    print("Test 3: Checking for dependency cycles...")
    print_and_run_test(test_detect_cycles_in_dependencies, domain_name)

    print("Test 4: Checking for constraint completeness...")
    print_and_run_test(test_constraint_completeness, domain_name)

    print("Test 5: Checking for circular dependencies...")
    print_and_run_test(test_circular_dependencies, domain_name)

    print("=" * 50)

if __name__ == "__main__":
    for domain_str in DOMAIN_NAMES: run_all_tests(domain_str)
