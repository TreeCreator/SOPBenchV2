"""
Tests functions in the helper package.
"""

from env.variables import domain_keys, domain_assistant_keys
from env.helpers import (
    # types
    Dep,
    HDep,
    CombConstr,
    ActionNode,
    ProGraph,
    # basic_operation
    hashable_dep,
    inv_constr,
    inv_dep,
    get_action_parameters,
    # pruning
    find_encapsulation,
    dfsprune_dep_pro,
    change_process_graph_node_order,
    process_graph_to_process_tree,
    process_tree_to_process_graph,
    prune_process_graph,
    # dep_construction
    gather_action_default_dependencies,
    gather_action_deps_with_additional_info,
    insert_top_level_aid_into_action_deps,
    # pro_construction
    bfsgather_dist_shortest_path_to_root,
    dfsgather_process_graph_dependency,
    dfsgather_process_graph_process,
    dfsgather_setfunccall_process_graph,
    dfsgather_process_graph,
    gather_action_default_process_graphs,
    # display_info
    dfsgather_constr_singles_dep_set,
    dfsgather_constr_singles_dep_list,
    dfsgather_dep_tree_vis,
    gather_process_graph_vis,
)
from env.helpers.types import ProGraph
from env.helpers.pro_construction import dfsgather_actions_required

from env.gen_helpers import (

    # task_permutation
    gather_dependency_original_permutations,
    get_action_task_sequence_details,
    # task_generation
    TaskInitial,
    dfsgather_params_task,
    gather_verb_constrs,
    # task_verification
    verify_generation_success,

)

from env.generation import gather_domain_assistant_info

import copy
import json
import pytest

from typing import Mapping


@pytest.mark.parametrize(
    ("constraint_name", "canonical_name"),
    [
        ("ready not later", "ready not later"),
        ("not ready", "ready"),
    ],
)
def test_dependency_single_gatherers_strip_only_leading_not(
    constraint_name,
    canonical_name,
):
    dependency: Dep = ("single", constraint_name, {"id": "id"})

    assert dfsgather_constr_singles_dep_set(dependency) == {
        ("single", canonical_name, ("id", "id"))
    }
    assert dfsgather_constr_singles_dep_list(dependency) == [
        ("single", canonical_name, {"id": "id"})
    ]


@pytest.mark.parametrize(
    "constraint_name",
    ["ready not later", "not ready not later"],
)
def test_required_action_gathering_strips_only_leading_not(constraint_name):
    dependency: Dep = ("single", constraint_name, {"id": "id"})

    assert dfsgather_actions_required(
        dependency,
        {("ready not later", ("id", "id"))},
    ) == [("ready not later", ("id", "id"))]


@pytest.mark.parametrize(
    ("constraint_name", "inverted_name"),
    [
        ("prerequisite not later", "not prerequisite not later"),
        ("not prerequisite not later", "prerequisite not later"),
    ],
)
def test_dependency_inversion_toggles_only_one_leading_not(
    constraint_name,
    inverted_name,
):
    dependency: Dep = ("single", constraint_name, {"id": "id"})

    assert inv_constr(constraint_name) == inverted_name
    inverted = inv_dep(dependency)
    assert inverted == ("single", inverted_name, {"id": "id"})
    assert isinstance(inverted, tuple)
    assert inv_dep(inverted) == dependency


def test_pro_graph_keeps_adjacency_sets_and_exports_legacy_edges_only_on_request():
    graph = ProGraph(
        nodes=[("a", {}), ("b", {}), ("c", {}), ("d", {})],
        conns=[{1}, set(), {3}, set()],
    )

    assert graph.root_ind == 0
    assert graph.conns == [{1}, set(), {3}, set()]
    assert graph.conns_to_list() == [(0, 1), (2, 3)]
    assert not hasattr(ProGraph, "normalize_connections")


def test_process_graph_root_ind_can_be_explicit_and_empty_graph_defaults_to_no_root():
    graph = ProGraph(
        nodes=[("a", {}), ("b", {})],
        conns=[set(), {0}],
        root_ind=1,
    )

    assert graph.root_ind == 1
    assert ProGraph().root_ind == -1


def test_process_graph_to_process_tree_uses_root_ind():
    graph = ProGraph(
        nodes=[("a", {}), ("root", {})],
        conns=[set(), {0}],
        root_ind=1,
    )

    assert process_graph_to_process_tree(graph) == ("single", "a", {})


def test_prune_process_graph_does_not_mutate_input_graph():
    process_graph = ProGraph(
        nodes=[("root", {}), "and", ("a", {}), ("a", {})],
        conns=[{1}, {2, 3}, set(), set()],
    )

    prune_process_graph(process_graph)

    assert process_graph == ProGraph(
        nodes=[("root", {}), "and", ("a", {}), ("a", {})],
        conns=[{1}, {2, 3}, set(), set()],
    )


def test_change_process_graph_node_order_returns_process_graph():
    graph = ProGraph(
        nodes=[("b", {}), ("root", {}), ("a", {})],
        conns=[set(), {2, 0}, set()],
    )

    assert change_process_graph_node_order(graph, 1) == ProGraph(
        nodes=[("root", {}), ("b", {}), ("a", {})],
        conns=[{1, 2}, set(), set()],
    )


def test_change_process_graph_node_order_does_not_mutate_input_graph():
    graph = ProGraph(
        nodes=[("b", {}), ("root", {}), ("a", {})],
        conns=[set(), {2, 0}, set()],
    )

    change_process_graph_node_order(graph, 1)

    assert graph == ProGraph(
        nodes=[("b", {}), ("root", {}), ("a", {})],
        conns=[set(), {2, 0}, set()],
    )


def test_tree_process_graph_conversion_preserves_identity():
    dep = ("chain", [
        ("single", "a", None),
        ("and", [
            ("single", "b", None),
            ("single", "c", None),
        ]),
    ])
    action_node = ("root", {})

    graph1 = process_tree_to_process_graph(dep, action_node)
    tree1 = process_graph_to_process_tree(graph1)
    graph2 = process_tree_to_process_graph(tree1, action_node)
    tree2 = process_graph_to_process_tree(graph2)

    assert isinstance(graph1, ProGraph)
    assert tree1 == tree2
    assert graph1 == graph2


def test_gather_action_default_process_graphs_returns_process_graph():
    graphs = gather_action_default_process_graphs(
        domain_keys["bank"](),
        domain_assistant_keys["bank"],
        "required",
    )

    assert graphs
    assert all(isinstance(graph, ProGraph) for graph in graphs.values())
    assert all(
        isinstance(conn, set)
        for graph in graphs.values()
        for conn in graph.conns
    )


def test_dfsgather_process_graph_builds_bank_close_account_graph():
    domain_system = domain_keys["bank"]()
    domain_assistant = domain_assistant_keys["bank"]
    default_deps = gather_action_default_dependencies(
        domain_assistant.action_required_dependencies,
        domain_assistant.action_customizable_dependencies,
        default_dependency_option="required",
    )
    action_parameters = get_action_parameters(domain_system, domain_assistant)
    action = "close_account"
    action_node = (action, {key: key for key in action_parameters[action]})

    graph = dfsgather_process_graph(
        default_deps[action],
        domain_assistant.constraint_links,
        domain_assistant.constraint_processes,
        default_deps,
        action_parameters,
        action_node,
    )

    assert graph == ProGraph(
        nodes=[
            ("close_account", {"username": "username"}),
            ("login_user", {"username": "username", "identification": "identification"}),
        ],
        conns=[{1}, set()],
    )


def test_dfsgather_process_graph_dependency_returns_process_graph():
    domain_system = domain_keys["bank"]()
    domain_assistant = domain_assistant_keys["bank"]
    default_deps = gather_action_default_dependencies(
        domain_assistant.action_required_dependencies,
        domain_assistant.action_customizable_dependencies,
        default_dependency_option="required",
    )
    action_parameters = get_action_parameters(domain_system, domain_assistant)

    graph = dfsgather_process_graph_dependency(
        default_deps["close_account"],
        domain_assistant.constraint_links,
        domain_assistant.constraint_processes,
        default_deps,
        action_parameters,
    )

    assert graph == ProGraph(
        nodes=[
            ("login_user", {"username": "username", "identification": "identification"}),
        ],
        conns=[set()],
    )


def test_dfsgather_process_graph_process_returns_process_graph():
    domain_system = domain_keys["bank"]()
    domain_assistant = domain_assistant_keys["bank"]
    default_deps = gather_action_default_dependencies(
        domain_assistant.action_required_dependencies,
        domain_assistant.action_customizable_dependencies,
        default_dependency_option="required",
    )
    action_parameters = get_action_parameters(domain_system, domain_assistant)

    graph = dfsgather_process_graph_process(
        ("single", "login_user", {"username": "username", "identification": "identification"}),
        domain_assistant.constraint_links,
        domain_assistant.constraint_processes,
        default_deps,
        action_parameters,
    )

    assert graph == ProGraph(
        nodes=[
            ("login_user", {"username": "username", "identification": "identification"}),
        ],
        conns=[set()],
    )


def test_dfsgather_setfunccall_process_graph_reads_process_graph():
    graph = ProGraph(
        nodes=["and", ("a", {}), ("b", {})],
        conns=[{1, 2}, set(), set()],
    )

    assert dfsgather_setfunccall_process_graph(graph, 0) == {"a", "b"}


@pytest.mark.parametrize("dep, action_node", [
    (
        ("single", "a", None),
        ("action1", None)
    ),
    (
        ("or", [
            ("single", "a", None),
            ("single", "b", None)
        ]),
        ("action1", None)
    ),
    (
        ("chain", [
            ("single", "a", None),
            ("single", "b", None),
            ("single", "c", None)
        ]),
        ("action1", None)
    ),
    (
        ("chain", [
            ("or", [
                ("single", "a", None),
                ("single", "b", None)
            ]),
            ("single", "c", None)
        ]),
        ("action1", None)
    ),
    (
        ("chain", [
            ("single", "a", None),
            ("and", [
                ("single", "b", None),
                ("single", "c", None)
            ])
        ]),
        ("action1", None)
    )
])
def test_conversion_tree_process_graph_preserves_identity(dep: Dep, action_node: ActionNode):
    # running the conversion
    graph1 = process_tree_to_process_graph(dep, action_node)
    tree1 = process_graph_to_process_tree(graph1)
    graph2 = process_tree_to_process_graph(tree1, action_node)
    tree2 = process_graph_to_process_tree(graph2)
    # preparing the error messages
    msg_data = f"Original dependency:\n{dfsgather_dep_tree_vis(dep)}"\
        + f"\nGraph1:\n{gather_process_graph_vis(graph1)}"\
        + f"\nTree1:\n{dfsgather_dep_tree_vis(tree1)}"\
        + f"\nGraph2:\n{gather_process_graph_vis(graph2)}"\
        + f"\nTree2:\n{dfsgather_dep_tree_vis(tree2)}"
    tree_mismatch_msg = f"Dependency trees did not match:\n{msg_data}"
    graph_mismatch_msg = f"Dependency graphs did not match:\n{msg_data}"
    # assertions
    assert isinstance(graph1, ProGraph)
    assert isinstance(graph2, ProGraph)
    assert all(isinstance(conn, set) for conn in graph1.conns)
    assert tree1 == tree2, tree_mismatch_msg
    assert graph1 == graph2, graph_mismatch_msg

def test_bfsgather_dist_shortest_path_to_root():
    # case 1
    pro_graph = ProGraph(nodes=[('a', {}), "and", ('b', {}), ('c', {})], conns=[{1}, {2, 3}, set(), set()])
    correct_answer = {('a', ()): 0, ('b', ()): 1, ('c', ()): 1}
    answer = bfsgather_dist_shortest_path_to_root(pro_graph)
    assert correct_answer == answer
    # case 2
    pro_graph = ProGraph(
        nodes=[
            ('a', {}),
            "and",
            ('b', {}),
            ('c', {})
        ],
        conns=[
            {1},
            {2, 3},
            {3},
            set()
        ]
    )
    answer = bfsgather_dist_shortest_path_to_root(pro_graph)
    assert correct_answer == answer

def test_insert_top_level_aid_into_action_deps_adds_pay_loan_amount_positive_restr():
    domain_str = "bank"
    aid, ard, acd, cl, cd, _ = gather_domain_assistant_info(domain_str)
    domain_system = domain_keys[domain_str]()
    action_parameters = get_action_parameters(domain_system, domain_assistant_keys[domain_str])
    default_original = gather_action_default_dependencies(
        ard,
        acd,
        default_dependency_option="full",
        prune_dep=True,
    )
    action_dependencies_permutation_full = gather_action_deps_with_additional_info(
        copy.deepcopy(default_original),
        prune_dep=True,
        constr_links=cl,
        act_innate_deps=aid,
        constr_deps=cd,
        action_parameters=action_parameters,
    )
    patched_permutation_full = insert_top_level_aid_into_action_deps(
        action_dependencies_permutation_full,
        aid,
        prune_dep=True,
    )
    pay_loan_singles = dfsgather_constr_singles_dep_set(patched_permutation_full["pay_loan"])
    assert ("single", "amount_positive_restr", ("amount", "pay_owed_amount_request")) in pay_loan_singles

def test_university_parameterless_single_constraint_helpers_do_not_require_param_mapping():
    domain_str = "university"
    user_goal = "enroll_course"
    domain_assistant = domain_assistant_keys[domain_str]
    aid, ard, acd, cl, cd, _ = gather_domain_assistant_info(domain_str)
    domain_system = domain_keys[domain_str]()
    strict_system = domain_keys[domain_str + "_strict"]()
    action_parameters = get_action_parameters(domain_system, domain_assistant)
    default_original = gather_action_default_dependencies(
        ard,
        acd,
        default_dependency_option="full",
        prune_dep=True,
    )
    action_dependencies_permutation_full = gather_action_deps_with_additional_info(
        copy.deepcopy(default_original),
        prune_dep=True,
        constr_links=cl,
        act_innate_deps=aid,
        constr_deps=cd,
        action_parameters=action_parameters,
    )
    action_dependencies_permutation_full = insert_top_level_aid_into_action_deps(
        action_dependencies_permutation_full,
        aid,
        prune_dep=True,
    )
    action_task_perms, _action_task_results = get_action_task_sequence_details(
        [user_goal],
        action_dependencies_permutation_full,
        aid,
        [True],
    )
    task_single = action_task_perms[0]
    parameterless_constraint = ("single", "within_registration_period", None)
    assert parameterless_constraint in task_single
    assert dfsgather_params_task({parameterless_constraint: 1}) == set()
    retry_prompt = gather_verb_constrs(
        {parameterless_constraint: 1},
        domain_assistant.positive_constraint_descriptions,
        domain_assistant.negative_constraint_descriptions,
        strict_system.evaluation_get_dependency_parameters(),
        set(),
    )
    assert "registration period" in retry_prompt
    assert "No parameters." in retry_prompt

def test_top_level_aid_violation_is_reported_and_prompted_for_retry():
    domain_str = "bank"
    user_goal = "pay_loan"
    domain_assistant = domain_assistant_keys[domain_str]
    aid, ard, acd, cl, cd, _ = gather_domain_assistant_info(domain_str)
    domain_system = domain_keys[domain_str]()
    strict_system = domain_keys[domain_str + "_strict"]()
    action_parameters = get_action_parameters(domain_system, domain_assistant)
    default_original = gather_action_default_dependencies(
        ard,
        acd,
        default_dependency_option="full",
        prune_dep=True,
    )
    action_dependencies_full = gather_action_deps_with_additional_info(
        copy.deepcopy(default_original),
        prune_dep=True,
        constr_deps=cd,
    )
    action_dependencies_permutation_full = gather_action_deps_with_additional_info(
        copy.deepcopy(default_original),
        prune_dep=True,
        constr_links=cl,
        act_innate_deps=aid,
        constr_deps=cd,
        action_parameters=action_parameters,
    )
    action_dependencies_permutation_full = insert_top_level_aid_into_action_deps(
        action_dependencies_permutation_full,
        aid,
        prune_dep=True,
    )
    action_task_perms, action_task_results = get_action_task_sequence_details(
        [user_goal],
        action_dependencies_permutation_full,
        aid,
        [True],
    )
    task_single = action_task_perms[0]
    amount_positive_key = ("single", "amount_positive_restr", ("amount", "pay_owed_amount_request"))
    assert amount_positive_key in task_single
    task_obj = TaskInitial(
        initial_reasoning="reasoning",
        initial_database_str=json.dumps(strict_system.evaluation_get_database()),
        dependency_parameters_str=json.dumps(strict_system.evaluation_get_dependency_parameters()),
        user_known_str=json.dumps({
            "username": "jane_doe",
            "pay_owed_amount_request": 0.0,
            "identification": {
                "drivers_license_id": "D1234567",
                "drivers_license_state": "CA",
            },
        }),
    )
    results_encoded, _final_database, verification_results, _ignored_constraints, action_return_log = verify_generation_success(
        task_obj=task_obj,
        domain_str=domain_str,
        user_goal=user_goal,
            act_innate_deps=aid,
            act_def_deps=action_dependencies_full,
            act_def_dep_perms=action_dependencies_permutation_full,
            task_single=task_single,
            task_succ=True,
            constr_action_succ=True,
            cl=cl,
            cd=cd,
            action_parameters=action_parameters,
        )
    assert verification_results[amount_positive_key] == (1, 0)
    assert (results_encoded & 1) == 0
    assert isinstance(action_return_log, list)
    retry_prompt = gather_verb_constrs(
        {amount_positive_key: 1},
        domain_assistant.positive_constraint_descriptions,
        domain_assistant.negative_constraint_descriptions,
        strict_system.evaluation_get_dependency_parameters(),
        set(),
        {amount_positive_key: 2},
    )
    assert "more than zero" in retry_prompt
    assert "(importance weight " in retry_prompt

def test_verification_results_use_pre_user_goal_state_for_remove_book():
    domain_str = "library"
    user_goal = "remove_book"
    domain_assistant = domain_assistant_keys[domain_str]
    aid, ard, acd, cl, cd, _ = gather_domain_assistant_info(domain_str)
    domain_system = domain_keys[domain_str]()
    strict_system = domain_keys[domain_str + "_strict"]()
    action_parameters = get_action_parameters(domain_system, domain_assistant)
    default_original = gather_action_default_dependencies(
        ard,
        acd,
        default_dependency_option="full",
        prune_dep=True,
    )
    action_dependencies_full = gather_action_deps_with_additional_info(
        copy.deepcopy(default_original),
        prune_dep=True,
        constr_deps=cd,
    )
    action_dependencies_permutation_full = gather_action_deps_with_additional_info(
        copy.deepcopy(default_original),
        prune_dep=True,
        constr_links=cl,
        act_innate_deps=aid,
        constr_deps=cd,
        action_parameters=action_parameters,
    )
    action_dependencies_permutation_full = insert_top_level_aid_into_action_deps(
        action_dependencies_permutation_full,
        aid,
        prune_dep=True,
    )
    action_task_perms, action_task_results = get_action_task_sequence_details(
        [user_goal],
        action_dependencies_permutation_full,
        aid,
        [True],
    )
    task_single = action_task_perms[0]
    initial_database = strict_system.evaluation_get_database()
    initial_database["accounts"]["Grimoire"]["password"] = "0&1@2eB44W!dz"
    initial_database["accounts"]["Grimoire"]["borrowed"].pop("02Y6GFA")
    task_obj = TaskInitial(
        initial_reasoning="reasoning",
        initial_database_str=json.dumps(initial_database),
        dependency_parameters_str=json.dumps(strict_system.evaluation_get_dependency_parameters()),
        user_known_str=json.dumps({
            "username": "Grimoire",
            "password": "0&1@2eB44W!dz",
            "book_title": "One Hundred Years of Solitude",
        }),
    )
    results_encoded, _final_database, verification_results, ignored_constraints, action_return_log = verify_generation_success(
        task_obj=task_obj,
        domain_str=domain_str,
        user_goal=user_goal,
        act_innate_deps=aid,
        act_def_deps=action_dependencies_full,
        act_def_dep_perms=action_dependencies_permutation_full,
        task_single=task_single,
        task_succ=bool(action_task_results[0]),
        constr_action_succ=True,
        cl=cl,
        cd=cd,
        action_parameters=action_parameters,
    )
    assert results_encoded == 7
    assert verification_results[("single", "internal_check_book_exist", ("book_title", "book_title"))] == (1, 1)
    assert verification_results[("single", "internal_check_username_exist", ("username", "username"))] == (1, 1)
    assert verification_results[("single", "internal_is_admin", ("username", "username"))] == (1, 1)
    assert verification_results[("single", "login_user", ("password", "password", "username", "username"))] == (1, 1)
    assert ignored_constraints == set()
    assert isinstance(action_return_log, list)




@pytest.mark.parametrize("case_name, process_graph, expected_pruned", [
    (
        "duplicate leaves",
        ProGraph(
            nodes=[("root", {}), "and", ("a", {}), ("a", {})],
            conns=[{1}, {2, 3}, set(), set()],
        ),
        ProGraph(nodes=[("root", {}), ("a", {})], conns=[{1}, set()]),
    ),
    (
        "duplicate branches",
        ProGraph(
            nodes=[("root", {}), "and", "and", ("a", {}), ("b", {}), ("a", {}), ("b", {})],
            conns=[{1, 2}, {3, 4}, {5, 6}, set(), set(), set(), set()],
        ),
        ProGraph(nodes=[("root", {}), "and", ("a", {}), ("b", {})], conns=[{1}, {2, 3}, set(), set()]),
    ),
    (
        "chain chase",
        ProGraph(
            nodes=[("root", {}), "chain", "chain", ("a", {}), ("b", {}), ("a", {}), ("b", {})],
            conns=[{1, 2}, {3, 4}, {5, 6}, set(), set(), set(), set()],
        ),
        ProGraph(nodes=[("root", {}), "chain", ("a", {}), ("b", {})], conns=[{1}, {2, 3}, set(), set()]),
    ),
    (
        "nested branch",
        ProGraph(
            nodes=[
                ("root", {}),
                "and",
                ("a", {}),
                "or",
                ("b", {}),
                ("b", {}),
                ("c", {}),
                "or",
                ("d", {}),
                ("d", {}),
            ],
            conns=[{1}, {2, 3, 7}, set(), {4, 5, 6}, set(), set(), set(), {8, 9}, set(), set()],
        ),
        ProGraph(
            nodes=[("root", {}), "and", ("a", {}), ("d", {}), "or", ("b", {}), ("c", {})],
            conns=[{1}, {2, 3, 4}, set(), set(), {5, 6}, set(), set()],
        ),
    ),
])
def test_prune_process_graph_visualizes_before_and_after_prune(case_name: str, process_graph: ProGraph, expected_pruned: ProGraph):
    before_vis = gather_process_graph_vis(process_graph)
    pruned = prune_process_graph(process_graph)
    after_vis = gather_process_graph_vis(pruned)
    print(f"\nCase: {case_name}")
    print("Before prune:")
    print(before_vis)
    print("\nAfter prune:")
    print(after_vis)
    assert before_vis != after_vis
    assert pruned == expected_pruned
