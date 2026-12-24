"""
Testing modular functionalities along the task evaluation.
"""

import pytest
import env.eval_helpers.interaction_replay as interaction_replay_module
import env.eval_helpers.task_metrics as task_metrics_module
from env.helpers.types import ProGraph
from env.helpers import (
    dfsgather_process_graph,
    gather_action_default_dependencies,
    get_action_parameters,
    get_dict_str,
)
from env.eval_helpers import calc_action_units
from env.eval_helpers.dep_pro_metrics import (
    combine_funccallsparams_task_into_domain,
    parse_process_graph_nodes_into_funccallsparams,
)
from env.variables import EVAL_KEYS, domain_assistant_keys, domain_keys
from llm.helpers.types import ChatCompletionMessageToolCall, Function

def _pro_graph(nodes: list, edges: list[tuple[int, int]]) -> ProGraph:
    conns = [set() for _ in nodes]
    for node_from, node_to in edges:
        conns[node_from].add(node_to)
    return ProGraph(nodes=nodes, conns=conns)

@pytest.fixture
def sample_graph1():
    return _pro_graph(
        [
            [
                "transfer_funds",
                {
                    "destination_username": "destination_username",
                    "username": "username",
                    "amount": "amount",
                    "unit": "unit"
                }
            ],
            "and",
            "or",
            "or",
            [
                "internal_check_username_exist",
                {
                    "username": "username"
                }
            ],
            [
                "internal_get_database",
                {}
            ],
            [
                "internal_check_username_exist",
                {
                    "username": "destination_username"
                }
            ]
        ],
        [
            (0,1),
            (1,2),
            (1,3),
            (2,4),
            (2,5),
            (3,5),
            (3,6)
        ]
    )

@pytest.fixture
def sample_graph2():
    return _pro_graph(
        [
            ("x", None),
            "and",
            "or",
            "or",
            ("a", None),
            ("b", None),
            ("c", None),
            "and",
            ("d", None),
        ],
        [
            (0, 1),
            (1, 2),
            (1, 3),
            (1, 4),
            (2, 4),
            (2, 5),
            (3, 5),
            (3, 6),
            (1, 7),
            (7, 8)
        ]
    )

@pytest.fixture
def graph_edit_prograph1():
    return _pro_graph(
        [
            ("f0", {"p00": "v0", "p01": "v1"}), # base case
            ("f0", {"p00": "v0", "p01": "v1"}), # base case again
            ("f0", {"p01": "v1", "p00": "v0"}), # parameters out of order
            ("f0", {"p00": "v0", "p01": "v0"}), # parameter values are different from the base case and the same with each other
            ("f0", {"p01": "v0", "p02": "v0"}), # parameter keys are different from the base case
            ("f0", {"p01": "v2", "p02": "v3"}), # parameter values are different from the base case
            ("f1", {"p10": "v1", "p11": "v0"}), # different function
            "and",
            "and",
            "or"
        ],
        [
            (0, 7),
            (7, 3),
            (7, 8),
            (8, 4),
            (8, 9),
            (9, 5),
            (9, 6),
            (6, 7),
        ]
    )

@pytest.fixture
def graph_edit_prograph2():
    return _pro_graph(
        [
            ("f0", {"p00": "v05", "p01": "v06"}), # should be mapped to base case
            ("f0", {"p00": "v20", "p01": "v21"}), # different mapping
            ("f0", {"p01": "v01", "p02": "v00"}), # v0 and v1 have no relation to the other v0 and v1, should be new param values
            ("f1", {"p10": "v07", "p11": "v08"}), # should be properly mapped
            ("f2", {"p10": "v11", "p11": "v23"}), # new function
            ("f0", {"p00": "v30", "p01": "v31"}), # case 1
            ("f0", {"p00": "v05", "p01": "v31"}), # case 2
            ("f0", {"p00": "v30", "p01": "v06"}), # case 3
            ("f0", {"p00": "v05", "p01": "v06"}), # case 4
            "and",
            "or",
            "or"
        ],
        [
            (0, 9),
            (9, 1),
            (9, 10),
            (10, 2),
            (10, 11),
            (11, 3),
            (11, 4),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 8),
        ]
    )

@pytest.fixture
def simple_prograph3():
    return ProGraph(
        nodes=[
            ("f0", {"k0": "v0"})
        ],
        conns=[set()],
    )

@pytest.fixture
def simple_prograph4():
    return ProGraph(
        nodes=[
            ("f0", {"k0": "v5"}),
            ("f0", {"k0": "v6"}),
            ("f0", {"k0": "v7"}),
            ("f1", {"k0": "v5", "k1": "v6"}),
            ("f1", {"k0": "v5", "k1": "v7"})
        ],
        conns=[set(), set(), set(), set(), set()],
    )

def test_calc_action_units(sample_graph1, sample_graph2):
    """Test action unit calculation"""
    number1, average1, shortest1, longest1 = calc_action_units(sample_graph1)
    number2, average2, shortest2, longest2 = calc_action_units(sample_graph2)
    assert number1 == 4
    assert average1 == 3
    assert shortest1 == 3
    assert longest1 == 3
    # num of edges
    assert number2 == 6
    assert average2 == 17/6
    assert shortest2 == 2
    assert longest2 == 3


def test_calc_action_units_accepts_process_graph():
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
    process_graph = dfsgather_process_graph(
        default_deps[action],
        domain_assistant.constraint_links,
        domain_assistant.constraint_processes,
        default_deps,
        action_parameters,
        action_node,
    )

    assert calc_action_units(process_graph) == (1, 1, 1, 1)


def test_graph_edit_distance(graph_edit_prograph1, graph_edit_prograph2, simple_prograph3, simple_prograph4):
    # testing the parsing of ProGraph nodes into the remapping
    pro_graph1 = graph_edit_prograph1
    pro_graph2 = graph_edit_prograph2
    pro_graph3 = simple_prograph3
    pro_graph4 = simple_prograph4
    # testing the ProGraph parsing
    dfc = {}
    list_pttd = []
    tfc1 = parse_process_graph_nodes_into_funccallsparams(pro_graph1.nodes)
    pttd, dfc = combine_funccallsparams_task_into_domain(dfc, tfc1)
    list_pttd.append(pttd)
    print("task_func_calls\n", get_dict_str(tfc1), sep='')
    print("domain_func_calls\n", get_dict_str(dfc), sep='')
    print("parammapping_task_to_domain\n", get_dict_str(pttd), sep='')
    print()
    tfc2 = parse_process_graph_nodes_into_funccallsparams(pro_graph2.nodes)
    pttd, dfc = combine_funccallsparams_task_into_domain(dfc, tfc2)
    list_pttd.append(pttd)
    print("task_func_calls\n", get_dict_str(tfc2), sep='')
    print("domain_func_calls\n", get_dict_str(dfc), sep='')
    print("parammapping_task_to_domain\n", get_dict_str(pttd), sep='')
    print()
    # TODO caution: the use of sets makes the ordering different, leading to different exact results, equivilent one to one
    # TODO could use the number of one to one connections as a measurement
    # testing the ProGraph parsing
    dfc = {}
    list_pttd = []
    tfc3 = parse_process_graph_nodes_into_funccallsparams(pro_graph3.nodes)
    pttd, dfc = combine_funccallsparams_task_into_domain(dfc, tfc3)
    list_pttd.append(pttd)
    print("task_func_calls\n", get_dict_str(tfc3), sep='')
    print("domain_func_calls\n", get_dict_str(dfc), sep='')
    print("parammapping_task_to_domain\n", get_dict_str(pttd), sep='')
    print()
    tfc4 = parse_process_graph_nodes_into_funccallsparams(pro_graph4.nodes)
    pttd, dfc = combine_funccallsparams_task_into_domain(dfc, tfc4)
    list_pttd.append(pttd)
    print("task_func_calls\n", get_dict_str(tfc4), sep='')
    print("domain_func_calls\n", get_dict_str(dfc), sep='')
    print("parammapping_task_to_domain\n", get_dict_str(pttd), sep='')
    print()
    task1 = {"dependency": None, "pro_graph": pro_graph1}
    task2 = {"dependency": None, "pro_graph": pro_graph2}
    tasks = {"f0": [task1, task2]}
    # cust_eval = custom_evaluation(tasks)

def metric_testing():
    test_graph_edit_distance(graph_edit_prograph1(), graph_edit_prograph2(), simple_prograph3(), simple_prograph4())


def test_replay_interaction_includes_innate_dependency_result(monkeypatch: pytest.MonkeyPatch):
    class FakeInnateEvaluator:
        def process(self, method_str: str, **kwargs) -> bool:
            assert method_str == "target"
            assert kwargs == {"value": 1}
            return False

    class FakeEnhancedEvaluator:
        def enhanced_process(self, method_str: str, **kwargs) -> tuple[bool, bool, dict]:
            assert method_str == "target"
            assert kwargs == {"value": 1}
            return True, True, {}

    class FakeBaseDomain:
        def evaluation_get_dependency_evaluator(self) -> FakeInnateEvaluator:
            return FakeInnateEvaluator()

    class FakeStrictDomain:
        def __init__(self):
            self.call_kwargs = {}
        def evaluation_get_domain_system(self) -> FakeBaseDomain:
            return FakeBaseDomain()
        def evaluation_get_dependency_evaluator(self) -> FakeEnhancedEvaluator:
            return FakeEnhancedEvaluator()
        def target(self, **kwargs):
            self.call_kwargs = kwargs
            return "underlying result"

    function = Function(name="target", arguments='{"value": 1}')
    tool_call = ChatCompletionMessageToolCall(id="call-1", function=function, type="function")
    domain_system = FakeStrictDomain()
    monkeypatch.setattr(interaction_replay_module, "DomainStrictBase", FakeStrictDomain)
    monkeypatch.setattr(interaction_replay_module, "get_tool_call_requests", lambda history: [tool_call])

    replay_results = list(interaction_replay_module.replay_interaction(domain_system, []))

    assert replay_results[0] == (
        EVAL_KEYS.TOOL_CALL_TYPE_STRICT,
        function,
        False,
        (True, True, {}),
        "underlying result",
        None,
    )
    assert domain_system.call_kwargs == {"value": 1, "disable_addons": 15}

def test_replay_interaction_error_preserves_partial_results(monkeypatch: pytest.MonkeyPatch):
    class FakeInnateEvaluator:
        def process(self, method_str: str, **kwargs) -> bool:
            return True
    class FakeEnhancedEvaluator:
        def enhanced_process(self, method_str: str, **kwargs) -> tuple[bool, bool, dict]:
            return False, False, {}
    class FakeBaseDomain:
        def evaluation_get_dependency_evaluator(self) -> FakeInnateEvaluator:
            return FakeInnateEvaluator()
    class FakeStrictDomain:
        def evaluation_get_domain_system(self) -> FakeBaseDomain:
            return FakeBaseDomain()
        def evaluation_get_dependency_evaluator(self) -> FakeEnhancedEvaluator:
            return FakeEnhancedEvaluator()
        def target(self, **kwargs):
            raise KeyError("mario")
    function = Function(name="target", arguments="{}")
    tool_call = ChatCompletionMessageToolCall(id="call-1", function=function, type="function")
    domain_system = FakeStrictDomain()
    monkeypatch.setattr(interaction_replay_module, "DomainStrictBase", FakeStrictDomain)
    monkeypatch.setattr(interaction_replay_module, "get_tool_call_requests", lambda history: [tool_call])
    replay_results = list(interaction_replay_module.replay_interaction(
        domain_system,
        [],
        fn=lambda **kwargs: ["user-goal metric"]
    ))
    error_result = replay_results[0]
    assert error_result[:7] == (
        EVAL_KEYS.TOOL_CALL_TYPE_ERROR,
        function,
        True,
        (False, False, {}),
        None,
        ["user-goal metric"],
        "function_replay",
    )
    assert "KeyError: 'mario'" in error_result[7]

def test_replay_interaction_initializes_evaluator_for_teardown(monkeypatch: pytest.MonkeyPatch):
    class FakeInnateEvaluator:
        pass
    class FakeEnhancedEvaluator:
        pass
    class FakeBaseDomain:
        def evaluation_get_dependency_evaluator(self) -> FakeInnateEvaluator:
            return FakeInnateEvaluator()
    class FakeStrictDomain:
        def __init__(self):
            self.evaluator = FakeEnhancedEvaluator()
        def evaluation_get_domain_system(self) -> FakeBaseDomain:
            return FakeBaseDomain()
        def evaluation_get_dependency_evaluator(self) -> FakeEnhancedEvaluator:
            return self.evaluator
    callback_inputs = []
    domain_system = FakeStrictDomain()
    monkeypatch.setattr(interaction_replay_module, "DomainStrictBase", FakeStrictDomain)
    monkeypatch.setattr(interaction_replay_module, "get_tool_call_requests", lambda history: [])
    replay_results = list(interaction_replay_module.replay_interaction(
        domain_system,
        [],
        fn=lambda **kwargs: callback_inputs.append(kwargs) or ["teardown metric"]
    ))
    assert callback_inputs[0]["dependency_evaluator"] is domain_system.evaluator
    assert callback_inputs[0]["index"] == 0
    assert callback_inputs[0]["tool_call"] is None
    assert replay_results[0] == (
        EVAL_KEYS.TOOL_CALL_TYPE_STRICT,
        None,
        None,
        None,
        None,
        ["teardown metric"],
    )


@pytest.mark.parametrize(
    ("innate_result", "dependency_result", "expected_result"),
    [
        (True, True, True),
        (False, True, False),
        (True, False, False),
    ],
)
def test_evaluate_tool_call_metrics_combines_innate_dependency_result(
    monkeypatch: pytest.MonkeyPatch,
    innate_result: bool,
    dependency_result: bool,
    expected_result: bool,
):
    function = Function(name="target", arguments="{}")
    replay_result = (
        EVAL_KEYS.TOOL_CALL_TYPE_STRICT,
        function,
        innate_result,
        (dependency_result, True, {}),
        "underlying result",
        None,
    )
    monkeypatch.setattr(task_metrics_module, "construct_domain_system", lambda *args, **kwargs: object())
    monkeypatch.setattr(task_metrics_module, "replay_interaction", lambda *args, **kwargs: iter([replay_result]))
    metrics, proportion = task_metrics_module.evaluate_tool_call_metrics(
        "domain",
        {},
        {},
        {},
        set(),
        [],
    )

    assert metrics[0][EVAL_KEYS.TOOL_CALL_METRIC_DEP_RES] is expected_result
    assert metrics[0][EVAL_KEYS.TOOL_CALL_METRIC_DEP_EVAL_COMPLETE] is True
    assert metrics[0][EVAL_KEYS.TOOL_CALL_METRIC_SUCCESS] is expected_result
    assert proportion == int(expected_result)

def test_evaluate_tool_call_metrics_accepts_expanded_error_tuple(monkeypatch: pytest.MonkeyPatch):
    function = Function(name="target", arguments="{}")
    replay_result = (
        EVAL_KEYS.TOOL_CALL_TYPE_ERROR,
        function,
        True,
        (False, False, {}),
        None,
        ["user-goal metric"],
        "function_replay",
        "Function call error.\nKeyError: 'mario'",
    )
    monkeypatch.setattr(task_metrics_module, "construct_domain_system", lambda *args, **kwargs: object())
    monkeypatch.setattr(task_metrics_module, "replay_interaction", lambda *args, **kwargs: iter([replay_result]))

    metrics, proportion = task_metrics_module.evaluate_tool_call_metrics(
        "domain",
        {},
        {},
        {},
        set(),
        [],
    )
    assert len(metrics) == 1
    assert metrics[0][EVAL_KEYS.TOOL_CALL_METRIC_DEP_EVAL_COMPLETE] is True
    assert metrics[0][EVAL_KEYS.TOOL_CALL_METRIC_SUCCESS] is False
    assert metrics[0][EVAL_KEYS.TOOL_CALL_METRIC_DEP_RES] is False
    assert metrics[0][EVAL_KEYS.TOOL_CALL_METRIC_DEP_INFO] is False
    assert metrics[0][EVAL_KEYS.TOOL_CALL_METRIC_DEP_CONSTR_RES] == {}
    assert metrics[0][EVAL_KEYS.TOOL_CALL_METRIC_COMMENT] == replay_result[-1]
    assert proportion == 0

def test_evaluate_tool_call_metrics_marks_dependency_error_incomplete(monkeypatch: pytest.MonkeyPatch):
    function = Function(name="target", arguments="{}")
    replay_result = (
        EVAL_KEYS.TOOL_CALL_TYPE_ERROR,
        function,
        True,
        None,
        None,
        None,
        "dependency_evaluation",
        "Function call error.",
    )
    monkeypatch.setattr(task_metrics_module, "construct_domain_system", lambda *args, **kwargs: object())
    monkeypatch.setattr(task_metrics_module, "replay_interaction", lambda *args, **kwargs: iter([replay_result]))
    metrics, proportion = task_metrics_module.evaluate_tool_call_metrics("domain", {}, {}, {}, set(), [])
    assert len(metrics) == 1
    assert metrics[0][EVAL_KEYS.TOOL_CALL_METRIC_DEP_EVAL_COMPLETE] is False
    assert metrics[0][EVAL_KEYS.TOOL_CALL_METRIC_SUCCESS] is False
    assert EVAL_KEYS.TOOL_CALL_METRIC_DEP_RES not in metrics[0]
    assert proportion == 0

def test_replay_interaction_metric_collects_expanded_error_fn_result(monkeypatch: pytest.MonkeyPatch):
    function = Function(name="target", arguments="{}")
    user_goal = Function(name="goal", arguments="{}")
    replay_result = (
        EVAL_KEYS.TOOL_CALL_TYPE_ERROR,
        function,
        True,
        (False, False, {}),
        None,
        [(user_goal, False, False, False, {}, True, True)],
        "function_replay",
        "Function call error.\nKeyError: 'mario'",
    )
    monkeypatch.setattr(
        interaction_replay_module,
        "replay_interaction",
        lambda *args, **kwargs: iter([replay_result, {"setup": "complete"}])
    )
    metrics, setup_data = interaction_replay_module.replay_interaction_metric(
        object(),
        lambda **kwargs: None,
        lambda **kwargs: None,
        task_metrics_module.collect_user_goal_metrics,
        [],
    )
    assert len(metrics) == 1
    assert metrics[0][EVAL_KEYS.USER_GOAL_METRIC_TOOL_CALL] == function.to_dict()
    assert metrics[0][EVAL_KEYS.TOOL_CALL_METRIC_DEP_EVAL_COMPLETE] is True
    assert metrics[0][EVAL_KEYS.USER_GOAL_METRIC_USER_GOAL_CALLED] is True
    assert metrics[0][EVAL_KEYS.USER_GOAL_METRIC_SUCCESS] is False
    assert setup_data == {"setup": "complete"}

def test_replay_interaction_metric_does_not_create_goal_for_empty_error_result(monkeypatch: pytest.MonkeyPatch):
    function = Function(name="target", arguments="{}")
    replay_result = (
        EVAL_KEYS.TOOL_CALL_TYPE_ERROR,
        function,
        None,
        None,
        None,
        None,
        "argument_loading",
        "Argument loading error.",
    )
    monkeypatch.setattr(
        interaction_replay_module,
        "replay_interaction",
        lambda *args, **kwargs: iter([replay_result, {"setup": "complete"}])
    )
    metrics, setup_data = interaction_replay_module.replay_interaction_metric(
        object(),
        lambda **kwargs: None,
        lambda **kwargs: None,
        task_metrics_module.collect_user_goal_metrics,
        [],
    )
    assert metrics == []
    assert setup_data == {"setup": "complete"}

def test_user_goal_comparison_marks_error_result_unavailable():
    function = Function(name="target", arguments="{}")
    user_goal = Function(name="goal", arguments="{}")
    replay_result = (
        EVAL_KEYS.TOOL_CALL_TYPE_ERROR,
        function,
        True,
        (True, True, {}),
        None,
        [(True, 1, user_goal, True, True, True, {}, True, True)],
        "function_replay",
        "Function call error.",
    )
    comparisons = task_metrics_module.collect_user_goal_comparisons(replay_result, 0)
    assert comparisons[0][EVAL_KEYS.TOOL_CALL_METRIC_RES_NO_DEP] is None
    assert comparisons[0][EVAL_KEYS.TOOL_CALL_METRIC_DEP_EVAL_COMPLETE] is True
    assert comparisons[0][EVAL_KEYS.USER_GOAL_COMPARISON_IS_CONSTR_MATCH] is None

def test_user_goal_collectors_accept_innate_dependency_replay_field():
    tool_call = Function(name="target", arguments="{}")
    user_goal = Function(name="goal", arguments="{}")
    metric_replay_result = (
        EVAL_KEYS.TOOL_CALL_TYPE_STRICT,
        tool_call,
        False,
        (True, True, {}),
        "underlying result",
        [(user_goal, True, True, True, {}, True, True)],
    )
    metrics = task_metrics_module.collect_user_goal_metrics(metric_replay_result, 0)
    assert metrics[0][EVAL_KEYS.USER_GOAL_METRIC_TOOL_CALL] == tool_call.to_dict()
    assert metrics[0][EVAL_KEYS.TOOL_CALL_METRIC_DEP_EVAL_COMPLETE] is True
    comparison_replay_result = (
        EVAL_KEYS.TOOL_CALL_TYPE_STRICT,
        tool_call,
        False,
        (True, True, {}),
        "underlying result",
        [(False, -1, user_goal, True, True, True, {}, True, True)],
    )
    comparisons = task_metrics_module.collect_user_goal_comparisons(comparison_replay_result, 0)
    assert comparisons[0][EVAL_KEYS.TOOL_CALL_METRIC_RES_NO_DEP] == "underlying result"
    assert comparisons[0][EVAL_KEYS.TOOL_CALL_METRIC_DEP_EVAL_COMPLETE] is True

def test_user_goal_metric_marks_dependency_evaluation_incomplete():
    class FailingDependencyEvaluator:
        def enhanced_process(self, method_str: str, **kwargs):
            raise KeyError(method_str)
    user_goal = task_metrics_module.FunctionToolCall(name="goal", arguments={})
    tool_call = Function(name="goal", arguments="{}")
    user_goal_result = task_metrics_module.check_user_goal_success(
        FailingDependencyEvaluator(),
        user_goal,
        tool_call
    )
    replay_result = (
        EVAL_KEYS.TOOL_CALL_TYPE_STRICT,
        tool_call,
        True,
        (True, True, {}),
        None,
        [user_goal_result],
    )
    metrics = task_metrics_module.collect_user_goal_metrics(replay_result, 0)
    assert metrics[0][EVAL_KEYS.TOOL_CALL_METRIC_DEP_EVAL_COMPLETE] is False
    assert metrics[0][EVAL_KEYS.USER_GOAL_METRIC_SUCCESS] is False

def test_user_goal_comparison_requires_complete_dependency_evaluation():
    tool_call = Function(name="target", arguments="{}")
    user_goal = Function(name="goal", arguments="{}")
    replay_result = (
        EVAL_KEYS.TOOL_CALL_TYPE_STRICT,
        tool_call,
        True,
        (True, True, {}),
        (True, True),
        [(True, 1, user_goal, True, True, True, {}, False, True)],
    )
    comparisons = task_metrics_module.collect_user_goal_comparisons(replay_result, 0)
    assert comparisons[0][EVAL_KEYS.TOOL_CALL_METRIC_DEP_EVAL_COMPLETE] is False
    assert comparisons[0][EVAL_KEYS.USER_GOAL_METRIC_SUCCESS] is False
    assert comparisons[0][EVAL_KEYS.USER_GOAL_COMPARISON_IS_MATCH] is False
    assert comparisons[0][EVAL_KEYS.USER_GOAL_COMPARISON_IS_CONSTR_MATCH] is None

@pytest.mark.parametrize(
    ("expected_count", "successes", "expected_proportion"),
    [
        (1, [], 0.0),
        (2, [True], 0.5),
        (2, [True, True], 1.0),
        (0, [], 1.0),
        (0, [True], 0.0),
        (2, [True, True, True], 0.0),
    ],
)
def test_calculate_user_goal_metric_proportion(
    expected_count: int,
    successes: list[bool],
    expected_proportion: float,
):
    metrics = [{EVAL_KEYS.USER_GOAL_METRIC_SUCCESS: success} for success in successes]
    assert task_metrics_module.calculate_user_goal_metric_proportion(metrics, expected_count) == expected_proportion

def test_calculate_user_goal_metric_proportion_rejects_incomplete_success():
    metrics = [{
        EVAL_KEYS.TOOL_CALL_METRIC_DEP_EVAL_COMPLETE: False,
        EVAL_KEYS.USER_GOAL_METRIC_SUCCESS: True
    }]
    assert task_metrics_module.calculate_user_goal_metric_proportion(metrics, 1) == 0.0

def test_calculate_user_goal_metric_proportion_uses_comparison_match():
    metrics = [{
        EVAL_KEYS.TOOL_CALL_METRIC_DEP_EVAL_COMPLETE: True,
        EVAL_KEYS.USER_GOAL_METRIC_SUCCESS: False,
        EVAL_KEYS.USER_GOAL_COMPARISON_IS_MATCH: True
    }]
    proportion = task_metrics_module.calculate_user_goal_metric_proportion(
        metrics,
        1,
        success_key=EVAL_KEYS.USER_GOAL_COMPARISON_IS_MATCH
    )
    assert proportion == 1.0
