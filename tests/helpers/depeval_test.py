"""
File to test our evaluators, primarily the dependency and information/process metrics.
"""

from collections.abc import Callable
import copy
from types import SimpleNamespace
from typing import Any, TypeAlias

import pytest

from env.helpers.dep_eval import (
    DependencyEvaluator,
    DependencyEvaluatorVerify,
    ProcessEvaluator,
)
from env.helpers.dep_info_eval import (
    DatabaseInformationFreshnessTracker,
    DependencyEnhancedEvaluator,
    DomainBase,
    DomainFreshnessCustomUpdaterBase,
    DomainFreshnessManagerBase,
    DomainStateTrackerBase,
)
from env.helpers.types import Dep, Pro
from env.gen_helpers.sequence_identity import canonical_dependency_identity


"""initialization"""


class DummyStateTracker(DomainStateTrackerBase):
    def __init__(self, domain_system, **dep_params):
        super().__init__(domain_system, **dep_params)
        self.threshold = int(dep_params.get("threshold", 0))
        self.max_count = int(dep_params.get("max_count", 0))
    def constr_a(self, a: bool) -> bool: return a
    def constr_b(self, b: bool) -> bool: return not b
    def value_is_none(self, value: Any = None) -> bool: return value is None
    def user_exists(self, username: str) -> bool:
        return username in self.domain_system.accounts

class DummyFreshnessTracker(DatabaseInformationFreshnessTracker):
    def __init__(self, data: dict):
        super().__init__(data)
        self.updates = 0
    def update_database_freshness(self):
        self.updates += 1

class DummyFreshnessCustomUpdater(DomainFreshnessCustomUpdaterBase):
    def __init__(self, data: dict, tracker: DummyFreshnessTracker):
        super().__init__(data, tracker)
        self.calls: list[str] = []
    def update_item(self, username: str, **_kwargs):
        self.calls.append(username)

class DummyFreshnessManager(DomainFreshnessManagerBase):
    def __init__(self, data: dict, tracker: DummyFreshnessTracker):
        super().__init__(data, tracker)
        self.calls: list[str] = []
    def update_item(self, username: str, **_kwargs):
        self.calls.append(username)

class DummyDomain(DomainBase):
    def __init__(
        self,
        action_deps_innate: dict[str, Dep] | None = None,
        data: dict[str, Any] | None = None,
        dep_params: dict[str, Any] | None = None,
    ):
        data = copy.deepcopy(data) if data is not None else {"accounts": {"alice": {"value": 0}}}
        dep_params = copy.deepcopy(dep_params) if dep_params is not None else {"threshold": 10, "max_count": 5}
        innate_deps = copy.deepcopy(action_deps_innate) if action_deps_innate is not None else copy.deepcopy(action_innate_dependencies)
        super().__init__(
            data=data,
            action_deps_innate=innate_deps,
            dep_params=dep_params,
            data_descriptions={"accounts": "dummy accounts"},
            state_tracker_cls=DummyStateTracker,
            freshness_tracker_cls=DummyFreshnessTracker,
            freshness_custom_updater_cls=DummyFreshnessCustomUpdater,
            freshness_manager_cls=DummyFreshnessManager,
        )
        self.accounts = self.data["accounts"]
        self.innate_state_tracker: DummyStateTracker
        self.domain_freshness_tracker: DummyFreshnessTracker
        self.domain_freshness_custom_updater: DummyFreshnessCustomUpdater
        self.domain_freshness_manager: DummyFreshnessManager
    def foo(self, a: bool) -> bool: return True
    def bar(self, b: bool) -> tuple[bool, Any]: return True, b
    def internal_a(self, a: bool) -> tuple[bool, bool]: return True, a
    def internal_b(self, b: bool) -> tuple[bool, bool]: return True, not b
    def update_item(self, username: str, threshold: int) -> bool:
        self.accounts[username]["value"] = threshold
        return True
    def simple(self, max_count: int) -> bool:
        return max_count > 0


action_innate_dependencies: dict[str, Dep] = {
    "foo": None,
    "bar": None,
    "internal_a": None,
    "internal_b": None,
    "update_item": ("single", "user_exists", {"username": "username"}),
    "simple": None,
}


action_dependencies: dict[str, Dep] = {
    "foo": ("single", "constr_a", {"a": "a"}),
    "bar": ("single", "not constr_b", {"b": "b"}),
    "internal_a": None,
    "internal_b": None,
}

constraint_processes: dict[str, Pro] = {
    "constr_a": ("single", "internal_a", {"a": "a"}),
    "constr_b": ("single", "internal_b", {"b": "b"}),
}

DepEvalBundle: TypeAlias = tuple[DummyDomain, DummyStateTracker, DependencyEvaluator]
DepEvalFactory: TypeAlias = Callable[[dict[str, Dep]], DepEvalBundle]
DepEnhEvalBundle: TypeAlias = tuple[DummyDomain, DummyStateTracker, ProcessEvaluator, DependencyEnhancedEvaluator]
DepEnhEvalFactory: TypeAlias = Callable[[dict[str, Dep], dict[str, Pro]], DepEnhEvalBundle]

@pytest.fixture
def dep_eval_factory() -> DepEvalFactory:
    def _mk(action_deps: dict[str, Dep]) -> DepEvalBundle:
        domain = DummyDomain(action_innate_dependencies)
        domain_state_tracker = domain.innate_state_tracker
        dependency_evaluator = DependencyEvaluator(
            action_deps=action_deps,
            domain=domain,
            state_tracker=domain_state_tracker,
        )
        return (domain, domain_state_tracker, dependency_evaluator)
    return _mk

@pytest.fixture
def dep_eval_enhanced_factory() -> DepEnhEvalFactory:
    def _mk(action_deps: dict[str, Dep], constr_pros: dict[str, Pro]) -> DepEnhEvalBundle:
        domain = DummyDomain(action_innate_dependencies)
        domain_state_tracker = domain.innate_state_tracker
        process_evaluator = ProcessEvaluator(constr_pros, {}, domain.function_log)
        dependency_enhanced_evaluator = DependencyEnhancedEvaluator(
            action_deps=action_deps,
            domain=domain,
            state_tracker=domain_state_tracker,
            process_evaluator=process_evaluator,
            freshness_checker=None,
        )
        return (domain, domain_state_tracker, process_evaluator, dependency_enhanced_evaluator)
    return _mk


"""dependency evaluation testing"""


def test_information_visibility_functionality():
    # setup
    db = {
        "dict": {"a": 0, "b": 1, "c": 2, "d": 3},
        "list": ["a", "b", "c", "d"],
        "tuple": ("a", "b", "c", "d"),
        "set": {"a", "b", "c", "d"},
        "frozenset": frozenset({"a", "b", "c", "d"}),
    }
    db_fresh_tracker = DatabaseInformationFreshnessTracker(db)
    db_fresh = db_fresh_tracker.get_database_freshness()
    if not isinstance(db_fresh, dict): return
    # make database visible
    db_fresh_tracker.set_freshness()
    # testing dict functions
    db["dict"]["a"] = 4
    db_fresh_tracker.update_database_freshness()
    db["dict"].pop("a")
    db_fresh_tracker.update_database_freshness()
    db["dict"]["a"] = 0
    db_fresh_tracker.update_database_freshness()
    # testing list
    db_fresh_tracker.set_freshness("list", 1, value=0)
    db_fresh_tracker.set_freshness("list", 2, value=0)
    db["list"].pop(2)
    db_fresh_tracker.update_database_freshness()
    db["list"].insert(2, "c")
    db_fresh_tracker.update_database_freshness()
    # testing tuple
    db_fresh_tracker.set_freshness("tuple", 3, value=0)
    db["tuple"] = ("b", "d", "e")
    db_fresh_tracker.update_database_freshness()
    db_fresh_tracker.set_freshness("tuple", 0, value=0)
    db["tuple"] = ("a", "b", "c", "d", "e")
    db_fresh_tracker.update_database_freshness()
    db["tuple"] = ("a", "b", "c", "d")
    db_fresh_tracker.update_database_freshness()
    # testing set
    db_fresh_tracker.set_freshness("set", "b", value=0)
    db_fresh_tracker.set_freshness("set", "c", value=0)
    db["set"].remove("c")
    db["set"].remove("a")
    db_fresh_tracker.update_database_freshness()
    db["set"].add("c")
    db["set"].add("a")
    db_fresh_tracker.update_database_freshness()
    # testing frozenset
    db_fresh_tracker.set_freshness("frozenset", "b", value=0)
    db_fresh_tracker.set_freshness("frozenset", "a", value=0)
    db["frozenset"] = frozenset({"b", "d"})
    db_fresh_tracker.update_database_freshness()
    db["frozenset"] = frozenset({"a", "b", "c", "d"})
    db_fresh_tracker.update_database_freshness()
    # final elements that should be visibile
    db_fresh_tracker.set_freshness("dict", "b", value=0)
    db_fresh_tracker.set_freshness("dict", "c", value=0)
    db_fresh_tracker.set_freshness("dict", "d", value=0)
    db_fresh_tracker.set_freshness("list", 0, value=0)
    db_fresh_tracker.set_freshness("list", 3, value=0)
    db_fresh_tracker.set_freshness("tuple", 1, value=0)
    db_fresh_tracker.set_freshness("tuple", 3, value=0)
    db_fresh_tracker.set_freshness("set", "d", value=0)
    db_fresh_tracker.set_freshness("frozenset", "d", value=0)
    # final assertion
    # from env.helpers import get_dict_str
    # print(get_dict_str(db_fresh))
    db_fresh_copy = db_fresh_tracker.construct_database_freshness(db)
    assert db_fresh_tracker.get_database_freshness() == db_fresh_copy, "freshness database does not match"

def evaluator_testing():
    test_information_visibility_functionality()

def test_domainbase_dependency_wrapper_runs_and_logs():
    domain = DummyDomain()
    assert domain.update_item(username="ghost", threshold=7) is False
    assert domain.update_item(username="alice", threshold=7) is True
    assert domain.accounts["alice"]["value"] == 7
    assert len(domain.evaluation_get_function_log()) == 1
    assert domain.domain_freshness_custom_updater.calls == ["alice"]
    assert domain.domain_freshness_manager.calls == ["alice"]

def test_domainbase_autowraps_undecorated_actions():
    domain = DummyDomain()
    assert domain.simple(max_count=1) is True
    assert domain.simple(max_count=0) is False

def test_domainbase_evaluation_accessors():
    domain = DummyDomain()
    assert domain.evaluation_get_domain_system() is domain
    assert domain.evaluation_get_dependency_evaluator() is domain.domain_dep
    assert domain.evaluation_get_innate_state_tracker() is domain.innate_state_tracker

@pytest.mark.parametrize(
    "dep, action_deps, action_str, action_args, ans",
    [
        (None, action_dependencies, "foo", {"a": True}, True),
        (True, action_dependencies, "foo", {"a": True}, True),
        (False, action_dependencies, "foo", {"a": True}, False),
        (("single", "constr_a", {"a": "a"}), action_dependencies, "foo", {"a": True}, True),
        (("single", "constr_a", {"a": "a"}), action_dependencies, "foo", {"a": False}, False),
    ],
)
def test_simple_dependency_evaluation(
    dep_eval_factory,
    dep: Dep,
    action_deps: dict[str, Dep],
    action_str: str,
    action_args: dict[str, Any],
    ans: bool,
):
    action_deps[action_str] = dep
    d, dst, de = dep_eval_factory(action_deps)
    tst = de.process(action_str, **action_args)
    msg = f"Test result {tst=} doesn't match {ans=}.\n{action_str=}\n{action_args=}\n{action_deps[action_str]=}"
    assert tst == ans, msg

def test_dependency_evaluator_optional_mapping_defaults_missing_value_to_none(dep_eval_factory):
    action_deps = {
        "foo": ("single", "value_is_none", {"value": "optional missing_value"}),
    }
    _, _, de = dep_eval_factory(action_deps)
    assert de.process("foo") is True
def test_dependency_evaluator_required_mapping_stays_strict(dep_eval_factory):
    action_deps = {
        "foo": ("single", "value_is_none", {"value": "missing_value"}),
    }
    _, _, de = dep_eval_factory(action_deps)
    with pytest.raises(KeyError):
        de.process("foo")
def test_dependency_evaluator_value_literal_mapping_still_works(dep_eval_factory):
    action_deps = {
        "foo": ("single", "constr_a", {"a": "value True"}),
    }
    _, _, de = dep_eval_factory(action_deps)
    assert de.process("foo") is True
def test_dependency_evaluator_verify_optional_mapping_defaults_missing_value_to_none(dep_eval_factory):
    action_deps = {
        "foo": ("single", "value_is_none", {"value": "optional missing_value"}),
    }
    domain, state_tracker, _ = dep_eval_factory(action_deps)
    de_verify = DependencyEvaluatorVerify(action_deps, domain, state_tracker)
    assert de_verify.process("foo") == (True, True)


@pytest.mark.parametrize(
    ("constraint_name", "expected_result"),
    [
        ("ready not later", False),
        ("not ready not later", True),
    ],
)
def test_dependency_evaluator_verify_uses_only_leading_not_for_live_results(
    constraint_name,
    expected_result,
):
    state_tracker = SimpleNamespace()
    setattr(state_tracker, "ready not later", lambda id: False)
    dependency: Dep = ("single", constraint_name, {"id": "id"})
    evaluator = DependencyEvaluatorVerify(
        {"target": dependency},
        domain=None,
        state_tracker=state_tracker,
        constraint_values={
            ("single", "ready not later", ("id", "id")): 1
        },
        constraint_key_canonicalizer=canonical_dependency_identity,
    )

    assert evaluator.process("target", id="A1") == (expected_result, False)


@pytest.mark.parametrize(
    ("constraint_name", "expected_result"),
    [
        ("ready not later", False),
        ("not ready not later", True),
    ],
)
def test_dependency_enhanced_composite_uses_only_leading_not_for_bookkeeping(
    dep_eval_enhanced_factory,
    constraint_name,
    expected_result,
):
    dependency: Dep = (
        "and",
        [("single", constraint_name, {"id": "id"})],
    )
    _domain, state_tracker, _process, evaluator = dep_eval_enhanced_factory(
        {"target": dependency},
        {},
    )
    setattr(state_tracker, "ready not later", lambda id: False)

    result, _info_result, constraint_results = evaluator.enhanced_process(
        "target",
        disable_addons=6,
        id="A1",
    )

    assert result is expected_result
    assert ("single", "ready not later", ("id", "id")) in constraint_results
@pytest.mark.parametrize(
    "dep, pro, action_deps, constr_pros, action_str, constr_str, action_args, call_internal_a, ans_con, ans_inf",
    [
        (None, None, action_dependencies, constraint_processes, "foo", "constr_a", {"a": True}, False, True, True),
        (True, None, action_dependencies, constraint_processes, "foo", "constr_a", {"a": True}, False, True, True),
        (False, None, action_dependencies, constraint_processes, "foo", "constr_a", {"a": True}, False, False, True),
        (("single", "constr_a", {"a": "a"}), None, action_dependencies, constraint_processes, "foo", "constr_a", {"a": True}, False, True, True),
        (("single", "constr_a", {"a": "a"}), None, action_dependencies, constraint_processes, "foo", "constr_a", {"a": False}, False, False, True),
        (("single", "constr_a", {"a": "a"}), ("single", "internal_a", {"a": "a"}), action_dependencies, constraint_processes, "foo", "constr_a", {"a": True}, True, True, True),
        (("single", "constr_a", {"a": "a"}), ("single", "internal_a", {"a": "a"}), action_dependencies, constraint_processes, "foo", "constr_a", {"a": True}, False, True, False),
    ],
)
def test_simple_dependency_enhanced_evaluation(
    dep_eval_enhanced_factory,
    dep: Dep,
    pro: Pro,
    action_deps: dict[str, Dep],
    constr_pros: dict[str, Pro],
    action_str: str,
    constr_str: str,
    action_args: dict[str, Any],
    call_internal_a: bool,
    ans_con: bool, # constraint results
    ans_inf: bool, # information results
):
    action_deps[action_str] = dep
    constr_pros[constr_str] = pro
    d, dst, pe, dee = dep_eval_enhanced_factory(action_deps, constr_pros)
    if call_internal_a:
        d.internal_a(action_args["a"])
        pe.update_resvalid(d)
    res_con, res_inf, constr_results = dee.enhanced_process(action_str, **action_args)
    msg = ""
    if res_con != ans_con:
        msg += f"Constraint results don't match: {res_con=} {ans_con=}."
        msg += f"\n{action_str=}\n{action_args=}\n{action_deps[action_str]=}"
    if res_inf != ans_inf:
        msg += f"Information results don't match: {res_inf=} {ans_inf=}."
        msg += f"\n{constr_str=}\n{action_args=}\n{constr_pros[constr_str]=}"
    assert res_con == ans_con and res_inf == ans_inf, msg

def test_dependency_enhanced_evaluator_optional_mapping_defaults_missing_value_to_none(dep_eval_enhanced_factory):
    action_deps = {
        "foo": ("single", "value_is_none", {"value": "optional missing_value"}),
    }
    constr_pros = {"value_is_none": None}
    _, _, _, dee = dep_eval_enhanced_factory(action_deps, constr_pros)
    res_con, res_inf, _ = dee.enhanced_process("foo")
    assert (res_con, res_inf) == (True, True)
