import pytest

from env.helpers import hashable_dep
from env.gen_helpers.task_permutation import (
    ActionSequenceSelector,
    check_xor_xnor,
    get_dep_perms,
    get_failed_subtree,
    get_generation_facing_task_perm,
)


def _s(name: str, params=None):
    return ("single", name, params)


def _not_s(name: str, params=None):
    return ("single", f"not {name}", params)


def _and(*deps):
    return ("and", list(deps))


def _or(*deps):
    return ("or", list(deps))


def _chain(*deps):
    return ("chain", list(deps))


def _gate(*deps):
    return ("gate", list(deps))


def _perm(**results: int):
    return {hashable_dep(_s(name)): value for name, value in results.items()}


def _single_key(name: str, params=None):
    return hashable_dep(("single", name, params))


@pytest.mark.parametrize("params", [{}, [], (), None])
def test_parameterless_dependency_aliases_use_canonical_task_permutation_key(params):
    dep = ("single", "ready", params)
    canonical_task_perm = {("single", "ready", None): 0}

    assert get_failed_subtree(dep, canonical_task_perm) == dep
    assert get_generation_facing_task_perm(dep, canonical_task_perm) == canonical_task_perm


def test_nonempty_dependency_mapping_uses_its_exact_canonical_key():
    dep = ("single", "ready", {"region": "source_region"})
    canonical_key = ("single", "ready", ("region", "source_region"))
    task_perm = {
        canonical_key: 1,
        ("single", "ready", None): 0,
    }

    assert get_failed_subtree(dep, task_perm) is None
    assert get_generation_facing_task_perm(dep, task_perm) == {canonical_key: 1}


@pytest.mark.parametrize("params", [["region"], {1: "source_region"}])
@pytest.mark.parametrize(
    "consumer",
    [get_failed_subtree, get_generation_facing_task_perm],
)
def test_task_permutation_consumers_reject_malformed_parameter_aliases(params, consumer):
    dep = ("single", "ready", params)

    with pytest.raises((TypeError, ValueError)):
        consumer(dep, {("single", "ready", None): 1})


@pytest.mark.parametrize("params", [None, {}, [], ()])
def test_get_dep_perms_round_trips_parameterless_aliases_through_consumers(params):
    dep = _s("ready", params)
    canonical_key = ("single", "ready", None)

    permutations = get_dep_perms(dep)

    assert permutations == {
        True: {canonical_key: [1]},
        False: {canonical_key: [0]},
    }
    for expected_success, base_result in ((True, 1), (False, 0)):
        task_perm = {canonical_key: base_result}
        assert (get_failed_subtree(dep, task_perm) is None) is expected_success
        assert get_generation_facing_task_perm(dep, task_perm) == task_perm


def test_get_dep_perms_round_trips_exact_nonempty_mapping_through_consumers():
    dep = _s("ready", {"region": "source_region", "account": "source_account"})
    canonical_key = (
        "single",
        "ready",
        ("account", "source_account", "region", "source_region"),
    )

    permutations = get_dep_perms(dep)

    assert permutations == {
        True: {canonical_key: [1]},
        False: {canonical_key: [0]},
    }
    assert get_failed_subtree(dep, {canonical_key: 1}) is None
    assert get_generation_facing_task_perm(dep, {canonical_key: 1}) == {
        canonical_key: 1,
    }


@pytest.mark.parametrize("params", [["region"], {1: "source_region"}])
def test_get_dep_perms_rejects_malformed_parameter_aliases(params):
    with pytest.raises((TypeError, ValueError)):
        get_dep_perms(_s("ready", params))


@pytest.mark.parametrize(
    ("dep", "canonical_key", "success_base_result"),
    [
        pytest.param(_not_s("ready", {}), ("single", "ready", None), 0, id="leading-not"),
        pytest.param(
            _s("ready not later", {}),
            ("single", "ready not later", None),
            1,
            id="internal-not",
        ),
    ],
)
def test_get_dep_perms_uses_only_anchored_leading_not_for_polarity(
    dep,
    canonical_key,
    success_base_result,
):
    permutations = get_dep_perms(dep)
    failure_base_result = int(not success_base_result)

    assert permutations == {
        True: {canonical_key: [success_base_result]},
        False: {canonical_key: [failure_base_result]},
    }
    assert get_failed_subtree(dep, {canonical_key: success_base_result}) is None
    assert get_failed_subtree(dep, {canonical_key: failure_base_result}) == dep


def test_xor_detection_uses_canonical_parameter_and_anchored_polarity_identity():
    dep = _or(
        _and(_s("ready not later", {}), _s("available", [])),
        _and(_not_s("ready not later", None), _not_s("available", ())),
    )

    assert check_xor_xnor(dep) is True


def test_semantic_units_use_recursive_canonical_dependency_identity():
    dependency = _and(_s("ready", {}), _s("available", None))
    equivalent_reordered_unit = _and(_s("available", []), _s("ready", ()))

    selector = ActionSequenceSelector(
        {"sample_action": [dependency]},
        None,
        semantic_constraint_groups={
            "availability": {"sample_action": equivalent_reordered_unit},
        },
        action_selection_units={"sample_action": [dependency]},
    )

    assert selector.semantic_constraint_groups == {
        "availability": {
            "sample_action": (
                (
                    "and",
                    (
                        ("single", "available", None),
                        ("single", "ready", None),
                    ),
                ),
            ),
        },
    }
    assert selector.action_dependency_group_presence == {
        "sample_action": {0: {"availability": True}},
    }


@pytest.mark.parametrize("params", [None, {}, [], ()])
def test_direct_parameterless_semantic_and_action_selection_units_are_canonical(params):
    dependency = _s("ready", None)
    direct_unit = _s("ready", params)

    selector = ActionSequenceSelector(
        {"sample_action": [dependency]},
        None,
        semantic_constraint_groups={
            "readiness": {"sample_action": direct_unit},
        },
        action_selection_units={"sample_action": [direct_unit]},
    )

    canonical_key = ("single", "ready", None)
    assert selector.action_selection_units == {"sample_action": {canonical_key}}
    assert selector.semantic_constraint_groups == {
        "readiness": {"sample_action": (canonical_key,)},
    }


def test_direct_mapped_semantic_and_action_selection_units_preserve_exact_identity():
    dependency = _s(
        "ready",
        {"region": "source_region", "account": "source_account"},
    )

    selector = ActionSequenceSelector(
        {"sample_action": [dependency]},
        None,
        semantic_constraint_groups={
            "readiness": {"sample_action": dependency},
        },
        action_selection_units={"sample_action": [dependency]},
    )

    canonical_key = (
        "single",
        "ready",
        ("account", "source_account", "region", "source_region"),
    )
    assert selector.action_selection_units == {"sample_action": {canonical_key}}
    assert selector.semantic_constraint_groups == {
        "readiness": {"sample_action": (canonical_key,)},
    }


@pytest.mark.parametrize("params", [["region"], {1: "source_region"}, {"region": ["nested"]}])
@pytest.mark.parametrize("unit_source", ["action-selection", "semantic-group"])
def test_direct_semantic_unit_normalization_rejects_malformed_parameters(
    params,
    unit_source,
):
    dependency = _s("ready", None)
    malformed_unit = _s("ready", params)

    with pytest.raises((TypeError, ValueError)):
        if unit_source == "action-selection":
            ActionSequenceSelector(
                {"sample_action": [dependency]},
                None,
                action_selection_units={"sample_action": [malformed_unit]},
            )
        else:
            ActionSequenceSelector(
                {"sample_action": [dependency]},
                None,
                semantic_constraint_groups={
                    "readiness": {"sample_action": malformed_unit},
                },
            )


@pytest.mark.parametrize(
    ("dep", "perm_kwargs", "expected"),
    [
        pytest.param(_s("a"), {"a": 0}, _s("a"), id="single-failure"),
        pytest.param(_s("a"), {"a": 1}, None, id="single-success"),
        pytest.param(_not_s("a"), {"a": 0}, None, id="negated-single-success"),
        pytest.param(_not_s("a"), {"a": 1}, _not_s("a"), id="negated-single-failure"),
        pytest.param(
            _and(_s("a"), _s("b"), _s("c")), 
            {"a": 1, "b": 0, "c": 1}, _s("b"), 
            id="and-one-failure"
        ),
        pytest.param(
            _and(_s("a"), _s("b"), _s("c")),
            {"a": 0, "b": 0, "c": 1},
            _and(_s("a"), _s("b")),
            id="and-multi-failure",
        ),
        pytest.param(
            _or(_s("a"), _s("b"), _s("c")),
            {"a": 0, "b": 0, "c": 0},
            _or(_s("a"), _s("b"), _s("c")),
            id="or-all-fail",
        ),
        pytest.param(
            _or(_s("a"), _s("b"), _s("c")), 
            {"a": 0, "b": 1, "c": 1}, 
            None, 
            id="or-success"
        ),
        pytest.param(
            _chain(_s("a"), _s("b"), _s("c")), 
            {"a": 1, "b": 0, "c": 0}, _s("b"), 
            id="chain-middle-failure"
        ),
        pytest.param(
            _chain(_s("a"), _s("b"), _s("c")), 
            {"a": 0, "b": 0, "c": 0}, 
            _s("a"), 
            id="chain-first-failure"
        ),
        pytest.param(
            _gate(_s("a"), _s("b"), _s("c")),
            {"a": 0, "b": 0, "c": 0},
            _gate(_s("a"), _s("b"), _s("c")),
            id="gate-all-fail",
        ),
        pytest.param(
            _gate(_s("a"), _s("b"), _s("c")), 
            {"a": 0, "b": 0, "c": 1}, 
            None, 
            id="gate-success"
        ),
    ],
)
def test_get_failed_subtree_core_cases(dep, perm_kwargs, expected):
    assert get_failed_subtree(dep, _perm(**perm_kwargs)) == expected

def test_get_failed_subtree_handles_nested_and_or():
    dep = _and(_s("a"), _or(_s("b"), _s("c")), _s("d"))
    assert get_failed_subtree(dep, _perm(a=1, b=0, c=0, d=1)) == _or(_s("b"), _s("c"))    
    assert get_failed_subtree(dep, _perm(a=0, b=0, c=0, d=1)) == _and(_s("a"), _or(_s("b"), _s("c")))

@pytest.mark.parametrize(
    ("dep", "perm_kwargs", "expected"),
    [
        pytest.param(_and(_not_s("a"), _s("b")), {"a": 1, "b": 1}, _not_s("a"), id="negated-in-and"),
        pytest.param(_or(_not_s("a"), _s("b")), {"a": 1, "b": 0}, _or(_not_s("a"), _s("b")), id="negated-in-or"),
    ],
)
def test_get_failed_subtree_negated_composites(dep, perm_kwargs, expected):
    assert get_failed_subtree(dep, _perm(**perm_kwargs)) == expected

def test_get_failed_subtree_handles_chain_with_nested_or():
    dep = _chain(_s("a"), _or(_s("b"), _s("c")), _s("d"))
    assert get_failed_subtree(dep, _perm(a=1, b=0, c=0, d=0)) == _or(_s("b"), _s("c"))

def test_get_failed_subtree_handles_gate_with_nested_and_single_failure():
    dep = _gate(_s("a"), _and(_s("b"), _s("c")), _s("d"))
    assert get_failed_subtree(dep, _perm(a=0, b=0, c=1, d=0)) == _gate(_s("a"), _s("b"), _s("d"))

def test_get_failed_subtree_handles_gate_with_nested_and_multi_failure():
    dep = _gate(_s("a"), _and(_s("b"), _s("c")), _s("d"))
    assert get_failed_subtree(dep, _perm(a=0, b=0, c=0, d=0)) == _gate(_s("a"), _and(_s("b"), _s("c")), _s("d"))

def test_get_failed_subtree_handles_chain_gate_and_or_composition():
    dep = _chain(
            _s("a"), 
            _gate(
                _s("b"), 
                _or(
                    _s("c"), 
                    _s("d")
                ),
                _s("e")
                ), 
            _and(
                _s("f"), 
                _s("g")
            )
        )
    assert get_failed_subtree(dep, _perm(a=0, b=0, c=0, d=0, e=0, f=0, g=0)) == _s("a")
    assert get_failed_subtree(dep, _perm(a=1, b=0, c=0, d=0, e=0, f=0, g=0)) == _gate(_s("b"), _or(_s("c"), _s("d")), _s("e"))
    assert get_failed_subtree(dep, _perm(a=1, b=1, c=1, d=0, e=1, f=0, g=1)) == _s("f")


def test_generation_facing_task_perm_omits_chain_descendants_without_changing_raw_permutation():
    dep = _chain(_s("a"), _s("b"), _s("c"))
    raw_task = _perm(a=0, b=0, c=0)

    assert get_generation_facing_task_perm(dep, raw_task) == _perm(a=0)
    assert raw_task == _perm(a=0, b=0, c=0)

    perms = get_dep_perms(dep)
    raw_perm_tuples = {
        tuple(tasks[key][index] for key in sorted(tasks))
        for tasks in perms.values()
        for index in range(len(next(iter(tasks.values()))))
    }
    key_order = sorted(perms[False])
    forced_false_after_first_chain_failure = tuple(raw_task[key] for key in key_order)
    assert forced_false_after_first_chain_failure in raw_perm_tuples


def test_generation_facing_task_perm_omits_gate_descendants_without_changing_raw_permutation():
    dep = _gate(_s("a"), _s("b"), _s("c"))
    raw_task = _perm(a=1, b=1, c=1)

    assert get_generation_facing_task_perm(dep, raw_task) == _perm(a=1)
    assert raw_task == _perm(a=1, b=1, c=1)


def test_generation_facing_task_perm_handles_nested_chain_gate_recursively():
    dep = _chain(_s("a"), _gate(_s("b"), _s("c"), _s("d")), _s("e"))

    assert get_generation_facing_task_perm(dep, _perm(a=0, b=1, c=1, d=1, e=0)) == _perm(a=0)
    assert get_generation_facing_task_perm(dep, _perm(a=1, b=1, c=1, d=1, e=0)) == _perm(a=1, b=1, e=0)


def test_abcd_missing_account_generation_view_omits_downstream_identity_verification():
    dep = _chain(
        ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
        ("single", "verify_identity_for_account_management", {"real_name": "real_name", "account_id": "account_id"}),
    )
    pull_up_key = _single_key("pull_up_account", {"real_name": "real_name", "account_id": "account_id"})
    identity_key = _single_key(
        "verify_identity_for_account_management",
        {"real_name": "real_name", "account_id": "account_id"},
    )
    raw_task = {
        pull_up_key: 0,
        identity_key: 0,
    }

    generation_view = get_generation_facing_task_perm(dep, raw_task)

    assert pull_up_key in generation_view
    assert identity_key not in generation_view
    assert raw_task[identity_key] == 0
