import json

import pytest

from env.gen_helpers.sequence_identity import (
    build_constraint_result_vector,
    build_sequence_identity,
    canonical_dependency_identity,
    canonical_single_parameters,
    canonicalize_constraint_result_mapping,
    canonicalize_sequence_identity,
    dependency_truth,
    gather_seen_sequence_keys_from_tasks_info,
    validate_unique_sequence_identities,
)
from env.helpers.types import Dep
from env.variables import GEN_KEYS


def test_canonical_dependency_identity_sorts_and_or_children_by_structure():
    dep_a: Dep = ("and", [
        ("single", "b", {"username": "username"}),
        ("single", "a", {"username": "username"}),
    ])
    dep_b: Dep = ("and", [
        ("single", "a", {"username": "username"}),
        ("single", "b", {"username": "username"}),
    ])

    assert canonical_dependency_identity(dep_a) == canonical_dependency_identity(dep_b)


def test_canonical_dependency_identity_preserves_chain_gate_order():
    chain_a: Dep = ("chain", [
        ("single", "a", {"username": "username"}),
        ("single", "b", {"username": "username"}),
    ])
    chain_b: Dep = ("chain", [
        ("single", "b", {"username": "username"}),
        ("single", "a", {"username": "username"}),
    ])

    assert canonical_dependency_identity(chain_a) != canonical_dependency_identity(chain_b)


def test_canonical_dependency_identity_strips_not_from_atomic_name():
    positive: Dep = ("single", "a", {"username": "username"})
    negative: Dep = ("single", "not a", {"username": "username"})

    assert canonical_dependency_identity(positive) == canonical_dependency_identity(negative)


@pytest.mark.parametrize("base_result", [0, 1])
def test_dependency_truth_treats_internal_not_as_positive(base_result):
    dependency: Dep = ("single", "ready not later", None)
    base_results = {("single", "ready not later", None): base_result}

    assert dependency_truth(dependency, base_results) is bool(base_result)


@pytest.mark.parametrize("base_result", [0, 1])
def test_dependency_truth_inverts_genuine_leading_not(base_result):
    dependency: Dep = ("single", "not ready", None)
    base_results = {("single", "ready", None): base_result}

    assert dependency_truth(dependency, base_results) is (not bool(base_result))


def test_canonical_dependency_identity_equates_only_parameterless_single_forms():
    parameterless_null: Dep = ("single", "ready", None)
    parameterless_tuple = ("single", "ready", ())
    first_mapping: Dep = ("single", "ready", {"account_id": "account_id"})
    second_mapping: Dep = ("single", "ready", {"account_id": "other_account_id"})

    assert canonical_dependency_identity(parameterless_null) == (
        "single",
        "ready",
        None,
    )
    assert canonical_dependency_identity(parameterless_tuple) == (
        "single",
        "ready",
        None,
    )
    assert canonical_dependency_identity(first_mapping) != canonical_dependency_identity(
        second_mapping
    )


def _parameter_representation(representation, pairs):
    if representation == "dict":
        return dict(pairs)
    if representation == "flat_tuple":
        return tuple(part for pair in pairs for part in pair)
    if representation == "flat_list":
        return [part for pair in pairs for part in pair]
    return json.loads(json.dumps(pairs))


@pytest.mark.parametrize(
    "representation",
    ["dict", "flat_tuple", "flat_list", "serialized_pairs"],
)
def test_canonical_single_parameters_preserves_valid_string_mappings(
    representation,
):
    params = _parameter_representation(
        representation,
        [("region", "source_region"), ("account_id", "source_account_id")],
    )

    assert canonical_single_parameters(params) == (
        "account_id",
        "source_account_id",
        "region",
        "source_region",
    )


@pytest.mark.parametrize("params", [None, (), [], {}])
def test_canonical_single_parameters_preserves_no_binding_aliases(params):
    assert canonical_single_parameters(params) is None


@pytest.mark.parametrize(
    ("invalid_key", "invalid_value"),
    [
        (True, "value"),
        (1, "value"),
        (1.5, "value"),
        (None, "value"),
        (("nested",), "value"),
        ("key", True),
        ("key", 1),
        ("key", 1.5),
        ("key", None),
        ("key", ("nested",)),
        ("key", ["nested"]),
        ("key", {"nested": "value"}),
    ],
)
@pytest.mark.parametrize(
    "representation",
    ["dict", "flat_tuple", "flat_list", "serialized_pairs"],
)
def test_canonical_single_parameters_rejects_non_string_mapping_parts(
    representation,
    invalid_key,
    invalid_value,
):
    params = _parameter_representation(
        representation, [(invalid_key, invalid_value)]
    )

    with pytest.raises(ValueError, match="string key/value"):
        canonical_single_parameters(params)


@pytest.mark.parametrize(
    "representation",
    ["dict", "flat_tuple", "flat_list", "serialized_pairs"],
)
def test_canonical_single_parameters_rejects_true_integer_alias_pair(
    representation,
):
    params = _parameter_representation(
        representation, [(True, "boolean"), (1, "integer")]
    )

    with pytest.raises(ValueError, match="string key/value"):
        canonical_single_parameters(params)


@pytest.mark.parametrize(
    "canonicalizer",
    [canonicalize_constraint_result_mapping, build_constraint_result_vector],
)
@pytest.mark.parametrize("alias_values", [(0, 1), (1, 1)])
def test_live_constraint_results_reject_duplicate_canonical_aliases(
    canonicalizer, alias_values
):
    task_single = {
        ("single", "ready", None): alias_values[0],
        ("single", "ready", ()): alias_values[1],
    }

    with pytest.raises(ValueError, match="duplicate canonical constraint result key"):
        canonicalizer(task_single)


def test_live_constraint_results_normalize_reordered_flat_hconstr_mapping():
    raw_key = (
        "single",
        "ready",
        ("region", "region", "account_id", "account_id"),
    )
    canonical_key = (
        "single",
        "ready",
        ("account_id", "account_id", "region", "region"),
    )

    assert canonicalize_constraint_result_mapping({raw_key: 1}) == {
        canonical_key: 1
    }
    assert build_constraint_result_vector({raw_key: 1}) == {
        '["single","ready",["account_id","account_id","region","region"]]': 1
    }


@pytest.mark.parametrize(
    "canonicalizer",
    [canonicalize_constraint_result_mapping, build_constraint_result_vector],
)
@pytest.mark.parametrize(
    "flat_parameters",
    [
        ("account_id", "account_id", "orphan"),
        ("account_id", "account_id", "account_id", "account_id"),
        (
            "account_id",
            "account_id",
            "account_id",
            "other_account_id",
        ),
    ],
)
def test_live_constraint_results_reject_corrupt_flat_hconstr_mapping(
    canonicalizer, flat_parameters
):
    with pytest.raises(ValueError):
        canonicalizer({("single", "ready", flat_parameters): 1})


@pytest.mark.parametrize("invalid_value", [0.0, 1.0, -1.0, -2, 2, None])
def test_live_constraint_results_reject_noncanonical_values(invalid_value):
    with pytest.raises(ValueError):
        canonicalize_constraint_result_mapping(
            {("single", "ready", None): invalid_value}
        )


@pytest.mark.parametrize(
    ("raw_value", "canonical_value"),
    [(False, 0), (True, 1), (0, 0), (1, 1), (-1, -1)],
)
def test_live_constraint_results_normalize_bool_int_and_undetermined_sentinel(
    raw_value, canonical_value
):
    canonical = canonicalize_constraint_result_mapping(
        {("single", "ready", None): raw_value}
    )
    value = canonical[("single", "ready", None)]

    assert value == canonical_value
    assert type(value) is int


def test_canonical_dependency_identity_normalizes_nonempty_json_list_of_pairs():
    mapping = {
        "account_id": "account_id",
        "region": "region",
    }
    json_pairs = [
        ["region", "region"],
        ["account_id", "account_id"],
    ]
    different_json_pairs = [
        ["region", "other_region"],
        ["account_id", "account_id"],
    ]

    mapping_identity = canonical_dependency_identity(
        ("single", "ready", mapping)
    )
    json_identity = canonical_dependency_identity(
        ["single", "ready", json_pairs]
    )
    tuple_identity = canonical_dependency_identity(
        (
            "single",
            "ready",
            ("account_id", "account_id", "region", "region"),
        )
    )
    try:
        hash(json_identity)
        is_hashable = True
    except TypeError:
        is_hashable = False

    assert is_hashable
    assert json_identity == mapping_identity == tuple_identity
    assert canonical_dependency_identity(
        ["single", "ready", different_json_pairs]
    ) != mapping_identity


def test_canonical_dependency_identity_normalizes_reordered_flat_mapping_pairs():
    mapping_identity = canonical_dependency_identity(
        (
            "single",
            "ready",
            {"account_id": "account_id", "region": "region"},
        )
    )
    flat_tuple_identity = canonical_dependency_identity(
        (
            "single",
            "ready",
            ("region", "region", "account_id", "account_id"),
        )
    )
    flat_list_identity = canonical_dependency_identity(
        [
            "single",
            "ready",
            ["account_id", "account_id", "region", "region"],
        ]
    )
    pair_list_identity = canonical_dependency_identity(
        [
            "single",
            "ready",
            [["region", "region"], ["account_id", "account_id"]],
        ]
    )

    assert (
        flat_tuple_identity
        == flat_list_identity
        == pair_list_identity
        == mapping_identity
    )


@pytest.mark.parametrize(
    ("flat_parameters", "message"),
    [
        (("account_id", "account_id", "orphan"), "even"),
        (
            ("account_id", "account_id", "account_id", "account_id"),
            "duplicate",
        ),
        (
            ("account_id", "account_id", "account_id", "other_account_id"),
            "duplicate",
        ),
    ],
)
def test_canonical_dependency_identity_rejects_corrupt_flat_mapping(
    flat_parameters, message
):
    with pytest.raises(ValueError, match=message):
        canonical_dependency_identity(("single", "ready", flat_parameters))


def _multi_result_order_aliases():
    first_dependency: Dep = (
        "single",
        "first_constraint",
        {"account_id": "account_id"},
    )
    second_dependency: Dep = (
        "single",
        "second_constraint",
        {"account_id": "account_id"},
    )
    dependency: Dep = ("and", [first_dependency, second_dependency])
    task_single = {
        ("single", "first_constraint", ("account_id", "account_id")): 1,
        ("single", "second_constraint", ("account_id", "account_id")): 0,
    }
    canonical = build_sequence_identity(
        ["foo"], {"foo": dependency}, [task_single], [0]
    )
    reversed_order = json.loads(json.dumps(canonical))
    reversed_order["constraint_results"][0] = dict(
        reversed(list(reversed_order["constraint_results"][0].items()))
    )
    reversed_order["step_keys"][0][3] = list(
        reversed(reversed_order["step_keys"][0][3])
    )
    reversed_order["key"] = json.dumps(
        reversed_order["step_keys"], sort_keys=True, separators=(",", ":")
    )
    return dependency, canonical, reversed_order


def test_canonical_sequence_identity_sorts_multi_result_vector_entries():
    _dependency, canonical, reversed_order = _multi_result_order_aliases()

    assert canonicalize_sequence_identity(reversed_order) == (
        canonicalize_sequence_identity(canonical)
    )


def test_canonical_sequence_identity_accepts_cross_copy_result_order_alias():
    _dependency, canonical, _reversed_order = _multi_result_order_aliases()
    cross_copy_alias = json.loads(json.dumps(canonical))
    cross_copy_alias["step_keys"][0][3] = list(
        reversed(cross_copy_alias["step_keys"][0][3])
    )
    cross_copy_alias["key"] = json.dumps(
        cross_copy_alias["step_keys"], sort_keys=True, separators=(",", ":")
    )

    assert canonicalize_sequence_identity(cross_copy_alias) == (
        canonicalize_sequence_identity(canonical)
    )


@pytest.mark.parametrize(
    "corruption",
    ["value", "key", "vector_count", "atomic_value"],
)
def test_canonical_sequence_identity_rejects_contradictory_result_vectors(
    corruption,
):
    dependency: Dep = ("single", "ready", None)
    result_key = ("single", "ready", None)
    identity = json.loads(
        json.dumps(
            build_sequence_identity(
                ["foo"], {"foo": dependency}, [{result_key: 1}], [1]
            )
        )
    )
    stringified_key = next(iter(identity["constraint_results"][0]))

    if corruption == "value":
        identity["constraint_results"][0][stringified_key] = 0
    elif corruption == "key":
        identity["constraint_results"][0] = {
            '["single","other_ready",null]': 1
        }
    elif corruption == "vector_count":
        identity["constraint_results"] = []
    else:
        identity["constraint_results"][0][stringified_key] = 2
        identity["step_keys"][0][3][0][1] = 2
        identity["key"] = json.dumps(
            identity["step_keys"], sort_keys=True, separators=(",", ":")
        )

    with pytest.raises(ValueError):
        canonicalize_sequence_identity(identity)


def _raw_complete_identity(dependency, vector, result=1):
    step_keys = [
        ["foo", dependency, result, [list(item) for item in vector.items()]]
    ]
    return {
        "key": json.dumps(step_keys, sort_keys=True, separators=(",", ":")),
        "step_keys": step_keys,
        "constraint_results": [dict(vector)],
    }


_INVALID_STEP_VECTOR_CASES = [
    (("single", "ready", None), {}),
    (
        (
            "and",
            [
                ("single", "ready", None),
                ("single", "other_ready", None),
            ],
        ),
        {("single", "ready", None): 1},
    ),
    (
        ("single", "ready", None),
        {
            ("single", "ready", None): 1,
            ("single", "extra_constraint", None): 0,
        },
    ),
    (
        ("single", "ready", None),
        {("single", "wrong_constraint", None): 1},
    ),
]


@pytest.mark.parametrize("dependency,task_single", _INVALID_STEP_VECTOR_CASES)
def test_build_sequence_identity_requires_exact_dependency_leaf_keys(
    dependency, task_single
):
    with pytest.raises(ValueError):
        build_sequence_identity(
            ["foo"], {"foo": dependency}, [task_single], [1]
        )


@pytest.mark.parametrize("dependency,task_single", _INVALID_STEP_VECTOR_CASES)
def test_canonical_sequence_identity_requires_exact_dependency_leaf_keys(
    dependency, task_single
):
    vector = build_constraint_result_vector(task_single)
    identity = _raw_complete_identity(dependency, vector)

    with pytest.raises(ValueError):
        canonicalize_sequence_identity(identity)


def test_sequence_identity_accepts_empty_dependency_with_empty_result_vector():
    built = build_sequence_identity(["foo"], {"foo": None}, [{}], [1])

    assert canonicalize_sequence_identity(built) == built


@pytest.mark.parametrize(
    ("task_perms", "task_results"),
    [
        ([{}], [1, 1]),
        ([{}, {}], [1]),
        ([{}], []),
        ([], [1]),
    ],
)
def test_build_sequence_identity_requires_aligned_step_data_lengths(
    task_perms, task_results
):
    with pytest.raises(
        ValueError, match="sequence identity step data lengths disagree"
    ):
        build_sequence_identity(
            ["foo"],
            {"foo": None},
            task_perms,
            task_results,
        )


def _paired_identity_inputs(
    task_dependency: Dep,
    identity_dependency: Dep,
):
    if (
        not isinstance(identity_dependency, tuple)
        or len(identity_dependency) != 3
        or identity_dependency[0] != "single"
    ):
        raise ValueError("paired identity test fixture requires an atomic dependency")
    identity_constraint = identity_dependency[1]
    task = {
        GEN_KEYS.USER_GOAL_LIST: ["foo"],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [1],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {
            "foo": task_dependency,
            "background": None,
        },
        GEN_KEYS.ACTION_DEPENDENCIES: {
            "foo": task_dependency,
            "background": None,
        },
    }
    task_info = {
        GEN_KEYS.SEQUENCE_IDENTITY: build_sequence_identity(
            ["foo"],
            {"foo": identity_dependency},
            [{("single", identity_constraint, None): 1}],
            [1],
        )
    }
    kwargs = {
        "expected_action_keys": {"foo", "background"},
        "constraint_links": {},
        "constraint_dependencies": {},
        "action_innate_dependencies": {},
        "action_parameters": {"foo": set(), "background": set()},
        "prune_dep": True,
    }
    return task, task_info, kwargs


def test_reconstruct_paired_sequence_identity_accepts_valid_complete_maps():
    import env.gen_helpers.sequence_identity as sequence_identity_module

    dependency: Dep = ("single", "ready", None)
    task, task_info, kwargs = _paired_identity_inputs(dependency, dependency)
    task = json.loads(json.dumps(task))
    task_info = json.loads(json.dumps(task_info))

    identity, enriched = sequence_identity_module.reconstruct_paired_sequence_identity(
        task, task_info, **kwargs
    )

    assert identity == canonicalize_sequence_identity(
        task_info[GEN_KEYS.SEQUENCE_IDENTITY]
    )
    assert set(enriched) == {"foo", "background"}


@pytest.mark.parametrize("malformed_value", [True, 1])
def test_reconstruct_paired_sequence_identity_rejects_nonselected_malformed_parameter(
    malformed_value,
):
    import env.gen_helpers.sequence_identity as sequence_identity_module

    dependency: Dep = ("single", "ready", None)
    task, task_info, kwargs = _paired_identity_inputs(dependency, dependency)
    malformed_dependency = (
        "single",
        "background_ready",
        {"account_id": malformed_value},
    )
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]["background"] = (
        malformed_dependency
    )
    task[GEN_KEYS.ACTION_DEPENDENCIES]["background"] = malformed_dependency
    kwargs["action_parameters"]["background"] = {"account_id"}

    with pytest.raises(ValueError, match="paired sequence identity"):
        sequence_identity_module.reconstruct_paired_sequence_identity(
            task, task_info, **kwargs
        )


def test_reconstruct_paired_sequence_identity_rejects_identity_for_other_task():
    import env.gen_helpers.sequence_identity as sequence_identity_module

    task_dependency: Dep = ("single", "task_ready", None)
    identity_dependency: Dep = ("single", "identity_ready", None)
    task, task_info, kwargs = _paired_identity_inputs(
        task_dependency, identity_dependency
    )

    with pytest.raises(ValueError, match="paired sequence identity"):
        sequence_identity_module.reconstruct_paired_sequence_identity(
            task, task_info, **kwargs
        )


@pytest.mark.parametrize("corruption", ["nested_vector", "invalid_option"])
def test_reconstruct_paired_sequence_identity_normalizes_nested_errors(corruption):
    import env.gen_helpers.sequence_identity as sequence_identity_module

    dependency: Dep = ("single", "ready", None)
    task, task_info, kwargs = _paired_identity_inputs(dependency, dependency)
    identity = json.loads(json.dumps(task_info[GEN_KEYS.SEQUENCE_IDENTITY]))
    if corruption == "nested_vector":
        identity["constraint_results"] = [[]]
    else:
        identity["step_keys"][0][1] = ["invalid_option", []]
        identity["key"] = json.dumps(
            identity["step_keys"], sort_keys=True, separators=(",", ":")
        )
    task_info[GEN_KEYS.SEQUENCE_IDENTITY] = identity

    with pytest.raises(ValueError, match="paired sequence identity"):
        sequence_identity_module.reconstruct_paired_sequence_identity(
            task, task_info, **kwargs
        )


def _boolean_expanded_alias_inputs(
    aliased_action: str,
    original_value: bool,
    stored_alias,
):
    selected_dependency: Dep = (
        original_value
        if aliased_action == "foo"
        else ("single", "ready", None)
    )
    background_dependency: Dep = (
        original_value if aliased_action == "background" else None
    )
    outcome = int(original_value) if aliased_action == "foo" else 1
    identity_dependency: Dep = (
        None if aliased_action == "foo" else selected_dependency
    )
    task_permutation = (
        {}
        if aliased_action == "foo"
        else {("single", "ready", None): 1}
    )
    task = {
        GEN_KEYS.USER_GOAL_LIST: ["foo"],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [outcome],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {
            "foo": selected_dependency,
            "background": background_dependency,
        },
        GEN_KEYS.ACTION_DEPENDENCIES: {
            "foo": selected_dependency,
            "background": background_dependency,
        },
    }
    task[GEN_KEYS.ACTION_DEPENDENCIES][aliased_action] = stored_alias
    task_info = {
        GEN_KEYS.SEQUENCE_IDENTITY: build_sequence_identity(
            ["foo"],
            {"foo": identity_dependency},
            [task_permutation],
            [outcome],
        )
    }
    kwargs = {
        "expected_action_keys": {"foo", "background"},
        "constraint_links": {},
        "constraint_dependencies": {},
        "action_innate_dependencies": {},
        "action_parameters": {"foo": set(), "background": set()},
        "prune_dep": True,
    }
    return task, task_info, kwargs


@pytest.mark.parametrize("aliased_action", ["foo", "background"])
@pytest.mark.parametrize(
    ("original_value", "stored_alias"),
    [(True, 1), (True, 1.0), (False, 0), (False, 0.0)],
)
def test_reconstruct_paired_sequence_identity_rejects_boolean_scalar_aliases(
    aliased_action, original_value, stored_alias
):
    import env.gen_helpers.sequence_identity as sequence_identity_module

    task, task_info, kwargs = _boolean_expanded_alias_inputs(
        aliased_action, original_value, stored_alias
    )

    with pytest.raises(ValueError, match="paired sequence identity"):
        sequence_identity_module.reconstruct_paired_sequence_identity(
            task, task_info, **kwargs
        )


def test_reconstruct_paired_sequence_identity_normalizes_recursion_error(monkeypatch):
    import env.gen_helpers.sequence_identity as sequence_identity_module

    dependency: Dep = ("single", "ready", None)
    task, task_info, kwargs = _paired_identity_inputs(dependency, dependency)

    def fail_recursive_interpretation(*_args, **_kwargs):
        raise RecursionError("defensive recursion limit")

    monkeypatch.setattr(
        sequence_identity_module,
        "expand_action_dependencies_for_persistence",
        fail_recursive_interpretation,
    )

    with pytest.raises(ValueError, match="paired sequence identity"):
        sequence_identity_module.reconstruct_paired_sequence_identity(
            task, task_info, **kwargs
        )


@pytest.mark.parametrize("location", ["top_level", "embedded"])
@pytest.mark.parametrize("float_value", [0.0, 1.0])
def test_canonical_sequence_identity_rejects_float_constraint_result_alias(
    location, float_value
):
    stringified_key = '["single","ready",null]'
    identity = _raw_complete_identity(
        ["single", "ready", None],
        {stringified_key: int(float_value)},
        int(float_value),
    )
    if location == "top_level":
        identity["constraint_results"][0][stringified_key] = float_value
    else:
        identity["step_keys"][0][3][0][1] = float_value
        identity["key"] = json.dumps(
            identity["step_keys"], sort_keys=True, separators=(",", ":")
        )

    with pytest.raises(ValueError):
        canonicalize_sequence_identity(identity)


@pytest.mark.parametrize("float_result", [0.0, 1.0])
def test_canonical_sequence_identity_rejects_float_step_outcome(float_result):
    identity = _raw_complete_identity(
        ["single", "ready", None],
        {'["single","ready",null]': int(float_result)},
        float_result,
    )

    with pytest.raises(ValueError):
        canonicalize_sequence_identity(identity)


@pytest.mark.parametrize("atomic_value", [False, True, 0, 1])
def test_sequence_identity_normalizes_boolean_and_integer_atomic_values(
    atomic_value,
):
    result_key = ("single", "ready", None)
    built = build_sequence_identity(
        ["foo"],
        {"foo": ("single", "ready", None)},
        [{result_key: atomic_value}],
        [atomic_value],
    )
    canonical = canonicalize_sequence_identity(built)
    normalized = int(atomic_value)

    assert canonical["constraint_results"] == [
        {'["single","ready",null]': normalized}
    ]
    assert canonical["step_keys"][0][2] == normalized
    assert type(canonical["step_keys"][0][2]) is int


@pytest.mark.parametrize(
    "raw_key",
    [
        '["single","ready",["account_id",1]]',
        '["single","ready",[["account_id"],"account_id"]]',
    ],
)
def test_canonical_sequence_identity_rejects_malformed_hconstr_parameter_parts(
    raw_key,
):
    identity = _raw_complete_identity(
        ["single", "ready", {"account_id": "account_id"}],
        {raw_key: 1},
    )

    with pytest.raises(ValueError):
        canonicalize_sequence_identity(identity)


def test_validate_unique_sequence_identities_rejects_result_order_alias():
    _dependency, canonical, reversed_order = _multi_result_order_aliases()

    with pytest.raises(ValueError, match="duplicate sequence identity.*0.*1"):
        validate_unique_sequence_identities(
            {"0": canonical, "1": reversed_order}
        )


def test_canonical_dependency_identity_normalizes_nested_parameterless_nodes():
    null_nested: Dep = (
        "and",
        [
            ("single", "outer", {"account_id": "account_id"}),
            ("or", [("single", "ready", None)]),
        ],
    )
    tuple_nested = (
        "and",
        [
            ("single", "outer", {"account_id": "account_id"}),
            ("or", [("single", "ready", ())]),
        ],
    )

    assert canonical_dependency_identity(null_nested) == canonical_dependency_identity(
        tuple_nested
    )


def test_dmv_update_test_status_identity_keeps_nested_test_scheduled_structure():
    complete: Dep = (
        "and",
        [
            ("single", "logged_in_user", {"username": "username"}),
            (
                "and",
                [
                    ("single", "test_scheduled", None),
                    ("single", "internal_valid_test_type", None),
                ],
            ),
            ("single", "not internal_has_dl", {"username": "username"}),
        ],
    )
    missing_test_scheduled: Dep = (
        "and",
        [
            ("single", "logged_in_user", {"username": "username"}),
            ("and", [("single", "internal_valid_test_type", ())]),
            ("single", "not internal_has_dl", {"username": "username"}),
        ],
    )
    complete_results = {
        ("single", "logged_in_user", ("username", "username")): 1,
        ("single", "test_scheduled", None): 1,
        ("single", "internal_valid_test_type", None): 1,
        ("single", "internal_has_dl", ("username", "username")): 0,
    }
    incomplete_results = dict(complete_results)
    incomplete_results.pop(("single", "test_scheduled", None))

    complete_identity = build_sequence_identity(
        ["update_test_status"],
        {"update_test_status": complete},
        [complete_results],
        [1],
    )
    incomplete_identity = build_sequence_identity(
        ["update_test_status"],
        {"update_test_status": missing_test_scheduled},
        [incomplete_results],
        [1],
    )

    assert complete_identity["key"] != incomplete_identity["key"]


def test_build_sequence_identity_distinguishes_ordered_actions():
    deps: dict[str, Dep] = {
        "foo": ("single", "a", {"username": "username"}),
        "bar": ("single", "c", {"username": "username"}),
    }
    task_perms = [
        {("single", "a", ("username", "username")): 1},
        {("single", "c", ("username", "username")): 1},
    ]

    foo_bar = build_sequence_identity(["foo", "bar"], deps, task_perms, [1, 1])
    bar_foo = build_sequence_identity(
        ["bar", "foo"],
        deps,
        list(reversed(task_perms)),
        [1, 1],
    )

    assert foo_bar["key"] != bar_foo["key"]


def test_build_sequence_identity_ignores_concrete_bindings():
    deps: dict[str, Dep] = {"foo": ("single", "a", {"username": "username"})}
    task_perms = [{("single", "a", ("username", "username")): 1}]

    first = build_sequence_identity(["foo"], deps, task_perms, [1])
    second = build_sequence_identity(["foo"], deps, task_perms, [1])

    assert first["key"] == second["key"]


def test_build_sequence_identity_distinguishes_action_outcome():
    deps: dict[str, Dep] = {"foo": ("single", "a", {"username": "username"})}
    task_perms = [{("single", "a", ("username", "username")): 1}]

    success = build_sequence_identity(["foo"], deps, task_perms, [1])
    failure = build_sequence_identity(["foo"], deps, task_perms, [0])

    assert success["key"] != failure["key"]


def test_build_sequence_identity_distinguishes_raw_constraint_permutation():
    deps: dict[str, Dep] = {"foo": ("single", "a", {"username": "username"})}

    true_perm = build_sequence_identity(
        ["foo"],
        deps,
        [{("single", "a", ("username", "username")): 1}],
        [1],
    )
    false_perm = build_sequence_identity(
        ["foo"],
        deps,
        [{("single", "a", ("username", "username")): 0}],
        [1],
    )

    assert true_perm["key"] != false_perm["key"]


def test_build_sequence_identity_uses_placeholder_structure_not_unhashable_concrete_values():
    deps: dict[str, Dep] = {
        "cancel_reservation": (
            "single",
            "slots_reserved",
            {
                "username": "username",
                "room_id": "room_id",
                "resv_date": "resv_date",
                "slots": "slots",
            },
        )
    }
    task_perms = [
        {
            (
                "single",
                "slots_reserved",
                (
                    "resv_date",
                    "resv_date",
                    "room_id",
                    "room_id",
                    "slots",
                    "slots",
                    "username",
                    "username",
                ),
            ): 1
        }
    ]

    identity = build_sequence_identity(["cancel_reservation"], deps, task_perms, [1])

    assert identity["constraint_results"]


def test_validate_unique_sequence_identities_rejects_run_wide_duplicate():
    deps: dict[str, Dep] = {"foo": ("single", "a", {"username": "username"})}
    task_perms = [{("single", "a", ("username", "username")): 1}]
    first = build_sequence_identity(["foo"], deps, task_perms, [1])
    duplicate = build_sequence_identity(["foo"], deps, task_perms, [1])

    with pytest.raises(ValueError, match="duplicate sequence identity.*0.*1"):
        validate_unique_sequence_identities({"0": first, "1": duplicate})


def test_validate_unique_sequence_identities_rejects_parameterless_json_alias():
    dependency: Dep = ("single", "parameterless_constraint", None)
    canonical_result_key = ("single", "parameterless_constraint", None)
    canonical = build_sequence_identity(
        ["foo"], {"foo": dependency}, [{canonical_result_key: 1}], [1]
    )
    historical = json.loads(json.dumps(canonical))
    json_result_key = '["single","parameterless_constraint",[]]'
    historical["step_keys"][0][1] = ["single", "parameterless_constraint", []]
    historical["step_keys"][0][3] = [[json_result_key, 1]]
    historical["constraint_results"][0] = {json_result_key: 1}
    historical["key"] = json.dumps(
        historical["step_keys"], sort_keys=True, separators=(",", ":")
    )

    assert gather_seen_sequence_keys_from_tasks_info(
        {"0": {"sequence_identity": historical}}
    ) == {canonical["key"]}
    with pytest.raises(ValueError, match="duplicate sequence identity.*0.*1"):
        validate_unique_sequence_identities({"0": historical, "1": canonical})


def test_validate_unique_sequence_identities_rejects_nonempty_json_pair_alias():
    dependency: Dep = (
        "single",
        "mapped_constraint",
        {"account_id": "account_id"},
    )
    canonical_result_key = (
        "single",
        "mapped_constraint",
        ("account_id", "account_id"),
    )
    canonical = build_sequence_identity(
        ["foo"], {"foo": dependency}, [{canonical_result_key: 1}], [1]
    )
    historical = json.loads(json.dumps(canonical))
    json_result_key = (
        '["single","mapped_constraint",[["account_id","account_id"]]]'
    )
    historical["step_keys"][0][1] = [
        "single",
        "mapped_constraint",
        [["account_id", "account_id"]],
    ]
    historical["step_keys"][0][3] = [[json_result_key, 1]]
    historical["constraint_results"][0] = {json_result_key: 1}
    historical["key"] = json.dumps(
        historical["step_keys"], sort_keys=True, separators=(",", ":")
    )

    with pytest.raises(ValueError, match="duplicate sequence identity.*0.*1"):
        validate_unique_sequence_identities({"0": historical, "1": canonical})


def test_validate_unique_sequence_identities_accepts_binding_agnostic_unique_decisions():
    deps: dict[str, Dep] = {"foo": ("single", "a", {"username": "username"})}
    task_perms = [{("single", "a", ("username", "username")): 1}]
    success = build_sequence_identity(["foo"], deps, task_perms, [1])
    failure = build_sequence_identity(["foo"], deps, task_perms, [0])

    validate_unique_sequence_identities({"0": success, "1": failure})
