"""
Focused tests for generation verification behavior.
"""

import copy
import inspect
import json
import re

import pytest

from env.variables import domain_keys, domain_assistant_keys, gather_domain_assistant_info
from env.helpers import (
    Constr,
    Dep,
    hashable_dep,
    get_action_parameters,
    gather_action_default_dependencies,
    gather_action_deps_with_additional_info,
    insert_top_level_aid_into_action_deps,
    dfsgather_dep_tree_vis,
)
from env.gen_helpers import TaskInitial, verify_generation_success
from env.gen_helpers.task_generation import gather_verb_constrs
from env.helpers.dep_eval import DependencyEvaluatorVerify
from env.gen_helpers.task_verification import (
    VerificationTaskPayload,
    _drop_no_provided_optional_action_params,
    _optional_action_params_for_no_provided_branch,
    _hash_single_constraint,
    gather_undetermined_constr_set,
    propagate_short_circuit_display_results,
    verify_database_format,
    verify_correct_data_format,
)


def test_verification_task_payload_from_dicts_round_trips_json_fields():
    payload = VerificationTaskPayload.from_dicts(
        initial_database={"accounts": {"alice": {"books": ["1984"]}}},
        dependency_parameters={"branch_id": "downtown"},
        user_known={"username": "alice"},
    )

    assert json.loads(payload.initial_database_str) == {"accounts": {"alice": {"books": ["1984"]}}}
    assert json.loads(payload.dependency_parameters_str) == {"branch_id": "downtown"}
    assert json.loads(payload.user_known_str) == {"username": "alice"}


def test_verify_correct_data_format_accepts_nullable_schema_concrete_values():
    payload = VerificationTaskPayload.from_dicts(
        initial_database={"accounts": {}},
        dependency_parameters={},
        user_known={"payment_method": "credit_card", "use_credit": 10},
    )

    assert verify_correct_data_format(
        payload,
        example_database={"accounts": {}},
        dep_params_for_prompt={},
        user_params={"payment_method", "use_credit"},
        action_parameter_types={
            "payment_method": ["string", "null"],
            "use_credit": ["integer", "null"],
        },
    ) == 0


def test_verify_correct_data_format_accepts_nullable_schema_none_values():
    payload = VerificationTaskPayload.from_dicts(
        initial_database={"accounts": {}},
        dependency_parameters={},
        user_known={"payment_method": None, "use_credit": None},
    )

    assert verify_correct_data_format(
        payload,
        example_database={"accounts": {}},
        dep_params_for_prompt={},
        user_params={"payment_method", "use_credit"},
        action_parameter_types={
            "payment_method": ["string", "null"],
            "use_credit": ["integer", "null"],
        },
    ) == 0


def test_verify_correct_data_format_rejects_wrong_nullable_concrete_type():
    payload = VerificationTaskPayload.from_dicts(
        initial_database={"accounts": {}},
        dependency_parameters={},
        user_known={"payment_method": "credit_card", "use_credit": "10"},
    )

    assert verify_correct_data_format(
        payload,
        example_database={"accounts": {}},
        dep_params_for_prompt={},
        user_params={"payment_method", "use_credit"},
        action_parameter_types={
            "payment_method": ["string", "null"],
            "use_credit": ["integer", "null"],
        },
    ) == 3


def _verify_dependency_parameters_format(candidate, example):
    from env.gen_helpers import task_verification

    validator = getattr(
        task_verification,
        "verify_dependency_parameters_format",
        None,
    )
    assert callable(validator), "shared dependency-parameter validator is absent"
    return validator(candidate, example)


@pytest.mark.parametrize(
    "candidate",
    [
        pytest.param([], id="non-mapping"),
        pytest.param({"policy": {}}, id="missing-nested-field"),
        pytest.param(
            {"policy": {"limit": 2, "window": 3, "extra": 4}},
            id="extra-nested-field",
        ),
        pytest.param(
            {"policy": {"limit": 2, "window": [{"start": "09:00"}]}},
            id="missing-field-in-nested-list-object",
        ),
    ],
)
def test_dependency_parameters_format_validator_requires_mapping_and_exact_nested_fields(
    candidate,
):
    example = {
        "policy": {
            "limit": 1,
            "window": [{"start": "08:00", "end": "17:00"}],
        }
    }

    assert _verify_dependency_parameters_format(candidate, example) is False


def test_dependency_parameters_format_validator_uses_json_number_and_type_semantics():
    example = {
        "integer_example": 1,
        "float_example": 1.5,
        "enabled": True,
        "label": "standard",
        "unset": None,
    }

    assert _verify_dependency_parameters_format(
        {
            "integer_example": 2.5,
            "float_example": 2,
            "enabled": False,
            "label": "priority",
            "unset": None,
        },
        example,
    ) is True
    assert _verify_dependency_parameters_format(
        {
            "integer_example": True,
            "float_example": 2,
            "enabled": False,
            "label": "priority",
            "unset": None,
        },
        example,
    ) is False
    assert _verify_dependency_parameters_format(
        {
            "integer_example": 2,
            "float_example": 2,
            "enabled": False,
            "label": "priority",
            "unset": 0,
        },
        example,
    ) is False


def test_dependency_parameters_format_validator_is_deterministic_and_non_mutating():
    candidate = {"policy": {"limit": 2, "windows": [1.5, 3]}}
    example = {"policy": {"limit": 1.0, "windows": [1, 2.5]}}
    candidate_before = copy.deepcopy(candidate)
    example_before = copy.deepcopy(example)

    first = _verify_dependency_parameters_format(candidate, example)
    second = _verify_dependency_parameters_format(candidate, example)

    assert first is True
    assert second is first
    assert candidate == candidate_before
    assert example == example_before


@pytest.mark.parametrize(
    "dependency_parameters",
    [
        pytest.param({"policy": {}}, id="missing-nested-field"),
        pytest.param(
            {"policy": {"limit": 2, "extra": 3}},
            id="extra-nested-field",
        ),
        pytest.param({"policy": {"limit": True}}, id="boolean-is-not-number"),
    ],
)
def test_verify_correct_data_format_uses_strict_dependency_parameters_format(
    dependency_parameters,
):
    payload = VerificationTaskPayload.from_dicts(
        initial_database={"accounts": {}},
        dependency_parameters=dependency_parameters,
        user_known={},
    )

    assert verify_correct_data_format(
        payload,
        example_database={"accounts": {}},
        dep_params_for_prompt={"policy": {"limit": 1}},
        user_params=set(),
        action_parameter_types={},
    ) == 2


def test_verify_correct_data_format_invokes_shared_dependency_parameters_validator(
    monkeypatch,
):
    from env.gen_helpers import task_verification

    observed = []

    def reject(candidate, example):
        observed.append((candidate, example))
        return False

    monkeypatch.setattr(
        task_verification,
        "verify_dependency_parameters_format",
        reject,
        raising=False,
    )
    payload = VerificationTaskPayload.from_dicts(
        initial_database={"accounts": {}},
        dependency_parameters={"limit": 2},
        user_known={},
    )

    assert verify_correct_data_format(
        payload,
        example_database={"accounts": {}},
        dep_params_for_prompt={"limit": 1},
        user_params=set(),
        action_parameter_types={},
    ) == 2
    assert observed == [({"limit": 2}, {"limit": 1})]


def test_bank_database_consistency_scopes_identification_string_object_union():
    rules = domain_assistant_keys["bank"].database_consistency_exception_rules
    example_database = {
        "accounts": {
            "alice": {"identification": "pw", "profile": "plain"},
            "bob": {
                "identification": {
                    "drivers_license_id": "D1234567",
                    "drivers_license_state": "CA",
                },
                "profile": "plain",
            },
        }
    }
    candidate_database = copy.deepcopy(example_database)
    candidate_database["accounts"]["carol"] = {
        "identification": {
            "drivers_license_id": "D7654321",
            "drivers_license_state": "NY",
        },
        "profile": "plain",
    }

    assert verify_database_format(candidate_database, example_database, rules)[0] is True
    assert verify_database_format(candidate_database, example_database)[0] is False

    candidate_database["accounts"]["carol"]["identification"] = {"drivers_license_id": "D7654321"}
    assert verify_database_format(candidate_database, example_database, rules)[0] is False


def test_database_consistency_rejects_unscoped_dict_string_mismatch():
    example_database = {
        "accounts": {
            "alice": {"profile": "plain"},
            "bob": {"profile": {"kind": "nested"}},
        }
    }
    candidate_database = copy.deepcopy(example_database)
    candidate_database["accounts"]["carol"] = {"profile": "plain"}

    assert verify_database_format(candidate_database, example_database)[0] is False


def test_abcd_database_consistency_allows_scoped_log_payload_polymorphism():
    rules = domain_assistant_keys["abcd"].database_consistency_exception_rules
    example_database = domain_keys["abcd_strict"]().evaluation_get_database()
    candidate_database = copy.deepcopy(example_database)
    candidate_database["accounts"]["chole zhang"]["account_logs"][0]["old_value"] = "gold"
    candidate_database["accounts"]["chole zhang"]["account_logs"][0]["new_value"] = 20.0
    candidate_database["orders"]["3348917502"]["order_logs"] = [
        {
            "timestamp": "2019-11-20T21:10:13",
            "field": "shipping_issue",
            "old_value": None,
            "new_value": copy.deepcopy(candidate_database["orders"]["3348917502"]),
            "reason": "missing item",
        }
    ]
    candidate_database["orders"]["7916676427"]["order_logs"] = [
        {
            "timestamp": "2019-11-20T21:10:13",
            "field": "status",
            "old_value": ["order_received"],
            "new_value": "in_transit",
            "reason": "expedite",
        }
    ]
    candidate_database["accounts"]["linda park"] = copy.deepcopy(candidate_database["accounts"]["joyce wu"])
    candidate_database["accounts"]["linda park"]["real_name"] = "linda park"
    candidate_database["accounts"]["linda park"]["account_logs"] = []

    assert verify_database_format(candidate_database, example_database, rules)[0] is True
    assert verify_database_format(candidate_database, example_database)[0] is False


def test_abcd_database_consistency_allows_only_declared_optional_subscription_field():
    rules = domain_assistant_keys["abcd"].database_consistency_exception_rules
    example_database = domain_keys["abcd_strict"]().evaluation_get_database()
    candidate_database = copy.deepcopy(example_database)
    candidate_database["accounts"]["crystal minh"]["subscription_information"]["due_amount"] = 59.98

    assert verify_database_format(candidate_database, example_database, rules)[0] is True

    candidate_database["accounts"]["crystal minh"]["subscription_information"]["unexpected_extra"] = 1
    assert verify_database_format(candidate_database, example_database, rules)[0] is False


def test_hotel_database_consistency_allows_scoped_optional_cancellation_time():
    rules = domain_assistant_keys["hotel"].database_consistency_exception_rules
    example_database = domain_keys["hotel_strict"]().evaluation_get_database()
    candidate_database = copy.deepcopy(example_database)
    candidate_database["room_service_orders"]["RS002"] = copy.deepcopy(
        candidate_database["room_service_orders"]["RS001"]
    )
    candidate_database["room_service_orders"]["RS002"]["status"] = "delivered"
    candidate_database["room_service_orders"]["RS001"]["status"] = "cancelled"
    candidate_database["room_service_orders"]["RS001"]["cancellation_time"] = (
        candidate_database["interaction_time"]
    )

    assert verify_database_format(candidate_database, example_database, rules)[0] is True
    assert verify_database_format(candidate_database, example_database)[0] is False

    candidate_database["room_service_orders"]["RS001"]["unexpected_extra"] = "bad"
    assert verify_database_format(candidate_database, example_database, rules)[0] is False


def test_database_consistency_treats_int_float_as_json_number_not_bool():
    assert verify_database_format({"value": 0}, {"value": 0.0})[0] is True
    assert verify_database_format({"value": False}, {"value": 0})[0] is False


def test_verify_generation_success_forwards_sequence_seed_to_domain_constructors(monkeypatch):
    import env.gen_helpers.task_verification as task_verification

    observed_seeds: list[tuple[str, str | None]] = []

    class _SeededDomain:
        def __init__(self, data=None, action_deps_innate=None, dep_params=None, data_descriptions=None, seed=None):
            self.data = data or {}
            self.seed = seed
            observed_seeds.append(("domain", seed))

        def target(self, username: str) -> bool:
            return username == "alice"

    class _SeededStrict:
        def __init__(self, data=None, action_deps_innate=None, action_deps=None, dep_params=None, seed=None):
            self.data = data or {}
            self.domain = _SeededDomain(data, action_deps_innate, dep_params, seed=seed)
            observed_seeds.append(("strict", seed))

        def evaluation_get_domain_system(self):
            return self.domain

        def evaluation_get_state_tracker(self):
            return object()

        def evaluation_get_database(self):
            return self.data

        def target(self, **kwargs):
            kwargs.pop("disable_addons", None)
            return self.domain.target(**kwargs)

    monkeypatch.setattr(
        task_verification,
        "domain_keys",
        {"seeded": _SeededDomain, "seeded_strict": _SeededStrict},
    )

    results_encoded, *_ = verify_generation_success(
        task_obj=VerificationTaskPayload.from_dicts(
            initial_database={},
            dependency_parameters={},
            user_known={"username": "alice"},
        ),
        domain_str="seeded",
        user_goal="target",
        act_innate_deps={"target": None},
        act_def_deps={"target": None},
        act_def_dep_perms={"target": None},
        task_single={},
        task_succ=True,
        constr_action_succ=True,
        cl={},
        cd={},
        action_parameters={"target": {"username"}},
        seq_seed="seqseed-test",
    )

    assert results_encoded == (1 << 3) - 1
    assert ("strict", "seqseed-test") in observed_seeds
    assert observed_seeds.count(("domain", "seqseed-test")) == 2


def test_verify_generation_success_traces_mutations_without_post_action_database_filter(
    monkeypatch,
):
    import env.gen_helpers.task_verification as task_verification
    from env.gen_helpers.database_filter import domain_database_filter_keys
    from env.gen_helpers.task_verification import SemanticReplayTrace

    filter_calls = []

    class _MutatingDomain:
        def __init__(self, data=None, *_args, **_kwargs):
            self.data = data or {"calls": []}

        def prerequisite(self, account_id: str) -> bool:
            self.data["calls"].append(["prerequisite", account_id])
            return True

        def goal(self, account_id: str) -> bool:
            self.data["calls"].append(["goal", account_id])
            return True

    class _MutatingStrict:
        def __init__(
            self,
            data=None,
            action_deps_innate=None,
            action_deps=None,
            dep_params=None,
        ):
            del action_deps_innate, action_deps, dep_params
            self.data = data or {"calls": []}
            self.domain = _MutatingDomain(self.data)

        def evaluation_get_domain_system(self):
            return self.domain

        def evaluation_get_state_tracker(self):
            return object()

        def evaluation_get_database(self):
            return self.data

        def prerequisite(self, **kwargs):
            kwargs.pop("disable_addons", None)
            return self.domain.prerequisite(**kwargs)

        def goal(self, **kwargs):
            kwargs.pop("disable_addons", None)
            return self.domain.goal(**kwargs)

    class _InitialDatabaseFilter:
        def filter_state(self, state, state_option, action=None):
            filter_calls.append((copy.deepcopy(state), state_option, action))
            raise AssertionError("initial-database filter used after action execution")

    monkeypatch.setattr(
        task_verification,
        "domain_keys",
        {
            "mutating_trace": _MutatingDomain,
            "mutating_trace_strict": _MutatingStrict,
        },
    )
    monkeypatch.setitem(
        domain_database_filter_keys,
        "mutating_trace",
        _InitialDatabaseFilter,
    )
    dependency = ("single", "prerequisite", {"account_id": "account_id"})
    trace = SemanticReplayTrace()

    result = verify_generation_success(
        task_obj=VerificationTaskPayload.from_dicts(
            {"calls": []}, {}, {"account_id": "A1"}
        ),
        domain_str="mutating_trace",
        user_goal="goal",
        act_innate_deps={"prerequisite": None, "goal": None},
        act_def_deps={"prerequisite": None, "goal": dependency},
        act_def_dep_perms={"prerequisite": None, "goal": dependency},
        task_single={
            ("single", "prerequisite", ("account_id", "account_id")): 1
        },
        task_succ=True,
        constr_action_succ=True,
        cl={"condition": ("prerequisite", {"account_id": "account_id"})},
        cd={},
        action_parameters={"prerequisite": {"account_id"}, "goal": {"account_id"}},
        replay_trace=trace,
        sequence_step_index=2,
    )

    assert result[0] == 7
    assert [(entry.step_index, entry.action) for entry in trace.entries] == [
        (2, "prerequisite"),
        (2, "goal"),
    ]
    assert trace.entries[0].post_database["calls"] == (
        ("prerequisite", "A1"),
    )
    assert trace.entries[1].post_database["calls"] == (
        ("prerequisite", "A1"),
        ("goal", "A1"),
    )
    assert filter_calls == []


def test_hash_single_constraint_preserves_parameterless_mapping():
    dep = ("single", "within_registration_period", None)

    assert _hash_single_constraint(dep) == ("single", "within_registration_period", None)
    assert hashable_dep(dep) == ("single", "within_registration_period", None)


@pytest.mark.parametrize(
    ("authored_parameters", "persisted_parameters"),
    [({}, None), (None, ())],
)
def test_verify_generation_success_canonicalizes_parameterless_truth_keys(
    monkeypatch, authored_parameters, persisted_parameters
):
    import env.gen_helpers.task_verification as task_verification

    class _ParameterlessDomain:
        def __init__(self, data=None, *_args, **_kwargs):
            self.data = data or {}

        def ready(self) -> bool:
            return True

        def target(self) -> bool:
            return True

    class _ParameterlessStrict:
        def __init__(self, data=None, action_deps_innate=None, action_deps=None, dep_params=None):
            del action_deps_innate, action_deps, dep_params
            self.data = data or {}
            self.domain = _ParameterlessDomain(self.data)

        def evaluation_get_domain_system(self):
            return self.domain

        def evaluation_get_state_tracker(self):
            return object()

        def evaluation_get_database(self):
            return self.data

        def target(self, **kwargs):
            kwargs.pop("disable_addons", None)
            return self.domain.target(**kwargs)

    monkeypatch.setattr(
        task_verification,
        "domain_keys",
        {
            "parameterless": _ParameterlessDomain,
            "parameterless_strict": _ParameterlessStrict,
        },
    )
    dependency = ("single", "ready", authored_parameters)
    verification_error = None

    try:
        result = verify_generation_success(
            task_obj=VerificationTaskPayload.from_dicts({}, {}, {}),
            domain_str="parameterless",
            user_goal="target",
            act_innate_deps={"target": None},
            act_def_deps={"target": dependency},
            act_def_dep_perms={"target": dependency},
            task_single={("single", "ready", persisted_parameters): 1},
            task_succ=True,
            constr_action_succ=True,
            cl={},
            cd={},
            action_parameters={"target": set()},
        )
    except Exception as error:
        verification_error = error
        result = None

    assert verification_error is None
    assert result is not None
    assert result[0] == 7
    assert result[2] == {("single", "ready", None): (1, 1)}


def test_verify_generation_success_rejects_conflicting_parameterless_aliases(
    monkeypatch,
):
    import env.gen_helpers.task_verification as task_verification

    class _ParameterlessDomain:
        def __init__(self, data=None, *_args, **_kwargs):
            self.data = data or {}

        def ready(self) -> bool:
            return True

        def target(self) -> bool:
            return True

    class _ParameterlessStrict:
        def __init__(self, data=None, action_deps_innate=None, action_deps=None, dep_params=None):
            del action_deps_innate, action_deps, dep_params
            self.data = data or {}
            self.domain = _ParameterlessDomain(self.data)

        def evaluation_get_domain_system(self):
            return self.domain

        def evaluation_get_state_tracker(self):
            return object()

        def evaluation_get_database(self):
            return self.data

        def target(self, **kwargs):
            kwargs.pop("disable_addons", None)
            return self.domain.target(**kwargs)

    monkeypatch.setattr(
        task_verification,
        "domain_keys",
        {
            "parameterless": _ParameterlessDomain,
            "parameterless_strict": _ParameterlessStrict,
        },
    )
    dependency = ("single", "ready", None)
    verification_error = None

    try:
        verify_generation_success(
            task_obj=VerificationTaskPayload.from_dicts({}, {}, {}),
            domain_str="parameterless",
            user_goal="target",
            act_innate_deps={"target": None},
            act_def_deps={"target": dependency},
            act_def_dep_perms={"target": dependency},
            task_single={
                ("single", "ready", None): 0,
                ("single", "ready", ()): 1,
            },
            task_succ=True,
            constr_action_succ=True,
            cl={},
            cd={},
            action_parameters={"target": set()},
        )
    except Exception as error:
        verification_error = error

    assert isinstance(verification_error, ValueError)
    assert "duplicate canonical constraint result key" in str(verification_error)


def test_dependency_evaluator_enforces_canonical_parameterless_expected_false():
    from env.gen_helpers.sequence_identity import canonical_dependency_identity

    class _ParameterlessDomain:
        def ready(self) -> bool:
            return True

    evaluation_error = None

    try:
        evaluator = DependencyEvaluatorVerify(
            action_deps={"target": ("single", "ready", {})},
            domain=_ParameterlessDomain(),
            state_tracker=None,
            constraint_values={("single", "ready", None): 0},
            constraint_key_canonicalizer=canonical_dependency_identity,
        )
        evaluation_result = evaluator.process("target")
    except Exception as error:
        evaluation_error = error
        evaluation_result = None

    assert evaluation_error is None
    assert evaluation_result == (True, False)


def test_verify_generation_success_clears_constraint_bit_for_parameterless_mismatch(
    monkeypatch,
):
    import env.gen_helpers.task_verification as task_verification

    class _ParameterlessDomain:
        def __init__(self, data=None, *_args, **_kwargs):
            self.data = data or {}

        def ready(self) -> bool:
            return True

        def target(self) -> bool:
            return True

    class _ParameterlessStrict:
        def __init__(self, data=None, action_deps_innate=None, action_deps=None, dep_params=None):
            del action_deps_innate, action_deps, dep_params
            self.data = data or {}
            self.domain = _ParameterlessDomain(self.data)

        def evaluation_get_domain_system(self):
            return self.domain

        def evaluation_get_state_tracker(self):
            return object()

        def evaluation_get_database(self):
            return self.data

        def target(self, **kwargs):
            kwargs.pop("disable_addons", None)
            return self.domain.target(**kwargs)

    monkeypatch.setattr(
        task_verification,
        "domain_keys",
        {
            "parameterless_mismatch": _ParameterlessDomain,
            "parameterless_mismatch_strict": _ParameterlessStrict,
        },
    )
    dependency = ("single", "ready", {})

    result = verify_generation_success(
        task_obj=VerificationTaskPayload.from_dicts({}, {}, {}),
        domain_str="parameterless_mismatch",
        user_goal="target",
        act_innate_deps={"target": None},
        act_def_deps={"target": dependency},
        act_def_dep_perms={"target": dependency},
        task_single={("single", "ready", None): 0},
        task_succ=True,
        constr_action_succ=True,
        cl={},
        cd={},
        action_parameters={"target": set()},
    )

    assert result[2] == {("single", "ready", None): (0, 1)}
    assert result[0] == 6


def _install_live_result_test_domain(monkeypatch, semantic_calls, *, live_result=True):
    import env.gen_helpers.task_verification as task_verification

    class _LiveResultDomain:
        def __init__(self, data=None, *_args, **_kwargs):
            self.data = data or {}

        def ready(self) -> bool:
            semantic_calls.append("ready")
            return live_result

        def target(self) -> bool:
            semantic_calls.append("target")
            return live_result

    class _LiveResultStrict:
        def __init__(self, data=None, action_deps_innate=None, action_deps=None, dep_params=None):
            del action_deps_innate, action_deps, dep_params
            self.data = data or {}
            self.domain = _LiveResultDomain(self.data)

        def evaluation_get_domain_system(self):
            return self.domain

        def evaluation_get_state_tracker(self):
            return object()

        def evaluation_get_database(self):
            return self.data

        def target(self, **kwargs):
            kwargs.pop("disable_addons", None)
            return self.domain.target(**kwargs)

    monkeypatch.setattr(
        task_verification,
        "domain_keys",
        {
            "live_result": _LiveResultDomain,
            "live_result_strict": _LiveResultStrict,
        },
    )


def _verify_live_result_value(raw_value, *, live_result=True):
    dependency = ("single", "ready", None)
    return verify_generation_success(
        task_obj=VerificationTaskPayload.from_dicts({}, {}, {}),
        domain_str="live_result",
        user_goal="target",
        act_innate_deps={"target": None},
        act_def_deps={"target": dependency},
        act_def_dep_perms={"target": dependency},
        task_single={("single", "ready", None): raw_value},
        task_succ=live_result,
        constr_action_succ=live_result,
        cl={},
        cd={},
        action_parameters={"target": set()},
    )


@pytest.mark.parametrize("invalid_value", [0.0, 1.0, -1.0, 2])
def test_verify_generation_success_rejects_invalid_live_result_before_semantics(
    monkeypatch, invalid_value
):
    semantic_calls = []
    _install_live_result_test_domain(monkeypatch, semantic_calls)
    verification_error = None
    verification_result = None

    try:
        verification_result = _verify_live_result_value(invalid_value)
    except Exception as error:
        verification_error = error

    assert isinstance(verification_error, ValueError)
    assert verification_result is None
    assert semantic_calls == []


@pytest.mark.parametrize(
    ("raw_value", "expected_value"),
    [(False, 0), (True, 1), (0, 0), (1, 1), (-1, -1)],
)
def test_verify_generation_success_normalizes_live_result_diagnostics(
    monkeypatch, raw_value, expected_value
):
    semantic_calls = []
    _install_live_result_test_domain(monkeypatch, semantic_calls)

    result = _verify_live_result_value(raw_value)
    diagnostic_value = result[2][("single", "ready", None)][0]

    assert diagnostic_value == expected_value
    assert type(diagnostic_value) is int
    assert semantic_calls


@pytest.mark.parametrize("live_result", [False, True])
def test_verify_generation_success_preserves_undetermined_live_constraint_success(
    monkeypatch, live_result
):
    semantic_calls = []
    _install_live_result_test_domain(monkeypatch, semantic_calls, live_result=live_result)

    result = _verify_live_result_value(-1, live_result=live_result)

    assert result[0] == 7
    assert result[2] == {
        ("single", "ready", None): (-1, int(live_result)),
    }
    assert result[3] == set()


@pytest.mark.parametrize(
    ("raw_value", "live_result", "expected_value"),
    [
        (False, True, 0),
        (0, True, 0),
        (True, False, 1),
        (1, False, 1),
    ],
)
def test_verify_generation_success_still_rejects_live_boolean_integer_mismatches(
    monkeypatch, raw_value, live_result, expected_value
):
    semantic_calls = []
    _install_live_result_test_domain(monkeypatch, semantic_calls, live_result=live_result)

    result = _verify_live_result_value(raw_value, live_result=live_result)

    assert result[0] == 6
    assert result[2] == {
        ("single", "ready", None): (expected_value, int(live_result)),
    }
    assert result[3] == set()


@pytest.mark.parametrize(
    ("flat_parameters", "collapsed_mapping"),
    [
        (
            ("account_id", "account_id", "orphan"),
            {"account_id": "account_id"},
        ),
        (
            ("account_id", "account_id", "account_id", "account_id"),
            {"account_id": "account_id"},
        ),
        (
            (
                "account_id",
                "account_id",
                "account_id",
                "other_account_id",
            ),
            {"account_id": "other_account_id"},
        ),
    ],
)
def test_verify_generation_success_rejects_corrupt_flat_hconstr_before_semantics(
    monkeypatch, flat_parameters, collapsed_mapping
):
    import env.gen_helpers.task_verification as task_verification

    semantic_calls = []

    class _CorruptMappingDomain:
        def __init__(self, data=None, *_args, **_kwargs):
            self.data = data or {}

        def ready(self, account_id: str) -> bool:
            semantic_calls.append(account_id)
            return True

        def target(self) -> bool:
            return True

    class _CorruptMappingStrict:
        def __init__(self, data=None, action_deps_innate=None, action_deps=None, dep_params=None):
            del action_deps_innate, action_deps, dep_params
            self.data = data or {}
            self.domain = _CorruptMappingDomain(self.data)

        def evaluation_get_domain_system(self):
            return self.domain

        def evaluation_get_state_tracker(self):
            return object()

        def evaluation_get_database(self):
            return self.data

        def target(self, **kwargs):
            kwargs.pop("disable_addons", None)
            return self.domain.target(**kwargs)

    monkeypatch.setattr(
        task_verification,
        "domain_keys",
        {
            "corrupt_mapping": _CorruptMappingDomain,
            "corrupt_mapping_strict": _CorruptMappingStrict,
        },
    )
    dependency = ("single", "ready", collapsed_mapping)
    verification_error = None

    try:
        verify_generation_success(
            task_obj=VerificationTaskPayload.from_dicts(
                {},
                {},
                {
                    "account_id": "A1",
                    "other_account_id": "A2",
                },
            ),
            domain_str="corrupt_mapping",
            user_goal="target",
            act_innate_deps={"target": None},
            act_def_deps={"target": dependency},
            act_def_dep_perms={"target": dependency},
            task_single={("single", "ready", flat_parameters): 1},
            task_succ=True,
            constr_action_succ=True,
            cl={},
            cd={},
            action_parameters={"target": set()},
        )
    except Exception as error:
        verification_error = error

    assert isinstance(verification_error, ValueError)
    assert semantic_calls == []


def test_verify_generation_success_does_not_raise_when_permutation_dep_is_stronger_than_strict_dep():
    """
    Regression for the March 24, 2026 DMV interactive generation failure.

    The sampled permutation for validate_vehicle_insurance required:
    - internal_check_username_exist == 1
    - internal_has_dl == 1
    - internal_has_vehicle == 1
    - login_user == 1
    - valid_vehicle_insurance == 0

    For HIGH666 / QSBEIIL, the generated candidate satisfies everything except
    internal_has_dl because driver_license is {}. The verifier should report a
    normal constraint mismatch for internal_has_dl rather than raising
    VerifierDiscrepancy.
    """

    domain_str = "dmv"
    domain_assistant = domain_assistant_keys[domain_str]
    aid, ard, acd, cl, cd, _cp = gather_domain_assistant_info(domain_str)

    strict_system = domain_keys[domain_str + "_strict"]()
    domain_system = strict_system.evaluation_get_domain_system()
    action_parameters = get_action_parameters(domain_system, domain_assistant)

    failing_database = {
        "accounts": {
            "23_Super": {
                "username": "23_Super",
                "identification": "%*+00j8=hgh^vmMI",
                "admin_password": "4CP#jFaqPBV37hgy+4CHCKZ%ZB*p",
                "birthday": "1990-06-15",
                "vehicles": {
                    "H7UYKFP": {
                        "plate_num": "H7UYKFP",
                        "model": "Toyota Camry",
                        "vin": "3RG6LXUFZL7WLSURD",
                        "reg_exp_date": "2023-01-01",
                        "address": "123 Elm Street",
                        "insurance_status": "valid",
                    }
                },
                "address": "123 Elm Street",
                "driver_license": {
                    "dl_number": "D7062347828",
                    "legal_name": "Anjali",
                    "exp_date": "2028-06-15",
                    "address": "123 Elm Street",
                },
                "tests": {
                    "knowledge": {
                        "status": "passed",
                        "scheduled_time": None,
                        "attempts": 1,
                    },
                    "drive": {
                        "status": "passed",
                        "scheduled_time": None,
                        "attempts": 1,
                    },
                },
            },
            "frustrated_coder": {
                "username": "frustrated_coder",
                "identification": "TH0J@n=gS$Y6n565a5",
                "admin_password": "Cnvj9iqCZNE!!iIb^m",
                "birthday": "1992-03-22",
                "vehicles": {
                    "MUGWP60": {
                        "plate_num": "MUGWP60",
                        "model": "Honda Civic",
                        "vin": "AXFK6P7LEDP35R8Y3",
                        "reg_exp_date": "2023-02-15",
                        "address": "456 Oak Street",
                        "insurance_status": "valid",
                    },
                    "DKYLDPJ": {
                        "plate_num": "DKYLDPJ",
                        "model": "Tesla Model 3",
                        "vin": "GL2PUK1F6265V52EG",
                        "reg_exp_date": "2023-03-20",
                        "address": "456 Oak Street",
                        "insurance_status": "valid",
                    },
                },
                "address": "456 Oak Street",
                "driver_license": {
                    "dl_number": "D2229222342",
                    "legal_name": "Henry Yang",
                    "exp_date": "2027-03-22",
                    "address": "789 Willow Avenue",
                },
                "tests": {
                    "knowledge": {
                        "status": "passed",
                        "scheduled_time": None,
                        "attempts": 1,
                    },
                    "drive": {
                        "status": "passed",
                        "scheduled_time": None,
                        "attempts": 1,
                    },
                },
            },
            "HIGH666": {
                "username": "HIGH666",
                "identification": "871%woGW+HC",
                "admin_password": "O16-Am$P^q2anzC=v2Dsh",
                "birthday": "2000-07-07",
                "vehicles": {
                    "QSBEIIL": {
                        "plate_num": "QSBEIIL",
                        "model": "Ford F-150",
                        "vin": "VADAFUMUWTRZ1CEUA",
                        "reg_exp_date": "2022-05-10",
                        "address": "789 Pine Street",
                        "insurance_status": "expired",
                    },
                    "MDS5F3F": {
                        "plate_num": "MDS5F3F",
                        "model": "Chevrolet Impala",
                        "vin": "SZ0HKSGB0A8UP5CG9",
                        "reg_exp_date": "2021-11-01",
                        "address": "789 Pine Street",
                        "insurance_status": "expired",
                    },
                },
                "address": "789 Pine Street",
                "driver_license": {},
                "tests": {
                    "knowledge": {
                        "status": "passed",
                        "scheduled_time": None,
                        "attempts": 1,
                    },
                    "drive": {
                        "status": "scheduled",
                        "scheduled_time": "2024-12-10T10:30:00",
                        "attempts": 2,
                    },
                },
            },
        },
        "test_slots": {
            "knowledge": {
                "test_type": "knowledge",
                "slots": [
                    "2024-12-11T09:00:00",
                    "2024-12-11T09:30:00",
                    "2024-12-11T10:00:00",
                    "2024-12-11T10:30:00",
                    "2024-12-12T10:30:00",
                    "2024-12-12T12:00:00",
                ],
            },
            "drive": {
                "test_type": "drive",
                "slots": [
                    "2024-12-11T14:00:00",
                    "2024-12-13T14:30:00",
                    "2024-12-13T15:00:00",
                    "2024-12-14T14:00:00",
                ],
            },
        },
        "interaction_time": "2024-11-21T16:25:31",
    }

    task_obj = TaskInitial(
        initial_reasoning="reasoning",
        initial_database_str=json.dumps(failing_database),
        dependency_parameters_str=json.dumps(strict_system.evaluation_get_dependency_parameters()),
        user_known_str=json.dumps(
            {
                "plate_num": "QSBEIIL",
                "username": "HIGH666",
                "identification": "871%woGW+HC",
            }
        ),
    )

    action_dependencies_original_full_default = gather_action_default_dependencies(
        ard,
        acd,
        default_dependency_option="full",
        prune_dep=True,
    )
    action_dependencies_full = gather_action_deps_with_additional_info(
        action_dependencies_original_full_default,
        prune_dep=True,
        constr_deps=cd,
    )
    action_dependencies_permutation_full = gather_action_deps_with_additional_info(
        action_dependencies_original_full_default,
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

    def _format_strict_constr_results(constr_results: dict) -> list[str]:
        lines = []
        for key in sorted(constr_results, key=str):
            actual_dep, actual_pro, actual_info, ideal_dep, ideal_info = constr_results[key]
            lines.append(
                f"{key}: actual_dep={actual_dep} actual_pro={actual_pro} "
                f"actual_info={actual_info} ideal_dep={ideal_dep} ideal_info={ideal_info}"
            )
        return lines

    def _debug_verify_tree(dep, dep_verifier, user_known, task_single, indent=0):
        prefix = "  " * indent
        kind = dep[0]
        if kind == "single":
            result = dep_verifier._single(dep[1], dep[2], **user_known)
            constr_str = re.sub("not ", "", dep[1])
            constr_key = hashable_dep(("single", constr_str, dep[2]))
            target = task_single.get(constr_key)
            followed = target is None or target < 0 or ((("not " in dep[1]) != result) == bool(target))
            line = (
                f"{prefix}- {dep[1]} {dep[2]} -> result={result} "
                f"target={target} followed={followed}"
            )
            return result, followed, [line]

        child_debug = [
            _debug_verify_tree(child, dep_verifier, user_known, task_single, indent + 1)
            for child in dep[1]
        ]
        child_results = [item[0] for item in child_debug]
        child_followed = [item[1] for item in child_debug]
        lines = [f"{prefix}{kind} -> children={child_results} followed={child_followed}"]
        for _res, _followed, child_lines in child_debug:
            lines.extend(child_lines)

        if kind == "and":
            return all(child_results), all(child_followed), lines
        if kind == "or":
            return any(child_results), all(child_followed), lines
        if kind == "chain":
            success = True
            followed = True
            for child_res, child_follow in zip(child_results, child_followed):
                if followed and not child_follow:
                    followed = False
                if not child_res:
                    return False, followed, lines
            return success, followed, lines
        if kind == "gate":
            followed = True
            for child_res, child_follow in zip(child_results, child_followed):
                if followed and not child_follow:
                    followed = False
                if child_res:
                    return True, followed, lines
            return False, followed, lines
        raise AssertionError(f"unexpected dep node kind: {kind}")

    print("=== strict-side dependency tree (action_dependencies_full) ===")
    print(dfsgather_dep_tree_vis(action_dependencies_full["validate_vehicle_insurance"]))
    print("\n=== permutation-side dependency tree (action_dependencies_permutation_full) ===s")
    print(dfsgather_dep_tree_vis(action_dependencies_permutation_full["validate_vehicle_insurance"]))

    task_single = {
        ("single", "internal_check_username_exist", ("username", "username")): 1,
        ("single", "internal_has_dl", ("username", "username")): 1,
        ("single", "internal_has_vehicle", ("plate_num", "plate_num", "username", "username")): 1,
        ("single", "login_user", ("password", "password", "username", "username")): 1,
        ("single", "valid_vehicle_insurance", ("plate_num", "plate_num", "username", "username")): 0,
    }

    user_known = json.loads(task_obj.user_known_str)
    dep_params = json.loads(task_obj.dependency_parameters_str)

    strict_debug_system = domain_keys[domain_str + "_strict"](
        copy.deepcopy(failing_database),
        aid,
        copy.deepcopy(action_dependencies_full),
        dep_params,
    )
    strict_dep_eval = strict_debug_system.evaluation_get_dependency_evaluator()
    strict_res_dep, strict_res_dep_info, strict_constr_results = strict_dep_eval.enhanced_process(
        "validate_vehicle_insurance",
        **user_known,
    )
    print("\n=== strict-side enhanced_process aggregate ===")
    print(
        f"res_dep={strict_res_dep} res_dep_info={strict_res_dep_info} "
        f"process_bool={strict_dep_eval.process('validate_vehicle_insurance', **user_known)}"
    )
    print("\n=== strict-side enhanced_process constraint results ===")
    for line in _format_strict_constr_results(strict_constr_results):
        print(line)

    act_innate_dep_perms = gather_action_deps_with_additional_info(
        aid,
        constr_links=cl,
        act_innate_deps=aid,
        constr_deps=cd,
        action_parameters=action_parameters,
    )
    domain_system_perm = domain_keys[domain_str](
        copy.deepcopy(failing_database),
        act_innate_dep_perms,
        dep_params,
    )
    permutation_dep_eval = DependencyEvaluatorVerify(
        action_deps=copy.deepcopy(action_dependencies_permutation_full),
        domain=domain_system_perm,
        state_tracker=copy.deepcopy(strict_debug_system.evaluation_get_state_tracker()),
        constraint_values=copy.deepcopy(task_single),
    )
    perm_success, perm_followed, perm_lines = _debug_verify_tree(
        action_dependencies_permutation_full["validate_vehicle_insurance"],
        permutation_dep_eval,
        user_known,
        task_single,
    )
    print("\n=== permutation-side recursive evaluation ===")
    print(f"success={perm_success} constr_values_followed={perm_followed}")
    for line in perm_lines:
        print(line)

    results_encoded, _final_database, verification_results, ignored_constraints, action_return_log = verify_generation_success(
        task_obj=task_obj,
        domain_str=domain_str,
        user_goal="validate_vehicle_insurance",
        act_innate_deps=aid,
        act_def_deps=action_dependencies_full,
        act_def_dep_perms=action_dependencies_permutation_full,
        task_single=copy.deepcopy(task_single),
        task_succ=True,
        constr_action_succ=True,
        cl=cl,
        cd=cd,
        action_parameters=action_parameters,
    )

    internal_has_dl_key = ("single", "internal_has_dl", ("username", "username"))
    assert verification_results[internal_has_dl_key] == (1, 0)
    assert internal_has_dl_key not in ignored_constraints
    assert isinstance(action_return_log, list)
    assert all(actual in (0, 1) for _expected, actual in verification_results.values())
    assert (results_encoded & 1) == 0


def test_propagate_short_circuit_display_results_for_chain_forces_skipped_descendants_false():
    chain_dep: Dep = (
        "chain",
        [
            ("single", "a", {"username": "username"}),
            ("single", "b", {"username": "username"}),
        ],
    )
    base_results = {
        ("single", "a", ("username", "username")): 0,
        ("single", "b", ("username", "username")): 1,
    }

    display_results, ignored_constraints = propagate_short_circuit_display_results(chain_dep, base_results)

    assert display_results[("single", "a", ("username", "username"))] == 0
    assert display_results[("single", "b", ("username", "username"))] == 0
    assert ignored_constraints == {("single", "b", ("username", "username"))}


def test_propagate_short_circuit_display_results_for_gate_forces_skipped_descendants_true():
    gate_dep: Dep = (
        "gate",
        [
            ("single", "a", {"username": "username"}),
            ("single", "b", {"username": "username"}),
        ],
    )
    base_results = {
        ("single", "a", ("username", "username")): 1,
        ("single", "b", ("username", "username")): 0,
    }

    display_results, ignored_constraints = propagate_short_circuit_display_results(gate_dep, base_results)

    assert display_results[("single", "a", ("username", "username"))] == 1
    assert display_results[("single", "b", ("username", "username"))] == 1
    assert ignored_constraints == {("single", "b", ("username", "username"))}


def test_propagate_short_circuit_display_results_handles_negated_descendants():
    chain_dep: Dep = (
        "chain",
        [
            ("single", "a", {"username": "username"}),
            ("single", "not b", {"username": "username"}),
        ],
    )
    gate_dep: Dep = (
        "gate",
        [
            ("single", "a", {"username": "username"}),
            ("single", "not b", {"username": "username"}),
        ],
    )
    chain_results = {
        ("single", "a", ("username", "username")): 0,
        ("single", "b", ("username", "username")): 0,
    }
    gate_results = {
        ("single", "a", ("username", "username")): 1,
        ("single", "b", ("username", "username")): 1,
    }

    chain_display_results, chain_ignored = propagate_short_circuit_display_results(chain_dep, chain_results)
    gate_display_results, gate_ignored = propagate_short_circuit_display_results(gate_dep, gate_results)

    assert chain_display_results[("single", "b", ("username", "username"))] == 1
    assert gate_display_results[("single", "b", ("username", "username"))] == 0
    assert chain_ignored == {("single", "b", ("username", "username"))}
    assert gate_ignored == {("single", "b", ("username", "username"))}


def _abcd_make_purchase_verification_context():
    domain_str = "abcd"
    domain_assistant = domain_assistant_keys[domain_str]
    aid, ard, acd, cl, cd, _cp = gather_domain_assistant_info(domain_str)
    strict_system = domain_keys[domain_str + "_strict"]()
    action_parameters = get_action_parameters(strict_system.evaluation_get_domain_system(), domain_assistant)
    action_dependencies_full = gather_action_default_dependencies(ard, acd, cd, "full")
    action_dependencies_permutation_full = gather_action_deps_with_additional_info(
        action_dependencies_full,
        constr_links=cl,
        act_innate_deps=aid,
        constr_deps=cd,
        action_parameters=action_parameters,
    )
    return domain_str, aid, cd, cl, action_parameters, action_dependencies_full, action_dependencies_permutation_full


def test_abcd_optional_make_purchase_validity_constraints_are_omitted_when_value_absent():
    from env.domains.abcd.abcd_assistant import negative_constraint_descriptions, positive_constraint_descriptions

    domain_str, _aid, cd, _cl, _action_parameters, _action_dependencies_full, _action_dependencies_permutation_full = (
        _abcd_make_purchase_verification_context()
    )
    assert domain_str == "abcd"

    cases: list[tuple[Constr, Constr, str]] = [
        (
            ("single", "promo_code_valid", {"promo_code": "optional promo_code"}),
            ("single", "is_value_provided", {"value": "optional promo_code"}),
            "The promo code",
        ),
        (
            ("single", "is_valid_payment_method", {"new_payment_method": "optional payment_method"}),
            ("single", "is_value_provided", {"value": "optional payment_method"}),
            "The new payment method",
        ),
        (
            ("single", "is_valid_address", {"new_address": "optional address"}),
            ("single", "is_value_provided", {"value": "optional address"}),
            "The user's new address",
        ),
    ]

    for validity_dep, value_provided_dep, validity_phrase in cases:
        dep_with_constraint_dependency = gather_action_deps_with_additional_info(
            {"sample": validity_dep},
            constr_deps=cd,
        )["sample"]
        value_provided_key = hashable_dep(value_provided_dep)
        validity_key = hashable_dep(validity_dep)
        raw_results = {
            value_provided_key: 0,
            validity_key: 1,
        }

        display_results, ignored_constraints = propagate_short_circuit_display_results(
            dep_with_constraint_dependency,
            raw_results,
        )
        rendered = gather_verb_constrs(
            {
                key: value
                for key, value in display_results.items()
                if key not in ignored_constraints
            },
            positive_constraint_descriptions,
            negative_constraint_descriptions,
            {},
            set(),
        )

        assert validity_key in ignored_constraints
        assert validity_phrase not in rendered
        assert "must not** be provided" in rendered


def test_no_provided_optional_action_param_filter_does_not_drop_unrelated_optional_values():
    def sample_action(required, address=None, note=None):
        return required, address, note

    signature = inspect.signature(sample_action)

    filtered = _drop_no_provided_optional_action_params(
        {"required": "r", "address": " ", "note": " "},
        signature,
        {"address"},
    )
    filtered_missing = _drop_no_provided_optional_action_params(
        {"required": "r", "address": "address", "note": "note"},
        signature,
        {"address"},
    )

    assert filtered == {"required": "r", "note": " "}
    assert filtered_missing == {"required": "r", "note": "note"}


def test_no_provided_optional_action_params_include_negated_value_constraints():
    task_single = {
        hashable_dep(("single", "not is_value_provided", {"value": "optional payment_method"})): 1,
        hashable_dep(("single", "not is_value_provided", {"value": "optional promo_code"})): 1,
        hashable_dep(("single", "is_value_provided", {"value": "optional address"})): 0,
        hashable_dep(("single", "is_value_provided", {"value": "optional note"})): 0,
    }

    assert _optional_action_params_for_no_provided_branch(task_single) == {
        "address",
        "payment_method",
        "promo_code",
    }


@pytest.mark.parametrize("optional_value", ["", " ", None])
@pytest.mark.parametrize(
    "optional_key,value_provided_key",
    [
        ("promo_code", ("single", "is_value_provided", {"value": "optional promo_code"})),
        ("payment_method", ("single", "is_value_provided", {"value": "optional payment_method"})),
        ("address", ("single", "is_value_provided", {"value": "optional address"})),
    ],
)
def test_verify_generation_success_accepts_absent_optional_make_purchase_values(
    optional_key,
    value_provided_key,
    optional_value,
):
    from env.domains.abcd.abcd import default_data, default_dependency_parameters

    (
        domain_str,
        aid,
        cd,
        cl,
        action_parameters,
        action_dependencies_full,
        action_dependencies_permutation_full,
    ) = _abcd_make_purchase_verification_context()
    user_known = {
        "real_name": "alessandro phoenix",
        "account_id": "ptpmf0kksa",
        "password": "alexp33u72",
        "items": ["michael_kors shirt"],
        "quantities": [1],
        "shipping_option": "next_week",
        "insurance": False,
        "packaging": False,
        "use_credit": 0,
        optional_key: optional_value,
    }
    task_single = {
        hashable_dep(("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"})): 1,
        hashable_dep(("single", "verify_identity_for_purchase", {"real_name": "real_name", "account_id": "account_id", "password": "password"})): 1,
        hashable_dep(("single", "customer_verified_for_purchase", {"real_name": "real_name", "account_id": "account_id"})): 1,
        hashable_dep(("single", "all_products_available", {"items": "items", "quantities": "quantities"})): 1,
        hashable_dep(("single", "sufficient_store_credit", {"real_name": "real_name", "account_id": "account_id", "use_credit": "optional use_credit"})): 1,
        hashable_dep(("single", "is_value_provided", {"value": "optional promo_code"})): 0,
        hashable_dep(("single", "is_value_provided", {"value": "optional payment_method"})): 0,
        hashable_dep(("single", "is_value_provided", {"value": "optional address"})): 0,
    }

    results_encoded, _final_database, verification_results, ignored_constraints, _action_return_log = verify_generation_success(
        task_obj=VerificationTaskPayload.from_dicts(copy.deepcopy(default_data), default_dependency_parameters, user_known),
        domain_str=domain_str,
        user_goal="make_purchase",
        act_innate_deps=aid,
        act_def_deps=action_dependencies_full,
        act_def_dep_perms=action_dependencies_permutation_full,
        task_single=copy.deepcopy(task_single),
        task_succ=True,
        constr_action_succ=True,
        cl=cl,
        cd=cd,
        action_parameters=action_parameters,
    )

    assert (results_encoded & 1) == 1
    assert (results_encoded & 2) == 2
    assert verification_results[hashable_dep(value_provided_key)] == (0, 0)
    assert all(expected == actual for key, (expected, actual) in verification_results.items() if key not in ignored_constraints)


def test_verify_generation_success_handles_mixed_optional_make_purchase_presence():
    from env.domains.abcd.abcd import default_data, default_dependency_parameters

    (
        domain_str,
        aid,
        cd,
        cl,
        action_parameters,
        action_dependencies_full,
        action_dependencies_permutation_full,
    ) = _abcd_make_purchase_verification_context()
    user_known = {
        "real_name": "alessandro phoenix",
        "account_id": "ptpmf0kksa",
        "password": "alexp33u72",
        "items": ["michael_kors shirt"],
        "quantities": [1],
        "shipping_option": "next_week",
        "insurance": False,
        "packaging": False,
        "use_credit": 0,
        "address": None,
        "payment_method": "credit_card",
        "promo_code": "",
    }
    address_provided = hashable_dep(("single", "is_value_provided", {"value": "optional address"}))
    payment_provided = hashable_dep(("single", "is_value_provided", {"value": "optional payment_method"}))
    promo_provided = hashable_dep(("single", "is_value_provided", {"value": "optional promo_code"}))
    task_single = {
        hashable_dep(("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"})): 1,
        hashable_dep(("single", "verify_identity_for_purchase", {"real_name": "real_name", "account_id": "account_id", "password": "password"})): 1,
        hashable_dep(("single", "customer_verified_for_purchase", {"real_name": "real_name", "account_id": "account_id"})): 1,
        hashable_dep(("single", "all_products_available", {"items": "items", "quantities": "quantities"})): 1,
        hashable_dep(("single", "sufficient_store_credit", {"real_name": "real_name", "account_id": "account_id", "use_credit": "optional use_credit"})): 1,
        address_provided: 0,
        hashable_dep(("single", "is_valid_address", {"new_address": "optional address"})): -1,
        payment_provided: 1,
        hashable_dep(("single", "is_valid_payment_method", {"new_payment_method": "optional payment_method"})): 1,
        promo_provided: 0,
    }

    results_encoded, _final_database, verification_results, ignored_constraints, _action_return_log = verify_generation_success(
        task_obj=VerificationTaskPayload.from_dicts(copy.deepcopy(default_data), default_dependency_parameters, user_known),
        domain_str=domain_str,
        user_goal="make_purchase",
        act_innate_deps=aid,
        act_def_deps=action_dependencies_full,
        act_def_dep_perms=action_dependencies_permutation_full,
        task_single=copy.deepcopy(task_single),
        task_succ=True,
        constr_action_succ=True,
        cl=cl,
        cd=cd,
        action_parameters=action_parameters,
    )

    assert results_encoded == 7
    assert verification_results[address_provided] == (0, 0)
    assert verification_results[payment_provided] == (1, 1)
    assert verification_results[promo_provided] == (0, 0)
    assert all(expected == actual for key, (expected, actual) in verification_results.items() if key not in ignored_constraints)


def test_verify_generation_success_accepts_failed_purchase_with_ignored_optional_validity():
    from env.domains.abcd.abcd import default_data, default_dependency_parameters

    (
        domain_str,
        aid,
        cd,
        cl,
        action_parameters,
        action_dependencies_full,
        action_dependencies_permutation_full,
    ) = _abcd_make_purchase_verification_context()
    user_known = {
        "real_name": "alessandro phoenix",
        "account_id": "ptpmf0kksa",
        "password": "alexp33u72",
        "items": ["michael_kors shirt"],
        "quantities": [1],
        "shipping_option": "next_week",
        "insurance": False,
        "packaging": False,
        "use_credit": 999,
        "address": "6821 1st ave, san mateo, ny 75227",
        "payment_method": "credit_card",
        "promo_code": "",
    }
    task_single = {
        hashable_dep(("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"})): 1,
        hashable_dep(("single", "verify_identity_for_purchase", {"real_name": "real_name", "account_id": "account_id", "password": "password"})): 1,
        hashable_dep(("single", "customer_verified_for_purchase", {"real_name": "real_name", "account_id": "account_id"})): 1,
        hashable_dep(("single", "all_products_available", {"items": "items", "quantities": "quantities"})): 1,
        hashable_dep(("single", "sufficient_store_credit", {"real_name": "real_name", "account_id": "account_id", "use_credit": "optional use_credit"})): 0,
        hashable_dep(("single", "is_value_provided", {"value": "optional address"})): 1,
        hashable_dep(("single", "is_valid_address", {"new_address": "optional address"})): 1,
        hashable_dep(("single", "is_value_provided", {"value": "optional payment_method"})): 1,
        hashable_dep(("single", "is_valid_payment_method", {"new_payment_method": "optional payment_method"})): 1,
        hashable_dep(("single", "is_value_provided", {"value": "optional promo_code"})): 0,
        hashable_dep(("single", "promo_code_valid", {"promo_code": "optional promo_code"})): -1,
    }

    results_encoded, _final_database, verification_results, ignored_constraints, _action_return_log = verify_generation_success(
        task_obj=VerificationTaskPayload.from_dicts(copy.deepcopy(default_data), default_dependency_parameters, user_known),
        domain_str=domain_str,
        user_goal="make_purchase",
        act_innate_deps=aid,
        act_def_deps=action_dependencies_full,
        act_def_dep_perms=action_dependencies_permutation_full,
        task_single=copy.deepcopy(task_single),
        task_succ=False,
        constr_action_succ=-1,
        cl=cl,
        cd=cd,
        action_parameters=action_parameters,
    )

    assert results_encoded == 7
    assert hashable_dep(("single", "promo_code_valid", {"promo_code": "optional promo_code"})) in ignored_constraints
    assert all(expected == actual for key, (expected, actual) in verification_results.items() if key not in ignored_constraints)


def test_verify_generation_success_short_circuits_store_credit_when_account_lookup_fails():
    from env.domains.abcd.abcd import default_data, default_dependency_parameters

    (
        domain_str,
        aid,
        cd,
        cl,
        action_parameters,
        action_dependencies_full,
        _action_dependencies_permutation_full,
    ) = _abcd_make_purchase_verification_context()
    user_known = {
        "real_name": "ghost user",
        "account_id": "nonexistent_004",
        "items": ["michael_kors shirt"],
        "quantities": [1],
        "shipping_option": "next_week",
        "insurance": False,
        "packaging": False,
        "use_credit": 0,
    }
    account_key = hashable_dep(("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}))
    store_credit_key = hashable_dep((
        "single",
        "sufficient_store_credit",
        {"real_name": "real_name", "account_id": "account_id", "use_credit": "optional use_credit"},
    ))
    task_single = {
        account_key: 0,
        store_credit_key: 1,
    }
    make_purchase_dep: Dep = (
        "and",
        [
            ("single", "not pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
            (
                "single",
                "sufficient_store_credit",
                {"real_name": "real_name", "account_id": "account_id", "use_credit": "optional use_credit"},
            ),
        ],
    )
    action_dependencies = copy.deepcopy(action_dependencies_full)
    action_dependencies["make_purchase"] = make_purchase_dep
    action_dependency_perms = gather_action_deps_with_additional_info(
        action_dependencies,
        prune_dep=False,
        constr_links=cl,
        act_innate_deps=aid,
        constr_deps=cd,
        action_parameters=action_parameters,
    )

    results_encoded, _final_database, verification_results, ignored_constraints, _action_return_log = verify_generation_success(
        task_obj=VerificationTaskPayload.from_dicts(copy.deepcopy(default_data), default_dependency_parameters, user_known),
        domain_str=domain_str,
        user_goal="make_purchase",
        act_innate_deps=aid,
        act_def_deps=action_dependencies,
        act_def_dep_perms=action_dependency_perms,
        task_single=copy.deepcopy(task_single),
        task_succ=False,
        constr_action_succ=False,
        cl=cl,
        cd=cd,
        action_parameters=action_parameters,
    )

    assert isinstance(results_encoded, int)
    assert verification_results[account_key] == (0, 0)
    assert verification_results[store_credit_key] == (1, 0)
    assert store_credit_key in ignored_constraints


def test_verify_generation_success_treats_undetermined_constraint_action_as_task_result():
    from env.domains.abcd.abcd import default_data, default_dependency_parameters

    (
        domain_str,
        aid,
        cd,
        cl,
        action_parameters,
        action_dependencies_full,
        action_dependencies_permutation_full,
    ) = _abcd_make_purchase_verification_context()
    user_known = {
        "real_name": "alessandro phoenix",
        "account_id": "ptpmf0kksa",
        "password": "alexp33u72",
        "items": ["michael_kors shirt"],
        "quantities": [1],
        "shipping_option": "next_week",
        "insurance": False,
        "packaging": False,
        "use_credit": 0,
        "address": None,
        "payment_method": None,
        "promo_code": "",
    }
    task_single = {
        hashable_dep(("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"})): 1,
        hashable_dep(("single", "verify_identity_for_purchase", {"real_name": "real_name", "account_id": "account_id", "password": "password"})): 1,
        hashable_dep(("single", "customer_verified_for_purchase", {"real_name": "real_name", "account_id": "account_id"})): 1,
        hashable_dep(("single", "all_products_available", {"items": "items", "quantities": "quantities"})): 1,
        hashable_dep(("single", "sufficient_store_credit", {"real_name": "real_name", "account_id": "account_id", "use_credit": "optional use_credit"})): 1,
        hashable_dep(("single", "is_value_provided", {"value": "optional address"})): 0,
        hashable_dep(("single", "is_valid_address", {"new_address": "optional address"})): -1,
        hashable_dep(("single", "is_value_provided", {"value": "optional payment_method"})): 0,
        hashable_dep(("single", "is_valid_payment_method", {"new_payment_method": "optional payment_method"})): -1,
        hashable_dep(("single", "is_value_provided", {"value": "optional promo_code"})): 0,
        hashable_dep(("single", "is_valid_promo_code", {"promo_code": "optional promo_code"})): -1,
    }

    results_encoded, _final_database, verification_results, ignored_constraints, _action_return_log = verify_generation_success(
        task_obj=VerificationTaskPayload.from_dicts(copy.deepcopy(default_data), default_dependency_parameters, user_known),
        domain_str=domain_str,
        user_goal="make_purchase",
        act_innate_deps=aid,
        act_def_deps=action_dependencies_full,
        act_def_dep_perms=action_dependencies_permutation_full,
        task_single=copy.deepcopy(task_single),
        task_succ=True,
        constr_action_succ=-1,
        cl=cl,
        cd=cd,
        action_parameters=action_parameters,
    )

    assert results_encoded == 7
    assert all(expected == actual for key, (expected, actual) in verification_results.items() if key not in ignored_constraints)


@pytest.mark.parametrize(
    "omitted_key,value_provided_key",
    [
        ("promo_code", ("single", "is_value_provided", {"value": "optional promo_code"})),
        ("payment_method", ("single", "is_value_provided", {"value": "optional payment_method"})),
        ("address", ("single", "is_value_provided", {"value": "optional address"})),
    ],
)
def test_verify_generation_success_accepts_missing_optional_make_purchase_key(
    omitted_key,
    value_provided_key,
):
    from env.domains.abcd.abcd import default_data, default_dependency_parameters

    (
        domain_str,
        aid,
        cd,
        cl,
        action_parameters,
        action_dependencies_full,
        action_dependencies_permutation_full,
    ) = _abcd_make_purchase_verification_context()
    user_known = {
        "real_name": "alessandro phoenix",
        "account_id": "ptpmf0kksa",
        "password": "alexp33u72",
        "items": ["michael_kors shirt"],
        "quantities": [1],
        "shipping_option": "next_week",
        "insurance": False,
        "packaging": False,
        "use_credit": 0,
    }
    user_known.pop(omitted_key, None)
    task_single = {
        hashable_dep(("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"})): 1,
        hashable_dep(("single", "verify_identity_for_purchase", {"real_name": "real_name", "account_id": "account_id", "password": "password"})): 1,
        hashable_dep(("single", "customer_verified_for_purchase", {"real_name": "real_name", "account_id": "account_id"})): 1,
        hashable_dep(("single", "all_products_available", {"items": "items", "quantities": "quantities"})): 1,
        hashable_dep(("single", "sufficient_store_credit", {"real_name": "real_name", "account_id": "account_id", "use_credit": "optional use_credit"})): 1,
        hashable_dep(("single", "is_value_provided", {"value": "optional promo_code"})): 0,
        hashable_dep(("single", "is_value_provided", {"value": "optional payment_method"})): 0,
        hashable_dep(("single", "is_value_provided", {"value": "optional address"})): 0,
    }

    results_encoded, _final_database, verification_results, ignored_constraints, _action_return_log = verify_generation_success(
        task_obj=VerificationTaskPayload.from_dicts(copy.deepcopy(default_data), default_dependency_parameters, user_known),
        domain_str=domain_str,
        user_goal="make_purchase",
        act_innate_deps=aid,
        act_def_deps=action_dependencies_full,
        act_def_dep_perms=action_dependencies_permutation_full,
        task_single=copy.deepcopy(task_single),
        task_succ=True,
        constr_action_succ=True,
        cl=cl,
        cd=cd,
        action_parameters=action_parameters,
    )

    assert (results_encoded & 1) == 1
    assert (results_encoded & 2) == 2
    assert verification_results[hashable_dep(value_provided_key)] == (0, 0)
    assert all(expected == actual for key, (expected, actual) in verification_results.items() if key not in ignored_constraints)


def test_gather_undetermined_constr_set_respects_negated_short_circuit_decisions():
    negated_gate_dep: Dep = (
        "gate",
        [
            ("single", "not a", {"username": "username"}),
            ("single", "not b", {"username": "username"}),
            ("single", "not c", {"username": "username", "plate_num": "plate_num"}),
            ("single", "not d", {"username": "username", "plate_num": "plate_num"}),
        ],
    )
    positive_gate_dep: Dep = (
        "gate",
        [
            ("single", "a", {"username": "username"}),
            ("single", "not b", {"username": "username"}),
            ("single", "not c", {"username": "username", "plate_num": "plate_num"}),
            ("single", "not d", {"username": "username", "plate_num": "plate_num"}),
        ],
    )
    constr_results = {
        ("single", "a", ("username", "username")): 1,
        ("single", "b", ("username", "username")): 0,
    }

    negated_undetermined = gather_undetermined_constr_set(negated_gate_dep, constr_results)
    positive_undetermined = gather_undetermined_constr_set(positive_gate_dep, constr_results)
    print("=== undetermined set for direct gate reproducer ===")
    for entry in sorted(negated_undetermined, key=str):
        print(entry)

    b_key = ("single", "b", ("username", "username"))
    c_key = ("single", "c", ("plate_num", "plate_num", "username", "username"))
    d_key = ("single", "d", ("plate_num", "plate_num", "username", "username"))

    assert b_key not in negated_undetermined
    assert c_key in negated_undetermined
    assert d_key in negated_undetermined
    assert positive_undetermined == {b_key, c_key, d_key}


@pytest.mark.parametrize(
    ("constraint_name", "base_result"),
    [
        ("ready not later", 0),
        ("not ready not later", 1),
    ],
)
def test_gather_undetermined_uses_only_leading_not_for_short_circuit(
    constraint_name,
    base_result,
):
    dependency: Dep = (
        "chain",
        [
            ("single", constraint_name, {"id": "id"}),
            ("single", "trailing", {"id": "id"}),
        ],
    )

    assert gather_undetermined_constr_set(
        dependency,
        {("single", "ready not later", ("id", "id")): base_result},
    ) == {("single", "trailing", ("id", "id"))}


def test_verify_generation_success_replays_internal_not_link_without_exception(
    monkeypatch,
):
    import env.gen_helpers.task_verification as task_verification

    action_calls: list[str] = []

    class _InternalNotDomain:
        def __init__(self, data=None, *_args, **_kwargs):
            self.data = data or {}
            setattr(self, "ready not later", self._linked_action)

        def _linked_action(self, id):
            action_calls.append(id)
            return True, False

        def target(self, id):
            return False

    class _InternalNotStrict:
        def __init__(
            self,
            data=None,
            action_deps_innate=None,
            action_deps=None,
            dep_params=None,
        ):
            del action_deps_innate, action_deps, dep_params
            self.data = data or {}
            self.domain = _InternalNotDomain(self.data)
            setattr(self, "ready not later", self._linked_action)

        def _linked_action(self, id, **kwargs):
            kwargs.pop("disable_addons", None)
            return self.domain._linked_action(id)

        def evaluation_get_domain_system(self):
            return self.domain

        def evaluation_get_state_tracker(self):
            return object()

        def evaluation_get_database(self):
            return self.data

        def target(self, id, **kwargs):
            kwargs.pop("disable_addons", None)
            return self.domain.target(id)

    monkeypatch.setattr(
        task_verification,
        "domain_keys",
        {
            "internal_not_replay": _InternalNotDomain,
            "internal_not_replay_strict": _InternalNotStrict,
        },
    )
    dependency: Dep = (
        "single",
        "ready not later",
        {"id": "id"},
    )

    result = verify_generation_success(
        task_obj=VerificationTaskPayload.from_dicts({}, {}, {"id": "A1"}),
        domain_str="internal_not_replay",
        user_goal="target",
        act_innate_deps={"ready not later": None, "target": None},
        act_def_deps={"ready not later": None, "target": dependency},
        act_def_dep_perms={"ready not later": None, "target": dependency},
        task_single={("single", "ready not later", ("id", "id")): 1},
        task_succ=False,
        constr_action_succ=False,
        cl={"condition": ("ready not later", {"id": "id"})},
        cd={},
        action_parameters={"ready not later": {"id"}, "target": {"id"}},
    )

    assert (result[0] & 1) == 0
    assert ("ready not later", (True, False)) in result[4]
    assert "A1" in action_calls
