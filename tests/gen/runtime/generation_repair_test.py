"""Tests for pure deterministic generation dependency repair."""

import copy
import json
from typing import Any

import pytest

import env.gen_helpers.generation_diagnostics as generation_diagnostics
import env.gen_helpers.generation_repair as generation_repair_module
from env.gen_helpers.generation_diagnostics import (
    FROZEN_BLUEPRINT_TERMINAL_ISSUE_CODES,
    SCENARIO_REGENERATION_ISSUE_CODES,
    UNAVAILABLE_OR_ERROR_ISSUE_CODES,
)
from env.gen_helpers.generation_outputs import (
    build_repaired_task_sequence_additional_info,
)
from env.gen_helpers.sequence_identity import (
    build_constraint_result_vector,
    build_sequence_identity,
    canonical_dependency_identity,
)
from env.gen_helpers.generation_repair import (
    DependencyDrift,
    DependencyRepairError,
    GenerationRunRepairResult,
    RepairClassification,
    SequenceRepairReplayResult,
    TRUTH_MIGRATION_ASSIGNMENT_LIMIT,
    TruthMigrationStatus,
    classify_dependency_drift,
    migrate_constraint_truth_assignment,
    migrate_sequence_truth_assignments,
    repair_generation_run,
    repair_expanded_dependency,
    repair_original_dependency,
)
from env.helpers import Dep
from env.variables import GEN_KEYS, REPLAY_EVIDENCE_SCHEMA_VERSION


ACTION = "submit_request"
OLD_REQUIRED: Dep = ("single", "legacy_required", {"account_id": "account_id"})
ACCOUNT_EXISTS: Dep = (
    "single", "account_exists", {"account_id": "account_id"}
)
NOT_SUSPENDED: Dep = (
    "single", "not suspended", {"account_id": "account_id"}
)
NEW_REQUIRED: Dep = (
    "and",
    [ACCOUNT_EXISTS, NOT_SUSPENDED],
)
NESTED_CUSTOM: Dep = (
    "or",
    [
        ("single", "manager_approved", {"account_id": "account_id"}),
        ("single", "not approval_required", {"account_id": "account_id"}),
    ],
)
REMOVED_CUSTOM: Dep = ("single", "legacy_override", {"account_id": "account_id"})
CURRENT_WITH_CUSTOM: Dep = (
    "and", [ACCOUNT_EXISTS, NOT_SUSPENDED, NESTED_CUSTOM]
)


def test_classify_unchanged_original_with_changed_expansion():
    original: dict[str, Dep] = {
        "authenticate": ("single", "logged_in", {"account_id": "account_id"}),
        ACTION: ("single", "authenticated", {"account_id": "account_id"}),
    }
    stale_expanded = dict(original)

    drift = classify_dependency_drift(
        original,
        stale_expanded,
        {"authenticate": [original["authenticate"]], ACTION: [original[ACTION]]},
        {"authenticated": ("authenticate", {"account_id": "account_id"})},
        {},
        {"authenticate": {"account_id"}, ACTION: {"account_id"}},
    )

    assert drift is DependencyDrift.EXPANDED


def test_repair_original_replaces_required_and_preserves_nested_current_customization():
    stored: dict[str, Dep] = {
        ACTION: ("and", [OLD_REQUIRED, NESTED_CUSTOM, REMOVED_CUSTOM]),
    }

    repaired = repair_original_dependency(
        stored,
        {ACTION: [NEW_REQUIRED, CURRENT_WITH_CUSTOM]},
        {ACTION: OLD_REQUIRED},
        {ACTION: [NESTED_CUSTOM, REMOVED_CUSTOM]},
        {ACTION: NEW_REQUIRED},
        {ACTION: [NESTED_CUSTOM]},
    )

    assert repaired.dependencies == {ACTION: CURRENT_WITH_CUSTOM}
    assert repaired.changed_actions == (ACTION,)


def test_repair_original_does_not_infer_parameter_equivalence():
    differently_bound_custom: Dep = (
        "single",
        "manager_approved",
        {"account_id": "legacy_account_id"},
    )
    current_custom: Dep = (
        "single",
        "manager_approved",
        {"account_id": "account_id"},
    )

    repaired = repair_original_dependency(
        {ACTION: ("and", [OLD_REQUIRED, differently_bound_custom])},
        {
            ACTION: [
                NEW_REQUIRED,
                ("and", [ACCOUNT_EXISTS, NOT_SUSPENDED, current_custom]),
            ]
        },
        {ACTION: OLD_REQUIRED},
        {ACTION: [differently_bound_custom]},
        {ACTION: NEW_REQUIRED},
        {ACTION: [current_custom]},
    )

    assert repaired.dependencies == {ACTION: NEW_REQUIRED}


def test_repair_original_returns_already_current_no_op():
    repaired = repair_original_dependency(
        {ACTION: CURRENT_WITH_CUSTOM},
        {ACTION: [NEW_REQUIRED, CURRENT_WITH_CUSTOM]},
        {ACTION: NEW_REQUIRED},
        {ACTION: [NESTED_CUSTOM]},
        {ACTION: NEW_REQUIRED},
        {ACTION: [NESTED_CUSTOM]},
    )

    assert repaired.dependencies == {ACTION: CURRENT_WITH_CUSTOM}
    assert repaired.changed_actions == ()


def test_repair_original_refuses_non_unique_authored_migration():
    alternative_required: Dep = (
        "single", "alternate_required", {"account_id": "account_id"}
    )

    with pytest.raises(DependencyRepairError) as exc_info:
        repair_original_dependency(
            {ACTION: ("and", [OLD_REQUIRED, NESTED_CUSTOM])},
            {
                ACTION: [
                    ("and", [NEW_REQUIRED, NESTED_CUSTOM]),
                    ("and", [alternative_required, NESTED_CUSTOM]),
                ]
            },
            {ACTION: OLD_REQUIRED},
            {ACTION: [NESTED_CUSTOM]},
            {ACTION: NEW_REQUIRED},
            {ACTION: [NESTED_CUSTOM]},
        )

    assert exc_info.value.classification is RepairClassification.REPAIR_UNAVAILABLE


def test_repair_original_refuses_missing_current_action_metadata():
    with pytest.raises(DependencyRepairError) as exc_info:
        repair_original_dependency({ACTION: OLD_REQUIRED}, {}, {}, {}, {}, {})

    assert exc_info.value.classification is RepairClassification.REPAIR_UNAVAILABLE


def test_repair_original_does_not_invent_constraint_moved_required_to_customizable():
    moved_unit: Dep = (
        "single", "policy_checked", {"account_id": "account_id"}
    )

    repaired = repair_original_dependency(
        {ACTION: moved_unit},
        {
            ACTION: [
                NEW_REQUIRED,
                ("and", [ACCOUNT_EXISTS, NOT_SUSPENDED, moved_unit]),
            ]
        },
        {ACTION: moved_unit},
        {ACTION: []},
        {ACTION: NEW_REQUIRED},
        {ACTION: [moved_unit]},
    )

    assert repaired.dependencies == {ACTION: NEW_REQUIRED}


def test_repair_original_refuses_missing_old_role_metadata_before_no_op():
    with pytest.raises(DependencyRepairError) as exc_info:
        repair_original_dependency(
            {ACTION: CURRENT_WITH_CUSTOM},
            {ACTION: [NEW_REQUIRED, CURRENT_WITH_CUSTOM]},
            {},
            {},
            {ACTION: NEW_REQUIRED},
            {ACTION: [NESTED_CUSTOM]},
        )

    assert exc_info.value.classification is RepairClassification.REPAIR_UNAVAILABLE


def test_repair_expanded_preserves_original_and_reports_changed_actions():
    original: dict[str, Dep] = {
        "authenticate": ("single", "logged_in", {"account_id": "account_id"}),
        ACTION: ("single", "authenticated", {"account_id": "account_id"}),
    }
    stale_expanded = dict(original)

    repaired = repair_expanded_dependency(
        original,
        stale_expanded,
        {"authenticated": ("authenticate", {"account_id": "account_id"})},
        {},
        {"authenticate": {"account_id"}, ACTION: {"account_id"}},
    )

    assert original[ACTION] == (
        "single", "authenticated", {"account_id": "account_id"}
    )
    assert repaired.dependencies[ACTION] == (
        "chain",
        [
            ("single", "logged_in", {"account_id": "account_id"}),
            ("single", "authenticated", {"account_id": "account_id"}),
        ],
    )
    assert repaired.changed_actions == (ACTION,)


@pytest.mark.parametrize(
    ("original", "action_parameters"),
    [
        (
            {ACTION: ("single", "authenticated", {"account_id": "account_id"})},
            {ACTION: {"account_id"}},
        ),
        (
            {
                "authenticate": (
                    "single", "logged_in", {"account_id": "account_id"}
                ),
                ACTION: (
                    "single", "authenticated", {"account_id": "account_id"}
                ),
            },
            {ACTION: {"account_id"}},
        ),
    ],
)
def test_repair_expanded_refuses_incomplete_constraint_link_closure(
    original: dict[str, Dep],
    action_parameters: dict[str, set[str]],
):
    with pytest.raises(DependencyRepairError) as exc_info:
        repair_expanded_dependency(
            original,
            original,
            {"authenticated": ("authenticate", {"account_id": "account_id"})},
            {},
            action_parameters,
        )

    assert exc_info.value.classification is RepairClassification.REPAIR_UNAVAILABLE


def test_classify_dependency_drift_refuses_incomplete_constraint_link_closure():
    original: dict[str, Dep] = {
        ACTION: ("single", "authenticated", {"account_id": "account_id"})
    }

    with pytest.raises(DependencyRepairError) as exc_info:
        classify_dependency_drift(
            original,
            original,
            {ACTION: [original[ACTION]]},
            {"authenticated": ("authenticate", {"account_id": "account_id"})},
            {},
            {ACTION: {"account_id"}},
        )

    assert exc_info.value.classification is RepairClassification.REPAIR_UNAVAILABLE


def test_repair_expanded_accepts_actual_link_shape_with_unmapped_fresh_parameter():
    original: dict[str, Dep] = {
        "login": (
            "single",
            "credentials_valid",
            {"username": "username", "password": "password"},
        ),
        ACTION: ("single", "logged_in", {"username": "buyer_username"}),
    }

    repaired = repair_expanded_dependency(
        original,
        original,
        {"logged_in": ("login", {"username": "username"})},
        {},
        {"login": {"username", "password"}, ACTION: {"buyer_username"}},
    )

    assert repaired.dependencies[ACTION] == (
        "chain",
        [
            (
                "single",
                "credentials_valid",
                {"username": "buyer_username", "password": "password"},
            ),
            ("single", "logged_in", {"username": "buyer_username"}),
        ],
    )


def test_repair_expanded_applies_outer_mapping_before_nested_constraint_link():
    original: dict[str, Dep] = {
        "login": (
            "single",
            "credentials_valid",
            {"username": "username", "password": "password"},
        ),
        ACTION: ("single", "eligible", {"account_id": "buyer_account"}),
    }

    repaired = repair_expanded_dependency(
        original,
        original,
        {"logged_in": ("login", {"username": "username"})},
        {
            "eligible": (
                "single", "logged_in", {"username": "account_id"}
            )
        },
        {"login": {"username", "password"}, ACTION: {"buyer_account"}},
    )

    assert repaired.dependencies[ACTION] == (
        "chain",
        [
            (
                "single",
                "credentials_valid",
                {"username": "buyer_account", "password": "password"},
            ),
            ("single", "logged_in", {"username": "buyer_account"}),
            ("single", "eligible", {"account_id": "buyer_account"}),
        ],
    )


@pytest.mark.parametrize(
    "malformed_link",
    [
        ("login", {"unknown": "username"}),
        ("login", {"username": "missing_placeholder"}),
        ("login", None),
        ("login", {"username": 7}),
    ],
)
def test_repair_expanded_normalizes_malformed_direct_link_mapping(
    malformed_link: Any,
):
    original: dict[str, Dep] = {
        "login": None,
        ACTION: ("single", "logged_in", {"username": "buyer_username"}),
    }

    with pytest.raises(DependencyRepairError) as exc_info:
        repair_expanded_dependency(
            original,
            original,
            {"logged_in": malformed_link},
            {},
            {"login": {"username", "password"}, ACTION: {"buyer_username"}},
        )

    assert exc_info.value.classification is RepairClassification.REPAIR_UNAVAILABLE


def test_repair_expanded_refuses_unresolved_nested_constraint_placeholder():
    original: dict[str, Dep] = {
        "login": None,
        ACTION: ("single", "eligible", {"account_id": "buyer_account"}),
    }

    with pytest.raises(DependencyRepairError) as exc_info:
        repair_expanded_dependency(
            original,
            original,
            {"logged_in": ("login", {"username": "username"})},
            {
                "eligible": (
                    "single", "logged_in", {"username": "missing_outer"}
                )
            },
            {"login": {"username", "password"}, ACTION: {"buyer_account"}},
        )

    assert exc_info.value.classification is RepairClassification.REPAIR_UNAVAILABLE


def test_classify_normalizes_malformed_link_mapping_to_repair_unavailable():
    original: dict[str, Dep] = {
        "login": None,
        ACTION: ("single", "logged_in", {"username": "buyer_username"}),
    }

    with pytest.raises(DependencyRepairError) as exc_info:
        classify_dependency_drift(
            original,
            original,
            {"login": [None], ACTION: [original[ACTION]]},
            {"logged_in": ("login", {"username": "missing_placeholder"})},
            {},
            {"login": {"username", "password"}, ACTION: {"buyer_username"}},
        )

    assert exc_info.value.classification is RepairClassification.REPAIR_UNAVAILABLE


def test_repair_expanded_detects_self_cycle_before_fresh_names_change_memo_key():
    original: dict[str, Dep] = {
        "cycle_action": (
            "single", "loop", {"left": "x", "right": "y"}
        )
    }

    with pytest.raises(DependencyRepairError) as exc_info:
        repair_expanded_dependency(
            original,
            original,
            {"loop": ("cycle_action", {"x": "right"})},
            {},
            {"cycle_action": {"x", "y"}},
        )

    assert exc_info.value.classification is RepairClassification.REPAIR_UNAVAILABLE


def test_classify_detects_mapping_changing_self_cycle():
    original: dict[str, Dep] = {
        "cycle_action": (
            "single", "loop", {"left": "x", "right": "y"}
        )
    }

    with pytest.raises(DependencyRepairError) as exc_info:
        classify_dependency_drift(
            original,
            original,
            {"cycle_action": [original["cycle_action"]]},
            {"loop": ("cycle_action", {"x": "right"})},
            {},
            {"cycle_action": {"x", "y"}},
        )

    assert exc_info.value.classification is RepairClassification.REPAIR_UNAVAILABLE


def test_repair_expanded_normalizes_defensive_recursion_error(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        generation_repair_module,
        "_validate_constraint_link_closure",
        lambda *_args: (_ for _ in ()).throw(RecursionError("defensive")),
    )

    with pytest.raises(DependencyRepairError) as exc_info:
        repair_expanded_dependency({ACTION: None}, {ACTION: None}, {}, {}, {ACTION: set()})

    assert exc_info.value.classification is RepairClassification.REPAIR_UNAVAILABLE


def test_repair_original_handles_many_customizable_units_without_subset_enumeration(
    monkeypatch: pytest.MonkeyPatch,
):
    required: Dep = ("single", "required", {"id": "id"})
    customizable: list[Dep] = [
        ("single", f"custom_{index}", {"id": "id"})
        for index in range(28)
    ]
    stored: Dep = ("and", [required, customizable[2], customizable[25]])

    def fail_eager_enumeration(*_args, **_kwargs):
        raise AssertionError("eager subset enumeration used")

    monkeypatch.setattr(
        generation_repair_module,
        "combinations",
        fail_eager_enumeration,
        raising=False,
    )

    repaired = repair_original_dependency(
        {ACTION: stored},
        {ACTION: [stored]},
        {ACTION: required},
        {ACTION: customizable},
        {ACTION: required},
        {ACTION: customizable},
    )

    assert repaired.dependencies == {ACTION: stored}
    assert repaired.changed_actions == ()


def test_repair_original_refuses_ambiguous_overlapping_role_factor():
    shared: Dep = ("single", "shared", {"id": "id"})

    with pytest.raises(DependencyRepairError) as exc_info:
        repair_original_dependency(
            {ACTION: shared},
            {ACTION: [shared]},
            {ACTION: shared},
            {ACTION: [shared]},
            {ACTION: shared},
            {ACTION: [shared]},
        )

    assert exc_info.value.classification is RepairClassification.REPAIR_UNAVAILABLE


@pytest.mark.parametrize(
    ("required", "alternative"),
    [
        (
            ("single", "A", {"id": "id"}),
            ("single", "B", {"id": "id"}),
        ),
        (
            ("single", "not A", {"id": "id"}),
            ("single", "B", {"id": "id"}),
        ),
        (
            (
                "chain",
                [
                    ("single", "A", {"id": "id"}),
                    ("single", "B", {"id": "id"}),
                ],
            ),
            ("single", "not A", {"id": "id"}),
        ),
    ],
)
def test_repair_original_refuses_cross_unit_absorption_ambiguity(
    required: Dep,
    alternative: Dep,
):
    absorbing_custom: Dep = ("or", [required, alternative])

    with pytest.raises(DependencyRepairError) as exc_info:
        repair_original_dependency(
            {ACTION: required},
            {ACTION: [required]},
            {ACTION: required},
            {ACTION: [absorbing_custom]},
            {ACTION: required},
            {ACTION: [absorbing_custom]},
        )

    assert exc_info.value.classification is RepairClassification.REPAIR_UNAVAILABLE


def test_repair_original_decodes_valid_composite_simplification_path():
    a: Dep = ("single", "A", {"id": "id"})
    b: Dep = ("single", "B", {"id": "id"})
    not_a: Dep = ("single", "not A", {"id": "id"})
    required: Dep = ("or", [a, b])
    selected_target: Dep = ("and", [not_a, b])

    repaired = repair_original_dependency(
        {ACTION: selected_target},
        {ACTION: [required, selected_target]},
        {ACTION: required},
        {ACTION: [not_a]},
        {ACTION: required},
        {ACTION: [not_a]},
    )

    assert repaired.dependencies == {ACTION: selected_target}
    assert repaired.changed_actions == ()


def test_repair_original_decodes_synthesized_nested_or_target_factor():
    a: Dep = ("single", "A", {"id": "id"})
    b: Dep = ("single", "B", {"id": "id"})
    c: Dep = ("single", "C", {"id": "id"})
    not_c: Dep = ("single", "not C", {"id": "id"})
    required: Dep = ("or", [a, b, c])
    selected_target: Dep = ("and", [not_c, ("or", [a, b])])

    repaired = repair_original_dependency(
        {ACTION: selected_target},
        {ACTION: [required, selected_target]},
        {ACTION: required},
        {ACTION: [not_c]},
        {ACTION: required},
        {ACTION: [not_c]},
    )

    assert repaired.dependencies == {ACTION: selected_target}
    assert repaired.changed_actions == ()


def test_repair_original_complex_search_exceeding_bound_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
):
    a: Dep = ("single", "A", {"id": "id"})
    b: Dep = ("single", "B", {"id": "id"})
    required: Dep = ("or", [a, b])
    impossible_target: Dep = (
        "chain", [("single", "X", {"id": "id"}), ("single", "Y", {"id": "id"})]
    )
    customizable: list[Dep] = [
        ("single", "not A", {"id": "id"}),
        ("single", "not B", {"id": "id"}),
        ("or", [a, ("single", "C", {"id": "id"})]),
    ]
    monkeypatch.setattr(generation_repair_module, "ROLE_DECODE_WORK_LIMIT", 4)

    with pytest.raises(DependencyRepairError, match="exceeded work limit"):
        repair_original_dependency(
            {ACTION: impossible_target},
            {ACTION: [impossible_target]},
            {ACTION: required},
            {ACTION: customizable},
            {ACTION: required},
            {ACTION: customizable},
        )


def test_classification_prioritizes_authored_drift_over_expansion_drift():
    drift = classify_dependency_drift(
        {ACTION: OLD_REQUIRED},
        {ACTION: OLD_REQUIRED},
        {ACTION: [NEW_REQUIRED]},
        {},
        {},
        {ACTION: {"account_id"}},
    )

    assert drift is DependencyDrift.ORIGINAL


def _single(name: str) -> Dep:
    return ("single", name, {"id": "id"})


def _base_key(name: str) -> tuple:
    return ("single", name, ("id", "id"))


def test_new_positive_literal_preserves_base_true():
    old = _single("A")
    corrected: Dep = ("and", [old, _single("B")])

    migrated = migrate_constraint_truth_assignment(
        old,
        corrected,
        {_base_key("A"): 1},
        expected_result=1,
    )

    assert migrated.status is TruthMigrationStatus.MIGRATED
    assert migrated.base_results == {_base_key("A"): 1, _base_key("B"): 1}


def test_new_negative_literal_preserves_base_false():
    old = _single("A")
    corrected: Dep = ("and", [old, _single("not B")])

    migrated = migrate_constraint_truth_assignment(
        old,
        corrected,
        {_base_key("A"): 1},
        expected_result=1,
    )

    assert migrated.status is TruthMigrationStatus.MIGRATED
    assert migrated.base_results == {_base_key("A"): 1, _base_key("B"): 0}


def test_nested_and_or_migration_preserves_existing_atomic_values():
    old: Dep = ("or", [_single("A"), _single("not B")])
    corrected: Dep = (
        "and",
        [old, ("or", [_single("C"), _single("not D")])],
    )

    migrated = migrate_constraint_truth_assignment(
        old,
        corrected,
        {_base_key("A"): 0, _base_key("B"): 0},
        expected_result=1,
    )

    assert migrated.status is TruthMigrationStatus.MIGRATED
    assert migrated.base_results[_base_key("A")] == 0
    assert migrated.base_results[_base_key("B")] == 0
    assert (
        migrated.base_results[_base_key("C")] == 1
        or migrated.base_results[_base_key("D")] == 0
    )


def test_failed_action_retains_existing_false_witness_and_satisfies_new_literals():
    old = _single("B")
    corrected: Dep = (
        "and",
        [_single("A"), old, _single("not C")],
    )

    migrated = migrate_constraint_truth_assignment(
        old,
        corrected,
        {_base_key("B"): 0},
        expected_result=0,
    )

    assert migrated.status is TruthMigrationStatus.MIGRATED
    assert migrated.base_results == {
        _base_key("A"): 1,
        _base_key("B"): 0,
        _base_key("C"): 0,
    }
    assert migrated.ignored_constraints == set()


def test_chain_keeps_old_failure_witness_and_marks_later_new_leaf_ignored():
    old = _single("purchase_membership")
    corrected: Dep = (
        "chain",
        [old, _single("all_products_returnable")],
    )

    migrated = migrate_constraint_truth_assignment(
        old,
        corrected,
        {_base_key("purchase_membership"): 0},
        expected_result=0,
    )

    assert migrated.status is TruthMigrationStatus.MIGRATED
    assert migrated.base_results[_base_key("purchase_membership")] == 0
    assert migrated.base_results[_base_key("all_products_returnable")] == 0
    assert migrated.display_results[_base_key("all_products_returnable")] == 0
    assert migrated.ignored_constraints == {_base_key("all_products_returnable")}


def test_chain_short_circuit_inverts_ignored_negative_literal_display():
    old = _single("A")
    corrected: Dep = ("chain", [old, _single("not B")])

    migrated = migrate_constraint_truth_assignment(
        old,
        corrected,
        {_base_key("A"): 0},
        expected_result=0,
    )

    assert migrated.status is TruthMigrationStatus.MIGRATED
    assert migrated.base_results[_base_key("B")] == 1
    assert migrated.display_results[_base_key("B")] == 1
    assert migrated.ignored_constraints == {_base_key("B")}


def test_nested_or_failure_assigns_negative_literal_false():
    old = _single("A")
    corrected: Dep = ("or", [old, _single("not C")])

    migrated = migrate_constraint_truth_assignment(
        old,
        corrected,
        {_base_key("A"): 0},
        expected_result=0,
    )

    assert migrated.status is TruthMigrationStatus.MIGRATED
    assert migrated.base_results[_base_key("A")] == 0
    assert migrated.base_results[_base_key("C")] == 1


def test_truth_migration_returns_unsatisfiable_without_changing_existing_value():
    old = _single("A")

    migrated = migrate_constraint_truth_assignment(
        old,
        _single("not A"),
        {_base_key("A"): 1},
        expected_result=1,
    )

    assert migrated.status is TruthMigrationStatus.UNSATISFIABLE_BLUEPRINT
    assert migrated.base_results == {_base_key("A"): 1}
    assert migrated.display_results == {_base_key("A"): 1}
    assert migrated.ignored_constraints == set()


def test_sequence_truth_migration_rebuilds_identity_from_frozen_order_and_labels():
    actions = ["first", "second"]
    old_dependencies = {"first": _single("A"), "second": _single("B")}
    corrected_dependencies: dict[str, Dep] = {
        "first": ("and", [_single("A"), _single("not C")]),
        "second": _single("B"),
    }

    migrated = migrate_sequence_truth_assignments(
        sequence_id="A",
        actions=actions,
        old_dependencies_by_action=old_dependencies,
        corrected_dependencies_by_action=corrected_dependencies,
        old_action_task_perms=[{_base_key("A"): 1}, {_base_key("B"): 0}],
        action_task_results=[1, 0],
        other_sequence_identities={},
    )

    assert migrated.status is TruthMigrationStatus.MIGRATED
    assert migrated.sequence_identity is not None
    assert [step[0] for step in migrated.sequence_identity["step_keys"]] == actions
    assert [step[2] for step in migrated.sequence_identity["step_keys"]] == [1, 0]
    assert migrated.action_task_perms[0][_base_key("C")] == 0


def test_sequence_truth_migration_rejects_duplicate_repaired_identity():
    actions = ["first"]
    old_dependencies = {"first": _single("A")}
    corrected_dependencies: dict[str, Dep] = {
        "first": ("and", [_single("A"), _single("B")]),
    }
    existing = build_sequence_identity(
        actions,
        corrected_dependencies,
        [{_base_key("A"): 1, _base_key("B"): 1}],
        [1],
    )

    with pytest.raises(ValueError, match="duplicate sequence identity.*0.*1"):
        migrate_sequence_truth_assignments(
            sequence_id="1",
            actions=actions,
            old_dependencies_by_action=old_dependencies,
            corrected_dependencies_by_action=corrected_dependencies,
            old_action_task_perms=[{_base_key("A"): 1}],
            action_task_results=[1],
            other_sequence_identities={"0": existing},
        )


def test_unsatisfiable_sequence_returns_original_assignments_without_identity():
    old_perms = [{_base_key("A"): 1}]

    migrated = migrate_sequence_truth_assignments(
        sequence_id="0",
        actions=["first"],
        old_dependencies_by_action={"first": _single("A")},
        corrected_dependencies_by_action={"first": _single("not A")},
        old_action_task_perms=old_perms,
        action_task_results=[1],
        other_sequence_identities={},
    )

    assert migrated.status is TruthMigrationStatus.UNSATISFIABLE_BLUEPRINT
    assert migrated.action_task_perms == old_perms
    assert migrated.action_task_perms is not old_perms
    assert migrated.sequence_identity is None


def test_old_ignored_base_value_is_not_frozen_in_corrected_dependency():
    old: Dep = ("chain", [_single("A"), _single("B")])

    migrated = migrate_constraint_truth_assignment(
        old,
        _single("B"),
        {_base_key("A"): 0, _base_key("B"): 1},
        expected_result=0,
    )

    assert migrated.status is TruthMigrationStatus.MIGRATED
    assert migrated.base_results == {_base_key("B"): 0}


def _dependency_exceeding_truth_migration_limit() -> Dep:
    new_literal_count = TRUTH_MIGRATION_ASSIGNMENT_LIMIT.bit_length()
    assert 2**new_literal_count > TRUTH_MIGRATION_ASSIGNMENT_LIMIT
    return (
        "and",
        [_single("A")]
        + [_single(f"new_{index}") for index in range(new_literal_count)],
    )


def test_truth_migration_returns_repair_unavailable_before_large_search(
    monkeypatch: pytest.MonkeyPatch,
):
    old_results = {_base_key("A"): 1}
    monkeypatch.setattr(
        generation_repair_module,
        "product",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("assignment search was enumerated")
        ),
    )

    migrated = migrate_constraint_truth_assignment(
        _single("A"),
        _dependency_exceeding_truth_migration_limit(),
        old_results,
        expected_result=1,
    )

    assert migrated.status is TruthMigrationStatus.REPAIR_UNAVAILABLE
    assert migrated.base_results == old_results


def test_sequence_truth_migration_propagates_repair_unavailable_without_identity():
    old_perms = [{_base_key("A"): 1}]

    migrated = migrate_sequence_truth_assignments(
        sequence_id="0",
        actions=["first"],
        old_dependencies_by_action={"first": _single("A")},
        corrected_dependencies_by_action={
            "first": _dependency_exceeding_truth_migration_limit()
        },
        old_action_task_perms=old_perms,
        action_task_results=[1],
        other_sequence_identities={},
    )

    assert migrated.status is TruthMigrationStatus.REPAIR_UNAVAILABLE
    assert migrated.action_task_perms == old_perms
    assert migrated.action_task_perms is not old_perms
    assert migrated.sequence_identity is None


def _paired_sequence(
    dependency: Dep,
    *,
    result: int = 1,
    action: str = ACTION,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if (
        not isinstance(dependency, tuple)
        or len(dependency) != 3
        or dependency[0] != "single"
    ):
        raise ValueError("paired test fixture requires one atomic dependency")
    base_results = {_base_key(dependency[1].removeprefix("not ")): result}
    identity = build_sequence_identity(
        [action], {action: dependency}, [base_results], [result]
    )
    task = {
        GEN_KEYS.USER_GOAL_LIST: [action],
        GEN_KEYS.SEQ_SEED: "seed",
        GEN_KEYS.USER_KNOWN_LIST: [{"account_id": "A1"}],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [result],
        GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST: [-1],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {action: dependency},
        GEN_KEYS.ACTION_DEPENDENCIES: {action: dependency},
        GEN_KEYS.INITIAL_DATABASE: {"accounts": {}},
        GEN_KEYS.DEPENDENCY_PARAMETERS: {},
        GEN_KEYS.SIMULATED_USER_PROMPT_LIST: ["prompt"],
        GEN_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST: ["one round"],
    }
    task_info = {
        GEN_KEYS.VERIFICATION_RESULTS_LIST: ["no issue"],
        GEN_KEYS.SEQUENCE_IDENTITY: identity,
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [
            {"action_index": 0, "action": action, "fields": []}
        ],
    }
    return task, task_info


def test_historical_no_issue_does_not_enter_deterministic_task_info_repair():
    from argparse import Namespace

    from env.gen_helpers.generation_dry_run import _validate_task_info

    dependency = _single("current_constraint")
    task, task_info = _paired_sequence(dependency)
    issue = _validate_task_info(
        Namespace(),
        "0",
        task,
        task_info,
        Namespace(
            innate_dependencies={},
            constraint_links={},
            constraint_dependencies={},
            action_parameters={ACTION: {"id"}},
        ),
    )
    sequence_issue_codes = {} if issue is None else {"0": issue.code}

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes=sequence_issue_codes,
        current_original_variants={ACTION: [dependency]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={ACTION: {"id"}},
        replay_callback=_matching_replay,
    )

    assert issue is None
    assert repaired.classifications["0"] is RepairClassification.UNCHANGED
    assert repaired.tasks["0"] == task
    assert repaired.tasks_info["0"] == task_info


def _corrupt_redundant_result_vector(
    task_info: dict[str, Any], corruption: str
) -> dict[str, Any]:
    corrupted = copy.deepcopy(task_info)
    identity = corrupted[GEN_KEYS.SEQUENCE_IDENTITY]
    stringified_key = next(iter(identity["constraint_results"][0]))

    def replace_redundant_vector(vector: dict[str, Any]) -> None:
        identity["constraint_results"][0] = dict(vector)
        step_key = list(identity["step_keys"][0])
        step_key[3] = tuple(vector.items())
        identity["step_keys"][0] = tuple(step_key)
        identity["key"] = json.dumps(
            identity["step_keys"], sort_keys=True, separators=(",", ":")
        )

    if corruption == "value":
        identity["constraint_results"][0][stringified_key] = 0
    elif corruption == "key":
        identity["constraint_results"][0] = {
            '["single","other_constraint",null]': 1
        }
    elif corruption == "vector_count":
        identity["constraint_results"] = []
    elif corruption == "atomic_value":
        identity["constraint_results"][0][stringified_key] = 2
        step_key = list(identity["step_keys"][0])
        step_vector = list(step_key[3])
        step_vector[0] = (step_vector[0][0], 2)
        step_key[3] = tuple(step_vector)
        identity["step_keys"][0] = tuple(step_key)
        identity["key"] = json.dumps(
            identity["step_keys"], sort_keys=True, separators=(",", ":")
        )
    elif corruption == "matched_empty":
        replace_redundant_vector({})
    elif corruption == "matched_extra":
        replace_redundant_vector(
            {
                stringified_key: 1,
                '["single","extra_constraint",null]': 0,
            }
        )
    elif corruption == "matched_wrong":
        replace_redundant_vector(
            {'["single","wrong_constraint",null]': 1}
        )
    elif corruption == "float_top_level_vector":
        identity["constraint_results"][0][stringified_key] = 1.0
    elif corruption == "float_embedded_vector":
        step_key = list(identity["step_keys"][0])
        step_vector = list(step_key[3])
        step_vector[0] = (step_vector[0][0], 1.0)
        step_key[3] = tuple(step_vector)
        identity["step_keys"][0] = tuple(step_key)
        identity["key"] = json.dumps(
            identity["step_keys"], sort_keys=True, separators=(",", ":")
        )
    elif corruption == "float_step_outcome":
        step_key = list(identity["step_keys"][0])
        step_key[2] = 1.0
        identity["step_keys"][0] = tuple(step_key)
        identity["key"] = json.dumps(
            identity["step_keys"], sort_keys=True, separators=(",", ":")
        )
    elif corruption == "malformed_non_string_parameter":
        replace_redundant_vector(
            {'["single","contradictory_constraint",["id",1]]': 1}
        )
    else:
        replace_redundant_vector(
            {
                '["single","contradictory_constraint",'
                '[["id"],"id"]]': 1
            }
        )
    return corrupted


def _matching_replay(_sequence_id, _task, _task_info, expected_results):
    return SequenceRepairReplayResult(expected_results, None)


def _mismatching_replay(_sequence_id, _task, _task_info, expected_results):
    actual_results = copy.deepcopy(expected_results)
    actual_results[0][_base_key("new_constraint")] = 0
    return SequenceRepairReplayResult(
        actual_results, "SEMANTIC_REPLAY_MISMATCH"
    )


def test_expanded_drift_without_historical_enrichment_is_repair_unavailable():
    stale = _single("old_constraint")
    prerequisite = _single("new_constraint")
    corrected: Dep = ("chain", [prerequisite, stale])
    task, task_info = _paired_sequence(stale)

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "EXPANDED_DEPENDENCY_DRIFT"},
        current_original_variants={ACTION: [stale]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={"old_constraint": prerequisite},
        action_innate_dependencies={},
        action_parameters={ACTION: {"account_id"}},
        replay_callback=_mismatching_replay,
    )

    assert repaired.classifications["0"] is RepairClassification.REPAIR_UNAVAILABLE
    assert repaired.tasks["0"] == task
    assert repaired.tasks_info["0"] == task_info
    assert repaired.post_repair_issues == {}


def test_task_info_drift_repair_uses_enriched_tree_and_preserves_persisted_maps():
    original = {
        "login_user": None,
        ACTION: _single("logged_in_user"),
    }
    expanded = {
        "login_user": None,
        ACTION: _single("logged_in_user"),
    }
    innate = {
        "login_user": _single("internal_check_username_exist"),
        ACTION: _single("amount_positive_restr"),
    }
    links = {"logged_in_user": ("login_user", {})}
    action_parameters = {"login_user": set(), ACTION: set()}
    from env.helpers import (
        dfsgather_constr_singles_dep_list,
        gather_action_deps_with_additional_info,
        hashable_dep,
        insert_top_level_aid_into_action_deps,
    )

    enriched = gather_action_deps_with_additional_info(
        original,
        prune_dep=True,
        constr_links=links,
        act_innate_deps=innate,
        constr_deps={},
        action_parameters=action_parameters,
    )
    enriched = insert_top_level_aid_into_action_deps(
        enriched, innate, prune_dep=True
    )
    dependencies = dfsgather_constr_singles_dep_list(enriched[ACTION])
    base_results = {hashable_dep(dependency): 1 for dependency in dependencies}
    task = {
        GEN_KEYS.USER_GOAL_LIST: [ACTION],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [1],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: original,
        GEN_KEYS.ACTION_DEPENDENCIES: expanded,
    }
    task_info = {
        GEN_KEYS.SEQUENCE_IDENTITY: build_sequence_identity(
            [ACTION], enriched, [base_results], [1]
        ),
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [],
    }
    replay_inputs = []

    def matching_enriched_replay(_sid, replay_task, replay_info, expected):
        replay_inputs.append((replay_task, replay_info, expected))
        return SequenceRepairReplayResult(copy.deepcopy(expected), None)

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
        current_original_variants={
            "login_user": [None],
            ACTION: [_single("logged_in_user")],
        },
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links=links,
        constraint_dependencies={},
        action_innate_dependencies=innate,
        action_parameters=action_parameters,
        replay_callback=matching_enriched_replay,
    )

    assert repaired.classifications["0"] is RepairClassification.REPAIRED
    assert repaired.tasks["0"][GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] == original
    assert repaired.tasks["0"][GEN_KEYS.ACTION_DEPENDENCIES] == expanded
    assert repaired.tasks_info["0"][GEN_KEYS.SEQUENCE_IDENTITY] == task_info[
        GEN_KEYS.SEQUENCE_IDENTITY
    ]
    assert replay_inputs[0][0][GEN_KEYS.ACTION_DEPENDENCIES] == expanded
    assert replay_inputs[0][1][GEN_KEYS.SEQUENCE_IDENTITY] == task_info[
        GEN_KEYS.SEQUENCE_IDENTITY
    ]
    diagnostic_names = {
        entry[1][1]
        for entry in repaired.tasks_info["0"][GEN_KEYS.VERIFICATION_RESULTS_LIST][0]
    }
    assert {
        "login_user",
        "amount_positive_restr",
        "internal_check_username_exist",
    }.issubset(diagnostic_names)
    assert "logged_in_user" not in diagnostic_names
    assert repaired.tasks["0"][GEN_KEYS.ACTION_DEPENDENCIES][ACTION][1] == (
        "logged_in_user"
    )


def _assert_complete_task_info_repair_preserves_anchored_negation(
    dependency: Dep,
    *,
    base_name: str,
    base_result: int,
    leading_negated: bool,
) -> None:
    from argparse import Namespace

    from env.gen_helpers.generation_dry_run import _validate_task_info

    original = {"background_action": None, ACTION: dependency}
    base_key = _base_key(base_name)
    prerequisite_base_name = "prerequisite not later"
    prerequisite_key = _base_key(prerequisite_base_name)
    dependency_option = "gate" if leading_negated else "chain"
    prerequisite_dependency = _single(
        (
            "not prerequisite not later"
            if dependency_option == "gate"
            else prerequisite_base_name
        )
    )
    expected_enriched: dict[str, Dep] = {
        "background_action": None,
        ACTION: (
            dependency_option,
            [prerequisite_dependency, dependency],
        ),
    }
    expanded = copy.deepcopy(expected_enriched)
    expected_base_results = {
        prerequisite_key: 1,
        base_key: base_result,
    }
    expected_identity = build_sequence_identity(
        [ACTION],
        expected_enriched,
        [expected_base_results],
        [1],
    )
    task = {
        GEN_KEYS.USER_GOAL_LIST: [ACTION],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [1],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: original,
        GEN_KEYS.ACTION_DEPENDENCIES: expanded,
    }
    task_info = {
        GEN_KEYS.VERIFICATION_RESULTS_LIST: ["no issue"],
        GEN_KEYS.SEQUENCE_IDENTITY: expected_identity,
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [],
    }
    replay_inputs: list[list[dict[tuple, int]]] = []

    def matching_replay(_sid, replay_task, _replay_info, expected_results):
        replay_inputs.append(copy.deepcopy(expected_results))
        assert replay_task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] == original
        assert replay_task[GEN_KEYS.ACTION_DEPENDENCIES] == expanded
        return SequenceRepairReplayResult(copy.deepcopy(expected_results), None)

    action_parameters = {"background_action": set(), ACTION: {"id"}}
    constraint_dependencies = {
        base_name: _single(prerequisite_base_name),
    }
    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
        current_original_variants={
            "background_action": [None],
            ACTION: [dependency],
        },
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies=constraint_dependencies,
        action_innate_dependencies={},
        action_parameters=action_parameters,
        replay_callback=matching_replay,
    )

    assert repaired.classifications == {"0": RepairClassification.REPAIRED}
    assert repaired.post_repair_issues == {}
    assert repaired.tasks["0"][GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] == original
    assert repaired.tasks["0"][GEN_KEYS.ACTION_DEPENDENCIES] == expanded
    repaired_identity = repaired.tasks_info["0"][GEN_KEYS.SEQUENCE_IDENTITY]
    assert repaired_identity == expected_identity
    assert repaired_identity["constraint_results"] == [
        build_constraint_result_vector(expected_base_results)
    ]
    assert replay_inputs == [[expected_base_results]]
    assert repaired.tasks_info["0"][GEN_KEYS.VERIFICATION_RESULTS_LIST] == [
        [
            (
                f"expected {value} actual {value}",
                ("single", key[1], {"id": "id"}),
            )
            for key, value in sorted(
                expected_base_results.items(), key=lambda item: repr(item[0])
            )
        ]
    ]
    validation_context = Namespace(
        original_dependencies=original,
        innate_dependencies={},
        constraint_links={},
        constraint_dependencies=constraint_dependencies,
        action_parameters=action_parameters,
    )
    assert _validate_task_info(
        Namespace(),
        "0",
        repaired.tasks["0"],
        repaired.tasks_info["0"],
        validation_context,
    ) is None


def test_complete_task_info_repair_treats_internal_not_name_as_positive():
    _assert_complete_task_info_repair_preserves_anchored_negation(
        _single("ready not later"),
        base_name="ready not later",
        base_result=1,
        leading_negated=False,
    )


def test_complete_task_info_repair_preserves_genuine_leading_not_truth():
    _assert_complete_task_info_repair_preserves_anchored_negation(
        _single("not ready"),
        base_name="ready",
        base_result=0,
        leading_negated=True,
    )


def test_task_info_repair_migrates_parameterless_json_identity_to_canonical_null():
    from argparse import Namespace

    from env.gen_helpers.generation_dry_run import _validate_task_info

    dependency: Dep = ("single", "parameterless_constraint", None)
    canonical_result_key = ("single", "parameterless_constraint", None)
    task = {
        GEN_KEYS.USER_GOAL_LIST: [ACTION],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [1],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {ACTION: dependency},
        GEN_KEYS.ACTION_DEPENDENCIES: {ACTION: dependency},
    }
    identity = build_sequence_identity(
        [ACTION], {ACTION: dependency}, [{canonical_result_key: 1}], [1]
    )
    identity = json.loads(json.dumps(identity))
    json_result_key = '["single","parameterless_constraint",[]]'
    identity["step_keys"][0][1] = ["single", "parameterless_constraint", []]
    identity["step_keys"][0][3] = [[json_result_key, 1]]
    identity["constraint_results"][0] = {json_result_key: 1}
    identity["key"] = json.dumps(
        identity["step_keys"], sort_keys=True, separators=(",", ":")
    )
    task_info = {
        GEN_KEYS.SEQUENCE_IDENTITY: identity,
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [],
    }

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
        current_original_variants={ACTION: [dependency]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={ACTION: set()},
        replay_callback=_matching_replay,
    )

    repaired_identity = repaired.tasks_info["0"][GEN_KEYS.SEQUENCE_IDENTITY]
    assert repaired.classifications["0"] is RepairClassification.REPAIRED
    assert repaired_identity["step_keys"][0][1] == (
        "single",
        "parameterless_constraint",
        None,
    )
    assert list(repaired_identity["constraint_results"][0]) == [
        '["single","parameterless_constraint",null]'
    ]
    assert _validate_task_info(
        Namespace(),
        "0",
        repaired.tasks["0"],
        repaired.tasks_info["0"],
        Namespace(
            innate_dependencies={},
            constraint_links={},
            constraint_dependencies={},
            action_parameters={ACTION: set()},
        ),
    ) is None


def test_truth_migration_accepts_nonempty_json_list_of_pairs_identity():
    json_dependency: Any = [
        "single",
        "mapped_constraint",
        [["account_id", "account_id"]],
    ]
    canonical_dependency: Dep = (
        "single",
        "mapped_constraint",
        {"account_id": "account_id"},
    )
    canonical_result_key = (
        "single",
        "mapped_constraint",
        ("account_id", "account_id"),
    )
    migration_error = None

    try:
        migrated = migrate_constraint_truth_assignment(
            json_dependency,
            canonical_dependency,
            {canonical_result_key: 1},
            expected_result=1,
        )
    except Exception as error:
        migration_error = error
        migrated = None

    assert migration_error is None
    assert migrated is not None
    assert migrated.status is TruthMigrationStatus.MIGRATED
    assert migrated.base_results == {canonical_result_key: 1}


def test_truth_migration_normalizes_reordered_flat_hconstr_mapping():
    dependency: Dep = (
        "single",
        "mapped_constraint",
        {"account_id": "account_id", "region": "region"},
    )
    raw_key = (
        "single",
        "mapped_constraint",
        ("region", "region", "account_id", "account_id"),
    )
    canonical_key = (
        "single",
        "mapped_constraint",
        ("account_id", "account_id", "region", "region"),
    )

    migrated = migrate_constraint_truth_assignment(
        dependency,
        dependency,
        {raw_key: 1},
        expected_result=1,
    )

    assert migrated.status is TruthMigrationStatus.MIGRATED
    assert migrated.base_results == {canonical_key: 1}


@pytest.mark.parametrize("base_result", [0, 1])
def test_truth_migration_treats_internal_not_as_positive(base_result):
    dependency: Dep = ("single", "ready not later", None)
    base_results = {("single", "ready not later", None): base_result}

    migrated = migrate_constraint_truth_assignment(
        dependency,
        dependency,
        base_results,
        expected_result=base_result,
    )

    assert migrated.status is TruthMigrationStatus.MIGRATED
    assert migrated.base_results == base_results


@pytest.mark.parametrize("base_result", [0, 1])
def test_truth_migration_inverts_genuine_leading_not(base_result):
    dependency: Dep = ("single", "not ready", None)
    base_results = {("single", "ready", None): base_result}

    migrated = migrate_constraint_truth_assignment(
        dependency,
        dependency,
        base_results,
        expected_result=1 - base_result,
    )

    assert migrated.status is TruthMigrationStatus.MIGRATED
    assert migrated.base_results == base_results


@pytest.mark.parametrize(
    "dependency",
    [
        (
            "and",
            [
                ("single", "ready not later", None),
                ("single", "not blocked", None),
            ],
        ),
        (
            "or",
            [
                (
                    "and",
                    [
                        ("single", "ready not later", None),
                        ("single", "not blocked", None),
                    ],
                ),
                ("single", "fallback", None),
            ],
        ),
        (
            "chain",
            [
                ("single", "ready not later", None),
                ("single", "not blocked", None),
            ],
        ),
        (
            "gate",
            [
                (
                    "and",
                    [
                        ("single", "ready not later", None),
                        ("single", "not blocked", None),
                    ],
                ),
                ("single", "fallback", None),
            ],
        ),
    ],
    ids=["and", "or", "chain", "gate"],
)
def test_truth_migration_preserves_anchored_polarity_in_nested_roles(dependency):
    base_results = {
        ("single", "ready not later", None): 1,
        ("single", "blocked", None): 0,
        ("single", "fallback", None): 0,
    }

    migrated = migrate_constraint_truth_assignment(
        dependency,
        dependency,
        base_results,
        expected_result=1,
    )

    assert migrated.status is TruthMigrationStatus.MIGRATED
    assert migrated.base_results[("single", "ready not later", None)] == 1
    assert migrated.base_results[("single", "blocked", None)] == 0


@pytest.mark.parametrize("alias_values", [(1, 1), (1, 0)])
def test_truth_migration_rejects_duplicate_canonical_aliases(alias_values):
    dependency: Dep = ("single", "ready", None)

    with pytest.raises(DependencyRepairError):
        migrate_constraint_truth_assignment(
            dependency,
            dependency,
            {
                ("single", "ready", None): alias_values[0],
                ("single", "ready", ()): alias_values[1],
            },
            expected_result=1,
        )


@pytest.mark.parametrize("float_value", [0.0, 1.0])
def test_truth_migration_rejects_float_base_result(float_value):
    dependency: Dep = ("single", "ready", None)

    with pytest.raises(DependencyRepairError):
        migrate_constraint_truth_assignment(
            dependency,
            dependency,
            {("single", "ready", None): float_value},
            expected_result=int(float_value),
        )


@pytest.mark.parametrize("float_result", [0.0, 1.0])
def test_truth_migration_rejects_float_expected_result(float_result):
    dependency: Dep = ("single", "ready", None)

    with pytest.raises(DependencyRepairError):
        migrate_constraint_truth_assignment(
            dependency,
            dependency,
            {("single", "ready", None): int(float_result)},
            expected_result=float_result,
        )


@pytest.mark.parametrize("boolean_value", [False, True])
def test_truth_migration_normalizes_boolean_atomic_values(boolean_value):
    dependency: Dep = ("single", "ready", None)

    migrated = migrate_constraint_truth_assignment(
        dependency,
        dependency,
        {("single", "ready", None): boolean_value},
        expected_result=boolean_value,
    )

    normalized = migrated.base_results[("single", "ready", None)]
    assert normalized == int(boolean_value)
    assert type(normalized) is int


@pytest.mark.parametrize(
    "flat_parameters",
    [
        ("account_id", 1),
        (("account_id",), "account_id"),
    ],
)
def test_truth_migration_wraps_malformed_hconstr_parameter_parts(
    flat_parameters,
):
    dependency: Dep = (
        "single",
        "ready",
        {"account_id": "account_id"},
    )
    migration_error = None

    try:
        migrate_constraint_truth_assignment(
            dependency,
            dependency,
            {("single", "ready", flat_parameters): 1},
            expected_result=1,
        )
    except Exception as error:
        migration_error = error

    assert isinstance(migration_error, DependencyRepairError)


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
def test_truth_migration_rejects_corrupt_flat_hconstr_mapping(
    flat_parameters, collapsed_mapping
):
    dependency: Dep = (
        "single",
        "mapped_constraint",
        collapsed_mapping,
    )

    with pytest.raises(DependencyRepairError):
        migrate_constraint_truth_assignment(
            dependency,
            dependency,
            {("single", "mapped_constraint", flat_parameters): 1},
            expected_result=1,
        )


def test_repair_generation_run_raw_key_consumer_rebuilds_nonempty_json_pairs():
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
    original = {ACTION: dependency, "internal_action": None}
    expanded = copy.deepcopy(original)
    task = {
        GEN_KEYS.USER_GOAL_LIST: [ACTION],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [1],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: original,
        GEN_KEYS.ACTION_DEPENDENCIES: expanded,
    }
    identity = build_sequence_identity(
        [ACTION], {ACTION: dependency}, [{canonical_result_key: 1}], [1]
    )
    identity = json.loads(json.dumps(identity))
    json_result_key = (
        '["single","mapped_constraint",[["account_id","account_id"]]]'
    )
    identity["step_keys"][0][1] = [
        "single",
        "mapped_constraint",
        [["account_id", "account_id"]],
    ]
    identity["step_keys"][0][3] = [[json_result_key, 1]]
    identity["constraint_results"][0] = {json_result_key: 1}
    identity["key"] = json.dumps(
        identity["step_keys"], sort_keys=True, separators=(",", ":")
    )
    task_info = {
        GEN_KEYS.SEQUENCE_IDENTITY: identity,
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [],
    }

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
        current_original_variants={ACTION: [dependency], "internal_action": [None]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={ACTION: {"account_id"}, "internal_action": set()},
        replay_callback=_matching_replay,
    )

    assert repaired.classifications["0"] is RepairClassification.REPAIRED
    assert repaired.tasks["0"][GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] == original
    assert repaired.tasks["0"][GEN_KEYS.ACTION_DEPENDENCIES] == expanded
    assert repaired.tasks_info["0"][GEN_KEYS.SEQUENCE_IDENTITY][
        "constraint_results"
    ] == [
        {'["single","mapped_constraint",["account_id","account_id"]]': 1}
    ]


def test_repair_collision_raw_key_consumer_rolls_back_parameterless_alias():
    dependency: Dep = ("single", "parameterless_constraint", None)
    canonical_result_key = ("single", "parameterless_constraint", None)
    task = {
        GEN_KEYS.USER_GOAL_LIST: [ACTION],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [1],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {ACTION: dependency},
        GEN_KEYS.ACTION_DEPENDENCIES: {ACTION: dependency},
    }
    canonical = build_sequence_identity(
        [ACTION], {ACTION: dependency}, [{canonical_result_key: 1}], [1]
    )
    historical = json.loads(json.dumps(canonical))
    json_result_key = '["single","parameterless_constraint",[]]'
    historical["step_keys"][0][1] = ["single", "parameterless_constraint", []]
    historical["step_keys"][0][3] = [[json_result_key, 1]]
    historical["constraint_results"][0] = {json_result_key: 1}
    historical["key"] = json.dumps(
        historical["step_keys"], sort_keys=True, separators=(",", ":")
    )
    canonical_info = {
        GEN_KEYS.SEQUENCE_IDENTITY: canonical,
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [],
    }
    historical_info = {
        GEN_KEYS.SEQUENCE_IDENTITY: historical,
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [],
    }
    repair_error = None

    try:
        repaired = repair_generation_run(
            tasks={"0": task, "1": task},
            tasks_info={"0": canonical_info, "1": historical_info},
            sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
            current_original_variants={ACTION: [dependency]},
            old_required_dependencies={},
            old_customizable_dependencies={},
            current_required_dependencies={},
            current_customizable_dependencies={},
            constraint_links={},
            constraint_dependencies={},
            action_innate_dependencies={},
            action_parameters={ACTION: set()},
            replay_callback=_matching_replay,
        )
    except Exception as error:
        repair_error = error
        repaired = None

    assert repair_error is None
    assert repaired is not None
    assert repaired.classifications == {
        "0": RepairClassification.REPAIR_UNAVAILABLE,
        "1": RepairClassification.UNCHANGED,
    }
    assert repaired.tasks["0"] == task
    assert repaired.tasks_info["0"] == canonical_info
    assert repaired.tasks_info["1"] == historical_info


def test_repair_mixed_run_isolates_malformed_identity_and_rolls_back_repair():
    dependency: Dep = ("single", "parameterless_constraint", None)
    result_key = ("single", "parameterless_constraint", None)
    task = {
        GEN_KEYS.USER_GOAL_LIST: [ACTION],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [1],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {ACTION: dependency},
        GEN_KEYS.ACTION_DEPENDENCIES: {ACTION: dependency},
    }
    identity = build_sequence_identity(
        [ACTION], {ACTION: dependency}, [{result_key: 1}], [1]
    )
    repairable_info = {
        GEN_KEYS.SEQUENCE_IDENTITY: identity,
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [],
    }
    malformed_info = copy.deepcopy(repairable_info)
    malformed_info[GEN_KEYS.SEQUENCE_IDENTITY]["key"] = "stale-key"
    repair_error = None

    try:
        repaired = repair_generation_run(
            tasks={"0": task, "1": task},
            tasks_info={"0": repairable_info, "1": malformed_info},
            sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
            current_original_variants={ACTION: [dependency]},
            old_required_dependencies={},
            old_customizable_dependencies={},
            current_required_dependencies={},
            current_customizable_dependencies={},
            constraint_links={},
            constraint_dependencies={},
            action_innate_dependencies={},
            action_parameters={ACTION: set()},
            replay_callback=_matching_replay,
        )
    except Exception as error:
        repair_error = error
        repaired = None

    assert repair_error is None
    assert repaired is not None
    assert repaired.classifications == {
        "0": RepairClassification.REPAIR_UNAVAILABLE,
        "1": RepairClassification.UNCHANGED,
    }
    assert repaired.tasks["0"] == task
    assert repaired.tasks_info["0"] == repairable_info
    assert repaired.tasks_info["1"] == malformed_info


@pytest.mark.parametrize("corruption", ["value", "key", "vector_count"])
def test_repair_generation_run_preserves_contradictory_sequence_identity(
    corruption,
):
    dependency = _single("stable_constraint")
    task, task_info = _paired_sequence(dependency)
    contradictory_info = _corrupt_redundant_result_vector(task_info, corruption)
    repair_error = None

    try:
        repaired = repair_generation_run(
            tasks={"0": task},
            tasks_info={"0": contradictory_info},
            sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
            current_original_variants={ACTION: [dependency]},
            old_required_dependencies={},
            old_customizable_dependencies={},
            current_required_dependencies={},
            current_customizable_dependencies={},
            constraint_links={},
            constraint_dependencies={},
            action_innate_dependencies={},
            action_parameters={ACTION: {"id"}},
            replay_callback=_matching_replay,
        )
    except Exception as error:
        repair_error = error
        repaired = None

    assert repair_error is None
    assert repaired is not None
    assert repaired.classifications == {
        "0": RepairClassification.REPAIR_UNAVAILABLE
    }
    assert repaired.tasks["0"] == task
    assert repaired.tasks_info["0"] == contradictory_info


@pytest.mark.parametrize(
    "corruption",
    ["value", "key", "vector_count", "atomic_value"],
)
def test_repair_mixed_run_rolls_back_unrelated_repair_for_contradictory_identity(
    corruption,
):
    repair_dependency = _single("repairable_constraint")
    repair_task, repair_info = _paired_sequence(repair_dependency)
    contradictory_dependency = _single("contradictory_constraint")
    contradictory_task, contradictory_info = _paired_sequence(
        contradictory_dependency
    )
    contradictory_info = _corrupt_redundant_result_vector(
        contradictory_info, corruption
    )
    repair_error = None

    try:
        repaired = repair_generation_run(
            tasks={"0": repair_task, "1": contradictory_task},
            tasks_info={"0": repair_info, "1": contradictory_info},
            sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
            current_original_variants={
                ACTION: [repair_dependency, contradictory_dependency]
            },
            old_required_dependencies={},
            old_customizable_dependencies={},
            current_required_dependencies={},
            current_customizable_dependencies={},
            constraint_links={},
            constraint_dependencies={},
            action_innate_dependencies={},
            action_parameters={ACTION: {"id"}},
            replay_callback=_matching_replay,
        )
    except Exception as error:
        repair_error = error
        repaired = None

    assert repair_error is None
    assert repaired is not None
    assert repaired.classifications == {
        "0": RepairClassification.REPAIR_UNAVAILABLE,
        "1": RepairClassification.UNCHANGED,
    }
    assert repaired.tasks["0"] == repair_task
    assert repaired.tasks_info["0"] == repair_info
    assert repaired.tasks["1"] == contradictory_task
    assert repaired.tasks_info["1"] == contradictory_info


@pytest.mark.parametrize("malformed_value", [True, 1])
def test_repair_mixed_run_rolls_back_for_nonselected_malformed_parameter_leaf(
    malformed_value,
):
    background_action = "background_action"
    repair_dependency = _single("repairable_constraint")
    repair_task, repair_info = _paired_sequence(repair_dependency)
    repair_task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL][background_action] = None
    repair_task[GEN_KEYS.ACTION_DEPENDENCIES][background_action] = None
    stable_dependency = _single("stable_constraint")
    malformed_task, malformed_info = _paired_sequence(stable_dependency)
    malformed_dependency = (
        "single",
        "background_constraint",
        {"account_id": malformed_value},
    )
    malformed_task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL][background_action] = (
        malformed_dependency
    )
    malformed_task[GEN_KEYS.ACTION_DEPENDENCIES][background_action] = (
        malformed_dependency
    )

    repaired = repair_generation_run(
        tasks={"0": repair_task, "1": malformed_task},
        tasks_info={"0": repair_info, "1": malformed_info},
        sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
        current_original_variants={
            ACTION: [repair_dependency, stable_dependency],
            background_action: [None, malformed_dependency],
        },
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={
            ACTION: {"id"},
            background_action: {"account_id"},
        },
        replay_callback=_matching_replay,
    )

    assert repaired.classifications == {
        "0": RepairClassification.REPAIR_UNAVAILABLE,
        "1": RepairClassification.UNCHANGED,
    }
    assert repaired.tasks == {"0": repair_task, "1": malformed_task}
    assert repaired.tasks_info == {"0": repair_info, "1": malformed_info}


def test_repair_mixed_run_rolls_back_for_unchanged_identity_from_other_task():
    repair_dependency = _single("repairable_constraint")
    repair_task, repair_info = _paired_sequence(repair_dependency)
    unchanged_dependency = _single("unchanged_constraint")
    mismatched_identity_dependency = _single("other_identity_constraint")
    unchanged_task, _unchanged_info = _paired_sequence(unchanged_dependency)
    _other_task, mismatched_info = _paired_sequence(mismatched_identity_dependency)

    repaired = repair_generation_run(
        tasks={"0": repair_task, "1": unchanged_task},
        tasks_info={"0": repair_info, "1": mismatched_info},
        sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
        current_original_variants={
            ACTION: [
                repair_dependency,
                unchanged_dependency,
                mismatched_identity_dependency,
            ]
        },
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={ACTION: {"id"}},
        replay_callback=_matching_replay,
    )

    assert repaired.classifications == {
        "0": RepairClassification.REPAIR_UNAVAILABLE,
        "1": RepairClassification.UNCHANGED,
    }
    assert repaired.tasks["0"] == repair_task
    assert repaired.tasks_info["0"] == repair_info
    assert repaired.tasks["1"] == unchanged_task
    assert repaired.tasks_info["1"] == mismatched_info


def test_repair_mixed_run_preserves_allowlisted_historical_original_drift():
    repair_dependency = _single("repairable_constraint")
    repair_task, repair_info = _paired_sequence(repair_dependency)
    historical_dependency = _single("historical_constraint")
    historical_task, historical_info = _paired_sequence(historical_dependency)
    current_original_variants = {ACTION: [repair_dependency]}

    assert (
        classify_dependency_drift(
            historical_task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL],
            historical_task[GEN_KEYS.ACTION_DEPENDENCIES],
            current_original_variants,
            {},
            {},
            {ACTION: {"id"}},
        )
        is DependencyDrift.ORIGINAL
    )

    repaired = repair_generation_run(
        tasks={"0": repair_task, "1": historical_task},
        tasks_info={"0": repair_info, "1": historical_info},
        sequence_issue_codes={
            "0": "TASK_INFO_DRIFT",
            "1": "ORIGINAL_DEPENDENCY_DRIFT",
        },
        accepted_historical_original_drift_sequence_ids=frozenset({"1"}),
        current_original_variants=current_original_variants,
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={ACTION: {"id"}},
        replay_callback=_matching_replay,
    )

    assert repaired.classifications == {
        "0": RepairClassification.REPAIRED,
        "1": RepairClassification.REPAIR_UNAVAILABLE,
    }
    assert repaired.tasks["1"] == historical_task
    assert repaired.tasks_info["1"] == historical_info


@pytest.mark.parametrize(
    ("historical_issue", "accepted_sequence_ids"),
    [
        ("ORIGINAL_DEPENDENCY_DRIFT", frozenset()),
        ("ORIGINAL_DEPENDENCY_DRIFT", frozenset({"wrong-sequence"})),
        ("EXPANDED_DEPENDENCY_DRIFT", frozenset({"1"})),
    ],
)
def test_repair_mixed_run_rolls_back_for_unaccepted_dependency_drift(
    historical_issue,
    accepted_sequence_ids,
):
    repair_dependency = _single("repairable_constraint")
    repair_task, repair_info = _paired_sequence(repair_dependency)
    historical_dependency = _single("historical_constraint")
    historical_task, historical_info = _paired_sequence(historical_dependency)

    if historical_issue == "ORIGINAL_DEPENDENCY_DRIFT":
        current_original_variants = {ACTION: [repair_dependency]}
        assert (
            classify_dependency_drift(
                historical_task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL],
                historical_task[GEN_KEYS.ACTION_DEPENDENCIES],
                current_original_variants,
                {},
                {},
                {ACTION: {"id"}},
            )
            is DependencyDrift.ORIGINAL
        )
    else:
        current_original_variants = {
            ACTION: [repair_dependency, historical_dependency]
        }
        historical_task[GEN_KEYS.ACTION_DEPENDENCIES][ACTION] = _single(
            "stale_constraint"
        )
        assert (
            classify_dependency_drift(
                historical_task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL],
                historical_task[GEN_KEYS.ACTION_DEPENDENCIES],
                current_original_variants,
                {},
                {},
                {ACTION: {"id"}},
            )
            is DependencyDrift.EXPANDED
        )

    repaired = repair_generation_run(
        tasks={"0": repair_task, "1": historical_task},
        tasks_info={"0": repair_info, "1": historical_info},
        sequence_issue_codes={
            "0": "TASK_INFO_DRIFT",
            "1": historical_issue,
        },
        accepted_historical_original_drift_sequence_ids=accepted_sequence_ids,
        current_original_variants=current_original_variants,
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={ACTION: {"id"}},
        replay_callback=_matching_replay,
    )

    assert repaired.classifications == {
        "0": RepairClassification.REPAIR_UNAVAILABLE,
        "1": RepairClassification.REPAIR_UNAVAILABLE,
    }
    assert repaired.tasks == {"0": repair_task, "1": historical_task}
    assert repaired.tasks_info == {"0": repair_info, "1": historical_info}


@pytest.mark.parametrize(
    "corruption",
    [
        "matched_empty",
        "matched_extra",
        "matched_wrong",
        "float_top_level_vector",
        "float_embedded_vector",
        "float_step_outcome",
        "malformed_non_string_parameter",
        "malformed_nested_parameter",
    ],
)
def test_repair_mixed_run_rolls_back_for_self_consistent_invalid_identity(
    corruption,
):
    repair_dependency = _single("repairable_constraint")
    repair_task, repair_info = _paired_sequence(repair_dependency)
    invalid_dependency = _single("contradictory_constraint")
    invalid_task, invalid_info = _paired_sequence(invalid_dependency)
    invalid_info = _corrupt_redundant_result_vector(invalid_info, corruption)
    repair_error = None

    try:
        repaired = repair_generation_run(
            tasks={"0": repair_task, "1": invalid_task},
            tasks_info={"0": repair_info, "1": invalid_info},
            sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
            current_original_variants={
                ACTION: [repair_dependency, invalid_dependency]
            },
            old_required_dependencies={},
            old_customizable_dependencies={},
            current_required_dependencies={},
            current_customizable_dependencies={},
            constraint_links={},
            constraint_dependencies={},
            action_innate_dependencies={},
            action_parameters={ACTION: {"id"}},
            replay_callback=_matching_replay,
        )
    except Exception as error:
        repair_error = error
        repaired = None

    assert repair_error is None
    assert repaired is not None
    assert repaired.classifications == {
        "0": RepairClassification.REPAIR_UNAVAILABLE,
        "1": RepairClassification.UNCHANGED,
    }
    assert repaired.tasks["0"] == repair_task
    assert repaired.tasks_info["0"] == repair_info
    assert repaired.tasks["1"] == invalid_task
    assert repaired.tasks_info["1"] == invalid_info


def test_repair_mixed_run_rolls_back_for_matched_missing_composite_identity():
    repair_dependency = _single("repairable_constraint")
    repair_task, repair_info = _paired_sequence(repair_dependency)
    first_leaf = _single("first_constraint")
    second_leaf = _single("second_constraint")
    composite_dependency: Dep = ("and", [first_leaf, second_leaf])
    composite_task, composite_info = _paired_sequence(first_leaf)
    composite_task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {
        ACTION: composite_dependency
    }
    composite_task[GEN_KEYS.ACTION_DEPENDENCIES] = {
        ACTION: composite_dependency
    }
    identity = build_sequence_identity(
        [ACTION],
        {ACTION: composite_dependency},
        [{_base_key("first_constraint"): 1, _base_key("second_constraint"): 1}],
        [1],
    )
    missing_vector = build_constraint_result_vector(
        {_base_key("first_constraint"): 1}
    )
    step_key = list(identity["step_keys"][0])
    step_key[3] = tuple(missing_vector.items())
    identity["step_keys"][0] = tuple(step_key)
    identity["constraint_results"][0] = missing_vector
    identity["key"] = json.dumps(
        identity["step_keys"], sort_keys=True, separators=(",", ":")
    )
    composite_info[GEN_KEYS.SEQUENCE_IDENTITY] = identity
    repair_error = None

    try:
        repaired = repair_generation_run(
            tasks={"0": repair_task, "1": composite_task},
            tasks_info={"0": repair_info, "1": composite_info},
            sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
            current_original_variants={
                ACTION: [repair_dependency, composite_dependency]
            },
            old_required_dependencies={},
            old_customizable_dependencies={},
            current_required_dependencies={},
            current_customizable_dependencies={},
            constraint_links={},
            constraint_dependencies={},
            action_innate_dependencies={},
            action_parameters={ACTION: {"id"}},
            replay_callback=_matching_replay,
        )
    except Exception as error:
        repair_error = error
        repaired = None

    assert repair_error is None
    assert repaired is not None
    assert repaired.classifications == {
        "0": RepairClassification.REPAIR_UNAVAILABLE,
        "1": RepairClassification.UNCHANGED,
    }
    assert repaired.tasks["0"] == repair_task
    assert repaired.tasks_info["0"] == repair_info
    assert repaired.tasks["1"] == composite_task
    assert repaired.tasks_info["1"] == composite_info


def test_repair_mixed_run_rolls_back_unrelated_repair_for_unchanged_aliases():
    repair_dependency = _single("repairable_constraint")
    repair_task, repair_info = _paired_sequence(repair_dependency)
    alias_dependency: Dep = ("single", "parameterless_constraint", None)
    alias_result_key = ("single", "parameterless_constraint", None)
    alias_task = {
        GEN_KEYS.USER_GOAL_LIST: [ACTION],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [1],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {ACTION: alias_dependency},
        GEN_KEYS.ACTION_DEPENDENCIES: {ACTION: alias_dependency},
    }
    canonical = build_sequence_identity(
        [ACTION],
        {ACTION: alias_dependency},
        [{alias_result_key: 1}],
        [1],
    )
    historical = json.loads(json.dumps(canonical))
    json_result_key = '["single","parameterless_constraint",[]]'
    historical["step_keys"][0][1] = [
        "single",
        "parameterless_constraint",
        [],
    ]
    historical["step_keys"][0][3] = [[json_result_key, 1]]
    historical["constraint_results"][0] = {json_result_key: 1}
    historical["key"] = json.dumps(
        historical["step_keys"], sort_keys=True, separators=(",", ":")
    )
    canonical_info = {
        GEN_KEYS.SEQUENCE_IDENTITY: canonical,
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [],
    }
    historical_info = {
        GEN_KEYS.SEQUENCE_IDENTITY: historical,
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [],
    }
    repair_error = None

    try:
        repaired = repair_generation_run(
            tasks={"0": repair_task, "1": alias_task, "2": alias_task},
            tasks_info={
                "0": repair_info,
                "1": canonical_info,
                "2": historical_info,
            },
            sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
            current_original_variants={
                ACTION: [repair_dependency, alias_dependency]
            },
            old_required_dependencies={},
            old_customizable_dependencies={},
            current_required_dependencies={},
            current_customizable_dependencies={},
            constraint_links={},
            constraint_dependencies={},
            action_innate_dependencies={},
            action_parameters={ACTION: {"id"}},
            replay_callback=_matching_replay,
        )
    except Exception as error:
        repair_error = error
        repaired = None

    assert repair_error is None
    assert repaired is not None
    assert repaired.classifications == {
        "0": RepairClassification.REPAIR_UNAVAILABLE,
        "1": RepairClassification.UNCHANGED,
        "2": RepairClassification.UNCHANGED,
    }
    assert repaired.tasks["0"] == repair_task
    assert repaired.tasks_info["0"] == repair_info
    assert repaired.tasks_info["1"] == canonical_info
    assert repaired.tasks_info["2"] == historical_info


@pytest.mark.parametrize(
    ("flat_parameters", "collapsed_mapping"),
    [
        (
            ["account_id", "account_id", "orphan"],
            {"account_id": "account_id"},
        ),
        (
            ["account_id", "account_id", "account_id", "account_id"],
            {"account_id": "account_id"},
        ),
        (
            [
                "account_id",
                "account_id",
                "account_id",
                "other_account_id",
            ],
            {"account_id": "other_account_id"},
        ),
    ],
)
def test_repair_generation_run_preserves_corrupt_flat_parameter_identity(
    flat_parameters, collapsed_mapping
):
    dependency: Dep = (
        "single",
        "corrupt_constraint",
        collapsed_mapping,
    )
    task = {
        GEN_KEYS.USER_GOAL_LIST: [ACTION],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [1],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {ACTION: dependency},
        GEN_KEYS.ACTION_DEPENDENCIES: {ACTION: dependency},
    }
    raw_result_key = json.dumps(
        ["single", "corrupt_constraint", flat_parameters],
        separators=(",", ":"),
    )
    step_keys = [
        [
            ACTION,
            ["single", "corrupt_constraint", flat_parameters],
            1,
            [[raw_result_key, 1]],
        ]
    ]
    identity = {
        "key": json.dumps(step_keys, sort_keys=True, separators=(",", ":")),
        "step_keys": step_keys,
        "constraint_results": [{raw_result_key: 1}],
    }
    task_info = {
        GEN_KEYS.SEQUENCE_IDENTITY: identity,
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [],
    }

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
        current_original_variants={ACTION: [dependency]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={ACTION: {"account_id", "other_account_id"}},
        replay_callback=_matching_replay,
    )

    assert repaired.classifications["0"] is RepairClassification.REPAIR_UNAVAILABLE
    assert repaired.tasks["0"] == task
    assert repaired.tasks_info["0"] == task_info


def test_repair_mixed_run_rolls_back_for_unchanged_result_order_aliases():
    repair_dependency = _single("repairable_constraint")
    repair_task, repair_info = _paired_sequence(repair_dependency)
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
    alias_dependency: Dep = ("and", [first_dependency, second_dependency])
    alias_results = {
        ("single", "first_constraint", ("account_id", "account_id")): 1,
        ("single", "second_constraint", ("account_id", "account_id")): 0,
    }
    canonical = build_sequence_identity(
        [ACTION], {ACTION: alias_dependency}, [alias_results], [0]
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
    alias_task = {
        GEN_KEYS.USER_GOAL_LIST: [ACTION],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [0],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {ACTION: alias_dependency},
        GEN_KEYS.ACTION_DEPENDENCIES: {ACTION: alias_dependency},
    }
    canonical_info = {
        GEN_KEYS.SEQUENCE_IDENTITY: canonical,
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [],
    }
    reversed_info = {
        GEN_KEYS.SEQUENCE_IDENTITY: reversed_order,
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [],
    }
    repair_error = None

    try:
        repaired = repair_generation_run(
            tasks={"0": repair_task, "1": alias_task, "2": alias_task},
            tasks_info={
                "0": repair_info,
                "1": canonical_info,
                "2": reversed_info,
            },
            sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
            current_original_variants={
                ACTION: [repair_dependency, alias_dependency]
            },
            old_required_dependencies={},
            old_customizable_dependencies={},
            current_required_dependencies={},
            current_customizable_dependencies={},
            constraint_links={},
            constraint_dependencies={},
            action_innate_dependencies={},
            action_parameters={ACTION: {"id", "account_id"}},
            replay_callback=_matching_replay,
        )
    except Exception as error:
        repair_error = error
        repaired = None

    assert repair_error is None
    assert repaired is not None
    assert repaired.classifications == {
        "0": RepairClassification.REPAIR_UNAVAILABLE,
        "1": RepairClassification.UNCHANGED,
        "2": RepairClassification.UNCHANGED,
    }
    assert repaired.tasks["0"] == repair_task
    assert repaired.tasks_info["0"] == repair_info
    assert repaired.tasks_info["1"] == canonical_info
    assert repaired.tasks_info["2"] == reversed_info


def test_run_repair_preserves_unaffected_sequence_and_classifies_remaining_work():
    task, task_info = _paired_sequence(_single("stable"))

    repaired = repair_generation_run(
        tasks={"0": task, "1": task, "2": task},
        tasks_info={"0": task_info, "1": task_info, "2": task_info},
        sequence_issue_codes={
            "1": "USER_KNOWN_FORMAT_INVALID",
            "2": "MISSING_TASK_INFO_SEQUENCE",
            "3": "MISSING_SEQUENCE",
        },
        current_original_variants={ACTION: [_single("stable")]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={ACTION: {"account_id"}},
        replay_callback=_matching_replay,
    )

    assert repaired.tasks["0"] == task
    assert repaired.tasks_info["0"] == task_info
    assert repaired.classifications == {
        "0": RepairClassification.UNCHANGED,
        "1": RepairClassification.REGENERATION_REQUIRED,
        "2": RepairClassification.REPAIR_UNAVAILABLE,
        "3": RepairClassification.REPAIR_UNAVAILABLE,
    }


@pytest.mark.parametrize(
    ("issue_code", "expected_classification"),
    [
        (
            "INITIAL_DATABASE_FORMAT_INVALID",
            RepairClassification.REGENERATION_REQUIRED,
        ),
        (
            "SEQUENCE_STATE_FILTER_REJECTED",
            RepairClassification.REGENERATION_REQUIRED,
        ),
        (
            "DEPENDENCY_GROUP_INCOMPATIBLE",
            RepairClassification.REPAIR_UNAVAILABLE,
        ),
        (
            "SEQUENCE_FILTER_REJECTED",
            RepairClassification.UNSATISFIABLE_BLUEPRINT,
        ),
        (
            "SEQUENCE_SUFFIX_FILTER_REJECTED",
            RepairClassification.UNSATISFIABLE_BLUEPRINT,
        ),
        ("SEMANTIC_REPLAY_ERROR", RepairClassification.REPAIR_UNAVAILABLE),
        ("INVALID_SEQUENCE_FIELD", RepairClassification.REPAIR_UNAVAILABLE),
        ("INITIAL_DATABASE_INVALID", RepairClassification.REPAIR_UNAVAILABLE),
        ("UNKNOWN_DIAGNOSTIC", RepairClassification.REPAIR_UNAVAILABLE),
    ],
)
def test_issue_code_policy_routing_fails_closed(
    issue_code: str, expected_classification: RepairClassification
):
    repaired = repair_generation_run(
        tasks={},
        tasks_info={},
        sequence_issue_codes={"0": issue_code},
        current_original_variants={},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={},
        replay_callback=_matching_replay,
    )

    assert repaired.classifications == {"0": expected_classification}


def test_terminal_repair_unavailable_policy_is_explicit_and_disjoint():
    terminal_issue_codes = (
        generation_diagnostics.TERMINAL_REPAIR_UNAVAILABLE_ISSUE_CODES
    )
    assert terminal_issue_codes == frozenset(
        {
            "DEPENDENCY_GROUP_INCOMPATIBLE",
        }
    )
    assert "SEQUENCE_STATE_FILTER_REJECTED" in SCENARIO_REGENERATION_ISSUE_CODES
    assert "POST_STATE_INVALID" not in generation_diagnostics.POST_MIGRATION_ISSUE_CODES
    assert terminal_issue_codes.isdisjoint(
        SCENARIO_REGENERATION_ISSUE_CODES
    )
    assert terminal_issue_codes.isdisjoint(
        FROZEN_BLUEPRINT_TERMINAL_ISSUE_CODES
    )
    assert terminal_issue_codes.isdisjoint(
        UNAVAILABLE_OR_ERROR_ISSUE_CODES
    )


def test_post_migration_issue_policy_accepts_downstream_codes_and_rejects_integrity_codes():
    legitimate_codes = generation_diagnostics.POST_MIGRATION_ISSUE_CODES

    assert legitimate_codes == (
        SCENARIO_REGENERATION_ISSUE_CODES
        | FROZEN_BLUEPRINT_TERMINAL_ISSUE_CODES
        | generation_diagnostics.TERMINAL_REPAIR_UNAVAILABLE_ISSUE_CODES
    )
    assert legitimate_codes.isdisjoint(
        generation_diagnostics.DETERMINISTIC_REPAIR_ISSUE_CODES
    )
    assert legitimate_codes.isdisjoint(UNAVAILABLE_OR_ERROR_ISSUE_CODES)


@pytest.mark.parametrize(
    "candidate_issue_code",
    [
        "SEQUENCE_STATE_FILTER_REJECTED",
        "DEPENDENCY_GROUP_INCOMPATIBLE",
        "SEMANTIC_REPLAY_MISMATCH",
    ],
)
def test_post_migration_replay_records_exact_legitimate_candidate_code(
    candidate_issue_code: str,
):
    stale = _single("old_constraint")
    task, task_info = _paired_sequence(stale)

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
        current_original_variants={ACTION: [stale]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={ACTION: {"account_id"}},
        replay_callback=lambda _id, _task, _info, expected: (
            SequenceRepairReplayResult(expected, candidate_issue_code)
        ),
    )

    assert repaired.classifications == {"0": RepairClassification.REPAIRED}
    assert repaired.post_repair_issues == {"0": candidate_issue_code}
    assert generation_repair_module.build_repair_outcome_metadata(repaired)[
        GEN_KEYS.POST_REPAIR_ISSUE_CODES
    ] == {"0": candidate_issue_code}


def test_original_drift_without_historical_enrichment_is_repair_unavailable():
    old = _single("eligibility")
    corrected = _single("not eligibility")
    other = _single("other")
    task, task_info = _paired_sequence(old)

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "ORIGINAL_DEPENDENCY_DRIFT"},
        current_original_variants={ACTION: [corrected], "other_action": [other]},
        old_required_dependencies={ACTION: old, "other_action": other},
        old_customizable_dependencies={ACTION: [], "other_action": []},
        current_required_dependencies={ACTION: corrected, "other_action": other},
        current_customizable_dependencies={ACTION: [], "other_action": []},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={ACTION: {"account_id"}, "other_action": {"id"}},
        replay_callback=_matching_replay,
    )

    assert repaired.classifications["0"] is RepairClassification.REPAIR_UNAVAILABLE
    assert repaired.tasks["0"] == task
    assert repaired.tasks_info["0"] == task_info


def _historical_original_drift_sequence(
    *,
    action: str,
    stored_original: Dep,
    historical_enriched: Dep,
    base_results: dict[tuple, int],
    expected_result: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    identity = build_sequence_identity(
        [action],
        {action: historical_enriched},
        [base_results],
        [expected_result],
    )
    task = {
        GEN_KEYS.USER_GOAL_LIST: [action],
        GEN_KEYS.SEQ_SEED: "historical-seed",
        GEN_KEYS.USER_KNOWN_LIST: [{"order_id": "ORDER-1"}],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [expected_result],
        GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST: [-1],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {action: stored_original},
        GEN_KEYS.ACTION_DEPENDENCIES: {action: stored_original},
        GEN_KEYS.INITIAL_DATABASE: {"orders": {}},
        GEN_KEYS.DEPENDENCY_PARAMETERS: {},
        GEN_KEYS.SIMULATED_USER_PROMPT_LIST: ["prompt"],
        GEN_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST: ["one round"],
    }
    task_info = {
        GEN_KEYS.VERIFICATION_RESULTS_LIST: ["no issue"],
        GEN_KEYS.SEQUENCE_IDENTITY: identity,
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [],
    }
    return task, task_info


def test_abcd_return_item_original_drift_uses_persisted_old_tree_and_keeps_purchase_failure():
    action = "return_item"
    params = {
        "order_id": "order_id",
        "items": "items",
        "quantities": "quantities",
    }
    purchased = ("single", "all_products_purchased", params)
    returnable = ("single", "all_products_returnable", params)
    task, task_info = _historical_original_drift_sequence(
        action=action,
        stored_original=purchased,
        historical_enriched=purchased,
        base_results={
            ("single", "all_products_purchased", tuple(params.items())): 0,
        },
        expected_result=0,
    )

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "ORIGINAL_DEPENDENCY_DRIFT"},
        original_drift_migration_domain="abcd",
        current_original_variants={action: [returnable]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={action: returnable},
        current_customizable_dependencies={action: []},
        constraint_links={},
        constraint_dependencies={"all_products_returnable": purchased},
        action_innate_dependencies={},
        action_parameters={action: set(params)},
        replay_callback=_matching_replay,
    )

    assert repaired.classifications == {"0": RepairClassification.REPAIRED}
    assert repaired.tasks["0"][GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] == {
        action: returnable
    }
    assert repaired.tasks["0"][GEN_KEYS.ACTION_DEPENDENCIES] == {
        action: ("chain", [purchased, returnable])
    }
    repaired_identity = repaired.tasks_info["0"][GEN_KEYS.SEQUENCE_IDENTITY]
    repaired_results = repaired_identity["constraint_results"][0]
    assert repaired_results[
        '["single","all_products_purchased",["items","items","order_id","order_id","quantities","quantities"]]'
    ] == 0
    assert repaired_results[
        '["single","all_products_returnable",["items","items","order_id","order_id","quantities","quantities"]]'
    ] == 0
    diagnostics = repaired.tasks_info["0"][GEN_KEYS.VERIFICATION_RESULTS_LIST][0]
    returnable_diagnostic = next(
        diagnostic for diagnostic in diagnostics if diagnostic[1][1] == "all_products_returnable"
    )
    assert returnable_diagnostic[0] == "expected 0 actual 0"
    assert repaired.tasks["0"][GEN_KEYS.SEQ_SEED] == "historical-seed"
    assert repaired.tasks["0"][GEN_KEYS.USER_GOAL_LIST] == [action]
    assert repaired.tasks["0"][GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST] == [0]
    assert repaired.tasks["0"][GEN_KEYS.USER_KNOWN_LIST] == [
        {"order_id": "ORDER-1"}
    ]


def test_original_drift_migration_is_unavailable_outside_approved_domains():
    old = _single("historical_constraint")
    current = _single("current_constraint")
    task, task_info = _historical_original_drift_sequence(
        action=ACTION,
        stored_original=old,
        historical_enriched=old,
        base_results={_base_key("historical_constraint"): 1},
        expected_result=1,
    )

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "ORIGINAL_DEPENDENCY_DRIFT"},
        original_drift_migration_domain="hotel",
        current_original_variants={ACTION: [current]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={ACTION: current},
        current_customizable_dependencies={ACTION: []},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={ACTION: {"id"}},
        replay_callback=_matching_replay,
    )

    assert repaired.classifications == {
        "0": RepairClassification.REPAIR_UNAVAILABLE
    }
    assert repaired.tasks["0"] == task
    assert repaired.tasks_info["0"] == task_info


def test_original_drift_rejects_historical_leaf_without_unique_stored_sign():
    action = "return_item"
    purchased = _single("all_products_purchased")
    returnable = _single("all_products_returnable")
    lost_historical_leaf = _single("historical_constraint_without_authority")
    task, task_info = _historical_original_drift_sequence(
        action=action,
        stored_original=purchased,
        historical_enriched=("and", [purchased, lost_historical_leaf]),
        base_results={
            _base_key("all_products_purchased"): 1,
            _base_key("historical_constraint_without_authority"): 1,
        },
        expected_result=1,
    )

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "ORIGINAL_DEPENDENCY_DRIFT"},
        original_drift_migration_domain="abcd",
        current_original_variants={action: [returnable]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={action: returnable},
        current_customizable_dependencies={action: []},
        constraint_links={},
        constraint_dependencies={"all_products_returnable": purchased},
        action_innate_dependencies={},
        action_parameters={action: set()},
        replay_callback=_matching_replay,
    )

    assert repaired.classifications == {
        "0": RepairClassification.REPAIR_UNAVAILABLE
    }
    assert repaired.tasks["0"] == task
    assert repaired.tasks_info["0"] == task_info


def _bank_reachability_original_drift_fixture():
    login_action = "login_user"
    action = "get_credit_card_info"
    username_params = {"username": "username"}
    card_params = {"username": "username", "card_number": "card_number"}
    username_exists = (
        "single",
        "internal_check_username_exist",
        username_params,
    )
    card_exists = (
        "single",
        "internal_check_credit_card_exist",
        card_params,
    )
    logged_in = ("single", "logged_in_user", username_params)
    old_action_dependency = (
        "and",
        [username_exists, card_exists, logged_in],
    )
    current_action_dependency = ("and", [card_exists, logged_in])
    stored_original = {
        login_action: None,
        action: old_action_dependency,
    }
    current_original = {
        login_action: None,
        action: current_action_dependency,
    }
    historical_enriched = (
        "and",
        [
            username_exists,
            ("chain", [username_exists, card_exists]),
            ("chain", [username_exists, ("single", "login_user", username_params)]),
        ],
    )
    base_results = {
        ("single", "internal_check_username_exist", tuple(username_params.items())): 1,
        ("single", "internal_check_credit_card_exist", tuple(card_params.items())): 1,
        ("single", "login_user", tuple(username_params.items())): 1,
    }
    identity = build_sequence_identity(
        [action],
        {action: historical_enriched},
        [base_results],
        [1],
    )
    task = {
        GEN_KEYS.USER_GOAL_LIST: [action],
        GEN_KEYS.SEQ_SEED: "bank-seed",
        GEN_KEYS.USER_KNOWN_LIST: [{"username": "alice", "card_number": "1"}],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [1],
        GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST: [-1],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: stored_original,
        GEN_KEYS.ACTION_DEPENDENCIES: copy.deepcopy(stored_original),
        GEN_KEYS.INITIAL_DATABASE: {"users": {}},
        GEN_KEYS.DEPENDENCY_PARAMETERS: {},
        GEN_KEYS.SIMULATED_USER_PROMPT_LIST: ["prompt"],
        GEN_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST: ["one round"],
    }
    task_info = {
        GEN_KEYS.VERIFICATION_RESULTS_LIST: ["no issue"],
        GEN_KEYS.SEQUENCE_IDENTITY: identity,
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [],
    }
    context = {
        "current_original_variants": {
            login_action: [None],
            action: [current_action_dependency],
        },
        "current_required_dependencies": current_original,
        "current_customizable_dependencies": {
            login_action: [],
            action: [],
        },
        "constraint_links": {
            "logged_in_user": (login_action, username_params),
        },
        "constraint_dependencies": {
            "internal_check_credit_card_exist": username_exists,
        },
        "action_innate_dependencies": {
            login_action: username_exists,
        },
        "action_parameters": {
            login_action: {"username"},
            action: {"username", "card_number"},
        },
    }
    return action, username_exists, current_original, task, task_info, context


def test_bank_original_drift_uses_generic_reachability_pruning_and_preserves_live_chains():
    (
        action,
        username_exists,
        current_original,
        task,
        task_info,
        context,
    ) = _bank_reachability_original_drift_fixture()

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "ORIGINAL_DEPENDENCY_DRIFT"},
        original_drift_migration_domain="bank",
        old_required_dependencies={},
        old_customizable_dependencies={},
        replay_callback=_matching_replay,
        **context,
    )

    assert repaired.classifications == {"0": RepairClassification.REPAIRED}
    assert repaired.tasks["0"][GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] == (
        current_original
    )
    repaired_step = repaired.tasks_info["0"][GEN_KEYS.SEQUENCE_IDENTITY][
        "step_keys"
    ][0]
    assert "internal_check_username_exist" in repr(repaired_step[1])
    assert "internal_check_credit_card_exist" in repr(repaired_step[1])
    assert "login_user" in repr(repaired_step[1])
    assert "logged_in_user" not in repr(repaired_step[1])
    repaired_vector = repaired.tasks_info["0"][GEN_KEYS.SEQUENCE_IDENTITY][
        "constraint_results"
    ][0]
    username_key = (
        '["single","internal_check_username_exist",'
        '["username","username"]]'
    )
    assert repaired_vector[username_key] == 1
    assert sum("internal_check_username_exist" in key for key in repaired_vector) == 1
    assert username_exists[1] == "internal_check_username_exist"


def test_bank_original_drift_rejects_non_unique_generic_reachability_match():
    _action, _username_exists, _current, task, task_info, context = (
        _bank_reachability_original_drift_fixture()
    )
    duplicate = copy.deepcopy(context["current_original_variants"])
    duplicate["get_credit_card_info"].append(
        copy.deepcopy(duplicate["get_credit_card_info"][0])
    )
    context["current_original_variants"] = duplicate

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "ORIGINAL_DEPENDENCY_DRIFT"},
        original_drift_migration_domain="bank",
        old_required_dependencies={},
        old_customizable_dependencies={},
        replay_callback=_matching_replay,
        **context,
    )

    assert repaired.classifications == {
        "0": RepairClassification.REPAIR_UNAVAILABLE
    }
    assert repaired.tasks["0"] == task
    assert repaired.tasks_info["0"] == task_info


def test_bank_original_drift_preserves_current_authored_factor_to_resolve_enriched_ambiguity():
    login_action = "login_user"
    action = "cancel_credit_card"
    username_params = {"username": "username"}
    card_params = {"username": "username", "card_number": "card_number"}
    username_exists = (
        "single",
        "internal_check_username_exist",
        username_params,
    )
    card_exists = (
        "single",
        "internal_check_credit_card_exist",
        card_params,
    )
    logged_in = ("single", "logged_in_user", username_params)
    stored_action_dependency = (
        "and",
        [username_exists, card_exists, logged_in],
    )
    candidate_without_logged_in = card_exists
    candidate_preserving_logged_in = ("and", [card_exists, logged_in])
    stored_original = {
        login_action: None,
        action: stored_action_dependency,
    }
    historical_enriched: dict[str, Dep] = {
        action: (
            "and",
            [
                username_exists,
                (
                    "chain",
                    [
                        username_exists,
                        ("single", login_action, username_params),
                        card_exists,
                    ],
                ),
                (
                    "chain",
                    [username_exists, ("single", login_action, username_params)],
                ),
            ],
        )
    }
    from env.helpers import dfsgather_constr_singles_dep_list, hashable_dep

    historical_results = {
        hashable_dep(dependency): 1
        for dependency in dfsgather_constr_singles_dep_list(
            historical_enriched[action]
        )
    }
    identity = build_sequence_identity(
        [action], historical_enriched, [historical_results], [1]
    )
    task = {
        GEN_KEYS.USER_GOAL_LIST: [action],
        GEN_KEYS.SEQ_SEED: "bank-cancel-seed",
        GEN_KEYS.USER_KNOWN_LIST: [{}],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [1],
        GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST: [-1],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: stored_original,
        GEN_KEYS.ACTION_DEPENDENCIES: copy.deepcopy(stored_original),
        GEN_KEYS.INITIAL_DATABASE: {},
        GEN_KEYS.DEPENDENCY_PARAMETERS: {},
        GEN_KEYS.SIMULATED_USER_PROMPT_LIST: ["prompt"],
        GEN_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST: ["one round"],
    }
    task_info = {
        GEN_KEYS.VERIFICATION_RESULTS_LIST: ["no issue"],
        GEN_KEYS.SEQUENCE_IDENTITY: identity,
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [],
    }

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "ORIGINAL_DEPENDENCY_DRIFT"},
        original_drift_migration_domain="bank",
        current_original_variants={
            login_action: [None],
            action: [candidate_without_logged_in, candidate_preserving_logged_in],
        },
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={
            login_action: None,
            action: candidate_without_logged_in,
        },
        current_customizable_dependencies={
            login_action: [],
            action: [logged_in],
        },
        constraint_links={
            "logged_in_user": (login_action, username_params),
        },
        constraint_dependencies={
            "internal_check_credit_card_exist": (
                "and",
                [username_exists, logged_in],
            ),
        },
        action_innate_dependencies={login_action: username_exists},
        action_parameters={
            login_action: {"username"},
            action: {"username", "card_number"},
        },
        replay_callback=_matching_replay,
    )

    assert repaired.classifications == {"0": RepairClassification.REPAIRED}
    assert repaired.tasks["0"][GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL][action] == (
        candidate_preserving_logged_in
    )


def test_bank_original_drift_matches_canonical_enriched_identity_across_order_and_containers():
    action = "review_account"
    first = _single("first_current_factor")
    second = _single("second_current_factor")
    historical_dependency: Dep = ("and", [first, second])
    stored_dependency: Any = ["and", [first, second]]
    current_dependency: Dep = ("and", [second, first])
    identity = build_sequence_identity(
        [action],
        {action: historical_dependency},
        [{_base_key("first_current_factor"): 1, _base_key("second_current_factor"): 1}],
        [1],
    )
    task = {
        GEN_KEYS.USER_GOAL_LIST: [action],
        GEN_KEYS.SEQ_SEED: "canonical-seed",
        GEN_KEYS.USER_KNOWN_LIST: [{}],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [1],
        GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST: [-1],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {action: stored_dependency},
        GEN_KEYS.ACTION_DEPENDENCIES: {action: stored_dependency},
        GEN_KEYS.INITIAL_DATABASE: {},
        GEN_KEYS.DEPENDENCY_PARAMETERS: {},
        GEN_KEYS.SIMULATED_USER_PROMPT_LIST: ["prompt"],
        GEN_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST: ["one round"],
    }
    task_info = {
        GEN_KEYS.VERIFICATION_RESULTS_LIST: ["no issue"],
        GEN_KEYS.SEQUENCE_IDENTITY: identity,
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [],
    }

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "ORIGINAL_DEPENDENCY_DRIFT"},
        original_drift_migration_domain="bank",
        current_original_variants={action: [current_dependency]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={action: current_dependency},
        current_customizable_dependencies={action: []},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={action: set()},
        replay_callback=_matching_replay,
    )

    assert repaired.classifications == {"0": RepairClassification.REPAIRED}
    assert repaired.tasks["0"][GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL][action] == (
        current_dependency
    )


@pytest.mark.parametrize(
    "action",
    [
        "remove_items_from_order",
        "return_item",
        "initiate_refund",
        "update_refund",
    ],
)
def test_abcd_original_drift_never_uses_generic_canonical_reordering(action):
    first = _single("first_factor")
    second = _single("second_factor")
    stored = ("and", [first, second])
    reordered = ("and", [second, first])
    task, task_info = _historical_original_drift_sequence(
        action=action,
        stored_original=stored,
        historical_enriched=stored,
        base_results={_base_key("first_factor"): 1, _base_key("second_factor"): 1},
        expected_result=1,
    )

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "ORIGINAL_DEPENDENCY_DRIFT"},
        original_drift_migration_domain="abcd",
        current_original_variants={action: [reordered]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={action: reordered},
        current_customizable_dependencies={action: []},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={action: set()},
        replay_callback=_matching_replay,
    )

    assert repaired.classifications == {
        "0": RepairClassification.REPAIR_UNAVAILABLE
    }
    assert repaired.tasks["0"] == task


def test_abcd_full_map_policy_window_uses_consuming_action_quantities():
    from env.gen_helpers.task_permutation import (
        gather_dependency_original_permutations,
    )
    from env.helpers import (
        dfsgather_constr_singles_dep_set,
        get_action_parameters,
    )
    from env.variables import (
        domain_assistant_keys,
        domain_keys,
        gather_domain_assistant_info,
    )

    _innate, required, customizable, links, constraint_deps, _processes = (
        gather_domain_assistant_info("abcd")
    )
    current_variants = gather_dependency_original_permutations(
        required,
        customizable,
        dependency_option="full",
    )
    current_full_map = {
        action: variants[0] for action, variants in current_variants.items()
    }
    action_parameters = get_action_parameters(
        domain_keys["abcd"](),
        domain_assistant_keys["abcd"],
    )

    repaired = repair_expanded_dependency(
        current_full_map,
        current_full_map,
        links,
        constraint_deps,
        action_parameters,
    )

    assert set(repaired.dependencies) == set(current_full_map)
    policy_actions = []
    for action, dependency in repaired.dependencies.items():
        singles = dfsgather_constr_singles_dep_set(dependency)
        names = {single[1] for single in singles}
        if "all_items_within_policy_window" not in names:
            continue
        policy_actions.append(action)
        assert "quantities" in action_parameters[action]
        assert any(
            single[1] == "all_products_purchased"
            and isinstance(single[2], tuple)
            and dict(zip(single[2][::2], single[2][1::2])).get("quantities")
            == "quantities"
            for single in singles
        )
    assert set(policy_actions) == {
        "initiate_refund",
        "return_item",
        "update_refund",
    }


def test_constraint_dependency_unknown_to_mapping_and_consuming_action_is_unavailable():
    action = "consume_policy"
    policy = (
        "single",
        "policy_constraint",
        {"order_id": "order_id"},
    )
    nested = (
        "single",
        "nested_constraint",
        {"missing": "truly_unknown_parameter"},
    )

    with pytest.raises(DependencyRepairError, match="truly_unknown_parameter"):
        repair_expanded_dependency(
            {action: policy},
            {action: policy},
            {},
            {"policy_constraint": nested},
            {action: {"order_id"}},
        )


@pytest.mark.parametrize(
    ("action", "old_lifecycle", "current_lifecycle"),
    [
        ("initiate_refund", "not refund_initiated", "not refund_initiated"),
        ("update_refund", "refund_initiated", "refund_updateable"),
    ],
)
def test_abcd_refund_original_drift_preserves_optional_factor_and_current_lifecycle(
    action,
    old_lifecycle,
    current_lifecycle,
):
    order_params = {"order_id": "order_id"}
    item_params = {
        "order_id": "order_id",
        "items": "items",
        "quantities": "quantities",
    }
    validated = ("single", "validated_purchase", order_params)
    old_status = ("single", old_lifecycle, order_params)
    current_status = ("single", current_lifecycle, order_params)
    purchased = ("single", "all_products_purchased", item_params)
    refundable = ("single", "all_products_refundable", item_params)
    optional_policy = ("single", "all_items_within_policy_window", item_params)
    old_dependency = ("and", [validated, old_status, optional_policy])
    current_dependency = (
        "and",
        [validated, current_status, refundable, optional_policy],
    )
    old_results: dict[tuple, int] = {}
    for dependency in old_dependency[1]:
        canonical_key = canonical_dependency_identity(dependency)
        assert isinstance(canonical_key, tuple)
        old_results[canonical_key] = int(
            not dependency[1].startswith("not ")
        )
    task, task_info = _historical_original_drift_sequence(
        action=action,
        stored_original=old_dependency,
        historical_enriched=old_dependency,
        base_results=old_results,
        expected_result=1,
    )

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "ORIGINAL_DEPENDENCY_DRIFT"},
        original_drift_migration_domain="abcd",
        current_original_variants={action: [current_dependency]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={action: current_dependency},
        current_customizable_dependencies={action: []},
        constraint_links={},
        constraint_dependencies={
            "all_products_refundable": purchased,
        },
        action_innate_dependencies={},
        action_parameters={action: set(item_params)},
        replay_callback=_matching_replay,
    )

    assert repaired.classifications == {"0": RepairClassification.REPAIRED}
    corrected = repaired.tasks["0"][GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL][
        action
    ]
    assert corrected == current_dependency
    assert optional_policy in corrected[1]
    assert current_status in corrected[1]
    assert refundable in corrected[1]


def test_abcd_original_drift_never_rewrites_remove_items_from_order():
    return_action = "return_item"
    remove_action = "remove_items_from_order"
    params = {
        "order_id": "order_id",
        "items": "items",
        "quantities": "quantities",
    }
    purchased = ("single", "all_products_purchased", params)
    returnable = ("single", "all_products_returnable", params)
    task, task_info = _historical_original_drift_sequence(
        action=return_action,
        stored_original=purchased,
        historical_enriched=purchased,
        base_results={
            ("single", "all_products_purchased", tuple(params.items())): 1,
        },
        expected_result=1,
    )
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL][remove_action] = purchased
    task[GEN_KEYS.ACTION_DEPENDENCIES][remove_action] = purchased

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "ORIGINAL_DEPENDENCY_DRIFT"},
        original_drift_migration_domain="abcd",
        current_original_variants={
            return_action: [returnable],
            remove_action: [purchased],
        },
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={
            return_action: returnable,
            remove_action: purchased,
        },
        current_customizable_dependencies={return_action: [], remove_action: []},
        constraint_links={},
        constraint_dependencies={"all_products_returnable": purchased},
        action_innate_dependencies={},
        action_parameters={return_action: set(params), remove_action: set(params)},
        replay_callback=_matching_replay,
    )

    assert repaired.classifications == {"0": RepairClassification.REPAIRED}
    assert repaired.tasks["0"][GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL][
        remove_action
    ] == purchased
    assert repaired.tasks["0"][GEN_KEYS.ACTION_DEPENDENCIES][remove_action] == (
        purchased
    )


def test_abcd_original_drift_returns_unsatisfiable_for_invalid_frozen_outcome():
    action = "return_item"
    purchased = _single("all_products_purchased")
    returnable = _single("all_products_returnable")
    task, task_info = _historical_original_drift_sequence(
        action=action,
        stored_original=purchased,
        historical_enriched=purchased,
        base_results={_base_key("all_products_purchased"): 1},
        expected_result=0,
    )

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "ORIGINAL_DEPENDENCY_DRIFT"},
        original_drift_migration_domain="abcd",
        current_original_variants={action: [returnable]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={action: returnable},
        current_customizable_dependencies={action: []},
        constraint_links={},
        constraint_dependencies={"all_products_returnable": purchased},
        action_innate_dependencies={},
        action_parameters={action: set()},
        replay_callback=_matching_replay,
    )

    assert repaired.classifications == {
        "0": RepairClassification.UNSATISFIABLE_BLUEPRINT
    }
    assert repaired.tasks["0"] == task
    assert repaired.tasks_info["0"] == task_info


def test_abcd_original_drift_does_not_link_repeated_placeholder_names():
    first_action = "inspect_order"
    repair_action = "return_item"
    first_dependency = (
        "single",
        "order_visible",
        {"order_id": "order_id"},
    )
    old_repair_dependency = (
        "single",
        "all_products_purchased",
        {"order_id": "order_id"},
    )
    differently_bound_current = (
        "single",
        "all_products_returnable",
        {"order_id": "other_step_order_id"},
    )
    old_original = {
        first_action: first_dependency,
        repair_action: old_repair_dependency,
    }
    old_results = [
        {("single", "order_visible", (("order_id", "order_id"),)): 1},
        {
            (
                "single",
                "all_products_purchased",
                (("order_id", "order_id"),),
            ): 1
        },
    ]
    task = {
        GEN_KEYS.USER_GOAL_LIST: [first_action, repair_action],
        GEN_KEYS.SEQ_SEED: "multi-step-placeholder-seed",
        GEN_KEYS.USER_KNOWN_LIST: [
            {"order_id": "FIRST"},
            {"order_id": "SECOND"},
        ],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [1, 1],
        GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST: [-1, -1],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: old_original,
        GEN_KEYS.ACTION_DEPENDENCIES: copy.deepcopy(old_original),
        GEN_KEYS.INITIAL_DATABASE: {},
        GEN_KEYS.DEPENDENCY_PARAMETERS: {},
        GEN_KEYS.SIMULATED_USER_PROMPT_LIST: ["first", "second"],
        GEN_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST: ["first", "second"],
    }
    task_info = {
        GEN_KEYS.VERIFICATION_RESULTS_LIST: ["no issue", "no issue"],
        GEN_KEYS.SEQUENCE_IDENTITY: build_sequence_identity(
            [first_action, repair_action], old_original, old_results, [1, 1]
        ),
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [],
    }

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "ORIGINAL_DEPENDENCY_DRIFT"},
        original_drift_migration_domain="abcd",
        current_original_variants={
            first_action: [first_dependency],
            repair_action: [differently_bound_current],
        },
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={
            first_action: first_dependency,
            repair_action: differently_bound_current,
        },
        current_customizable_dependencies={first_action: [], repair_action: []},
        constraint_links={},
        constraint_dependencies={
            "all_products_returnable": (
                "single",
                "all_products_purchased",
                {"order_id": "other_step_order_id"},
            )
        },
        action_innate_dependencies={},
        action_parameters={
            first_action: {"order_id"},
            repair_action: {"order_id", "other_step_order_id"},
        },
        replay_callback=_matching_replay,
    )

    assert repaired.classifications == {
        "0": RepairClassification.REPAIR_UNAVAILABLE
    }
    assert repaired.tasks["0"] == task
    assert repaired.tasks_info["0"] == task_info
    assert task[GEN_KEYS.USER_KNOWN_LIST][0]["order_id"] != (
        task[GEN_KEYS.USER_KNOWN_LIST][1]["order_id"]
    )


def test_run_repair_classifies_identity_collision_and_rolls_back_repaired_pair():
    action = "return_item"
    purchased = _single("all_products_purchased")
    returnable = _single("all_products_returnable")
    corrected_enriched = ("chain", [purchased, returnable])
    task, task_info = _historical_original_drift_sequence(
        action=action,
        stored_original=purchased,
        historical_enriched=purchased,
        base_results={_base_key("all_products_purchased"): 1},
        expected_result=1,
    )
    unchanged_task, unchanged_info = _historical_original_drift_sequence(
        action=action,
        stored_original=returnable,
        historical_enriched=corrected_enriched,
        base_results={
            _base_key("all_products_purchased"): 1,
            _base_key("all_products_returnable"): 1,
        },
        expected_result=1,
    )
    unchanged_task[GEN_KEYS.ACTION_DEPENDENCIES] = {
        action: corrected_enriched
    }

    repaired = repair_generation_run(
        tasks={"0": task, "1": unchanged_task},
        tasks_info={"0": task_info, "1": unchanged_info},
        sequence_issue_codes={"0": "ORIGINAL_DEPENDENCY_DRIFT"},
        original_drift_migration_domain="abcd",
        current_original_variants={action: [returnable]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={action: returnable},
        current_customizable_dependencies={action: []},
        constraint_links={},
        constraint_dependencies={"all_products_returnable": purchased},
        action_innate_dependencies={},
        action_parameters={action: set()},
        replay_callback=_matching_replay,
    )

    assert repaired.classifications == {
        "0": RepairClassification.REPAIR_UNAVAILABLE,
        "1": RepairClassification.UNCHANGED,
    }
    assert repaired.tasks["0"] == task
    assert repaired.tasks_info["0"] == task_info
    assert repaired.tasks["1"] == unchanged_task
    assert repaired.tasks_info["1"] == unchanged_info


def test_run_repair_replay_failure_preserves_original_pair():
    stale = _single("old_constraint")
    task, task_info = _paired_sequence(stale)

    def unavailable_replay(*_args):
        raise RuntimeError("replay unavailable")

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
        current_original_variants={ACTION: [stale]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={ACTION: {"account_id"}},
        replay_callback=unavailable_replay,
    )

    assert repaired.classifications["0"] is RepairClassification.REPAIR_UNAVAILABLE
    assert repaired.tasks["0"] == task
    assert repaired.tasks_info["0"] == task_info


def test_run_repair_incomplete_replay_does_not_synthesize_later_actuals():
    stale = _single("old_constraint")
    task, task_info = _paired_sequence(stale)

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
        current_original_variants={ACTION: [stale]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={ACTION: {"account_id"}},
        replay_callback=lambda *_args: SequenceRepairReplayResult([], None),
    )

    assert repaired.classifications["0"] is RepairClassification.REPAIR_UNAVAILABLE
    assert repaired.tasks["0"] == task
    assert repaired.tasks_info["0"] == task_info


def _replay_prefix_fixture(
    num_steps: int,
) -> tuple[dict[str, Any], dict[str, Any], Dep]:
    dependency = _single("prefix_constraint")
    base_results = [{_base_key("prefix_constraint"): 1} for _ in range(num_steps)]
    actions = [ACTION] * num_steps
    task = {
        GEN_KEYS.USER_GOAL_LIST: actions,
        GEN_KEYS.SEQ_SEED: "prefix-seed",
        GEN_KEYS.USER_KNOWN_LIST: [
            {"account_id": f"A{index}"} for index in range(num_steps)
        ],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [1] * num_steps,
        GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST: [-1] * num_steps,
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {ACTION: dependency},
        GEN_KEYS.ACTION_DEPENDENCIES: {ACTION: dependency},
        GEN_KEYS.INITIAL_DATABASE: {"accounts": {}},
        GEN_KEYS.DEPENDENCY_PARAMETERS: {},
        GEN_KEYS.SIMULATED_USER_PROMPT_LIST: ["prompt"] * num_steps,
        GEN_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST: ["one round"] * num_steps,
    }
    task_info = {
        GEN_KEYS.VERIFICATION_RESULTS_LIST: ["no issue"] * num_steps,
        GEN_KEYS.SEQUENCE_IDENTITY: build_sequence_identity(
            actions,
            {ACTION: dependency},
            base_results,
            [1] * num_steps,
        ),
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [
            {"action_index": index, "action": ACTION, "fields": []}
            for index in range(num_steps)
        ],
    }
    return task, task_info, dependency


def _repair_with_replay_prefix(
    *,
    num_steps: int,
    executed_steps: int,
    issue_code: str,
    mutate_actual=None,
):
    task, task_info, dependency = _replay_prefix_fixture(num_steps)

    def replay(_sequence_id, _task, _task_info, expected_results):
        actual_results = copy.deepcopy(expected_results[:executed_steps])
        if mutate_actual is not None:
            mutate_actual(actual_results)
        return SequenceRepairReplayResult(
            actual_results=actual_results,
            issue_code=issue_code,
            terminal_step_index=executed_steps - 1,
            unreached_step_indices=tuple(range(executed_steps, num_steps)),
        )

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
        current_original_variants={ACTION: [dependency]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={ACTION: {"account_id"}},
        replay_callback=replay,
    )
    return task, task_info, repaired


@pytest.mark.parametrize(
    ("actual_step_count", "terminal_step_index", "terminal_issue_code", "unreached"),
    [
        pytest.param(2, None, None, (), id="full-pass"),
        pytest.param(
            2,
            1,
            "SEMANTIC_REPLAY_MISMATCH",
            (),
            id="final-terminal",
        ),
        pytest.param(
            1,
            0,
            "SEQUENCE_STATE_FILTER_REJECTED",
            (1,),
            id="early-terminal",
        ),
    ],
)
def test_repaired_task_info_builder_versions_every_replay_boundary(
    actual_step_count: int,
    terminal_step_index: int | None,
    terminal_issue_code: str | None,
    unreached: tuple[int, ...],
):
    dependency = _single("versioned_constraint")
    display_results = [{_base_key("versioned_constraint"): 1}] * 2
    result = build_repaired_task_sequence_additional_info(
        sequence_identity=build_sequence_identity(
            [ACTION, ACTION],
            {ACTION: dependency},
            display_results,
            [1, 1],
        ),
        display_results=display_results,
        actual_results=copy.deepcopy(display_results[:actual_step_count]),
        list_user_known_redaction_plan_info=[],
        terminal_step_index=terminal_step_index,
        terminal_issue_code=terminal_issue_code,
        unreached_step_indices=unreached,
    )

    assert (
        result[GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION]
        == REPLAY_EVIDENCE_SCHEMA_VERSION
    )


@pytest.mark.parametrize(
    ("next_issue", "executed_steps"),
    [
        pytest.param(None, 3, id="full-pass-suffix"),
        pytest.param("SEMANTIC_REPLAY_MISMATCH", 2, id="later-real-mismatch"),
    ],
)
def test_replay_evidence_v1_post_state_migration_rebuilds_complete_suffix(
    next_issue: str | None,
    executed_steps: int,
):
    from env.gen_helpers.generation_persistence import canonical_persisted_json_value

    task, task_info, dependency = _replay_prefix_fixture(3)
    marker = {
        GEN_KEYS.REPLAY_UNREACHED: {
            GEN_KEYS.TERMINAL_STEP_INDEX: 0,
            GEN_KEYS.TERMINAL_ISSUE_CODE: "POST_STATE_INVALID",
        }
    }
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = [
        [["expected 1 actual 1", dependency]],
        copy.deepcopy(marker),
        copy.deepcopy(marker),
    ]
    task_info[GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION] = 1
    original_task = canonical_persisted_json_value(task)

    def replay(_sequence_id, replay_task, _replay_info, expected_results):
        assert canonical_persisted_json_value(replay_task) == original_task
        return SequenceRepairReplayResult(
            actual_results=copy.deepcopy(expected_results[:executed_steps]),
            issue_code=next_issue,
            terminal_step_index=(executed_steps - 1 if next_issue else None),
            unreached_step_indices=(
                tuple(range(executed_steps, len(expected_results)))
                if next_issue
                else ()
            ),
        )

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
        current_original_variants={ACTION: [dependency]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={ACTION: {"account_id"}},
        replay_callback=replay,
    )

    assert repaired.classifications == {"0": RepairClassification.REPAIRED}
    assert canonical_persisted_json_value(repaired.tasks["0"]) == original_task
    rebuilt_info = repaired.tasks_info["0"]
    assert (
        rebuilt_info[GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION]
        == REPLAY_EVIDENCE_SCHEMA_VERSION
    )
    assert len(rebuilt_info[GEN_KEYS.VERIFICATION_RESULTS_LIST]) == 3
    assert "POST_STATE_INVALID" not in json.dumps(rebuilt_info, sort_keys=True)
    if next_issue is None:
        assert repaired.post_repair_issues == {}
        assert all(
            isinstance(entry, list)
            for entry in rebuilt_info[GEN_KEYS.VERIFICATION_RESULTS_LIST]
        )
    else:
        expected_marker = {
            GEN_KEYS.REPLAY_UNREACHED: {
                GEN_KEYS.TERMINAL_STEP_INDEX: 1,
                GEN_KEYS.TERMINAL_ISSUE_CODE: next_issue,
            }
        }
        assert rebuilt_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][2] == expected_marker
        assert repaired.post_repair_issues == {"0": next_issue}
    metadata = generation_repair_module.build_repair_outcome_metadata(repaired)
    assert metadata[GEN_KEYS.POST_REPAIR_ISSUE_CODES] == repaired.post_repair_issues


@pytest.mark.parametrize(
    ("num_steps", "executed_steps", "issue_code"),
    [
        pytest.param(10, 1, "SEQUENCE_STATE_FILTER_REJECTED", id="l10-prefix-1"),
        pytest.param(10, 8, "SEQUENCE_STATE_FILTER_REJECTED", id="l10-prefix-8"),
        pytest.param(3, 1, "SEQUENCE_STATE_FILTER_REJECTED", id="l3-prefix-1"),
        pytest.param(
            3, 1, "SEMANTIC_REPLAY_MISMATCH", id="l3-prefix-1-semantic"
        ),
        pytest.param(3, 2, "SEQUENCE_STATE_FILTER_REJECTED", id="l3-prefix-2"),
        pytest.param(3, 3, "SEQUENCE_STATE_FILTER_REJECTED", id="l3-prefix-3"),
        pytest.param(5, 1, "SEQUENCE_STATE_FILTER_REJECTED", id="l5-prefix-1"),
        pytest.param(
            5, 1, "SEMANTIC_REPLAY_MISMATCH", id="l5-prefix-1-semantic"
        ),
        pytest.param(5, 2, "SEMANTIC_REPLAY_MISMATCH", id="l5-prefix-2"),
        pytest.param(5, 3, "SEMANTIC_REPLAY_MISMATCH", id="l5-prefix-3"),
        pytest.param(5, 4, "SEQUENCE_STATE_FILTER_REJECTED", id="l5-prefix-4"),
    ],
)
def test_replay_prefix_early_termination_persists_exact_unreached_suffix(
    num_steps: int,
    executed_steps: int,
    issue_code: str,
):
    _task, _task_info, repaired = _repair_with_replay_prefix(
        num_steps=num_steps,
        executed_steps=executed_steps,
        issue_code=issue_code,
    )

    assert repaired.classifications == {"0": RepairClassification.REPAIRED}
    assert repaired.post_repair_issues == {"0": issue_code}
    identity = repaired.tasks_info["0"][GEN_KEYS.SEQUENCE_IDENTITY]
    assert len(identity["step_keys"]) == num_steps
    assert len(identity["constraint_results"]) == num_steps
    evidence = repaired.tasks_info["0"][GEN_KEYS.VERIFICATION_RESULTS_LIST]
    assert len(evidence) == num_steps
    assert all(isinstance(entry, list) for entry in evidence[:executed_steps])
    marker = {
        GEN_KEYS.REPLAY_UNREACHED: {
            GEN_KEYS.TERMINAL_STEP_INDEX: executed_steps - 1,
            GEN_KEYS.TERMINAL_ISSUE_CODE: issue_code,
        }
    }
    assert evidence[executed_steps:] == [marker] * (num_steps - executed_steps)


@pytest.mark.parametrize(
    "corruption",
    ["overlong_actual_results", "invalid_final_issue_code"],
)
def test_replay_prefix_rejects_overlong_actuals_and_invalid_final_issue_code(
    corruption: str,
):
    task, task_info, dependency = _replay_prefix_fixture(3)

    def replay(_sequence_id, _task, _task_info, expected_results):
        actual_results = copy.deepcopy(expected_results)
        issue_code = "SEMANTIC_REPLAY_ERROR"
        if corruption == "overlong_actual_results":
            actual_results.append(copy.deepcopy(expected_results[-1]))
            issue_code = "SEQUENCE_STATE_FILTER_REJECTED"
        return SequenceRepairReplayResult(
            actual_results=actual_results,
            issue_code=issue_code,
            terminal_step_index=len(actual_results) - 1,
            unreached_step_indices=(),
        )

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
        current_original_variants={ACTION: [dependency]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={ACTION: {"account_id"}},
        replay_callback=replay,
    )

    assert repaired.classifications == {
        "0": RepairClassification.REPAIR_UNAVAILABLE
    }
    assert repaired.tasks == {"0": task}
    assert repaired.tasks_info == {"0": task_info}


def test_terminal_step_issue_has_complete_diagnostics_and_no_unreached_suffix():
    _task, _task_info, repaired = _repair_with_replay_prefix(
        num_steps=10,
        executed_steps=10,
        issue_code="SEMANTIC_REPLAY_MISMATCH",
    )

    assert repaired.classifications == {"0": RepairClassification.REPAIRED}
    evidence = repaired.tasks_info["0"][GEN_KEYS.VERIFICATION_RESULTS_LIST]
    assert len(evidence) == 10
    assert all(isinstance(entry, list) for entry in evidence)


@pytest.mark.parametrize("corruption", ["missing", "malformed"])
def test_replay_prefix_rejects_missing_or_malformed_executed_diagnostics(corruption: str):
    def mutate(actual_results):
        if corruption == "missing":
            actual_results[1].clear()
        else:
            actual_results[1][next(iter(actual_results[1]))] = 2

    task, task_info, repaired = _repair_with_replay_prefix(
        num_steps=5,
        executed_steps=3,
        issue_code="SEQUENCE_STATE_FILTER_REJECTED",
        mutate_actual=mutate,
    )

    assert repaired.classifications == {"0": RepairClassification.REPAIR_UNAVAILABLE}
    assert repaired.tasks == {"0": task}
    assert repaired.tasks_info == {"0": task_info}


@pytest.mark.parametrize(
    ("terminal_step_index", "unreached_step_indices"),
    [
        pytest.param(1, (3, 4), id="missing-unreached-marker"),
        pytest.param(1, (4, 3), id="misordered-unreached-markers"),
        pytest.param(2, (2, 3, 4), id="marker-before-terminal-step"),
    ],
)
def test_replay_prefix_rejects_noncanonical_unreached_boundaries(
    terminal_step_index: int,
    unreached_step_indices: tuple[int, ...],
):
    task, task_info, dependency = _replay_prefix_fixture(5)

    def replay(_sequence_id, _task, _task_info, expected_results):
        return SequenceRepairReplayResult(
            actual_results=copy.deepcopy(expected_results[:3]),
            issue_code="SEQUENCE_STATE_FILTER_REJECTED",
            terminal_step_index=terminal_step_index,
            unreached_step_indices=unreached_step_indices,
        )

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
        current_original_variants={ACTION: [dependency]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={ACTION: {"account_id"}},
        replay_callback=replay,
    )

    assert repaired.classifications == {"0": RepairClassification.REPAIR_UNAVAILABLE}
    assert repaired.tasks == {"0": task}
    assert repaired.tasks_info == {"0": task_info}


def test_run_repair_isolates_replay_callback_mutations_from_returned_pair():
    stale = _single("old_constraint")
    task, task_info = _paired_sequence(stale)

    def mutating_replay(_sequence_id, replay_task, replay_info, expected_results):
        replay_task[GEN_KEYS.USER_GOAL_LIST].append("injected_action")
        replay_info[GEN_KEYS.SEQUENCE_IDENTITY]["step_keys"].clear()
        return SequenceRepairReplayResult(expected_results, None)

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
        current_original_variants={ACTION: [stale]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={ACTION: {"account_id"}},
        replay_callback=mutating_replay,
    )

    assert repaired.classifications["0"] is RepairClassification.REPAIRED
    assert repaired.tasks["0"][GEN_KEYS.USER_GOAL_LIST] == [ACTION]
    assert len(
        repaired.tasks_info["0"][GEN_KEYS.SEQUENCE_IDENTITY]["step_keys"]
    ) == 1


@pytest.mark.parametrize("noncanonical_actual", [True, False])
def test_run_repair_rejects_boolean_replay_diagnostics(noncanonical_actual):
    stale = _single("old_constraint")
    task, task_info = _paired_sequence(stale)

    def boolean_replay(_sequence_id, _task, _info, expected_results):
        actual = copy.deepcopy(expected_results)
        key = next(iter(actual[0]))
        actual[0][key] = noncanonical_actual
        return SequenceRepairReplayResult(actual, None)

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
        current_original_variants={ACTION: [stale]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies={},
        action_parameters={ACTION: {"account_id"}},
        replay_callback=boolean_replay,
    )

    assert repaired.classifications["0"] is RepairClassification.REPAIR_UNAVAILABLE
    assert repaired.tasks["0"] == task
    assert repaired.tasks_info["0"] == task_info


def test_repair_outcome_metadata_builder_is_deterministic_and_complete():
    result = GenerationRunRepairResult(
        tasks={"A": {}, "2": {}},
        tasks_info={"A": {}, "2": {}},
        classifications={
            "A": RepairClassification.UNCHANGED,
            "2": RepairClassification.REPAIRED,
        },
        post_repair_issues={},
    )

    metadata = generation_repair_module.build_repair_outcome_metadata(result)

    assert metadata == {
        GEN_KEYS.SCHEMA_VERSION: 1,
        GEN_KEYS.OVERALL_STATUS: "complete",
        GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION: {
            RepairClassification.REPAIRED.value: ["2"],
            RepairClassification.REPAIR_UNAVAILABLE.value: [],
            RepairClassification.UNSATISFIABLE_BLUEPRINT.value: [],
            RepairClassification.REGENERATION_REQUIRED.value: [],
            RepairClassification.UNCHANGED.value: ["A"],
        },
        GEN_KEYS.POST_REPAIR_ISSUE_CODES: {},
    }


def test_repair_outcome_metadata_builder_is_deterministic_and_mixed():
    result = GenerationRunRepairResult(
        tasks={sequence_id: {} for sequence_id in ("B", "3", "A", "1", "2")},
        tasks_info={
            sequence_id: {} for sequence_id in ("B", "3", "A", "1", "2")
        },
        classifications={
            "B": RepairClassification.REPAIRED,
            "3": RepairClassification.REPAIR_UNAVAILABLE,
            "A": RepairClassification.REPAIRED,
            "1": RepairClassification.REGENERATION_REQUIRED,
            "2": RepairClassification.UNSATISFIABLE_BLUEPRINT,
        },
        post_repair_issues={
            "B": "SEMANTIC_REPLAY_MISMATCH",
            "A": "DERIVED_OUTPUT_INVALID",
        },
    )

    metadata = generation_repair_module.build_repair_outcome_metadata(result)

    assert metadata == {
        GEN_KEYS.SCHEMA_VERSION: 1,
        GEN_KEYS.OVERALL_STATUS: "mixed",
        GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION: {
            RepairClassification.REPAIRED.value: ["A", "B"],
            RepairClassification.REPAIR_UNAVAILABLE.value: ["3"],
            RepairClassification.UNSATISFIABLE_BLUEPRINT.value: ["2"],
            RepairClassification.REGENERATION_REQUIRED.value: ["1"],
            RepairClassification.UNCHANGED.value: [],
        },
        GEN_KEYS.POST_REPAIR_ISSUE_CODES: {
            "A": "DERIVED_OUTPUT_INVALID",
            "B": "SEMANTIC_REPLAY_MISMATCH",
        },
    }


@pytest.mark.parametrize(
    "invalid_part",
    [
        "unsupported_issue_code",
        "non_string_issue_code",
        "issue_on_unchanged",
        "unknown_classification",
        "non_enum_classification",
        "classification_coverage_mismatch",
        "no_repaired_id",
    ],
)
def test_repair_outcome_metadata_builder_rejects_malformed_results(invalid_part):
    result = GenerationRunRepairResult(
        tasks={"0": {}, "1": {}},
        tasks_info={"0": {}, "1": {}},
        classifications={
            "0": RepairClassification.REPAIRED,
            "1": RepairClassification.UNCHANGED,
        },
        post_repair_issues={},
    )
    if invalid_part == "unsupported_issue_code":
        result.post_repair_issues["0"] = "TASK_INFO_DRIFT"
    elif invalid_part == "non_string_issue_code":
        post_repair_issues: Any = result.post_repair_issues
        post_repair_issues["0"] = 7
    elif invalid_part == "issue_on_unchanged":
        result.post_repair_issues["1"] = "SEMANTIC_REPLAY_MISMATCH"
    elif invalid_part == "unknown_classification":
        malformed_classifications: Any = result.classifications
        malformed_classifications["1"] = "UNKNOWN"
    elif invalid_part == "non_enum_classification":
        malformed_classifications = result.classifications
        malformed_classifications["1"] = 1
    elif invalid_part == "classification_coverage_mismatch":
        result.classifications.pop("1")
    elif invalid_part == "no_repaired_id":
        result.classifications["0"] = RepairClassification.UNCHANGED
    else:
        raise AssertionError(f"unhandled invalid part {invalid_part}")

    with pytest.raises(ValueError, match="repair outcome metadata"):
        generation_repair_module.build_repair_outcome_metadata(result)


def test_generation_maintenance_partitions_mixed_source_issues_once():
    from env.gen_helpers.generation_maintenance import (
        partition_generation_maintenance_issues,
    )

    partitions = partition_generation_maintenance_issues(
        {
            "0": "TASK_INFO_DRIFT",
            "1": "USER_KNOWN_FILTER_REJECTED",
            "2": "SEMANTIC_REPLAY_MISMATCH",
            "3": "DEPENDENCY_GROUP_INCOMPATIBLE",
            "4": "PASS",
            "5": "MISSING_SEQUENCE",
        }
    )

    assert partitions.passed == frozenset({"4"})
    assert partitions.deterministic == frozenset({"0"})
    assert partitions.scenario == frozenset({"1", "2"})
    assert partitions.terminal == frozenset({"3"})
    assert partitions.missing == frozenset({"5"})


def test_generation_maintenance_partition_rejects_unknown_or_overlapping_codes(
    monkeypatch: pytest.MonkeyPatch,
):
    from env.gen_helpers import generation_maintenance

    with pytest.raises(ValueError, match="unknown maintenance issue code"):
        generation_maintenance.partition_generation_maintenance_issues(
            {"0": "NEW_UNROUTED_ISSUE"}
        )

    monkeypatch.setattr(
        generation_maintenance,
        "SCENARIO_REGENERATION_ISSUE_CODES",
        generation_maintenance.SCENARIO_REGENERATION_ISSUE_CODES
        | {"TASK_INFO_DRIFT"},
    )
    with pytest.raises(ValueError, match="overlap"):
        generation_maintenance.partition_generation_maintenance_issues(
            {"0": "TASK_INFO_DRIFT"}
        )
