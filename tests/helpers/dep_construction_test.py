"""Tests for dependency construction helpers."""

import pytest

from env.helpers import Dep
from env.helpers.basic_operation import InvalidDependency
from env.helpers.dep_construction import (
    dependency_contains_selection_unit,
    dependency_values_equal,
    expand_action_dependencies_for_persistence,
    reconstruct_enriched_action_dependencies,
)


def test_dependency_values_equal_preserves_negation_and_parameter_bindings():
    dependency = (
        "or",
        [
            ("single", "not eligible", {"account_id": "account_id"}),
            ("single", "approved", {"account_id": "account_id"}),
        ],
    )

    assert dependency_values_equal(dependency, ["or", [
        ["single", "not eligible", {"account_id": "account_id"}],
        ["single", "approved", {"account_id": "account_id"}],
    ]])
    assert not dependency_values_equal(
        dependency,
        (
            "or",
            [
                ("single", "eligible", {"account_id": "account_id"}),
                ("single", "approved", {"account_id": "account_id"}),
            ],
        ),
    )
    assert not dependency_values_equal(
        dependency,
        (
            "or",
            [
                ("single", "not eligible", {"account_id": "other_id"}),
                ("single", "approved", {"account_id": "account_id"}),
            ],
        ),
    )


def test_dependency_contains_selection_unit_only_flattens_authored_and_layers():
    nested_or: Dep = (
        "or",
        [
            ("single", "eligible", {"id": "id"}),
            ("single", "not blocked", {"id": "id"}),
        ],
    )
    authored: Dep = (
        "and",
        [
            ("single", "required", {"id": "id"}),
            ("and", [nested_or, ("single", "selected", {"id": "id"})]),
        ],
    )

    assert dependency_contains_selection_unit(authored, nested_or)
    assert dependency_contains_selection_unit(
        authored, ("single", "selected", {"id": "id"})
    )
    assert not dependency_contains_selection_unit(
        authored, ("single", "eligible", {"id": "id"})
    )


def test_expand_action_dependencies_for_persistence_expands_dmv_admin_password_without_innate():
    action_dependencies_original = {
        "login_user": None,
        "authenticate_admin_password": ("single", "logged_in_user", {"username": "username"}),
        "set_admin_password": ("single", "authenticated_admin_password", {"username": "username"}),
    }
    constraint_links = {
        "logged_in_user": ("login_user", {"username": "username"}),
        "authenticated_admin_password": ("authenticate_admin_password", {"username": "username"}),
    }
    action_parameters = {
        "login_user": {"username", "identification"},
        "authenticate_admin_password": {"username", "admin_password"},
        "set_admin_password": {"username", "admin_password_new"},
    }
    result = expand_action_dependencies_for_persistence(
        action_dependencies_original,
        constraint_links,
        {},
        action_parameters,
    )
    assert result["set_admin_password"] == (
        "chain",
        [
            ("single", "logged_in_user", {"username": "username"}),
            ("single", "authenticated_admin_password", {"username": "username"}),
        ],
    )
    assert "internal_check_username_exist" not in repr(result["set_admin_password"])
    assert "login_user" not in repr(result["set_admin_password"])

def test_expand_action_dependencies_for_persistence_uses_selected_linked_action_dependency():
    d0 = ("single", "D_0", {"x": "x"})
    d2 = ("single", "D_2", {"x": "x"})
    d_a = ("single", "D_A", {"x": "x"})
    action_dependencies_original = {
        "action_a": ("and", [d0, d2]),
        "action_b": d_a,
    }
    constraint_links = {"D_A": ("action_a", {"x": "x"})}
    action_parameters = {"action_a": {"x"}, "action_b": {"x"}}
    result = expand_action_dependencies_for_persistence(
        action_dependencies_original,
        constraint_links,
        {},
        action_parameters,
    )
    assert result["action_b"] == ("chain", [("and", [d0, d2]), d_a])

def test_expand_action_dependencies_for_persistence_preserves_constraint_dependency_expansion():
    original: dict[str, Dep] = {
        "validate_vehicle_insurance": (
            "single",
            "not valid_vehicle_insurance",
            {"username": "username", "plate_num": "plate_num"},
        )
    }
    cd: dict[str, Dep] = {
        "valid_vehicle_insurance": (
            "single",
            "internal_has_vehicle",
            {"username": "username", "plate_num": "plate_num"},
        )
    }
    result = expand_action_dependencies_for_persistence(
        original,
        {},
        cd,
        {"validate_vehicle_insurance": {"username", "plate_num"}},
    )
    assert result["validate_vehicle_insurance"] == (
        "gate",
        [
            ("single", "not internal_has_vehicle", {"username": "username", "plate_num": "plate_num"}),
            ("single", "not valid_vehicle_insurance", {"username": "username", "plate_num": "plate_num"}),
        ],
    )


@pytest.mark.parametrize(
    ("constraint_name", "metadata_name", "expected_dependency"),
    [
        (
            "ready not later",
            "ready not later",
            (
                "chain",
                [
                    ("single", "prerequisite", {"id": "id"}),
                    ("single", "ready not later", {"id": "id"}),
                ],
            ),
        ),
        (
            "not ready",
            "ready",
            (
                "gate",
                [
                    ("single", "not prerequisite", {"id": "id"}),
                    ("single", "not ready", {"id": "id"}),
                ],
            ),
        ),
    ],
)
def test_persisted_expansion_uses_only_leading_not_for_authoritative_metadata(
    constraint_name,
    metadata_name,
    expected_dependency,
):
    original: dict[str, Dep] = {
        "source": ("single", "source_ready", {"id": "id"}),
        "target": ("single", constraint_name, {"id": "id"}),
    }
    action_parameters = {"source": {"id"}, "target": {"id"}}
    constraint_dependency: dict[str, Dep] = {
        metadata_name: ("single", "prerequisite", {"id": "id"})
    }

    expanded_from_dependency = expand_action_dependencies_for_persistence(
        original,
        {},
        constraint_dependency,
        action_parameters,
        prune_dep=False,
    )
    expanded_from_link = expand_action_dependencies_for_persistence(
        original,
        {metadata_name: ("source", {"id": "id"})},
        {},
        action_parameters,
        prune_dep=False,
    )

    assert expanded_from_dependency["target"] == expected_dependency
    expected_linked = (
        expected_dependency[0],
        [
            (
                "single",
                (
                    "not source_ready"
                    if expected_dependency[0] == "gate"
                    else "source_ready"
                ),
                {"id": "id"},
            ),
            ("single", constraint_name, {"id": "id"}),
        ],
    )
    assert expanded_from_link["target"] == expected_linked


@pytest.mark.parametrize(
    ("constraint_name", "metadata_name", "dependency_option"),
    [
        ("ready not later", "ready not later", "chain"),
        ("not ready", "ready", "gate"),
    ],
)
def test_enriched_reconstruction_uses_only_leading_not_for_authoritative_metadata(
    constraint_name,
    metadata_name,
    dependency_option,
):
    original: dict[str, Dep] = {
        "source": ("single", "source_ready", {"id": "id"}),
        "target": ("single", constraint_name, {"id": "id"}),
    }
    action_parameters = {"source": {"id"}, "target": {"id"}}
    constraint_dependency: dict[str, Dep] = {
        metadata_name: ("single", "prerequisite", {"id": "id"})
    }

    enriched_from_dependency = reconstruct_enriched_action_dependencies(
        original,
        constraint_links={},
        action_innate_dependencies={},
        constraint_dependencies=constraint_dependency,
        action_parameters=action_parameters,
        prune_dep=False,
    )
    enriched_from_link = reconstruct_enriched_action_dependencies(
        original,
        constraint_links={metadata_name: ("source", {"id": "id"})},
        action_innate_dependencies={},
        constraint_dependencies={},
        action_parameters=action_parameters,
        prune_dep=False,
    )

    polarity_prefix = "not " if dependency_option == "gate" else ""
    assert enriched_from_dependency["target"] == (
        dependency_option,
        [
            ("single", f"{polarity_prefix}prerequisite", {"id": "id"}),
            ("single", constraint_name, {"id": "id"}),
        ],
    )
    assert enriched_from_link["target"] == (
        dependency_option,
        [
            ("single", f"{polarity_prefix}source_ready", {"id": "id"}),
            ("single", f"{polarity_prefix}source", {"id": "id"}),
        ],
    )


def test_negated_outer_metadata_preserves_internal_not_during_nested_inversion():
    prerequisite: Dep = (
        "single",
        "prerequisite not later",
        {"id": "id"},
    )
    outer: Dep = ("single", "not ready", {"id": "id"})
    original: dict[str, Dep] = {"source": prerequisite, "target": outer}
    action_parameters = {"source": {"id"}, "target": {"id"}}
    expected_prerequisite: Dep = (
        "single",
        "not prerequisite not later",
        {"id": "id"},
    )

    expanded_dependency = expand_action_dependencies_for_persistence(
        original,
        {},
        {"ready": prerequisite},
        action_parameters,
        prune_dep=False,
    )
    expanded_link = expand_action_dependencies_for_persistence(
        original,
        {"ready": ("source", {"id": "id"})},
        {},
        action_parameters,
        prune_dep=False,
    )
    enriched_dependency = reconstruct_enriched_action_dependencies(
        original,
        constraint_links={},
        action_innate_dependencies={},
        constraint_dependencies={"ready": prerequisite},
        action_parameters=action_parameters,
        prune_dep=False,
    )
    enriched_link = reconstruct_enriched_action_dependencies(
        original,
        constraint_links={"ready": ("source", {"id": "id"})},
        action_innate_dependencies={},
        constraint_dependencies={},
        action_parameters=action_parameters,
        prune_dep=False,
    )
    enriched_innate = reconstruct_enriched_action_dependencies(
        {"target": outer},
        constraint_links={},
        action_innate_dependencies={"ready": prerequisite},
        constraint_dependencies={},
        action_parameters={"target": {"id"}},
        prune_dep=False,
    )

    expected_outer = ("gate", [expected_prerequisite, outer])
    assert expanded_dependency["target"] == expected_outer
    assert expanded_link["target"] == expected_outer
    assert enriched_dependency["target"] == expected_outer
    assert enriched_link["target"] == (
        "gate",
        [
            expected_prerequisite,
            ("single", "not source", {"id": "id"}),
        ],
    )
    assert enriched_innate["target"] == expected_outer


def test_expand_action_dependencies_for_persistence_rejects_constraint_link_cycle():
    action_dependencies_original: dict[str, Dep] = {
        "action_a": ("single", "D_B", {"x": "x"}),
        "action_b": ("single", "D_A", {"x": "x"}),
    }
    constraint_links = {
        "D_A": ("action_a", {"x": "x"}),
        "D_B": ("action_b", {"x": "x"}),
    }
    action_parameters = {"action_a": {"x"}, "action_b": {"x"}}
    with pytest.raises(InvalidDependency, match="circular persisted dependency expansion"):
        expand_action_dependencies_for_persistence(
            action_dependencies_original,
            constraint_links,
            {},
            action_parameters,
        )
