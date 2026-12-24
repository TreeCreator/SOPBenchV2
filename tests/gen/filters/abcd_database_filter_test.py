from __future__ import annotations

import copy

import pytest

from env.domains.abcd.abcd import ABCD, default_data, default_dependency_parameters
from env.gen_helpers.database_filter.abcd import ABCDDatabaseFilter


def _run_filter(state: dict) -> tuple[bool, list[str], list[str]]:
    return ABCDDatabaseFilter().filter_state(state, 0)


def _run_dep_filter(state: dict) -> tuple[bool, list[str], list[str]]:
    return ABCDDatabaseFilter().filter_state(state, 1)


def _default_state() -> dict:
    return copy.deepcopy(default_data)


def _default_dependency_parameters() -> dict:
    return copy.deepcopy(default_dependency_parameters)


def _assert_dependency_parameter_failed(
    prompts: list[str],
    failed_filters: list[str],
    parameter_name: str,
    filter_name: str,
) -> None:
    assert f"ABCDDatabaseFilter.{filter_name}" in failed_filters
    assert any(parameter_name in prompt for prompt in prompts)


def _assert_dependency_parameters_pass(state: dict) -> None:
    passed, prompts, failed_filters = _run_dep_filter(state)

    assert passed is True
    assert prompts == []
    assert failed_filters == []


def test_default_abcd_database_passes_semantic_filters():
    passed, prompts, failed_filters = _run_filter(_default_state())

    assert passed is True
    assert prompts == []
    assert failed_filters == []


def test_default_abcd_dependency_parameters_pass_semantic_filters():
    _assert_dependency_parameters_pass(_default_dependency_parameters())


@pytest.mark.parametrize(
    ("parameter_name", "filter_name"),
    [
        ("subscription_refund_window_days", "filterdepparam_subscription_refund_window_days"),
        ("expedite_deadline_time", "filterdepparam_expedite_deadline_time"),
        ("membership_change_cooldown_days", "filterdepparam_membership_change_cooldown_days"),
        ("valid_promo_reasons", "filterdepparam_valid_promo_reasons"),
        ("max_gift_subscription_cycles", "filterdepparam_max_gift_subscription_cycles"),
        ("max_gift_subscription_discount", "filterdepparam_max_gift_subscription_discount"),
    ],
)
def test_abcd_dependency_parameters_require_all_default_keys(
    parameter_name: str,
    filter_name: str,
):
    state = _default_dependency_parameters()
    del state[parameter_name]

    passed, prompts, failed_filters = _run_dep_filter(state)

    assert passed is False
    _assert_dependency_parameter_failed(prompts, failed_filters, parameter_name, filter_name)


@pytest.mark.parametrize("value", [-1, 1.5, True, "7"])
def test_subscription_refund_window_days_rejects_invalid_values(value):
    parameter_name = "subscription_refund_window_days"
    state = _default_dependency_parameters()
    state[parameter_name] = value

    passed, prompts, failed_filters = _run_dep_filter(state)

    assert passed is False
    _assert_dependency_parameter_failed(
        prompts,
        failed_filters,
        parameter_name,
        "filterdepparam_subscription_refund_window_days",
    )


@pytest.mark.parametrize("value", [0, 14])
def test_subscription_refund_window_days_accepts_valid_values(value: int):
    state = _default_dependency_parameters()
    state["subscription_refund_window_days"] = value

    _assert_dependency_parameters_pass(state)


@pytest.mark.parametrize("value", ["25:00", "16:60", "4:00", "4pm", 1600])
def test_expedite_deadline_time_rejects_invalid_values(value):
    parameter_name = "expedite_deadline_time"
    state = _default_dependency_parameters()
    state[parameter_name] = value

    passed, prompts, failed_filters = _run_dep_filter(state)

    assert passed is False
    _assert_dependency_parameter_failed(
        prompts,
        failed_filters,
        parameter_name,
        "filterdepparam_expedite_deadline_time",
    )


@pytest.mark.parametrize("value", ["00:00", "23:59"])
def test_expedite_deadline_time_accepts_boundary_values(value: str):
    state = _default_dependency_parameters()
    state["expedite_deadline_time"] = value

    _assert_dependency_parameters_pass(state)


@pytest.mark.parametrize("value", [-1, 2.5, False, "30"])
def test_membership_change_cooldown_days_rejects_invalid_values(value):
    parameter_name = "membership_change_cooldown_days"
    state = _default_dependency_parameters()
    state[parameter_name] = value

    passed, prompts, failed_filters = _run_dep_filter(state)

    assert passed is False
    _assert_dependency_parameter_failed(
        prompts,
        failed_filters,
        parameter_name,
        "filterdepparam_membership_change_cooldown_days",
    )


@pytest.mark.parametrize("value", [0, 45])
def test_membership_change_cooldown_days_accepts_valid_values(value: int):
    state = _default_dependency_parameters()
    state["membership_change_cooldown_days"] = value

    _assert_dependency_parameters_pass(state)


@pytest.mark.parametrize(
    "value",
    [
        [],
        "welcome",
        ["welcome", " "],
        ["welcome", "WELCOME"],
    ],
)
def test_valid_promo_reasons_rejects_invalid_values(value):
    parameter_name = "valid_promo_reasons"
    state = _default_dependency_parameters()
    state[parameter_name] = value

    passed, prompts, failed_filters = _run_dep_filter(state)

    assert passed is False
    _assert_dependency_parameter_failed(
        prompts,
        failed_filters,
        parameter_name,
        "filterdepparam_valid_promo_reasons",
    )


@pytest.mark.parametrize(
    "value",
    [
        (" welcome ", "Apology"),
        [" retention ", "VIP_Thanks"],
    ],
)
def test_valid_promo_reasons_accepts_unique_trimmed_strings(value):
    state = _default_dependency_parameters()
    state["valid_promo_reasons"] = value

    _assert_dependency_parameters_pass(state)


@pytest.mark.parametrize("value", [0, -1, 2.5, True, "12"])
def test_max_gift_subscription_cycles_rejects_invalid_values(value):
    parameter_name = "max_gift_subscription_cycles"
    state = _default_dependency_parameters()
    state[parameter_name] = value

    passed, prompts, failed_filters = _run_dep_filter(state)

    assert passed is False
    _assert_dependency_parameter_failed(
        prompts,
        failed_filters,
        parameter_name,
        "filterdepparam_max_gift_subscription_cycles",
    )


@pytest.mark.parametrize("value", [1, 6])
def test_max_gift_subscription_cycles_accepts_valid_values(value: int):
    state = _default_dependency_parameters()
    state["max_gift_subscription_cycles"] = value

    _assert_dependency_parameters_pass(state)


@pytest.mark.parametrize("value", [-1, 101, True, "100"])
def test_max_gift_subscription_discount_rejects_invalid_values(value):
    parameter_name = "max_gift_subscription_discount"
    state = _default_dependency_parameters()
    state[parameter_name] = value

    passed, prompts, failed_filters = _run_dep_filter(state)

    assert passed is False
    _assert_dependency_parameter_failed(
        prompts,
        failed_filters,
        parameter_name,
        "filterdepparam_max_gift_subscription_discount",
    )


@pytest.mark.parametrize("value", [0, 50, 100, 12.5])
def test_max_gift_subscription_discount_accepts_valid_values(value):
    state = _default_dependency_parameters()
    state["max_gift_subscription_discount"] = value

    _assert_dependency_parameters_pass(state)


def test_product_review_rating_outside_one_to_five_fails_with_actionable_prompt():
    state = _default_state()
    state["products"]["michael_kors jeans"]["reviews"]["xjiw8ufp3b"]["rating"] = 6

    passed, prompts, failed_filters = _run_filter(state)

    assert passed is False
    assert any("rating must be between 1 and 5 inclusive" in prompt for prompt in prompts)
    assert all("must not" not in prompt.lower() for prompt in prompts)
    assert "ABCDDatabaseFilter.filterdatabase_reviews_consistent" in failed_filters


def test_account_order_reference_must_point_to_exactly_one_owner():
    state = _default_state()
    state["accounts"]["joyce wu"]["orders"].append("3348917502")

    passed, prompts, failed_filters = _run_filter(state)

    assert passed is False
    assert any(
        "Order 3348917502 must be listed under exactly one account" in prompt
        for prompt in prompts
    )
    assert all("must not" not in prompt.lower() for prompt in prompts)
    assert "ABCDDatabaseFilter.filterdatabase_account_order_references_consistent" in failed_filters


@pytest.mark.parametrize("shipping_status", ["out_for_delivery"])
def test_shipping_status_must_match_runtime_constraint_hierarchy(shipping_status: str):
    state = _default_state()
    state["orders"]["7916676427"]["shipping_status"] = shipping_status

    passed, prompts, failed_filters = _run_filter(state)

    assert passed is False
    assert any(
        "shipping_status must be one of awaiting_restock, order_processing, order_received, in_transit, or delivered"
        in prompt
        for prompt in prompts
    )
    assert all("must not" not in prompt.lower() for prompt in prompts)
    assert "ABCDDatabaseFilter.filterdatabase_order_vocabularies_and_refunds_consistent" in failed_filters


def test_order_processing_shipping_status_is_valid():
    state = _default_state()
    state["orders"]["7916676427"]["shipping_status"] = "order_processing"

    passed, prompts, failed_filters = _run_filter(state)

    assert passed is True
    assert prompts == []
    assert failed_filters == []


def test_post_reshipment_database_state_passes_filters():
    domain = ABCD(data=_default_state())

    result = domain.reshipment_for_missing_item(
        real_name="alessandro phoenix",
        account_id="ptpmf0kksa",
        order_id="7916676427",
        item="michael_kors shirt",
        reason="missing item",
        quantity=1,
    )

    assert result is not False
    passed, prompts, failed_filters = _run_filter(domain.data)

    assert passed is True
    assert prompts == []
    assert failed_filters == []


def test_subscription_and_promo_references_must_be_consistent():
    state = _default_state()
    state["accounts"]["crystal minh"]["subscription_information"] = {
        "active": False,
        "due_date": "2019-12-01",
        "amount": 29.99,
        "billing_frequency": "monthly",
        "tier": "standard",
        "payment_method": "credit_card",
        "sponsored_by": "missing-account-id",
        "sponsored_discount_percent": 10,
    }
    state["accounts"]["crystal minh"]["promo_codes"].append("MISSING")

    passed, prompts, failed_filters = _run_filter(state)

    assert passed is False
    assert any(
        "Inactive subscription for account crystal minh must use inactive subscription fields"
        in prompt
        for prompt in prompts
    )
    assert any(
        "Promo code MISSING for account crystal minh must reference a top-level promo_codes entry"
        in prompt
        for prompt in prompts
    )
    assert all("must not" not in prompt.lower() for prompt in prompts)
    assert "ABCDDatabaseFilter.filterdatabase_subscription_information_consistent" in failed_filters
    assert "ABCDDatabaseFilter.filterdatabase_promo_codes_consistent" in failed_filters
