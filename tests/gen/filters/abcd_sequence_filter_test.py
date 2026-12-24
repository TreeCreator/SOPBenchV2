from collections.abc import Callable
from typing import Any

import pytest

from env.gen_helpers.sequence_filter.abcd import ABCDTaskSequenceFilter


def ckey(name, **mapping):
    flat = []
    for key, value in mapping.items():
        flat.extend([key, value])
    return ("single", name, tuple(flat))


def require_verifier(verifier: Callable[..., bool] | None) -> Callable[..., bool]:
    assert verifier is not None
    return verifier


def order_capacity_database(
    *,
    purchased: int,
    refunded: int = 0,
    returned: int = 0,
    refund_status: str | None = None,
) -> dict[str, Any]:
    return {
        "accounts": {"sam": {"orders": ["o1"]}},
        "orders": {
            "o1": {
                "shipping_status": "delivered",
                "purchased": {"Widget": purchased},
                "refund_status": refund_status,
                "refunded_items": {"Widget": refunded} if refunded else None,
                "returns": {"mail": {"Widget": returned}} if returned else {},
            }
        },
    }


def test_refund_feasibility_is_independent_of_optional_policy_window():
    filt = ABCDTaskSequenceFilter()
    ok, _prompt, verifier = filt.filtersequence_update_refund_requires_initiated_orders(
        actions=["update_refund"],
        action_task_perms=[{}],
        action_task_results=[1],
        constr_action_results=[1],
    )

    assert ok is True
    verifier = require_verifier(verifier)
    assert verifier(order_capacity_database(purchased=2, refunded=1, refund_status="in_progress"))


def test_successful_returns_require_an_independent_returnable_candidate():
    filt = ABCDTaskSequenceFilter()
    ok, _prompt, verifier = filt.filtersequence_return_item_requires_returnable_products(
        actions=["return_item", "return_item"],
        action_task_results=[1, 1],
        constr_action_results=[1, 1],
    )

    assert ok is True
    verifier = require_verifier(verifier)
    assert verifier(order_capacity_database(purchased=1))


def test_refund_completion_does_not_supply_updateable_refund():
    filt = ABCDTaskSequenceFilter()
    ok, _prompt, verifier = filt.filtersequence_update_refund_requires_initiated_orders(
        actions=["update_refund"],
        action_task_results=[1],
        constr_action_results=[1],
    )

    assert ok is True
    verifier = require_verifier(verifier)
    assert verifier(order_capacity_database(purchased=2, refunded=1, refund_status="in_progress"))
    assert not verifier(order_capacity_database(purchased=2, refunded=1, refund_status="complete"))


def test_refund_and_return_capacity_do_not_consume_each_other():
    filt = ABCDTaskSequenceFilter()
    _ok, _prompt, refund_verifier = filt.filtersequence_update_refund_requires_initiated_orders(
        actions=["update_refund"],
        action_task_results=[1],
        constr_action_results=[1],
    )
    _ok, _prompt, return_verifier = filt.filtersequence_return_item_requires_returnable_products(
        actions=["return_item"],
        action_task_results=[1],
        constr_action_results=[1],
    )

    refund_verifier = require_verifier(refund_verifier)
    return_verifier = require_verifier(return_verifier)
    assert refund_verifier(order_capacity_database(purchased=1, returned=1, refund_status="in_progress"))
    assert return_verifier(order_capacity_database(purchased=1, refunded=1))


def test_repeated_order_id_placeholders_do_not_imply_linkage():
    filt = ABCDTaskSequenceFilter()
    ok, prompt, state_verifier = filt.filtersequence_update_refund_requires_initiated_orders(
        actions=["initiate_refund", "update_refund"],
        action_task_perms=[
            {ckey("all_products_refundable", order_id="order_id"): 1},
            {ckey("refund_updateable", order_id="order_id"): 1},
        ],
        action_task_results=[1, 1],
        constr_action_results=[1, 1],
    )
    assert ok is True
    assert "not_started" in prompt
    state_verifier = require_verifier(state_verifier)
    assert state_verifier(order_capacity_database(purchased=1, refund_status="in_progress"))


def test_update_refund_rejects_split_lifecycle_and_capacity_evidence():
    filt = ABCDTaskSequenceFilter()
    _ok, _prompt, verifier = filt.filtersequence_update_refund_requires_initiated_orders(
        actions=["update_refund"],
        action_task_results=[1],
        constr_action_results=[1],
    )
    verifier = require_verifier(verifier)
    split_database = {
        "accounts": {
            "open": {"orders": ["exhausted"]},
            "capacity": {"orders": ["uninitiated"]},
        },
        "orders": {
            "exhausted": {
                "refund_status": "in_progress",
                "purchased": {"Widget": 1},
                "refunded_items": {"Widget": 1},
            },
            "uninitiated": {
                "refund_status": None,
                "purchased": {"Widget": 1},
                "refunded_items": None,
            },
        },
    }
    assert not verifier(split_database)


def test_initiate_refund_requires_actual_null_status_with_capacity():
    filt = ABCDTaskSequenceFilter()
    _ok, _prompt, verifier = filt.filtersequence_initiate_refund_requires_uninitiated_orders(
        actions=["initiate_refund"],
        action_task_results=[1],
        constr_action_results=[1],
    )
    verifier = require_verifier(verifier)
    assert verifier(order_capacity_database(purchased=1, refund_status=None))
    assert not verifier(order_capacity_database(purchased=1, refund_status="none"))
    assert not verifier(order_capacity_database(purchased=1, refunded=1, refund_status=None))


@pytest.mark.parametrize(
    "verifier_name",
    ["verifysequence_user_has_unrefunded_orders", "verifysequence_user_has_initiated_refunds"],
)
def test_refund_lifecycle_verifiers_fail_closed_for_non_mapping_orders(verifier_name: str):
    verifier = getattr(ABCDTaskSequenceFilter(), verifier_name)
    assert verifier({"accounts": {"sam": {"orders": ["o1"]}}, "orders": []}, required=1) is False


@pytest.mark.parametrize(
    "verifier_name",
    ["verifysequence_user_has_unrefunded_orders", "verifysequence_user_has_initiated_refunds"],
)
def test_refund_lifecycle_verifiers_fail_closed_for_non_mapping_linked_order(verifier_name: str):
    verifier = getattr(ABCDTaskSequenceFilter(), verifier_name)
    database = {"accounts": {"sam": {"orders": ["o1"]}}, "orders": {"o1": []}}
    assert verifier(database, required=1) is False


@pytest.mark.parametrize("bad_quantity", [True, -1, "1"])
@pytest.mark.parametrize("ledger_name", ["purchased", "refunded_items"])
def test_refund_capacity_rejects_non_integer_or_negative_persisted_quantities(
    ledger_name: str,
    bad_quantity: Any,
):
    database = order_capacity_database(purchased=2, refunded=1, refund_status="in_progress")
    database["orders"]["o1"][ledger_name] = {"Widget": bad_quantity}
    assert not ABCDTaskSequenceFilter().verifysequence_user_has_initiated_refunds(database, required=1)


@pytest.mark.parametrize("ledger_name", ["purchased", "refunded_items"])
def test_refund_capacity_rejects_malformed_persisted_ledgers(ledger_name: str):
    database = order_capacity_database(purchased=2, refunded=1, refund_status="in_progress")
    database["orders"]["o1"][ledger_name] = []
    assert not ABCDTaskSequenceFilter().verifysequence_user_has_initiated_refunds(database, required=1)


def test_refund_capacity_normalizes_item_case():
    database = order_capacity_database(purchased=2, refund_status="in_progress")
    database["orders"]["o1"]["refunded_items"] = {"widget": 1}
    assert ABCDTaskSequenceFilter().verifysequence_user_has_initiated_refunds(database, required=1)
    database["orders"]["o1"]["purchased"] = {"Widget": 1}
    assert not ABCDTaskSequenceFilter().verifysequence_user_has_initiated_refunds(database, required=1)


@pytest.mark.parametrize(
    "purchased,returns",
    [
        ({"Widget": True}, {}),
        ({"Widget": "1"}, {}),
        ({"Widget": -1}, {}),
        ({"Widget": 1}, {"mail": []}),
        ({"Widget": 1}, {"mail": {"Widget": True}}),
        ({"Widget": 1}, {"mail": {"Widget": "1"}}),
        ({"Widget": 1}, {"mail": {"Widget": -1}}),
    ],
)
def test_return_capacity_rejects_malformed_persisted_ledgers(
    purchased: Any,
    returns: Any,
):
    database = order_capacity_database(purchased=1)
    database["orders"]["o1"]["purchased"] = purchased
    database["orders"]["o1"]["returns"] = returns
    assert not ABCDTaskSequenceFilter().verifysequence_user_has_returnable_item_units(database, required=1)


def test_return_capacity_normalizes_item_case():
    database = order_capacity_database(purchased=2)
    database["orders"]["o1"]["returns"] = {"mail": {"widget": 1}}
    assert ABCDTaskSequenceFilter().verifysequence_user_has_returnable_item_units(database, required=1)
    database["orders"]["o1"]["purchased"] = {"Widget": 1}
    assert not ABCDTaskSequenceFilter().verifysequence_user_has_returnable_item_units(database, required=1)


def test_no_conflicting_step_constraint_outcomes_normalizes_optional_placeholders():
    filt = ABCDTaskSequenceFilter()

    rejected = filt.filtersequence_no_conflicting_step_constraint_outcomes(
        action_task_perms=[
            {
                ckey("pull_up_account", real_name="optional real_name", account_id="optional account_id"): 1,
                ckey("pull_up_account", real_name="real_name", account_id="account_id"): 0,
            }
        ],
    )
    assert rejected == (False, "", None)

    allowed = filt.filtersequence_no_conflicting_step_constraint_outcomes(
        action_task_perms=[
            {
                ckey("pull_up_account", real_name="optional real_name", account_id="optional account_id"): 1,
                ckey("pull_up_account", real_name="real_name", account_id="account_id"): 1,
            }
        ],
    )
    assert allowed == (True, "", None)


def test_session_state_progression_rejects_true_to_false_and_allows_false_to_true():
    filt = ABCDTaskSequenceFilter()

    rejected = filt.filtersequence_session_state_constraint_progression(
        actions=["get_shipping_status", "get_purchase_date"],
        action_task_perms=[
            {ckey("customer_verified_for_order_management"): 1},
            {ckey("customer_verified_for_order_management"): 0},
        ],
        action_task_results=[1, 1],
        constr_action_results=[1, 1],
    )
    assert rejected == (False, "", None)

    allowed = filt.filtersequence_session_state_constraint_progression(
        actions=["get_shipping_status", "get_purchase_date"],
        action_task_perms=[
            {ckey("customer_verified_for_order_management"): 0},
            {ckey("customer_verified_for_order_management"): 1},
        ],
        action_task_results=[1, 1],
        constr_action_results=[1, 1],
    )
    assert allowed == (True, "", None)


def test_order_received_status_support_uses_or_capacity_for_defer():
    filt = ABCDTaskSequenceFilter()
    ok, _prompt, verifier = filt.filtersequence_order_received_status_support(
        actions=["defer_to_next_week_delivery", "defer_to_next_week_delivery"],
        action_task_results=[1, 1],
        constr_action_results=[1, 1],
    )

    assert ok is True
    verifier = require_verifier(verifier)
    assert verifier(
        {
            "accounts": {
                "sam": {"orders": ["o1"], "member_level": "bronze"},
            },
            "orders": {
                "o1": {"shipping_status": "order_received"},
            },
        }
    )
    assert not verifier(
        {
            "accounts": {
                "sam": {"orders": ["o1"], "member_level": "guest"},
            },
            "orders": {
                "o1": {"shipping_status": "order_received"},
            },
        }
    )


@pytest.mark.parametrize("shipping_status", ["awaiting_restock", "order_processing"])
def test_order_received_status_support_counts_early_statuses(shipping_status: str):
    filt = ABCDTaskSequenceFilter()
    ok, _prompt, verifier = filt.filtersequence_order_received_status_support(
        actions=["update_order_delivery_time"],
        action_task_results=[1],
        constr_action_results=[1],
    )

    assert ok is True
    verifier = require_verifier(verifier)
    assert verifier(
        {
            "accounts": {"sam": {"orders": ["o1"], "member_level": "guest"}},
            "orders": {"o1": {"shipping_status": shipping_status}},
        }
    )


@pytest.mark.parametrize("shipping_status", ["awaiting_restock", "order_processing"])
def test_in_transit_status_support_counts_early_statuses_and_uses_gold_or_capacity(shipping_status: str):
    filt = ABCDTaskSequenceFilter()

    ok, _prompt, fixed_verifier = filt.filtersequence_in_transit_status_support(
        actions=["update_order_payment_method"],
        action_task_results=[1],
        constr_action_results=[1],
    )
    assert ok is True
    fixed_verifier = require_verifier(fixed_verifier)
    assert fixed_verifier(
        {
            "accounts": {"sam": {"orders": ["o1"], "member_level": "guest"}},
            "orders": {"o1": {"shipping_status": shipping_status}},
        }
    )

    ok, _prompt, flexible_verifier = filt.filtersequence_in_transit_status_support(
        actions=["offer_refund_for_shipping", "offer_refund_for_shipping"],
        action_task_results=[1, 1],
        constr_action_results=[1, 1],
    )
    assert ok is True
    flexible_verifier = require_verifier(flexible_verifier)
    assert flexible_verifier(
        {
            "accounts": {
                "sam": {"orders": ["o1"], "member_level": "gold"},
            },
            "orders": {"o1": {"shipping_status": "in_transit"}},
        }
    )
    assert not flexible_verifier(
        {
            "accounts": {
                "sam": {"orders": ["o1"], "member_level": "silver"},
            },
            "orders": {"o1": {"shipping_status": "in_transit"}},
        }
    )


def test_delivered_product_filter_counts_return_only_with_delivered_constraint_and_counts_units():
    filt = ABCDTaskSequenceFilter()
    assert not hasattr(filt, "filtersequence_add_review_requires_delivered_products")

    ok, _prompt, verifier = filt.filtersequence_delivered_product_actions_require_delivered_products(
        actions=["add_review", "return_item"],
        action_task_perms=[
            {},
            {ckey("is_order_delivered"): 1},
        ],
        action_task_results=[1, 1],
        constr_action_results=[1, 1],
    )
    assert ok is True
    verifier = require_verifier(verifier)
    assert verifier(
        {
            "accounts": {"sam": {"orders": ["o1"]}},
            "orders": {"o1": {"shipping_status": "delivered", "purchased": {"Widget": 2}}},
        }
    )

    ok, prompt, verifier = filt.filtersequence_delivered_product_actions_require_delivered_products(
        actions=["return_item"],
        action_task_perms=[{ckey("eligible_for_exception_return"): 1}],
        action_task_results=[1],
        constr_action_results=[1],
    )
    assert (ok, prompt, verifier) == (True, "", None)


def test_repeated_delivered_return_placeholders_require_one_independent_candidate():
    filt = ABCDTaskSequenceFilter()
    delivered = {ckey("is_order_delivered"): 1}
    _ok, _prompt, verifier = filt.filtersequence_delivered_product_actions_require_delivered_products(
        actions=["return_item", "return_item"],
        action_task_perms=[delivered, delivered],
        action_task_results=[1, 1],
        constr_action_results=[1, 1],
    )

    verifier = require_verifier(verifier)
    assert verifier(order_capacity_database(purchased=1))


def test_review_and_delivered_return_share_one_broad_unbound_candidate():
    filt = ABCDTaskSequenceFilter()
    delivered = {ckey("is_order_delivered"): 1}
    _ok, _prompt, verifier = filt.filtersequence_delivered_product_actions_require_delivered_products(
        actions=["add_review", "return_item"],
        action_task_perms=[{}, delivered],
        action_task_results=[1, 1],
        constr_action_results=[1, 1],
    )

    verifier = require_verifier(verifier)
    assert verifier(order_capacity_database(purchased=1))


def test_policy_window_verifier_counts_units_within_refund_window():
    filt = ABCDTaskSequenceFilter()
    ok, _prompt, verifier = filt.filtersequence_refund_policy_window_support(
        actions=["initiate_refund"],
        action_task_perms=[
            {ckey("all_items_within_policy_window", policy_type='value "refund"'): 1},
        ],
        action_task_results=[1],
        constr_action_results=[1],
    )

    assert ok is True
    verifier = require_verifier(verifier)
    valid_db = {
        "interaction_time": "2025-01-10T09:00:00",
        "accounts": {"sam": {"orders": ["o1"]}},
        "orders": {"o1": {"purchase_time": "2025-01-05T09:00:00", "purchased": {"Widget": 2}}},
        "products": {"Widget": {"policy": {"refund": 7}}},
    }
    expired_db = {
        "interaction_time": "2025-01-20T09:00:00",
        "accounts": {"sam": {"orders": ["o1"]}},
        "orders": {"o1": {"purchase_time": "2025-01-05T09:00:00", "purchased": {"Widget": 2}}},
        "products": {"Widget": {"policy": {"refund": 7}}},
    }
    assert verifier(valid_db)
    assert not verifier(expired_db)


@pytest.mark.parametrize(
    ("action", "policy_type", "filter_name"),
    [
        ("initiate_refund", "refund", "filtersequence_refund_policy_window_support"),
        ("return_item", "return", "filtersequence_return_policy_window_support"),
    ],
)
def test_repeated_policy_window_placeholders_require_one_independent_candidate(
    action: str,
    policy_type: str,
    filter_name: str,
):
    filt = ABCDTaskSequenceFilter()
    filter_func = getattr(filt, filter_name)
    _ok, _prompt, verifier = filter_func(
        actions=[action, action],
        action_task_perms=[
            {ckey("all_items_within_policy_window", policy_type=f'value "{policy_type}"'): 1},
            {ckey("all_items_within_policy_window", policy_type=f'value "{policy_type}"'): 1},
        ],
        action_task_results=[1, 1],
        constr_action_results=[1, 1],
    )
    verifier = require_verifier(verifier)
    database = {
        "interaction_time": "2025-01-10T09:00:00",
        "accounts": {"sam": {"orders": ["o1"]}},
        "orders": {"o1": {"purchase_time": "2025-01-05T09:00:00", "purchased": {"Widget": 1}}},
        "products": {"Widget": {"policy": {policy_type: 7}}},
    }
    assert verifier(database)


def test_promo_support_only_requires_initial_valid_code_for_positive_promo_code_path():
    filt = ABCDTaskSequenceFilter()
    ok, _prompt, verifier = filt.filtersequence_promo_code_support(
        actions=["make_purchase"],
        action_task_perms=[{ckey("promo_code_valid"): 1}],
        action_task_results=[1],
        constr_action_results=[1],
    )
    assert ok is True
    verifier = require_verifier(verifier)
    assert verifier(
        {
            "interaction_time": "2025-01-10T09:00:00",
            "promo_codes": {
                "SAVE": {"expires": "2025-01-11"},
                "OLD": {"expires": "2025-01-01"},
            },
        }
    )

    ok, prompt, verifier = filt.filtersequence_promo_code_support(
        actions=["make_purchase"],
        action_task_perms=[{ckey("not is_value_provided"): 1}],
        action_task_results=[1],
        constr_action_results=[1],
    )
    assert (ok, prompt, verifier) == (True, "", None)

    ok, prompt, verifier = filt.filtersequence_promo_code_support(
        actions=["add_review", "make_purchase"],
        action_task_perms=[{}, {ckey("promo_code_valid"): 1}],
        action_task_results=[1, 1],
        constr_action_results=[1, 1],
    )
    assert (ok, prompt, verifier) == (True, "", None)


def test_store_credit_and_order_linked_support_basic_verifiers():
    filt = ABCDTaskSequenceFilter()

    ok, _prompt, credit_verifier = filt.filtersequence_store_credit_support(
        actions=["make_purchase"],
        action_task_perms=[{ckey("sufficient_store_credit"): 1}],
        action_task_results=[1],
        constr_action_results=[1],
    )
    assert ok is True
    credit_verifier = require_verifier(credit_verifier)
    assert credit_verifier({"accounts": {"sam": {"credit": 1}}})
    assert not credit_verifier({"accounts": {"sam": {"credit": 0}}})

    ok, _prompt, linked_verifier = filt.filtersequence_order_linked_account_support(
        actions=["validate_purchase"],
        action_task_results=[1],
        constr_action_results=[1],
    )
    assert ok is True
    linked_verifier = require_verifier(linked_verifier)
    assert linked_verifier({"accounts": {"sam": {"orders": ["o1"]}}, "orders": {"o1": {}}})
    assert not linked_verifier({"accounts": {"sam": {"orders": ["missing"]}}, "orders": {}})


def test_positive_order_state_rejects_missing_account_requirement_combo():
    filt = ABCDTaskSequenceFilter()

    rejected = filt.filtersequence_positive_order_state_requires_existing_account(
        actions=["add_items_to_order"],
        action_task_perms=[
            {
                ckey("pull_up_account", real_name="real_name", account_id="account_id"): 0,
                ckey(
                    "shipping_status_at_most",
                    real_name="real_name",
                    account_id="account_id",
                    order_id="order_id",
                    max_status='value "order_received"',
                ): 1,
            }
        ],
        action_task_results=[1],
        constr_action_results=[1],
    )
    assert rejected == (False, "", None)

    rejected_negated = filt.filtersequence_positive_order_state_requires_existing_account(
        actions=["expedite_to_next_day_delivery"],
        action_task_perms=[
            {
                ckey("not pull_up_account", real_name="real_name", account_id="account_id"): 1,
                ckey(
                    "shipping_status_at_most",
                    real_name="real_name",
                    account_id="account_id",
                    order_id="order_id",
                    max_status='value "order_received"',
                ): 1,
            }
        ],
        action_task_results=[1],
        constr_action_results=[1],
    )
    assert rejected_negated == (False, "", None)

    rejected_failed_action = filt.filtersequence_positive_order_state_requires_existing_account(
        actions=["defer_to_next_week_delivery"],
        action_task_perms=[
            {
                ckey("pull_up_account", real_name="real_name", account_id="account_id"): 0,
                ckey(
                    "has_minimum_member_level",
                    real_name="real_name",
                    account_id="account_id",
                    required_level='value "bronze"',
                ): 1,
            }
        ],
        action_task_results=[0],
        constr_action_results=[0],
    )
    assert rejected_failed_action == (False, "", None)

    allowed = filt.filtersequence_positive_order_state_requires_existing_account(
        actions=["add_items_to_order"],
        action_task_perms=[
            {
                ckey("pull_up_account", real_name="real_name", account_id="account_id"): 0,
                ckey(
                    "shipping_status_at_most",
                    real_name="real_name",
                    account_id="account_id",
                    order_id="order_id",
                    max_status='value "order_received"',
                ): 0,
            }
        ],
        action_task_results=[1],
        constr_action_results=[1],
    )
    assert allowed == (True, "", None)


def test_before_expedite_deadline_support_verifies_interaction_time_against_dep_param():
    filt = ABCDTaskSequenceFilter()

    ok, prompt, verifier = filt.filtersequence_before_expedite_deadline_support(
        actions=["expedite_to_next_day_delivery"],
        action_task_perms=[{ckey("before_expedite_deadline"): 1}],
        action_task_results=[1],
        constr_action_results=[1],
    )

    assert ok is True
    assert "interaction_time is before" in prompt
    verifier = require_verifier(verifier)
    assert verifier(
        {"interaction_time": "2019-11-20T15:59:00"},
        dep_params={"expedite_deadline_time": "16:00"},
    )
    assert not verifier(
        {"interaction_time": "2019-11-20T21:10:13"},
        dep_params={"expedite_deadline_time": "16:00"},
    )


def test_linked_order_tuple_constraint_support_requires_same_tuple_for_order_state():
    filt = ABCDTaskSequenceFilter()

    ok, prompt, verifier = filt.filtersequence_linked_order_tuple_constraint_support(
        actions=["defer_to_next_week_delivery"],
        action_task_perms=[
            {
                ckey(
                    "verify_identity_for_order_management",
                    real_name="real_name",
                    account_id="account_id",
                    order_id="order_id",
                ): 1,
                ckey(
                    "delivery_option_matches",
                    real_name="real_name",
                    account_id="account_id",
                    order_id="order_id",
                    expected_delivery_option='value "tomorrow"',
                ): 1,
                ckey(
                    "shipping_status_at_most",
                    real_name="real_name",
                    account_id="account_id",
                    order_id="order_id",
                    max_status='value "order_received"',
                ): 0,
                ckey(
                    "has_minimum_member_level",
                    real_name="real_name",
                    account_id="account_id",
                    required_level='value "bronze"',
                ): 0,
            }
        ],
    )

    assert ok is True
    assert "single linked account/order tuple" in prompt
    assert "Step 0 `defer_to_next_week_delivery`" in prompt
    assert "shipping_status after order_received" in prompt
    assert "membership below bronze" in prompt
    verifier = require_verifier(verifier)
    split_support = {
        "accounts": {
            "guest": {"member_level": "guest", "orders": []},
            "gold": {"member_level": "gold", "orders": ["o1"]},
        },
        "orders": {"o1": {"shipping_status": "in_transit", "delivery_option": "tomorrow"}},
    }
    assert not verifier(split_support)
    same_tuple_support = {
        "accounts": {"guest": {"member_level": "guest", "orders": ["o1"]}},
        "orders": {"o1": {"shipping_status": "in_transit", "delivery_option": "tomorrow"}},
    }
    assert verifier(same_tuple_support)


def test_linked_order_tuple_constraint_support_handles_negative_policy_window():
    filt = ABCDTaskSequenceFilter()

    ok, _prompt, verifier = filt.filtersequence_linked_order_tuple_constraint_support(
        actions=["return_item"],
        action_task_perms=[
            {
                ckey(
                    "validate_purchase",
                    real_name="real_name",
                    account_id="account_id",
                    email="email",
                    username="username",
                    order_id="order_id",
                ): 1,
                ckey(
                    "is_order_delivered",
                    order_id="order_id",
                    real_name="optional real_name",
                    account_id="optional account_id",
                ): 0,
                ckey("all_products_purchased", order_id="order_id", items="items", quantities="quantities"): 1,
                ckey("all_items_within_policy_window", order_id="order_id", items="items", policy_type='value "return"'): 0,
            }
        ],
    )

    assert ok is True
    verifier = require_verifier(verifier)
    within_window = {
        "interaction_time": "2019-11-20T12:00:00",
        "accounts": {"sam": {"orders": ["o1"]}},
        "orders": {
            "o1": {
                "shipping_status": "in_transit",
                "purchase_time": "2019-11-19T12:00:00",
                "purchased": {"widget": 1},
            }
        },
        "products": {"widget": {"policy": {"return": 7}}},
    }
    assert not verifier(within_window)
    expired_window = {
        **within_window,
        "orders": {
            "o1": {
                "shipping_status": "in_transit",
                "purchase_time": "2019-11-01T12:00:00",
                "purchased": {"widget": 1},
            }
        },
    }
    assert verifier(expired_window)


def test_subscription_refund_support_counts_silver_with_numeric_due_amount_and_recent_cancellation():
    filt = ABCDTaskSequenceFilter()
    ok, prompt, verifier = filt.filtersequence_subscription_refund_support(
        actions=["offer_refund_for_subscription"],
        action_task_results=[1],
        constr_action_results=[1],
    )

    assert ok is True
    assert "same account" in prompt
    assert "subscription_information.active true" in prompt
    assert "timestamp is within subscription_refund_window_days" in prompt
    verifier = require_verifier(verifier)
    assert verifier(
        {
            "interaction_time": "2025-01-10T09:00:00",
            "accounts": {
                "sam": {
                    "member_level": "silver",
                    "subscription_information": {"active": True, "due_amount": 25},
                    "account_logs": [
                        {
                            "timestamp": "2025-01-08T09:00:00",
                            "field": "subscription_information",
                            "old_value": {"active": True},
                            "new_value": {"active": False},
                        }
                    ],
                }
            },
        },
        dep_params={"subscription_refund_window_days": 7},
    )


def subscription_refund_database_with_cancellation_days_ago(days_ago: int) -> dict[str, Any]:
    interaction_day = 20
    cancellation_day = interaction_day - days_ago
    return {
        "interaction_time": f"2025-01-{interaction_day:02d}T09:00:00",
        "accounts": {
            "sam": {
                "member_level": "silver",
                "subscription_information": {"active": True, "due_amount": 25},
                "account_logs": [
                    {
                        "timestamp": f"2025-01-{cancellation_day:02d}T09:00:00",
                        "field": "subscription_information",
                        "old_value": {"active": True},
                        "new_value": {"active": False},
                    }
                ],
            }
        },
    }


def test_subscription_refund_window_comes_from_dep_params_not_database():
    filt = ABCDTaskSequenceFilter()
    database = subscription_refund_database_with_cancellation_days_ago(10)

    assert not filt.verifysequence_subscription_refund_opportunities(
        database,
        required=1,
        dep_params={"subscription_refund_window_days": 7},
    )
    assert filt.verifysequence_subscription_refund_opportunities(
        database,
        required=1,
        dep_params={"subscription_refund_window_days": 14},
    )

    database["subscription_refund_window_days"] = 30
    assert not filt.verifysequence_subscription_refund_opportunities(
        database,
        required=1,
        dep_params={"subscription_refund_window_days": 7},
    )


@pytest.mark.parametrize(
    "dep_params",
    [
        None,
        "not a dict",
        {},
        {"subscription_refund_window_days": True},
        {"subscription_refund_window_days": -1},
        {"subscription_refund_window_days": 7.0},
        {"subscription_refund_window_days": "7"},
    ],
)
def test_subscription_refund_window_rejects_missing_or_malformed_dep_params(dep_params: Any):
    filt = ABCDTaskSequenceFilter()
    assert not filt.verifysequence_subscription_refund_opportunities(
        subscription_refund_database_with_cancellation_days_ago(1),
        required=1,
        dep_params=dep_params,
    )
