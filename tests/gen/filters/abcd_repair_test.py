from typing import Any

from env.gen_helpers.database_filter.abcd import ABCDDatabaseFilter
from env.gen_helpers.repair import repair_initial_database
from env.gen_helpers.repair.base import RepairTrigger
from env.gen_helpers.sequence_filter.abcd import ABCDTaskSequenceFilter


def empty_abcd_database() -> dict[str, Any]:
    return {
        "accounts": {},
        "orders": {},
        "products": {},
        "interaction_time": "2019-11-20T12:00:00",
        "tax_rate": {"ny": 0.06},
        "acceptable_payment_methods": ["credit_card"],
        "acceptable_refund_methods": ["gift_card"],
    }


def repair_for(actions: list[str], candidate: dict[str, Any] | None = None) -> dict[str, Any]:
    trigger = RepairTrigger.sequence_filter(
        filter_name="ABCDTaskSequenceFilter.filtersequence_refund_actions_require_refundable_products",
        prompt="Ensure successful refund actions have an independent refundable candidate.",
    )
    result = repair_initial_database(
        domain_str="abcd",
        candidate_initial_db=candidate or empty_abcd_database(),
        actions=actions,
        action_task_perms=[{} for _ in actions],
        action_task_results=[1 for _ in actions],
        constr_action_results=[1 for _ in actions],
        repair_triggers=[trigger],
    )
    return result.database


def has_refundable_order(database: dict[str, Any], statuses: set[str | None]) -> bool:
    for account in database["accounts"].values():
        for order_id in account.get("orders") or []:
            order = database["orders"].get(order_id, {})
            if order.get("refund_status") not in statuses:
                continue
            purchased = order.get("purchased") or {}
            refunded = order.get("refunded_items") or {}
            if any(purchased[item] > refunded.get(item, 0) for item in purchased):
                return True
    return False


def test_repair_does_not_exhaust_seeded_update_refund_capacity():
    database = repair_for(["update_refund"])
    filt = ABCDTaskSequenceFilter()

    assert filt.verifysequence_user_has_initiated_refunds(database, required=1)
    assert filt.verifysequence_user_has_refundable_item_units(database, required=1)
    for order in database["orders"].values():
        if order.get("refund_status") not in {"not_started", "in_progress"}:
            continue
        purchased = order["purchased"]
        refunded = order.get("refunded_items") or {}
        assert any(purchased[item] > refunded.get(item, 0) for item in purchased)


def test_repair_provisions_independent_initiate_and_update_refund_candidates():
    database = repair_for(["initiate_refund", "update_refund"])
    filt = ABCDTaskSequenceFilter()

    assert filt.verifysequence_user_has_unrefunded_orders(database, required=1)
    assert filt.verifysequence_user_has_initiated_refunds(database, required=1)


def test_repair_co_locates_update_lifecycle_and_capacity():
    candidate = empty_abcd_database()
    candidate["accounts"] = {
        "open": {"orders": ["exhausted"]},
        "capacity": {"orders": ["uninitiated"]},
    }
    candidate["orders"] = {
        "exhausted": {
            "refund_status": "in_progress",
            "refund_method": "gift_card",
            "purchased": {"Widget": 1},
            "refunded_items": {"Widget": 1},
            "shipping_status": "delivered",
            "returns": {},
        },
        "uninitiated": {
            "refund_status": None,
            "refund_method": None,
            "purchased": {"Widget": 1},
            "refunded_items": None,
            "shipping_status": "delivered",
            "returns": {},
        },
    }

    database = repair_for(["update_refund"], candidate)

    assert has_refundable_order(database, {"not_started", "in_progress"})


def test_repair_replaces_string_none_with_actual_null_initiation_candidate():
    candidate = empty_abcd_database()
    candidate["accounts"] = {"sam": {"orders": ["o1"]}}
    candidate["orders"] = {
        "o1": {
            "refund_status": "none",
            "refund_method": None,
            "purchased": {"Widget": 1},
            "refunded_items": None,
            "shipping_status": "delivered",
            "returns": {},
        }
    }

    database = repair_for(["initiate_refund"], candidate)

    assert has_refundable_order(database, {None})


def test_repair_preserves_independent_refund_and_return_capacity():
    database = repair_for(["update_refund", "return_item"])
    filt = ABCDTaskSequenceFilter()

    assert filt.verifysequence_user_has_refundable_item_units(database, required=1)
    assert filt.verifysequence_user_has_returnable_item_units(database, required=1)


def test_repair_is_idempotent_and_never_orphans_orders_from_malformed_account_links():
    candidate = empty_abcd_database()
    candidate["accounts"] = {"broken": {"orders": "not-a-list"}}

    first = repair_for(["initiate_refund", "update_refund"], candidate)
    second = repair_for(["initiate_refund", "update_refund"], first)

    assert second["accounts"]["broken"] == first["accounts"]["broken"]
    assert second["accounts"]["broken"]["orders"] == "not-a-list"
    assert set(second["orders"]) == set(first["orders"])
    linked_order_ids = {
        order_id
        for account in second["accounts"].values()
        if isinstance(account.get("orders"), list)
        for order_id in account["orders"]
    }
    assert set(second["orders"]) <= linked_order_ids


def test_sequence_support_repair_reports_no_op_on_identical_rerun():
    trigger = RepairTrigger.sequence_filter(
        filter_name="ABCDTaskSequenceFilter.filtersequence_refund_actions_require_refundable_products",
        prompt="Ensure successful refund actions have an independent refundable candidate.",
    )
    kwargs = {
        "domain_str": "abcd",
        "actions": ["initiate_refund", "update_refund"],
        "action_task_perms": [{}, {}],
        "action_task_results": [1, 1],
        "constr_action_results": [1, 1],
        "repair_triggers": [trigger],
    }
    first = repair_initial_database(candidate_initial_db=empty_abcd_database(), **kwargs)
    second = repair_initial_database(candidate_initial_db=first.database, **kwargs)

    assert second.database == first.database
    assert second.events[0].details["status"] == "no_op"


def test_repair_rejects_malformed_refund_capacity_candidate_without_coercion():
    candidate = empty_abcd_database()
    candidate["accounts"] = {"sam": {"orders": ["o1"]}}
    candidate["orders"] = {
        "o1": {
            "refund_status": "in_progress",
            "refund_method": "gift_card",
            "purchased": {"Widget": True},
            "refunded_items": {"widget": 0},
            "shipping_status": "delivered",
            "returns": {},
        }
    }

    database = repair_for(["update_refund"], candidate)

    assert has_refundable_order(database, {"not_started", "in_progress"})
    assert len(database["orders"]) == 2


def test_repair_rejects_malformed_return_capacity_and_is_idempotent():
    candidate = empty_abcd_database()
    candidate["accounts"] = {"sam": {"orders": ["o1"]}}
    candidate["orders"] = {
        "o1": {
            "refund_status": None,
            "refund_method": None,
            "purchased": {"Widget": 1},
            "refunded_items": None,
            "shipping_status": "delivered",
            "returns": {"mail": {"Widget": True}},
        }
    }

    first = repair_for(["return_item"], candidate)
    second = repair_for(["return_item"], first)

    assert ABCDTaskSequenceFilter().verifysequence_user_has_returnable_item_units(first, required=1)
    assert len(first["orders"]) == 2
    assert set(second["orders"]) == set(first["orders"])


def test_repair_uses_one_broad_candidate_for_review_and_unbound_return():
    database = repair_for(["add_review", "return_item"])
    purchased_units = sum(
        quantity
        for order in database["orders"].values()
        for quantity in (order.get("purchased") or {}).values()
    )

    assert purchased_units == 1


def test_general_consistency_repair_normalizes_account_links_and_reports_idempotence():
    candidate = empty_abcd_database()
    candidate["accounts"] = {"broken": {"orders": "not-a-list"}}
    candidate["orders"] = {
        "o1": {
            "order_id": "o1",
            "shipping_status": "delivered",
            "purchased": {},
            "refund_status": None,
            "refund_method": None,
            "refunded_items": None,
            "returns": {},
        }
    }
    trigger = RepairTrigger.database_filter(
        filter_name="ABCDDatabaseFilter.filterdatabase_account_order_references_consistent",
        prompt="Normalize malformed account order links.",
    )

    first = repair_initial_database(
        domain_str="abcd",
        candidate_initial_db=candidate,
        repair_triggers=[trigger],
    )
    passed, _prompt = ABCDDatabaseFilter().filterdatabase_account_order_references_consistent(first.database)
    assert passed
    assert first.database["accounts"]["broken"]["orders"] == ["o1"]
    assert first.events[0].details["status"] == "changed"

    second = repair_initial_database(
        domain_str="abcd",
        candidate_initial_db=first.database,
        repair_triggers=[trigger],
    )
    assert second.database == first.database
    assert second.events[0].details["status"] == "no_op"
