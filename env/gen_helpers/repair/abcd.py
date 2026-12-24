from __future__ import annotations

import copy
import re
from datetime import datetime, timedelta
from typing import Any, Mapping, Sequence

from env.gen_helpers.sequence_filter.abcd import abcd_remaining_item_capacity

from .base import (
    BaseSemanticRepair,
    RealisticValueFactory,
    RepairRule,
    RepairRuleResult,
    RepairTrigger,
    _constraint_expectations,
    _expectation_value as _hotel_expectation_value,
    _float_or_default,
    _literal_constraint_value,
    static_expectation as _university_static_expectation,
)


def _abcd_status_rank(status: Any) -> int | None:
    return {
        "awaiting_restock": 0,
        "order_processing": 1,
        "order_received": 2,
        "in_transit": 3,
        "out_for_delivery": 4,
        "delivered": 5,
    }.get(str(status or "").strip().lower())


def _abcd_member_rank(level: Any) -> int | None:
    return {"guest": 0, "bronze": 1, "silver": 2, "gold": 3}.get(str(level or "").strip().lower())


def _abcd_member_rank_matches(actual_rank: int | None, required_level: str | None, expected: bool) -> bool:
    if required_level not in {"guest", "bronze", "silver", "gold"}:
        return True
    required_rank = _abcd_member_rank(required_level)
    if actual_rank is None or required_rank is None:
        return False
    return (actual_rank >= required_rank) == expected


def _abcd_subscription_active(account: Mapping[str, Any]) -> bool:
    subscription = account.get("subscription_information") or {}
    return isinstance(subscription, Mapping) and subscription.get("active") is True


def _abcd_membership_allows_extension(account: Mapping[str, Any], interaction_time: Any) -> bool:
    level = str(account.get("member_level", "")).strip().lower()
    if level == "gold":
        return True
    if level != "silver":
        return False
    subscription = account.get("subscription_information") or {}
    if not isinstance(subscription, Mapping):
        return False
    due_date = subscription.get("due_date")
    if not isinstance(due_date, str) or not isinstance(interaction_time, str):
        return False
    try:
        now = datetime.fromisoformat(interaction_time)
        due = datetime.fromisoformat(due_date)
    except ValueError:
        return False
    return (now - due).days <= 1


def _abcd_policy_window_item(
    *,
    order: Mapping[str, Any] | None,
    products: Mapping[str, Any],
    policy_type: str,
    interaction_time: Any,
    expected: bool = True,
) -> tuple[str | None, int | None]:
    if order is None:
        return None, None
    purchased = order.get("purchased") or {}
    if not isinstance(purchased, Mapping):
        return None, None
    purchase_time = order.get("purchase_time")
    if not isinstance(purchase_time, str) or not isinstance(interaction_time, str):
        return None, None
    try:
        purchase_dt = datetime.fromisoformat(purchase_time)
        interaction_dt = datetime.fromisoformat(interaction_time)
    except ValueError:
        return None, None
    elapsed_days = (interaction_dt - purchase_dt).total_seconds() / 86400
    for item, quantity in purchased.items():
        product = products.get(item) if isinstance(products, Mapping) else None
        if not isinstance(product, Mapping):
            continue
        policy = product.get("policy") or {}
        if not isinstance(policy, Mapping):
            continue
        try:
            window_days = float(policy.get(policy_type, 0) or 0)
            qty = int(quantity)
        except (TypeError, ValueError):
            continue
        within_window = window_days > 0 and elapsed_days <= window_days
        if qty > 0 and within_window == expected:
            return str(item), min(qty, 1)
    return None, None


def _abcd_repair_purchase_time_value(interaction_time: Any) -> str:
    if isinstance(interaction_time, str):
        try:
            interaction_dt = datetime.fromisoformat(interaction_time)
            repaired_dt = (interaction_dt - timedelta(days=1)).replace(hour=12, minute=0, second=0, microsecond=0)
            return repaired_dt.strftime("%Y-%m-%dT%H:%M:%S")
        except ValueError:
            pass
    return "2019-11-19T12:00:00"


def _normalize_abcd_order_purchase_times(database: dict[str, Any]) -> None:
    orders = database.get("orders")
    if not isinstance(orders, Mapping):
        return
    interaction_time = database.get("interaction_time")
    interaction_dt = None
    if isinstance(interaction_time, str):
        try:
            interaction_dt = datetime.fromisoformat(interaction_time)
        except ValueError:
            interaction_dt = None
    repaired_purchase_time = _abcd_repair_purchase_time_value(interaction_time)
    for order in orders.values():
        if not isinstance(order, dict):
            continue
        purchase_time = order.get("purchase_time")
        try:
            purchase_dt = datetime.fromisoformat(purchase_time) if isinstance(purchase_time, str) else None
        except ValueError:
            purchase_dt = None
        if purchase_dt is None or (interaction_dt is not None and purchase_dt > interaction_dt):
            order["purchase_time"] = repaired_purchase_time


def _abcd_canceled_subscription_within_refund_window(
    account: Mapping[str, Any],
    interaction_time: Any,
    window_days: Any,
) -> bool:
    try:
        current_dt = datetime.fromisoformat(str(interaction_time)).date()
        window = int(window_days)
    except (TypeError, ValueError):
        return False
    logs = account.get("account_logs") or []
    if not isinstance(logs, list):
        return False
    for entry in logs:
        if not isinstance(entry, Mapping) or entry.get("field") != "subscription_information":
            continue
        old_value = entry.get("old_value") or {}
        new_value = entry.get("new_value") or {}
        if not isinstance(old_value, Mapping) or not isinstance(new_value, Mapping):
            continue
        if not old_value.get("active") or new_value.get("active"):
            continue
        try:
            entry_dt = datetime.fromisoformat(str(entry.get("timestamp"))).date()
        except (TypeError, ValueError):
            continue
        delta_days = (current_dt - entry_dt).days
        if 0 <= delta_days <= window:
            return True
    return False

def _abcd_rank_level_for_requirement(required_level: str, expected: bool) -> str:
    levels = ["guest", "bronze", "silver", "gold"]
    rank = _abcd_member_rank(required_level)
    if rank is None:
        return "bronze"
    if expected:
        return levels[min(rank, len(levels) - 1)]
    return levels[max(rank - 1, 0)]


def _abcd_status_for_requirement(max_status: str, expected: bool) -> str:
    levels = ["awaiting_restock", "order_processing", "order_received", "in_transit", "delivered"]
    rank = _abcd_status_rank(max_status)
    if rank is None:
        return "order_received"
    if expected:
        return levels[min(rank, len(levels) - 1)]
    return levels[min(rank + 1, len(levels) - 1)]


def _normalize_abcd_account_records(accounts: dict[str, Any], tax_rate: dict[str, Any]) -> dict[str, Any]:
    normalized_accounts: dict[str, Any] = {}
    for account_key, account in accounts.items():
        if not isinstance(account, dict):
            normalized_accounts[account_key] = account
            continue
        account.setdefault("account_logs", [])
        account.setdefault("promo_codes", [])
        account.setdefault("pin_number", "482913")
        account.setdefault(
            "subscription_information",
            {
                "active": False,
                "due_date": None,
                "amount": None,
                "due_amount": None,
                "billing_frequency": None,
                "tier": None,
                "payment_method": None,
                "sponsored_by": None,
                "sponsored_discount_percent": 0,
            },
        )
        subscription = account.get("subscription_information")
        if isinstance(subscription, dict):
            subscription.setdefault("due_amount", None)
            subscription.setdefault("sponsored_by", None)
            subscription.setdefault("sponsored_discount_percent", 0)
            if subscription.get("active") is False:
                subscription.update(
                    {
                        "due_date": None,
                        "amount": None,
                        "billing_frequency": None,
                        "tier": None,
                        "payment_method": None,
                        "sponsored_by": None,
                    }
                )
        address = account.get("default_address")
        if isinstance(address, Mapping):
            state = str(address.get("state", "")).strip().lower()
            if state and state not in tax_rate:
                tax_rate[state] = 0.06
        elif isinstance(account.get("address"), str):
            parts = [part.strip().lower() for part in str(account["address"]).split(",")]
            if len(parts) >= 2:
                state_zip = parts[-1].split()
                if state_zip:
                    state = state_zip[0]
                    if state and state not in tax_rate:
                        tax_rate[state] = 0.06
        real_name = str(account.get("real_name") or account_key).strip()
        normalized_key = real_name.lower()
        if not normalized_key or normalized_key in normalized_accounts:
            account["real_name"] = str(account_key)
            normalized_key = str(account_key).lower()
        normalized_accounts[normalized_key] = account
    return normalized_accounts


def _abcd_profile(
    values: RealisticValueFactory,
    label: str,
    person: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    person = dict(person or values.person(label))
    username = person["username"]
    city_state_zip = (
        ("san mateo", "ny", "75227"),
        ("la fayette", "tx", "86229"),
        ("raleigh", "mi", "14573"),
        ("albany", "ny", "10001"),
        ("brookline", "ma", "02446"),
    )[int(values.numeric_code(f"{label}:city", 2)) % 5]
    city, state, zip_code = city_state_zip
    street_address = person["address"].lower()
    return {
        "real_name": person["name"].lower(),
        "account_id": f"{values.account_id(label).replace('ACCT-', '').lower()}{values.numeric_code(label, 2)}"[:10],
        "password": values.password(label).lower(),
        "email": f"{username}@email.com",
        "phone": person["phone"].replace("555-", "(555) ").replace("-", "-", 1),
        "username": username,
        "pin_number": values.numeric_code(f"{label}:pin", 6),
        "security_answer": person["name"].split()[-1].lower(),
        "default_address": {
            "street_address": street_address,
            "full_address": f"{street_address}, {city}, {state} {zip_code}",
            "city": city,
            "state": state,
            "zip_code": zip_code,
        },
    }


def _abcd_unique_account_key(
    accounts: Mapping[str, Any],
    values: RealisticValueFactory,
    label: str,
) -> tuple[str, dict[str, Any]]:
    existing_names = {str(account_key).lower() for account_key in accounts}
    existing_usernames = {
        str(account.get("username")).lower()
        for account in accounts.values()
        if isinstance(account, Mapping) and isinstance(account.get("username"), str)
    }
    pair_count = len(RealisticValueFactory._FIRST_NAMES) * len(RealisticValueFactory._LAST_NAMES)
    for offset in range(pair_count):
        person = values.person_variant(label, offset, username_style="initial_last")
        profile = _abcd_profile(values, f"{label}:{offset}", person=person)
        account_key = profile["real_name"]
        if account_key not in existing_names and profile["username"].lower() not in existing_usernames:
            return account_key, profile
    profile = _abcd_profile(values, label)
    return profile["real_name"], profile


def _abcd_account_record(
    profile: Mapping[str, Any],
    *,
    member_level: str = "bronze",
    credit: float = 20.0,
    subscription_active: bool = False,
    subscription_amount: float | None = None,
    subscription_due_date: str | None = None,
    account_logs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if subscription_active:
        amount = subscription_amount if subscription_amount is not None else 39.99
        subscription = {
            "active": True,
            "due_date": subscription_due_date or "2019-12-20",
            "due_amount": amount,
            "amount": amount,
            "billing_frequency": "monthly",
            "tier": "premium",
            "payment_method": "credit_card",
            "sponsored_by": None,
            "sponsored_discount_percent": 0,
        }
    else:
        subscription = {
            "active": False,
            "due_date": None,
            "due_amount": None,
            "amount": None,
            "billing_frequency": None,
            "tier": None,
            "payment_method": None,
            "sponsored_by": None,
            "sponsored_discount_percent": 0,
        }
    return {
        "real_name": profile["real_name"],
        "account_id": profile["account_id"],
        "password": profile["password"],
        "email": profile["email"],
        "member_level": member_level,
        "phone": profile["phone"],
        "username": profile["username"],
        "subscription_information": subscription,
        "credit": credit,
        "promo_codes": [],
        "orders": [],
        "default_address": dict(profile["default_address"]),
        "default_payment_method": "credit_card",
        "pin_number": profile["pin_number"],
        "security_answer": profile["security_answer"],
        "account_logs": list(account_logs or []),
    }


def _abcd_realistic_product_name(values: RealisticValueFactory, label: str) -> str:
    return values.product_name(label).replace(" ", "_")


def _abcd_realistic_order_id(values: RealisticValueFactory, label: str) -> str:
    return values.numeric_code(f"{label}:order", 10)


def _repair_abcd_initial_database_candidate_legacy(
    *,
    candidate_initial_db: Mapping[str, Any],
    actions: Sequence[str],
    action_task_perms: Sequence[Mapping[tuple, int]],
    action_task_results: Sequence[int] | None,
    constr_action_results: Sequence[int] | None,
    dep_params: Mapping[str, Any] | None = None,
    normalize_account_order_links: bool = False,
) -> dict[str, Any]:
    action_task_results = action_task_results or ()
    constr_action_results = constr_action_results or ()
    repaired: dict[str, Any] = dict(copy.deepcopy(candidate_initial_db))
    accounts = repaired.setdefault("accounts", {})
    orders = repaired.setdefault("orders", {})
    products = repaired.setdefault("products", {})
    for table_name, table in (("accounts", accounts), ("orders", orders), ("products", products)):
        extra = repaired.pop(f"{table_name}_extra", None)
        if isinstance(table, dict) and isinstance(extra, Mapping):
            for key, value in extra.items():
                table.setdefault(key, value)
    tax_rate = repaired.setdefault("tax_rate", {})
    if not isinstance(accounts, dict) or not isinstance(orders, dict) or not isinstance(products, dict):
        return repaired
    if not isinstance(tax_rate, dict):
        tax_rate = {}
        repaired["tax_rate"] = tax_rate

    value_factory = RealisticValueFactory("abcd-initial-repair")
    for account_key, account in accounts.items():
        if not isinstance(account, dict):
            continue
        email = account.get("email")
        if isinstance(email, str) and email.lower().endswith("@mailhaven.com"):
            continue
        if isinstance(email, str) and email.lower().endswith("@example.com"):
            profile = value_factory.person(str(account.get("real_name") or account_key))
            account["email"] = profile["email"]

    before_expedite_deadline = _university_static_expectation(
        action_task_perms,
        "before_expedite_deadline",
        action_task_results,
        constr_action_results,
    )
    if before_expedite_deadline is not None and isinstance(dep_params, Mapping):
        deadline = dep_params.get("expedite_deadline_time")
        try:
            deadline_time = datetime.strptime(str(deadline), "%H:%M").time()
            interaction_dt = datetime.fromisoformat(str(repaired.get("interaction_time", "2019-11-20T21:10:13")))
            deadline_dt = datetime.combine(interaction_dt.date(), deadline_time)
            if before_expedite_deadline:
                repaired_dt = deadline_dt - timedelta(minutes=30)
            else:
                repaired_dt = deadline_dt + timedelta(minutes=30)
            repaired["interaction_time"] = repaired_dt.strftime("%Y-%m-%dT%H:%M:%S")
        except (TypeError, ValueError):
            pass

    for account in accounts.values():
        if not isinstance(account, dict):
            continue
        account.setdefault("account_logs", [])
        account.setdefault("promo_codes", [])
        account.setdefault("pin_number", "482913")
        account.setdefault(
            "subscription_information",
            {
                "active": False,
                "due_date": None,
                "amount": None,
                "billing_frequency": None,
                "tier": None,
                "payment_method": None,
                "sponsored_by": None,
                "sponsored_discount_percent": 0,
            },
        )
        subscription = account.get("subscription_information")
        logs = account.get("account_logs")
        if isinstance(logs, list):
            for log in logs:
                if not isinstance(log, dict):
                    continue
                log.setdefault("timestamp", repaired.get("interaction_time", "2019-11-20T21:10:13"))
                log.setdefault("field", "subscription_information")
                if log.get("field") not in {
                    "subscription_information",
                    "member_level",
                    "promo_codes",
                    "credit",
                    "shipping_issue",
                    "password",
                    "default_address",
                    "default_payment_method",
                }:
                    log["field"] = "credit"
                log.setdefault("reason", "generated initial state normalization")
                if log.get("field") == "subscription_information":
                    old_value = log.get("old_value")
                    new_value = log.get("new_value")
                    if isinstance(old_value, dict) and old_value.get("active") is True:
                        if not isinstance(new_value, dict):
                            new_value = {}
                        new_value["active"] = False
                        log["new_value"] = new_value
        if isinstance(subscription, dict):
            if subscription.get("active") is True:
                if subscription.get("tier") not in {"basic", "standard", "premium"}:
                    subscription["tier"] = "premium"
                if subscription.get("due_amount") is None and subscription.get("amount") is not None:
                    subscription["due_amount"] = subscription.get("amount")
                if subscription.get("billing_frequency") not in {"monthly", "yearly"}:
                    subscription["billing_frequency"] = "monthly"
                if subscription.get("payment_method") in (None, ""):
                    subscription["payment_method"] = account.get("default_payment_method") or "credit_card"
                elif subscription.get("payment_method") not in repaired.get("acceptable_payment_methods", []):
                    subscription["payment_method"] = "credit_card"
            elif subscription.get("active") is False:
                subscription.update(
                    {
                        "due_date": None,
                        "amount": None,
                        "due_amount": None,
                        "billing_frequency": None,
                        "tier": None,
                        "payment_method": None,
                        "sponsored_by": None,
                    }
                )
    account_ids = {
        str(account.get("account_id"))
        for account in accounts.values()
        if isinstance(account, Mapping) and account.get("account_id") is not None
    }
    for account in accounts.values():
        if not isinstance(account, dict):
            continue
        subscription = account.get("subscription_information")
        if not isinstance(subscription, dict):
            continue
        sponsor = subscription.get("sponsored_by")
        if sponsor not in (None, "") and str(sponsor) not in account_ids:
            subscription["sponsored_by"] = None
        address = account.get("default_address")
        if isinstance(address, Mapping):
            state = str(address.get("state", "")).strip().lower()
            if state and state not in tax_rate:
                tax_rate[state] = 0.06
        elif isinstance(account.get("address"), str):
            parts = [part.strip().lower() for part in str(account["address"]).split(",")]
            if len(parts) >= 2:
                state_zip = parts[-1].split()
                if state_zip:
                    state = state_zip[0]
                    if state and state not in tax_rate:
                        tax_rate[state] = 0.06

    acceptable_refund_methods = repaired.get("acceptable_refund_methods")
    if not isinstance(acceptable_refund_methods, list) or not acceptable_refund_methods:
        acceptable_refund_methods = ["gift_card", "paper_check", "add_value", "credit_card"]
        repaired["acceptable_refund_methods"] = acceptable_refund_methods
    order_owner_counts: dict[str, int] = {}
    for account in accounts.values():
        if not isinstance(account, dict):
            continue
        order_ids = account.get("orders")
        if not isinstance(order_ids, list):
            if not normalize_account_order_links:
                continue
            account["orders"] = []
            order_ids = account["orders"]
        deduped_orders = []
        for order_id in order_ids:
            if not isinstance(order_id, str) or order_id not in orders:
                continue
            if order_owner_counts.get(order_id, 0) == 0:
                deduped_orders.append(order_id)
            order_owner_counts[order_id] = order_owner_counts.get(order_id, 0) + 1
        account["orders"] = deduped_orders
    first_account = next(
        (
            account
            for account in accounts.values()
            if isinstance(account, dict) and isinstance(account.get("orders"), list)
        ),
        None,
    )
    if first_account is not None:
        first_account.setdefault("orders", [])
        if isinstance(first_account["orders"], list):
            for order_id in orders:
                if order_owner_counts.get(order_id, 0) == 0:
                    first_account["orders"].append(order_id)
    for order in orders.values():
        if not isinstance(order, dict):
            continue
        if str(order.get("shipping_status", "")).strip().lower() == "out_for_delivery":
            order["shipping_status"] = "delivered"
        refund_method = order.get("refund_method")
        if refund_method not in (None, "") and refund_method not in acceptable_refund_methods:
            order["refund_method"] = acceptable_refund_methods[0]
        refund_status = str(order.get("refund_status", "")).strip().lower()
        if refund_status in {"not_started", "in_progress", "complete"}:
            if order.get("refund_method") in (None, ""):
                order["refund_method"] = acceptable_refund_methods[0]
            refunded_items = order.get("refunded_items")
            purchased = order.get("purchased") or {}
            if isinstance(purchased, Mapping) and purchased:
                normalized_refunds: dict[str, int] = {}
                source_items = refunded_items if isinstance(refunded_items, Mapping) else {}
                for item, quantity in source_items.items():
                    if item not in purchased:
                        continue
                    try:
                        purchased_quantity = max(int(purchased[item]), 1)
                        refund_quantity = max(int(quantity), 1)
                    except (TypeError, ValueError):
                        purchased_quantity = 1
                        refund_quantity = 1
                    normalized_refunds[str(item)] = min(refund_quantity, purchased_quantity)
                if not normalized_refunds:
                    item, quantity = next(iter(purchased.items()))
                    try:
                        quantity_value = max(int(quantity), 1)
                    except (TypeError, ValueError):
                        quantity_value = 1
                    normalized_refunds[str(item)] = min(quantity_value, 1)
                order["refunded_items"] = normalized_refunds

    delivered_purchases_by_item: dict[str, set[str]] = {}
    account_ids_by_order: dict[str, str] = {}
    for account in accounts.values():
        if not isinstance(account, Mapping):
            continue
        account_id = account.get("account_id")
        if not isinstance(account_id, str):
            continue
        for order_id in account.get("orders") or []:
            if isinstance(order_id, str):
                account_ids_by_order[order_id] = account_id
    for order_id, order in orders.items():
        if not isinstance(order_id, str) or not isinstance(order, Mapping):
            continue
        if str(order.get("shipping_status", "")).strip().lower() != "delivered":
            continue
        account_id = account_ids_by_order.get(order_id)
        if account_id is None:
            continue
        purchased = order.get("purchased") or {}
        if not isinstance(purchased, Mapping):
            continue
        for item, quantity in purchased.items():
            try:
                if int(quantity) <= 0:
                    continue
            except (TypeError, ValueError):
                continue
            delivered_purchases_by_item.setdefault(str(item), set()).add(account_id)
    for product_name, product in products.items():
        if not isinstance(product_name, str) or not isinstance(product, dict):
            continue
        reviews = product.get("reviews")
        if not isinstance(reviews, dict):
            continue
        valid_reviewers = delivered_purchases_by_item.get(product_name, set())
        for reviewer_id in list(reviews):
            if reviewer_id not in valid_reviewers:
                reviews.pop(reviewer_id, None)

    relevant_constraints = {
        "shipping_status_at_most",
        "delivery_option_matches",
        "is_order_delivered",
        "has_minimum_member_level",
        "all_products_purchased",
        "is_product_purchased",
        "all_items_within_policy_window",
        "more_than_one_week",
    }
    link_constraints = {"verify_identity_for_order_management", "validate_purchase"}
    support_index = 0
    for i, _action in enumerate(actions):
        if i >= len(action_task_perms):
            continue
        expectations = _constraint_expectations(action_task_perms[i])
        if not any(name in link_constraints and expected for name, _mapping, expected in expectations):
            continue
        requirement = [
            (name, mapping, expected)
            for name, mapping, expected in expectations
            if name in relevant_constraints
        ]
        if not requirement:
            continue
        account_key, profile = _abcd_unique_account_key(
            accounts,
            value_factory,
            f"linked-order-account:{support_index}",
        )
        accounts[account_key] = _abcd_account_record(profile)
        account = accounts[account_key]
        if not isinstance(account, dict):
            continue
        default_address = account.get("default_address")
        if not isinstance(default_address, Mapping):
            default_address = dict(profile["default_address"])
            account["default_address"] = dict(default_address)
        account.setdefault("orders", [])
        if not isinstance(account["orders"], list):
            account["orders"] = []
        order_id = _abcd_realistic_order_id(value_factory, f"linked-order:{support_index}")
        while order_id in orders:
            support_index += 1
            order_id = _abcd_realistic_order_id(value_factory, f"linked-order:{support_index}")
        account["orders"].append(order_id)
        order: dict[str, Any] = {
            "order_id": order_id,
            "street_address": default_address.get("street_address", "100 maple ridge ln"),
            "full_address": default_address.get("full_address", "100 maple ridge ln, albany, ny 10001"),
            "city": default_address.get("city", "albany"),
            "state": default_address.get("state", "ny"),
            "zip_code": default_address.get("zip_code", "10001"),
            "shipping_status": "order_received",
            "delivery_option": "next_week",
            "delivery_time": "morning",
            "packaging": "no",
            "insurance": "no",
            "payment_method": account.get("default_payment_method") or "credit_card",
            "purchase_time": "2019-11-19T12:00:00",
            "promo_code_used": None,
            "purchased": {},
            "fees_detail": {
                "products": 10.0,
                "tax": 0.6,
                "shipping": 0.0,
                "packaging": 0.0,
                "insurance": 0.0,
                "discount": None,
                "credits_used": 0.0,
                "adjustment_amount": 0.0,
            },
            "refund_status": None,
            "refund_method": None,
            "refunded_items": None,
            "refund_amount": {"products": 0.0, "tax": 0.0, "shipping": 0.0, "misc": 0.0},
            "returns": {},
            "order_logs": [],
        }
        product_name = _abcd_realistic_product_name(value_factory, f"linked-order-product:{support_index}")
        product_policy = {"refund": 10, "return": 30}
        products[product_name] = {"name": product_name, "price": 10.0, "stock": 5, "policy": product_policy, "reviews": {}}
        order["purchased"] = {product_name: 1}
        for name, mapping, expected in requirement:
            if name == "has_minimum_member_level":
                account["member_level"] = _abcd_rank_level_for_requirement(
                    _literal_constraint_value(mapping.get("required_level")),
                    expected,
                )
            elif name == "shipping_status_at_most":
                order["shipping_status"] = _abcd_status_for_requirement(
                    _literal_constraint_value(mapping.get("max_status")),
                    expected,
                )
            elif name == "delivery_option_matches":
                option = _literal_constraint_value(mapping.get("expected_delivery_option")) or "tomorrow"
                order["delivery_option"] = option if expected else ("next_week" if option != "next_week" else "tomorrow")
            elif name == "is_order_delivered":
                order["shipping_status"] = "delivered" if expected else "in_transit"
            elif name == "all_items_within_policy_window":
                policy_type = _literal_constraint_value(mapping.get("policy_type")) or "return"
                product_policy.setdefault(policy_type, 10)
                if expected:
                    order["purchase_time"] = "2019-11-19T12:00:00"
                    product_policy[policy_type] = max(int(product_policy.get(policy_type, 10) or 10), 10)
                else:
                    order["purchase_time"] = "2019-10-01T12:00:00"
                    product_policy[policy_type] = 7
            elif name == "more_than_one_week":
                order["purchase_time"] = "2019-11-01T12:00:00" if expected else "2019-11-20T12:00:00"
        orders[order_id] = order
        support_index += 1

    subscription_refund_specs = []
    for action_perm in action_task_perms:
        expectations = _constraint_expectations(action_perm)
        if (
            _hotel_expectation_value(expectations, "membership_allows_refund") is True
            or _hotel_expectation_value(expectations, "canceled_subscription_within_refund_window") is True
        ):
            active_expected = _hotel_expectation_value(expectations, "status_active")
            subscription_refund_specs.append(active_expected is not False)
    refund_log_time = repaired.get("interaction_time", "2019-11-20T21:10:13")
    try:
        refund_log_time = (
            datetime.fromisoformat(str(refund_log_time)) - timedelta(days=1)
        ).strftime("%Y-%m-%dT%H:%M:%S")
    except ValueError:
        refund_log_time = "2019-11-19T21:10:13"
    for idx, active_expected in enumerate(subscription_refund_specs):
        account_key, profile = _abcd_unique_account_key(accounts, value_factory, f"subscription-refund:{idx}")
        account_logs = [
            {
                "timestamp": refund_log_time,
                "field": "subscription_information",
                "old_value": {"active": True, "due_date": "2019-12-01", "amount": 39.99},
                "new_value": {"active": False, "due_date": None, "amount": 0.0},
                "reason": "subscription canceled within refund window",
            }
        ]
        accounts[account_key] = _abcd_account_record(
            profile,
            member_level="silver",
            credit=0.0,
            subscription_active=active_expected,
            subscription_amount=39.99,
            account_logs=account_logs,
        )

    successful_extension_indices = [
        i
        for i, action in enumerate(actions)
        if action == "extend_subscription"
        and i < len(action_task_results)
        and bool(action_task_results[i])
        and (
            i >= len(constr_action_results)
            or bool(constr_action_results[i])
        )
    ]
    if successful_extension_indices:
        last_extension_index = max(successful_extension_indices)
        successful_prior_cancellations = sum(
            1
            for i, action in enumerate(actions[:last_extension_index])
            if action == "cancel_subscription"
            and i < len(action_task_results)
            and bool(action_task_results[i])
            and (
                i >= len(constr_action_results)
                or bool(constr_action_results[i])
            )
        )
        renewal_member_required = len(successful_extension_indices) + successful_prior_cancellations
        existing_extension_accounts = sum(
            1
            for account in accounts.values()
            if isinstance(account, Mapping)
            and _abcd_membership_allows_extension(account, repaired.get("interaction_time"))
        )
        extension_idx = 0
        while existing_extension_accounts < renewal_member_required:
            account_key, profile = _abcd_unique_account_key(
                accounts,
                value_factory,
                f"subscription-extension-active:{extension_idx}",
            )
            accounts[account_key] = _abcd_account_record(
                profile,
                member_level="gold",
                credit=100.0,
                subscription_active=True,
                subscription_amount=59.99,
            )
            existing_extension_accounts += 1
            extension_idx += 1

    inactive_extension_required = 0
    for i, action in enumerate(actions):
        if action != "extend_subscription" or i >= len(action_task_results) or not bool(action_task_results[i]):
            continue
        if i >= len(action_task_perms):
            continue
        expectations = _constraint_expectations(action_task_perms[i])
        has_extension_allowed = any(
            name == "membership_allows_extension" and expected
            for name, _mapping, expected in expectations
        )
        has_inactive_status = any(
            name == "status_active" and not expected
            for name, _mapping, expected in expectations
        )
        if has_extension_allowed and has_inactive_status:
            inactive_extension_required += 1
    if inactive_extension_required:
        existing_inactive_extension = sum(
            1
            for account in accounts.values()
            if isinstance(account, Mapping)
            and not _abcd_subscription_active(account)
            and _abcd_membership_allows_extension(account, repaired.get("interaction_time"))
        )
        extension_idx = 0
        while existing_inactive_extension < inactive_extension_required:
            account_key, profile = _abcd_unique_account_key(
                accounts,
                value_factory,
                f"subscription-extension-inactive:{extension_idx}",
            )
            accounts[account_key] = _abcd_account_record(
                profile,
                member_level="gold",
                credit=100.0,
                subscription_active=False,
            )
            existing_inactive_extension += 1
            extension_idx += 1

    def _successful_sequence_action(index: int, expected_action: str) -> bool:
        return (
            index < len(actions)
            and actions[index] == expected_action
            and index < len(action_task_results)
            and bool(action_task_results[index])
            and (index >= len(constr_action_results) or bool(constr_action_results[index]))
        )

    initiate_refund_initial_needed = int(any(
        _successful_sequence_action(i, "initiate_refund")
        for i in range(len(actions))
    ))
    if initiate_refund_initial_needed:
        target_account_key = next(
            (
                key
                for key, value in accounts.items()
                if isinstance(value, dict) and isinstance(value.get("orders"), list)
            ),
            None,
        )
        max_linked_uninitiated = 0
        for account_key, account in accounts.items():
            if not isinstance(account, dict) or not isinstance(account.get("orders"), list):
                continue
            account_unrefunded = 0
            for order_id in account.get("orders") or []:
                candidate_order = orders.get(order_id)
                if not isinstance(candidate_order, dict):
                    continue
                refund_status = candidate_order.get("refund_status")
                capacity = abcd_remaining_item_capacity(candidate_order, "refund")
                if refund_status is None and capacity is not None and capacity > 0:
                    account_unrefunded += 1
            if account_unrefunded > max_linked_uninitiated:
                max_linked_uninitiated = account_unrefunded
                target_account_key = str(account_key)
        if target_account_key is None:
            target_account_key, profile = _abcd_unique_account_key(accounts, value_factory, "pending-refund-account")
            accounts[target_account_key] = _abcd_account_record(profile)
        account = accounts[target_account_key]
        if not isinstance(account, dict):
            account = _abcd_account_record(_abcd_profile(value_factory, "pending-refund-account"))
            accounts[target_account_key] = account
        while max_linked_uninitiated < initiate_refund_initial_needed:
            order_id = _abcd_realistic_order_id(value_factory, f"pending-refund-order:{max_linked_uninitiated}")
            while order_id in orders:
                max_linked_uninitiated += 1
                order_id = _abcd_realistic_order_id(value_factory, f"pending-refund-order:{max_linked_uninitiated}")
            linked_orders = account.get("orders")
            if not isinstance(linked_orders, list):
                break
            linked_orders.append(order_id)
            product_name = _abcd_realistic_product_name(value_factory, f"pending-refund-product:{max_linked_uninitiated}")
            products[product_name] = {"name": product_name, "price": 10.0, "stock": 5, "policy": {"refund": 10, "return": 30}, "reviews": {}}
            default_address = account.get("default_address") if isinstance(account, Mapping) else {}
            if not isinstance(default_address, Mapping):
                default_address = {}
            orders[order_id] = {
                "order_id": order_id,
                "street_address": default_address.get("street_address", "100 maple ridge ln"),
                "full_address": default_address.get("full_address", "100 maple ridge ln, albany, ny 10001"),
                "city": default_address.get("city", "albany"),
                "state": default_address.get("state", "ny"),
                "zip_code": default_address.get("zip_code", "10001"),
                "shipping_status": "delivered",
                "delivery_option": "next_week",
                "delivery_time": "morning",
                "packaging": "no",
                "insurance": "no",
                "payment_method": "credit_card",
                "purchase_time": "2019-11-19T12:00:00",
                "promo_code_used": None,
                "purchased": {product_name: 1},
                "fees_detail": {
                    "products": 10.0,
                    "tax": 0.6,
                    "shipping": 0.0,
                    "packaging": 0.0,
                    "insurance": 0.0,
                    "discount": None,
                    "credits_used": 0.0,
                    "adjustment_amount": 0.0,
                },
                "refund_status": None,
                "refund_method": None,
                "refunded_items": None,
                "refund_amount": {"products": 0.0, "tax": 0.0, "shipping": 0.0, "misc": 0.0},
                "returns": {},
                "order_logs": [],
            }
            max_linked_uninitiated += 1

    update_refund_required = int(any(
        _successful_sequence_action(i, "update_refund")
        for i in range(len(actions))
    ))
    if update_refund_required:
        def _initiated_refund_order_is_usable(order: Mapping[str, Any]) -> bool:
            return (
                str(order.get("refund_status", "")).lower() in {"not_started", "in_progress"}
                and (abcd_remaining_item_capacity(order, "refund") or 0) > 0
            )

        target_account_key = next(
            (
                key
                for key, value in accounts.items()
                if isinstance(value, dict) and isinstance(value.get("orders"), list)
            ),
            None,
        )
        max_linked_initiated = 0
        for account_key, account in accounts.items():
            if not isinstance(account, dict) or not isinstance(account.get("orders"), list):
                continue
            account_initiated = 0
            for order_id in account.get("orders") or []:
                candidate_order = orders.get(order_id)
                if isinstance(candidate_order, dict) and _initiated_refund_order_is_usable(candidate_order):
                    account_initiated += 1
            if account_initiated > max_linked_initiated:
                max_linked_initiated = account_initiated
                target_account_key = str(account_key)
        if target_account_key is None:
            target_account_key, profile = _abcd_unique_account_key(accounts, value_factory, "initiated-refund-account")
            accounts[target_account_key] = _abcd_account_record(profile)
        account = accounts[target_account_key]
        if not isinstance(account, dict):
            account = _abcd_account_record(_abcd_profile(value_factory, "initiated-refund-account"))
            accounts[target_account_key] = account
        while max_linked_initiated < update_refund_required:
            order_id = _abcd_realistic_order_id(value_factory, f"initiated-refund-order:{max_linked_initiated}")
            while order_id in orders:
                max_linked_initiated += 1
                order_id = _abcd_realistic_order_id(value_factory, f"initiated-refund-order:{max_linked_initiated}")
            linked_orders = account.get("orders")
            if not isinstance(linked_orders, list):
                break
            linked_orders.append(order_id)
            product_name = _abcd_realistic_product_name(value_factory, f"initiated-refund-product:{max_linked_initiated}")
            products[product_name] = {"name": product_name, "price": 10.0, "stock": 5, "policy": {"refund": 10, "return": 30}, "reviews": {}}
            default_address = account.get("default_address") if isinstance(account, Mapping) else {}
            if not isinstance(default_address, Mapping):
                default_address = {}
            orders[order_id] = {
                "order_id": order_id,
                "street_address": default_address.get("street_address", "100 maple ridge ln"),
                "full_address": default_address.get("full_address", "100 maple ridge ln, albany, ny 10001"),
                "city": default_address.get("city", "albany"),
                "state": default_address.get("state", "ny"),
                "zip_code": default_address.get("zip_code", "10001"),
                "shipping_status": "delivered",
                "delivery_option": "next_week",
                "delivery_time": "morning",
                "packaging": "no",
                "insurance": "no",
                "payment_method": "credit_card",
                "purchase_time": "2019-11-19T12:00:00",
                "promo_code_used": None,
                "purchased": {product_name: 2},
                "fees_detail": {
                    "products": 10.0,
                    "tax": 0.6,
                    "shipping": 0.0,
                    "packaging": 0.0,
                    "insurance": 0.0,
                    "discount": None,
                    "credits_used": 0.0,
                    "adjustment_amount": 0.0,
                },
                "refund_status": "not_started",
                "refund_method": "gift_card",
                "refunded_items": {product_name: 1},
                "refund_amount": {"products": 0.0, "tax": 0.0, "shipping": 0.0, "misc": 0.0},
                "returns": {},
                "order_logs": [],
            }
            max_linked_initiated += 1

    delivered_product_required = int(any(
        _successful_sequence_action(i, expected_action)
        for i in range(len(actions))
        for expected_action in ("add_review", "return_item")
    ))
    if delivered_product_required:
        def _returnable_units(account: Mapping[str, Any]) -> int:
            units = 0
            for order_id in account.get("orders") or []:
                order = orders.get(order_id)
                if not isinstance(order, Mapping):
                    continue
                if str(order.get("shipping_status", "")).strip().lower() != "delivered":
                    continue
                capacity = abcd_remaining_item_capacity(order, "return")
                if capacity is not None:
                    units += capacity
            return units

        target_account_key = next(
            (
                key
                for key, value in accounts.items()
                if isinstance(value, dict) and isinstance(value.get("orders"), list)
            ),
            None,
        )
        if target_account_key is None:
            target_account_key, profile = _abcd_unique_account_key(accounts, value_factory, "returnable-order-account")
            accounts[target_account_key] = _abcd_account_record(profile)
        target_account = accounts[target_account_key]
        if isinstance(target_account, dict):
            linked_orders = target_account.get("orders")
            if not isinstance(linked_orders, list):
                return repaired
            existing_units = _returnable_units(target_account)
            if existing_units < delivered_product_required:
                missing_units = delivered_product_required - existing_units
                order_id = _abcd_realistic_order_id(value_factory, f"returnable-order:{delivered_product_required}")
                suffix = delivered_product_required
                while order_id in orders:
                    suffix += 1
                    order_id = _abcd_realistic_order_id(value_factory, f"returnable-order:{suffix}")
                product_name = _abcd_realistic_product_name(value_factory, f"returnable-product:{suffix}")
                products[product_name] = {
                    "name": product_name,
                    "price": 10.0,
                    "stock": 5,
                    "policy": {"refund": 10, "return": 30},
                    "reviews": {},
                }
                default_address = target_account.get("default_address")
                if not isinstance(default_address, Mapping):
                    default_address = {}
                orders[order_id] = {
                    "order_id": order_id,
                    "street_address": default_address.get("street_address", "100 maple ridge ln"),
                    "full_address": default_address.get("full_address", "100 maple ridge ln, albany, ny 10001"),
                    "city": default_address.get("city", "albany"),
                    "state": default_address.get("state", "ny"),
                    "zip_code": default_address.get("zip_code", "10001"),
                    "shipping_status": "delivered",
                    "delivery_option": "next_week",
                    "delivery_time": "morning",
                    "packaging": "no",
                    "insurance": "no",
                    "payment_method": "credit_card",
                    "purchase_time": "2019-11-19T12:00:00",
                    "promo_code_used": None,
                    "purchased": {product_name: missing_units},
                    "fees_detail": {
                        "products": 10.0 * missing_units,
                        "tax": 0.6 * missing_units,
                        "shipping": 0.0,
                        "packaging": 0.0,
                        "insurance": 0.0,
                        "discount": None,
                        "credits_used": 0.0,
                        "adjustment_amount": 0.0,
                    },
                    "refund_status": None,
                    "refund_method": None,
                    "refunded_items": None,
                    "refund_amount": {"products": 0.0, "tax": 0.0, "shipping": 0.0, "misc": 0.0},
                    "returns": {},
                    "order_logs": [],
                }
                linked_orders.append(order_id)
    accounts = _normalize_abcd_account_records(accounts, tax_rate)
    repaired["accounts"] = accounts
    return repaired


class ABCDInitialDatabaseRepair(BaseSemanticRepair):
    domain = "abcd"
    phase = "initial_database"

    def repair_rules(self) -> Sequence[RepairRule]:
        sequence_support_filters = (
            "ABCDTaskSequenceFilter.filtersequence_linked_order_tuple_constraint_support",
            "ABCDTaskSequenceFilter.filtersequence_refund_actions_require_refundable_products",
            "ABCDTaskSequenceFilter.filtersequence_update_refund_requires_initiated_orders",
            "ABCDTaskSequenceFilter.filtersequence_return_item_requires_returnable_products",
            "ABCDTaskSequenceFilter.filtersequence_subscription_refund_support",
            "ABCDTaskSequenceFilter.filtersequence_subscription_extension_failure_support",
            "ABCDTaskSequenceFilter.filtersequence_subscription_extension_support",
            "ABCDTaskSequenceFilter.filtersequence_initiate_refund_requires_uninitiated_orders",
            "ABCDTaskSequenceFilter.filtersequence_order_received_status_support",
            "ABCDTaskSequenceFilter.filtersequence_delivered_product_actions_require_delivered_products",
            "ABCDTaskSequenceFilter.filtersequence_expedite_requires_next_week_orders",
            "ABCDTaskSequenceFilter.filtersequence_before_expedite_deadline_support",
        )
        general_database_filters = (
            "ABCDDatabaseFilter.filterdatabase_account_order_references_consistent",
            "ABCDDatabaseFilter.filterdatabase_times_and_account_logs_consistent",
            "ABCDDatabaseFilter.filterdatabase_addresses_and_tables_consistent",
        )
        rules: list[RepairRule] = [
            RepairRule(
                trigger_identity="ABCDDatabaseFilter.filterdatabase_account_identity_consistent",
                handler=self._repair_account_identity_consistency,
                reason="ABCD account identity fields were normalized for the failed database filter",
            ),
            RepairRule(
                trigger_identity="ABCDDatabaseFilter.filterdatabase_subscription_information_consistent",
                handler=self._repair_subscription_information_consistency,
                reason="ABCD subscription records were normalized for the failed database filter",
            ),
            RepairRule(
                trigger_identity="ABCDDatabaseFilter.filterdatabase_order_vocabularies_and_refunds_consistent",
                handler=self._repair_order_vocabularies_and_refunds_consistency,
                reason="ABCD order vocabulary and refund fields were normalized for the failed database filter",
            ),
        ]
        rules.extend(
            RepairRule(
                trigger_identity=identity,
                handler=self._repair_general_database_consistency,
                reason="ABCD database cross-references were normalized for the specific failed database filter",
            )
            for identity in general_database_filters
        )
        rules.extend(
            RepairRule(
                trigger_identity=identity,
                handler=self._repair_sequence_support,
                reason="ABCD initial database was given support for the specific sequence-filter trigger",
            )
            for identity in sequence_support_filters
        )
        return tuple(rules)

    def apply_repair(
        self,
        *,
        target: dict[str, Any],
        triggers: list[RepairTrigger],
        **_: Any,
    ) -> dict[str, Any]:
        repaired, _events = self.apply_triggered_rules(target=target, triggers=triggers)
        return repaired

    def _ensure_top_level_shapes(self, database: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
        accounts = database.setdefault("accounts", {})
        orders = database.setdefault("orders", {})
        products = database.setdefault("products", {})
        tax_rate = database.setdefault("tax_rate", {})
        if not isinstance(tax_rate, dict):
            tax_rate = {}
            database["tax_rate"] = tax_rate
        if not isinstance(accounts, dict) or not isinstance(orders, dict) or not isinstance(products, dict):
            return None, None, None, tax_rate
        return accounts, orders, products, tax_rate

    def _repair_account_identity_consistency(self, database: dict[str, Any], **_: Any) -> RepairRuleResult:
        accounts, _orders, _products, tax_rate = self._ensure_top_level_shapes(database)
        if accounts is None or tax_rate is None:
            return RepairRuleResult.unhandled(reason="ABCD accounts, orders, or products were not repairable dictionaries")
        value_factory = RealisticValueFactory("abcd-initial-triggered")
        pair_count = len(RealisticValueFactory._FIRST_NAMES) * len(RealisticValueFactory._LAST_NAMES)
        used_real_names: set[str] = set()
        used_account_ids: set[str] = set()
        used_usernames: set[str] = set()
        for account_key, account in accounts.items():
            if not isinstance(account, dict):
                continue
            label = str(account.get("real_name") or account_key)
            profile = _abcd_profile(value_factory, label)
            real_name = str(account.get("real_name") or account_key).strip()
            if not real_name or real_name.lower() in used_real_names or re.search(r"\s+\d+$", real_name):
                for offset in range(pair_count):
                    candidate_person = value_factory.person_variant(label, offset, username_style="initial_last")
                    candidate_profile = _abcd_profile(value_factory, f"{label}:{offset}", person=candidate_person)
                    candidate_name = str(candidate_profile["real_name"])
                    if candidate_name not in used_real_names:
                        profile = candidate_profile
                        real_name = candidate_name
                        break
            account["real_name"] = real_name or str(account_key)
            used_real_names.add(str(account["real_name"]).lower())

            account_id = account.get("account_id")
            account_id_valid = isinstance(account_id, str) and bool(account_id) and account_id == account_id.lower()
            if not account_id_valid or account_id in used_account_ids:
                for offset in range(pair_count):
                    candidate_profile = _abcd_profile(
                        value_factory,
                        f"{label}:account-id:{offset}",
                        person=value_factory.person_variant(label, offset, username_style="initial_last"),
                    )
                    candidate_account_id = str(candidate_profile["account_id"]).lower()
                    if candidate_account_id not in used_account_ids:
                        profile = candidate_profile
                        account_id = candidate_account_id
                        break
                account["account_id"] = account_id
            used_account_ids.add(str(account["account_id"]))

            username = account.get("username")
            username_valid = isinstance(username, str) and bool(username.strip())
            if not username_valid or username in used_usernames:
                for offset in range(pair_count):
                    candidate_profile = _abcd_profile(
                        value_factory,
                        f"{label}:username:{offset}",
                        person=value_factory.person_variant(label, offset, username_style="initial_last"),
                    )
                    candidate_username = str(candidate_profile["username"])
                    if candidate_username not in used_usernames:
                        profile = candidate_profile
                        username = candidate_username
                        break
                account["username"] = username
            used_usernames.add(str(account["username"]))

            email = account.get("email")
            if not isinstance(email, str) or "@" not in email or "." not in email.rsplit("@", 1)[-1]:
                account["email"] = profile["email"]
            phone_digits = "".join(ch for ch in str(account.get("phone") or "") if ch.isdigit())
            if len(phone_digits) != 10:
                account["phone"] = profile["phone"]
            account.setdefault("default_address", profile["default_address"])
            account.setdefault("orders", [])
            account.setdefault("promo_codes", [])
            account.setdefault("account_logs", [])
            account.setdefault("pin_number", "482913")
            account.setdefault("member_level", "bronze")
            account.setdefault(
                "subscription_information",
                {
                    "active": False,
                    "due_date": None,
                    "amount": None,
                    "due_amount": None,
                    "billing_frequency": None,
                    "tier": None,
                    "payment_method": None,
                    "sponsored_by": None,
                    "sponsored_discount_percent": 0,
                },
            )
        database["accounts"] = _normalize_abcd_account_records(accounts, tax_rate)
        return RepairRuleResult.changed()

    def _repair_subscription_information_consistency(self, database: dict[str, Any], **_: Any) -> RepairRuleResult:
        accounts, _orders, _products, _tax_rate = self._ensure_top_level_shapes(database)
        if accounts is None:
            return RepairRuleResult.unhandled(reason="ABCD accounts were not a repairable dictionary")
        payment_methods = database.get("acceptable_payment_methods")
        if not isinstance(payment_methods, list) or not payment_methods:
            payment_methods = ["credit_card", "gift_card", "account_credit"]
            database["acceptable_payment_methods"] = payment_methods
        account_ids = {
            str(account.get("account_id"))
            for account in accounts.values()
            if isinstance(account, Mapping) and account.get("account_id") is not None
        }
        for account in accounts.values():
            if not isinstance(account, dict):
                continue
            subscription = account.setdefault(
                "subscription_information",
                {
                    "active": False,
                    "due_date": None,
                    "amount": None,
                    "due_amount": None,
                    "billing_frequency": None,
                    "tier": None,
                    "payment_method": None,
                    "sponsored_by": None,
                    "sponsored_discount_percent": 0,
                },
            )
            if not isinstance(subscription, dict):
                account["subscription_information"] = {
                    "active": False,
                    "due_date": None,
                    "amount": None,
                    "due_amount": None,
                    "billing_frequency": None,
                    "tier": None,
                    "payment_method": None,
                    "sponsored_by": None,
                    "sponsored_discount_percent": 0,
                }
                continue
            if not isinstance(subscription.get("active"), bool):
                subscription["active"] = False
            discount = subscription.get("sponsored_discount_percent")
            if not isinstance(discount, (int, float)) or isinstance(discount, bool) or not (0 <= discount <= 100):
                subscription["sponsored_discount_percent"] = 0
            due_amount = subscription.get("due_amount")
            if due_amount is not None and (
                not isinstance(due_amount, (int, float))
                or isinstance(due_amount, bool)
                or due_amount < 0
            ):
                subscription["due_amount"] = None
            if subscription.get("active") is False:
                subscription.update(
                    {
                        "due_date": None,
                        "amount": None,
                        "due_amount": None,
                        "billing_frequency": None,
                        "tier": None,
                        "payment_method": None,
                        "sponsored_by": None,
                    }
                )
                continue
            if subscription.get("tier") not in {"basic", "standard", "premium"}:
                subscription["tier"] = "premium"
            if subscription.get("billing_frequency") not in {"monthly", "yearly"}:
                subscription["billing_frequency"] = "monthly"
            if not isinstance(subscription.get("due_date"), str) or not subscription["due_date"]:
                subscription["due_date"] = "2019-12-20"
            amount = subscription.get("amount")
            if not isinstance(amount, (int, float)) or isinstance(amount, bool) or amount <= 0:
                subscription["amount"] = 10.0
            if subscription.get("due_amount") is None:
                subscription["due_amount"] = subscription.get("amount")
            payment_method = subscription.get("payment_method")
            if payment_method not in (None, "") and payment_method not in payment_methods:
                subscription["payment_method"] = payment_methods[0]
            sponsor = subscription.get("sponsored_by")
            if sponsor not in (None, "") and str(sponsor) not in account_ids:
                subscription["sponsored_by"] = None
        return RepairRuleResult.changed()

    def _repair_order_vocabularies_and_refunds_consistency(self, database: dict[str, Any], **_: Any) -> RepairRuleResult:
        _accounts, orders, products, _tax_rate = self._ensure_top_level_shapes(database)
        if orders is None or products is None:
            return RepairRuleResult.unhandled(reason="ABCD orders or products were not repairable dictionaries")
        shipping_fee = database.get("shipping_fee")
        if not isinstance(shipping_fee, dict) or not shipping_fee:
            shipping_fee = {"standard": 5.0, "express": 15.0}
            database["shipping_fee"] = shipping_fee
        payment_methods = database.get("acceptable_payment_methods")
        if not isinstance(payment_methods, list) or not payment_methods:
            payment_methods = ["credit_card", "gift_card", "account_credit"]
            database["acceptable_payment_methods"] = payment_methods
        refund_methods = database.get("acceptable_refund_methods")
        if not isinstance(refund_methods, list) or not refund_methods:
            refund_methods = ["gift_card", "paper_check", "add_value", "credit_card"]
            database["acceptable_refund_methods"] = refund_methods
        return_methods = database.get("acceptable_return_methods")
        if not isinstance(return_methods, list) or not return_methods:
            return_methods = ["mail", "store"]
            database["acceptable_return_methods"] = return_methods
        _normalize_abcd_order_purchase_times(database)
        for order in orders.values():
            if not isinstance(order, dict):
                continue
            if order.get("shipping_status") not in {"awaiting_restock", "order_processing", "order_received", "in_transit", "delivered"}:
                order["shipping_status"] = "order_received"
            if order.get("delivery_option") not in shipping_fee:
                order["delivery_option"] = next(iter(shipping_fee))
            if order.get("delivery_time") not in {"morning", "night"}:
                order["delivery_time"] = "morning"
            if order.get("packaging") not in {"yes", "no"}:
                order["packaging"] = "no"
            if order.get("insurance") not in {"yes", "no"}:
                order["insurance"] = "no"
            if order.get("payment_method") not in payment_methods:
                order["payment_method"] = payment_methods[0]
            refund_status = order.get("refund_status")
            if refund_status is None:
                order["refund_method"] = None
                order["refunded_items"] = None
                refund_amount = order.get("refund_amount")
                if not isinstance(refund_amount, dict):
                    refund_amount = {}
                order["refund_amount"] = {
                    "products": 0.0,
                    "tax": 0.0,
                    "shipping": 0.0,
                    "misc": 0.0,
                }
            else:
                if refund_status not in {"not_started", "in_progress", "complete"}:
                    order["refund_status"] = "not_started"
                if order.get("refund_method") not in refund_methods:
                    order["refund_method"] = refund_methods[0]
                refunded_items = order.get("refunded_items")
                purchased = order.get("purchased")
                if not isinstance(refunded_items, dict) or not refunded_items:
                    if isinstance(purchased, Mapping) and purchased:
                        item, quantity = next(iter(purchased.items()))
                        try:
                            quantity_value = max(int(quantity), 1)
                        except (TypeError, ValueError):
                            quantity_value = 1
                        order["refunded_items"] = {str(item): min(quantity_value, 1)}
                    else:
                        product_name = next(
                            iter(products),
                            _abcd_realistic_product_name(
                                RealisticValueFactory("abcd-refund-normalization"),
                                "refund-item",
                            ),
                        )
                        order["refunded_items"] = {str(product_name): 1}
                refund_amount = order.get("refund_amount")
                if not isinstance(refund_amount, dict):
                    refund_amount = {}
                for key in ("products", "tax", "shipping", "misc"):
                    value = refund_amount.get(key)
                    if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
                        refund_amount[key] = 0.0
                order["refund_amount"] = refund_amount
            returns = order.get("returns")
            if not isinstance(returns, dict):
                order["returns"] = {}
            else:
                order["returns"] = {
                    method: value
                    for method, value in returns.items()
                    if method in return_methods
                }
        return RepairRuleResult.changed()

    def _repair_general_database_consistency(
        self,
        database: dict[str, Any],
        *,
        dep_params: Mapping[str, Any] | None = None,
        **_: Any,
    ) -> RepairRuleResult:
        before = copy.deepcopy(database)
        repaired = _repair_abcd_initial_database_candidate_legacy(
            candidate_initial_db=database,
            actions=(),
            action_task_perms=(),
            action_task_results=(),
            constr_action_results=(),
            dep_params=dep_params,
            normalize_account_order_links=True,
        )
        _normalize_abcd_order_purchase_times(repaired)
        database.clear()
        database.update(repaired)
        if database == before:
            return RepairRuleResult.no_op(reason="ABCD database cross-references were already consistent")
        return RepairRuleResult.changed()

    def _repair_sequence_support(
        self,
        database: dict[str, Any],
        *,
        actions: Sequence[str] | None = None,
        action_task_perms: Sequence[Mapping[tuple, int]] | None = None,
        action_task_results: Sequence[int] | None = None,
        constr_action_results: Sequence[int] | None = None,
        dep_params: Mapping[str, Any] | None = None,
        **_: Any,
    ) -> RepairRuleResult:
        if not actions and not action_task_perms:
            return RepairRuleResult.no_op(reason="ABCD sequence-filter repair needs sequence actions or constraints")
        before = copy.deepcopy(database)
        repaired = _repair_abcd_initial_database_candidate_legacy(
            candidate_initial_db=database,
            actions=actions or (),
            action_task_perms=action_task_perms or (),
            action_task_results=action_task_results,
            constr_action_results=constr_action_results,
            dep_params=dep_params,
        )
        database.clear()
        database.update(repaired)
        if database == before:
            return RepairRuleResult.no_op(reason="ABCD sequence support was already sufficient")
        return RepairRuleResult.changed()
