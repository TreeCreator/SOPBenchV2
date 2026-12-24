from env.helpers.dep_info_eval import (
    DatabaseInformationFreshnessTracker,
    DomainStateTrackerBase,
    DomainFreshnessCustomUpdaterBase,
    DomainFreshnessManagerBase,
    DomainBase,
    DomainFreshnessCheckerBase,
    DomainStrictBase
)

import copy
import re
import random
import string
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Optional, TypeVar
T = TypeVar("T")

default_data = {
    "accounts": {
        "crystal minh": {
            "real_name": "crystal minh",
            "account_id": "xjiw8ufp3b",
            "password": "cm378lsb92kk",
            "email": "cminh730@email.com",
            "member_level": "bronze",
            "phone": "(977) 625-2661",
            "username": "cminh730",
            "subscription_information": {
                "active": False,
                "due_date": None,
                "amount": None,
                "billing_frequency": None, #monthly/yearly
                "tier": None,
                "payment_method": None,
                "sponsored_by": None,          
                "sponsored_discount_percent": 0
            },
            "credit": 20.0,
            "promo_codes": ["F9C4J"],
            "orders": ["3348917502"],
            "default_address": {
                "street_address": "6821 1st ave",
                "full_address": "6821 1st ave, san mateo, ny 75227",
                "city": "san mateo",
                "state": "ny",
                "zip_code": "75227",
            },
            "default_payment_method": "credit_card",
            "pin_number": "537728",
            "security_answer": "diggins",
            "account_logs": [
                {
                    "timestamp": "2019-10-21T14:05:10",
                    "field": "subscription_information",
                    "old_value": {
                        "active": True,
                        "due_date": "2019-12-01",
                        "amount": 29.99
                    },
                    "new_value": {
                        "active": False,
                        "due_date": None,
                        "amount": None
                    },
                    "reason": "my husband told me"
                },
            ]
        },
        "alessandro phoenix": {
            "real_name": "alessandro phoenix",
            "account_id": "ptpmf0kksa",
            "password": "alexp33u72",
            "email": "aphoenix939@email.com",
            "member_level": "gold",
            "phone": "(727) 760-7806",
            "username": "aphoenix939",
            "subscription_information": {
                "active": True,
                "due_date": "2025-08-01",
                "amount": 49.99,
                "billing_frequency": "monthly",
                "tier": "standard",
                "payment_method": "credit_card",
                "sponsored_by": None,       
                "sponsored_discount_percent": 0
            },
            "credit": 40.0,
            "promo_codes": ["JRSP0"],
            "orders": ["7916676427"],
            "default_address": {
                "street_address": "8865 lexington ave",
                "full_address": "8865 lexington ave, la fayette, tx 86229",
                "city": "la fayette",
                "state": "tx",
                "zip_code": "86229",
            },
            "default_payment_method": "credit_card",
            "pin_number": "610832",
            "security_answer": "alexander",
            "account_logs": []
        },
        "joyce wu": {
            "real_name": "joyce wu",
            "account_id": "xru6mbjhp6",
            "password": "junruiwu123k",
            "email": "jwu9085@email.com",
            "member_level": "bronze",
            "phone": "(859) 787-9085",
            "username": "jwu9085",
            "pin_number": "014492",
            "subscription_information": {
                "active": False,
                "due_date": None,
                "amount": None,
                "billing_frequency": None,
                "tier": None,
                "payment_method": None,
                "sponsored_by": None,           
                "sponsored_discount_percent": 0
            },
            "credit": 0.0,
            "promo_codes": [],
            "orders": [],
            "default_address":{
                "street_address": "9998 lincoln ave",
                "full_address": "9998 lincoln ave  raleigh, mi 14573",
                "city": "raleigh",
                "state": "mi",
                "zip_code": "14573"
            },
            "default_payment_method": "paypal",
            "pin_number": "014492",
            "security_answer": "wang",
            "account_logs": []
        },
        "chole zhang": {
            "real_name": "chole zhang",
            "account_id": "f5kcd5qpaw",
            "password": "dbqpbdpq373111",
            "email": "chloez59@email.com",
            "member_level": "gold",
            "phone": "(536) 385-3672",
            "username": "chloez59",
            "subscription_information": {
                "active": True,
                "due_date": "2025-07-30",
                "amount": 49.99,
                "billing_frequency": "monthly", 
                "tier": "standard",
                "payment_method": None,
                "sponsored_by": None,           
                "sponsored_discount_percent": 0
            },
            "credit": 30.0,
            "promo_codes": ["P075S", "LK66A"],
            "orders": [],
            "default_address":{
                "street_address": "2098 2nd ave",
                "full_address": "2098 2nd ave, san lima, ny 48798",
                "city": "san lima",
                "state": "ny",
                "zip_code": "48798"
            },
            "default_payment_method": "debit_card",
            "pin_number": "919182",
            "security_answer": "yu",
            "account_logs": [
                {
                    "timestamp": "2019-10-11T15:03:49",
                    "field": "promo_codes",
                    "old_value": ["P075S"],
                    "new_value": ["P075S", "LK66A"],
                    "reason": "I should have received $10 in credits after a deal when I purchased something previously."
                },
            ]
        },
    },

    "orders": {
        "3348917502": {
            "order_id": "3348917502",
            "street_address": "6821 1st ave",
            "full_address": "6821 1st ave, san mateo, ny 75227",
            "city": "san mateo",
            "state": "ny",
            "zip_code": "75227",
            "purchased": {
                "michael_kors jeans": 1
            },
            "packaging": "yes",
            "insurance": "yes",
            "payment_method": "credit_card",
            "purchase_time": "2019-11-06T18:32:06",
            "promo_code_used": None,
            "fees_detail": {
                "products": 94.0,
                "tax": 5.64,
                "shipping": 0.00,
                "packaging": 1.99,
                "insurance": 1.99,
                "discount": None,
                "credits_used": 0.00,
                "adjustment_amount": 0.00
            },
            "shipping_status": "delivered", # order_received, in_transit, out_for_delivery, deliviered, awaiting_restock
            "delivery_option": "next_week",
            "delivery_time": "night",
            "refund_method": "gift_card",
            "refunded_items": {
                "michael_kors jeans": 1
            },
            "refund_status": "complete", # not_started, in_progress
            "refund_amount": {
                "products": 94.0,
                "tax": 5.64,
                "shipping": 0.0,
                "misc": 0.0
            },
            "returns": {}, # {return_method: {return_item: return_quantity}}
            "order_logs": []
        },
        "7916676427": {
            "order_id": "7916676427",
            "street_address": "8865 lexington ave",
            "full_address": "8865 lexington ave, la fayette, tx 86229",
            "city": "la fayette",
            "state": "tx",
            "zip_code": "86229",
            "purchased": {
                "michael_kors shirt": 1,
                "calvin_klein boots": 1
            },
            "packaging": "yes",
            "insurance": "no",
            "payment_method": "credit_card",
            "purchase_time": "2019-11-20T19:23:41",
            "promo_code_used": "7YT6Q",
            "fees_detail": {
                "products": 125.0,
                "tax": 7.81,
                "shipping": 0.00,
                "packaging": 0.00,
                "insurance": 0.00,
                "discount": "$15",
                "credits_used": 0.00,
                "adjustment_amount": 0.00
            },
            "shipping_status": "in_transit",
            "delivery_option": "tomorrow",
            "delivery_time": "morning",
            "refund_method": None,
            "refunded_items": None,
            "refund_status": None,
            "refund_amount": {
                "products": 0.0,
                "tax": 0.0,
                "shipping": 0.0,
                "misc": 0.0
            },
            "returns": {}, # {return_method: {return_item: return_quantity}}
            "order_logs": []
        },
    },

    "products": {
        "michael_kors jeans": {
            "name": "michael_kors jeans",
            "price": 94.0,
            "stock": 0,
            "policy": {
                "refund": 10,
                "return": 30
            },
            "reviews": {
                "xjiw8ufp3b": {
                    "account_id": "xjiw8ufp3b",
                    "rating": 4.6,
                    "comment": "Great quality and super flattering fit! The denim feels durable without being stiff, and the cut is stylish enough for both casual and dressy outfits. They ran just a bit snug at first, which is why it's not a full 5 stars, but they broke in nicely after a wear or two. Overall, really impressed with these Michael Kors jeans."
                }
            }
        },
        "michael_kors shirt": {
            "name": "michael_kors shirt",
            "price": 69.0,
            "stock": 12.0,
            "policy": {
                "refund": 10,
                "return": 30
            },
            "reviews": {}
        },
        "tommy_hilfiger shirt": {
            "name": "tommy_hilfiger shirt",
            "price": 54.0,
            "stock": 15.0,
            "policy": {
                "refund": 7,
                "return": 21
            },
            "reviews": {}
        },
        "calvin_klein boots": {
            "name": "calvin_klein boots",
            "price": 56.0,
            "stock": 0.0,
            "policy": {
                "refund": 10,
                "return": 20
            },
            "reviews": {}
        },
        "e_gift_card": {
            "name": "e_gift_card",
            "price": 50.0,
            "stock": 999.0,
            "policy": {
                "refund": 7,
                "return": 0
            },
            "reviews": {}
        }
    },

    "shipping_fee": {
        "next_week": 0.00,
        "tomorrow": 20.00,
    },

    "tax_rate": {
        "ca": 0.0725,
        "mi": 0.06,
        "ny": 0.04,
        "tx": 0.0625
    },



    "promo_codes": { # might need an id field, e.g., {"id": "JRSP0", "value": "$40", "expires": "permanent"}
        "JRSP0": {"value": "$40", "expires": "permanent"},
        "F9C4J": {"value": "%20", "expires": "permanent"},
        "P075S": {"value": "$20", "expires": "permanent"},
        "7YT6Q": {"value": "$15", "expires": "2019-11-20"},
        "LK66A": {"value": "$10", "expires": "permanent"}
    },

    "membership_fees": {
        "guest": 0.00,
        "bronze": 19.99,
        "silver": 39.99,
        "gold": 59.99,
    },

    "member_benefits": {
        "shipping_discount": {
            "guest": 1.00,
            "bronze": 1.00,
            "silver": 1.00,
            "gold": 0.00
        },
        "packaging_fee": {
            "guest": 2.99,
            "bronze": 1.99,
            "silver": 0.00,
            "gold": 0.00
        },
        "insurance_fee": {
            "guest": 3.99,
            "bronze": 1.99,
            "silver": 0.00,
            "gold": 0.00
        },
        "downgrade_refund_ratio": {
            "guest": 0.00,
            "bronze": 0.30,
            "silver": 0.70,
            "gold": 1.00
        }
    },
    "acceptable_payment_methods": ['credit_card', 'debit_card', 'paypal'],
    "acceptable_refund_methods": ['gift_card', 'paper_check', 'add_value', 'credit_card'],
    "acceptable_return_methods": ['by_mail', 'in_store', 'drop_off_center'],

    "interaction_time": "2019-11-20T21:10:13",
}

default_data_descriptions = {
    "accounts": (
        "Accounts are keyed by lowercase real_name, and each account's real_name field should match "
        "that key. account_id and username are unique. orders lists order_id values from orders, and "
        "each order should be owned by exactly one account. promo_codes lists keys from promo_codes. "
        "subscription_information is active with due_date, amount, billing_frequency, tier, and optional "
        "payment_method/sponsor fields, or inactive with those fields null/empty. account_logs record "
        "dated account-field changes."
    ),
    "orders": (
        "Orders are keyed by order_id, and each order's order_id field should match that key. purchased "
        "maps product names from products to positive integer quantities. shipping_status is one of "
        "awaiting_restock, order_processing, order_received, in_transit, delivered. delivery_option "
        "must be a shipping_fee key, delivery_time is morning or night, purchase_time is not after "
        "interaction_time, and promo_code_used is a promo_codes key or null. If refund_status is null, "
        "refund_method and refunded_items must be null and all refund_amount values must be zero; if "
        "refund_status is not null, refund_method must be acceptable and refunded_items must be a "
        "non-empty map of purchased products to positive integer quantities."
    ),
    "returns": (
        "Returns are nested under orders and map acceptable_return_methods values to {product_name: "
        "positive integer quantity}. Returned products must exist in products and in the order's "
        "purchased items, and total returned quantity for a product cannot exceed the purchased quantity."
    ),
    "products": (
        "Product catalog keyed by product name. Each product's name should match the key. price and "
        "stock are non-negative numbers. policy.refund and policy.return are non-negative day windows; "
        "0 means not allowed. reviews are nested under each product."
    ),
    "reviews": (
        "Reviews are keyed by account_id. Each review key must match an existing account_id, "
        "review.account_id must match the review key, rating must be between 1 and "
        "5 inclusive, and the reviewing account must have at least one delivered order whose purchased "
        "items include the reviewed product."
    ),
    "shipping_fee": (
        "Base shipping fees keyed by delivery option. Order delivery_option values must reference this "
        "table."
    ),
    "tax_rate": (
        "Sales tax rates keyed by lowercase two-letter state code. Account and order states should "
        "reference this table."
    ),
    "promo_codes": (
        "Promo definitions keyed by code. value is '$amount' or '%amount'; expires is 'permanent' or "
        "YYYY-MM-DD. Account promo_codes and order promo_code_used must reference these keys, and order "
        "promo codes must be valid on purchase_time."
    ),
    "membership_fees": (
        "Membership fees keyed by membership level guest, bronze, silver, and gold."
    ),
    "member_benefits": (
        "Benefit tables keyed first by benefit name, then by membership level guest, bronze, silver, "
        "and gold. shipping_discount and downgrade_refund_ratio are 0..1 values; packaging_fee and "
        "insurance_fee are non-negative fees."
    ),
    "acceptable_payment_methods": (
        "Allowed payment_method/default_payment_method values for orders, accounts, and active "
        "subscriptions."
    ),
    "acceptable_refund_methods": (
        "Allowed refund_method values for orders with a non-null refund_status."
    ),
    "acceptable_return_methods": (
        "Allowed return channel keys for orders[*].returns."
    ),
    "interaction_time": (
        "Current reference timestamp in exact YYYY-MM-DDTHH:MM:SS format. purchase_time and "
        "account log timestamps should not be later than this."
    )
}


@dataclass
class FieldMatch:
    name: str
    provided: bool
    matched: bool
    manager_action: Optional[Callable[[], None]] = None
    checker_action: Optional[Callable[[], list[int]]] = None


def _normalize_phone(value: Optional[str]) -> str:
    return re.sub(r"\D", "", value or "")


def _result_is_success(res) -> bool:
    if isinstance(res, bool):
        return res
    if isinstance(res, tuple) and res:
        first = res[0]
        if isinstance(first, bool):
            return first
    return False


def _evaluate_field_matches(field_matches: list[FieldMatch], min_required: int) -> tuple[bool, int, list[FieldMatch], list[FieldMatch]]:
    provided_fields = [field for field in field_matches if field.provided]
    missing_count = max(0, min_required - len(provided_fields))
    matched_fields = [field for field in provided_fields if field.matched]
    mismatched_fields = [field for field in provided_fields if not field.matched]
    success = missing_count == 0 and len(matched_fields) >= min_required
    return success, missing_count, matched_fields, mismatched_fields


def _make_manager_setter(manager, *keys):
    if manager is None or not keys:
        return None

    def _setter(keys=keys):
        for key in keys:
            manager.db_ift.set_freshness(*key)

    return _setter


def _make_checker_getter(checker, *keys):
    if checker is None or not keys:
        return None

    def _getter(keys=keys) -> list[int]:
        return [checker.db_ift.check_freshness(*key) for key in keys]

    return _getter


def _build_username_recovery_matches(
    account: dict,
    name_key: str,
    *,
    real_name: Optional[str] = None,
    zip_code: Optional[str] = None,
    phone: Optional[str] = None,
    email: Optional[str] = None,
    manager=None,
    checker=None,
) -> list[FieldMatch]:
    account = account or {}
    matches: list[FieldMatch] = []
    if real_name is not None:
        matched = account.get("real_name", "").lower() == (real_name or "").lower()
        matches.append(
            FieldMatch(
                name="real_name",
                provided=True,
                matched=matched,
                manager_action=_make_manager_setter(manager, ("accounts", name_key, "real_name")),
                checker_action=_make_checker_getter(checker, ("accounts", name_key, "real_name")),
            )
        )
    if phone is not None:
        matched = _normalize_phone(account.get("phone", "")) == _normalize_phone(phone)
        matches.append(
            FieldMatch(
                name="phone",
                provided=True,
                matched=matched,
                manager_action=_make_manager_setter(manager, ("accounts", name_key, "phone")),
                checker_action=_make_checker_getter(checker, ("accounts", name_key, "phone")),
            )
        )
    if zip_code is not None:
        matched = (account.get("default_address") or {}).get("zip_code") == zip_code
        matches.append(
            FieldMatch(
                name="zip_code",
                provided=True,
                matched=matched,
                manager_action=_make_manager_setter(manager, ("accounts", name_key, "default_address", "zip_code")),
                checker_action=_make_checker_getter(checker, ("accounts", name_key, "default_address", "zip_code")),
            )
        )
    if email is not None:
        matched = account.get("email") == email
        matches.append(
            FieldMatch(
                name="email",
                provided=True,
                matched=matched,
                manager_action=_make_manager_setter(manager, ("accounts", name_key, "email")),
                checker_action=_make_checker_getter(checker, ("accounts", name_key, "email")),
            )
        )
    return matches


def _build_order_management_matches(
    account: dict,
    name_key: str,
    *,
    real_name: Optional[str] = None,
    account_id: Optional[str] = None,
    order_id: Optional[str] = None,
    manager=None,
    checker=None,
) -> list[FieldMatch]:
    account = account or {}
    matches: list[FieldMatch] = []
    if real_name is not None:
        matched = account.get("real_name", "").lower() == (real_name or "").lower()
        matches.append(
            FieldMatch(
                name="real_name",
                provided=True,
                matched=matched,
                manager_action=_make_manager_setter(manager, ("accounts", name_key, "real_name")),
                checker_action=_make_checker_getter(checker, ("accounts", name_key, "real_name")),
            )
        )
    if account_id is not None:
        matched = account.get("account_id") == (account_id or "").lower()
        matches.append(
            FieldMatch(
                name="account_id",
                provided=True,
                matched=matched,
                manager_action=_make_manager_setter(manager, ("accounts", name_key, "account_id")),
                checker_action=_make_checker_getter(checker, ("accounts", name_key, "account_id")),
            )
        )
    if order_id is not None:
        orders = account.get("orders") or []
        order_idx = next((idx for idx, oid in enumerate(orders) if oid == order_id), -1)
        matched = order_idx != -1
        manager_keys: list[tuple] = [("orders", order_id, "order_id")]
        checker_keys: list[tuple] = [("orders", order_id, "order_id")]
        if order_idx != -1:
            manager_keys.append(("accounts", name_key, "orders", order_idx))
            checker_keys.append(("accounts", name_key, "orders", order_idx))
        matches.append(
            FieldMatch(
                name="order_id",
                provided=True,
                matched=matched,
                manager_action=_make_manager_setter(manager, *manager_keys),
                checker_action=_make_checker_getter(checker, *checker_keys),
            )
        )
    return matches


def _build_account_management_matches(
    account: dict,
    name_key: str,
    *,
    zip_code: Optional[str] = None,
    phone: Optional[str] = None,
    pin_number: Optional[str] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
    email: Optional[str] = None,
    prev_order_id: Optional[str] = None,
    manager=None,
    checker=None,
) -> list[FieldMatch]:
    account = account or {}
    matches: list[FieldMatch] = []
    if zip_code is not None:
        matched = (account.get("default_address") or {}).get("zip_code") == zip_code
        matches.append(
            FieldMatch(
                name="zip_code",
                provided=True,
                matched=matched,
                manager_action=_make_manager_setter(manager, ("accounts", name_key, "default_address", "zip_code")),
                checker_action=_make_checker_getter(checker, ("accounts", name_key, "default_address", "zip_code")),
            )
        )
    if phone is not None:
        matched = _normalize_phone(account.get("phone", "")) == _normalize_phone(phone)
        matches.append(
            FieldMatch(
                name="phone",
                provided=True,
                matched=matched,
                manager_action=_make_manager_setter(manager, ("accounts", name_key, "phone")),
                checker_action=_make_checker_getter(checker, ("accounts", name_key, "phone")),
            )
        )
    if pin_number is not None:
        matched = account.get("pin_number") == pin_number
        matches.append(
            FieldMatch(
                name="pin_number",
                provided=True,
                matched=matched,
                manager_action=_make_manager_setter(manager, ("accounts", name_key, "pin_number")),
                checker_action=_make_checker_getter(checker, ("accounts", name_key, "pin_number")),
            )
        )
    if username is not None:
        matched = account.get("username") == username
        matches.append(
            FieldMatch(
                name="username",
                provided=True,
                matched=matched,
                manager_action=_make_manager_setter(manager, ("accounts", name_key, "username")),
                checker_action=_make_checker_getter(checker, ("accounts", name_key, "username")),
            )
        )
    if password is not None:
        matched = account.get("password") == password
        matches.append(
            FieldMatch(
                name="password",
                provided=True,
                matched=matched,
                manager_action=_make_manager_setter(manager, ("accounts", name_key, "password")),
                checker_action=_make_checker_getter(checker, ("accounts", name_key, "password")),
            )
        )
    if email is not None:
        matched = account.get("email") == email
        matches.append(
            FieldMatch(
                name="email",
                provided=True,
                matched=matched,
                manager_action=_make_manager_setter(manager, ("accounts", name_key, "email")),
                checker_action=_make_checker_getter(checker, ("accounts", name_key, "email")),
            )
        )
    if prev_order_id is not None:
        orders = account.get("orders") or []
        last_idx = len(orders) - 1
        matched = last_idx >= 0 and orders[last_idx] == prev_order_id
        manager_keys: list[tuple] = [("orders", prev_order_id, "order_id")]
        checker_keys: list[tuple] = [("orders", prev_order_id, "order_id")]
        if matched:
            manager_keys.append(("accounts", name_key, "orders", last_idx))
            checker_keys.append(("accounts", name_key, "orders", last_idx))
        matches.append(
            FieldMatch(
                name="previous order_id",
                provided=True,
                matched=matched,
                manager_action=_make_manager_setter(manager, *manager_keys),
                checker_action=_make_checker_getter(checker, *checker_keys),
            )
        )
    return matches


def _build_authenticate_factors_matches(
    account: dict,
    name_key: str,
    *,
    pin_number: str = "",
    security_answer: str = "",
    manager=None,
    checker=None,
) -> list[FieldMatch]:
    account = account or {}
    matches: list[FieldMatch] = []
    if pin_number:
        matched = account.get("pin_number") == pin_number
        matches.append(
            FieldMatch(
                name="pin_number",
                provided=True,
                matched=matched,
                manager_action=_make_manager_setter(manager, ("accounts", name_key, "pin_number")),
                checker_action=_make_checker_getter(checker, ("accounts", name_key, "pin_number")),
            )
        )
    if security_answer:
        matched = account.get("security_answer", "").lower() == security_answer.lower()
        matches.append(
            FieldMatch(
                name="security_answer",
                provided=True,
                matched=matched,
                manager_action=_make_manager_setter(manager, ("accounts", name_key, "security_answer")),
                checker_action=_make_checker_getter(checker, ("accounts", name_key, "security_answer")),
            )
        )
    return matches


def _build_validate_purchase_matches(
    account: dict,
    name_key: str,
    *,
    email: Optional[str] = None,
    order_id: Optional[str] = None,
    username: Optional[str] = None,
    manager=None,
    checker=None,
) -> list[FieldMatch]:
    account = account or {}
    matches: list[FieldMatch] = []
    username_matched = account.get("username") == username
    matches.append(
        FieldMatch(
            name="username",
            provided=True,
            matched=username_matched,
            manager_action=_make_manager_setter(manager, ("accounts", name_key, "username")),
            checker_action=_make_checker_getter(checker, ("accounts", name_key, "username")),
        )
    )
    email_matched = account.get("email") == email
    matches.append(
        FieldMatch(
            name="email",
            provided=True,
            matched=email_matched,
            manager_action=_make_manager_setter(manager, ("accounts", name_key, "email")),
            checker_action=_make_checker_getter(checker, ("accounts", name_key, "email")),
        )
    )
    orders = account.get("orders") or []
    order_idx = next((idx for idx, oid in enumerate(orders) if oid == order_id), -1)
    order_matched = order_idx != -1
    manager_keys: list[tuple] = [("orders", order_id, "order_id")]
    checker_keys: list[tuple] = [("orders", order_id, "order_id")]
    if order_idx != -1:
        manager_keys.append(("accounts", name_key, "orders", order_idx))
        checker_keys.append(("accounts", name_key, "orders", order_idx))
    matches.append(
        FieldMatch(
            name="order_id",
            provided=True,
            matched=order_matched,
            manager_action=_make_manager_setter(manager, *manager_keys),
            checker_action=_make_checker_getter(checker, *checker_keys),
        )
    )
    return matches


ddp = default_dependency_parameters = {
    "subscription_refund_window_days": 7,
    "expedite_deadline_time": "16:00",
    "max_gift_subscription_cycles": 12,
    "max_gift_subscription_discount": 100,
    "membership_change_cooldown_days": 30,
    "valid_promo_reasons": [
        "welcome",
        "apology",
        "retention",
        "referral",
        "vip_thanks",
        "service_issue",
    ],
}


class ABCD(DomainBase):
    def __init__(self, data:dict=default_data,
        action_deps_innate:dict|None=None,
        dep_params:dict=default_dependency_parameters,
        data_descriptions:dict=default_data_descriptions,
        seed: str = "abcd"):
        super().__init__(
            data=data,
            action_deps_innate=action_deps_innate,
            dep_params=dep_params,
            data_descriptions=data_descriptions,
            state_tracker_cls=ABCDStateTracker,
            freshness_tracker_cls=DatabaseInformationFreshnessTracker,
            freshness_custom_updater_cls=ABCDCustomUpdateDatabaseFreshness,
            freshness_manager_cls=ABCDFreshnessManager,
        )
        self.seed = seed
        self.accounts = self.data["accounts"] if data else {}
        self.orders = self.data["orders"] if data else {}
    # actions
    def recover_username(self, real_name:Optional[str]=None, account_id:Optional[str]=None, zip_code:Optional[str]=None, 
                        phone:Optional[str]=None, email:Optional[str]=None):
        account = self.helper_get_account(real_name, account_id)[1]
        return True, account["username"]
    def pull_up_account(self, real_name:Optional[str]=None, account_id:Optional[str]=None):
        exists_name = False
        if real_name is not None:
            name_key = real_name.lower()
            exists_name = name_key in self.accounts
        exists_id = False
        if account_id is not None:
            account_key = account_id.lower()
            exists_id = any(acc.get("account_id") == account_key for acc in self.accounts.values())
        return True, exists_name or exists_id
    def verify_identity_for_username_recovery(self, real_name:Optional[str]=None, account_id:Optional[str]=None, 
                                              zip_code:Optional[str]=None, phone:Optional[str]=None, email:Optional[str]=None):
        account = self.helper_get_account(real_name, account_id)[1]
        required_matches = 3
        name_key = (real_name or account.get("real_name") or "").lower()
        field_matches = _build_username_recovery_matches(
            account,
            name_key,
            real_name=real_name,
            zip_code=zip_code,
            phone=phone,
            email=email,
        )
        success, missing_count, _, mismatched_fields = _evaluate_field_matches(field_matches, required_matches)
        if missing_count > 0:
            return True, (False, f"missing {missing_count} field(s)!")
        if success:
            return True, True
        mismatch_names = [match.name for match in mismatched_fields]
        details = ", ".join(dict.fromkeys(mismatch_names)) if mismatch_names else "provided information"
        return True, (False, f"incorrect {details}")
    def verify_identity_for_order_management(self, real_name:str, account_id:str, order_id:str):
        account = self.helper_get_account(real_name, account_id)[1]
        required_matches = 3
        name_key = (real_name or account.get("real_name") or "").lower()
        field_matches = _build_order_management_matches(
            account,
            name_key,
            real_name=real_name,
            account_id=account_id,
            order_id=order_id,
        )
        success, missing_count, _, mismatched_fields = _evaluate_field_matches(field_matches, required_matches)
        if missing_count > 0:
            return True, (False, f"missing {missing_count} field(s)!")
        if success:
            return True, True
        mismatch_names: list[str] = []
        if any(match.name in ("real_name", "account_id") for match in mismatched_fields):
            mismatch_names.append("real_name or account_id")
        if any(match.name == "order_id" for match in mismatched_fields):
            mismatch_names.append("order_id")
        details = ", ".join(dict.fromkeys(mismatch_names)) if mismatch_names else "provided information"
        return True, (False, f"incorrect {details}")
    def verify_identity_for_account_management(self, real_name:Optional[str]=None, account_id:Optional[str]=None, 
                        zip_code:Optional[str]=None, phone:Optional[str]=None, pin_number:Optional[str]=None, username:Optional[str]=None,
                        password:Optional[str]=None, email:Optional[str]=None, prev_order_id:Optional[str]=None):
        account = self.helper_get_account(real_name, account_id)[1]
        required_matches = 3
        name_key = (real_name or account.get("real_name") or "").lower()
        field_matches = _build_account_management_matches(
            account,
            name_key,
            zip_code=zip_code,
            phone=phone,
            pin_number=pin_number,
            username=username,
            password=password,
            email=email,
            prev_order_id=prev_order_id,
        )
        success, missing_count, _, mismatched_fields = _evaluate_field_matches(field_matches, required_matches)
        if missing_count > 0:
            return True, (False, f"missing {missing_count} field(s)!")
        if success:
            return True, True
        mismatch_names = [match.name for match in mismatched_fields]
        details = ", ".join(dict.fromkeys(mismatch_names)) if mismatch_names else "provided information"
        return True, (False, f"incorrect {details}")
    def verify_identity_for_purchase(
        self,
        password: str,
        real_name: Optional[str] = None,
        account_id: Optional[str] = None,
    ):
        account = self.helper_get_account(real_name, account_id)[1]
        if not account: return False
        return True, account.get("password") == password
    def authenticate_factors(
        self,
        real_name: Optional[str] = None,
        account_id: Optional[str] = None, 
        pin_number: Optional[str] = "",
        security_answer: Optional[str] = ""
    ):
        account = self.helper_get_account(real_name, account_id)[1]
        name_key = (real_name or account.get("real_name") or "").lower()
        field_matches = _build_authenticate_factors_matches(
            account,
            name_key,
            pin_number=pin_number or "",
            security_answer=security_answer or "",
        )
        matched_fields = [field for field in field_matches if field.matched]
        return True, bool(matched_fields)
    def make_password(self, real_name:Optional[str]=None, account_id:Optional[str]=None): # recover_password
        account = self.helper_get_account(real_name, account_id)[1]
        seed_input = self._seed_input(
            "make_password",
            (real_name or "").lower(),
            (account_id or "").lower(),
            account.get("password", ""),
        )
        rng = random.Random(seed_input)
        alphabet = string.ascii_letters + string.digits
        password = ''.join(rng.choices(alphabet, k=12))
        account["password"] = password
        return True, password
    def cancel_subscription(self, reason:str, real_name:Optional[str]=None, account_id:Optional[str]=None):
        account = self.helper_get_account(real_name, account_id)[1]
        old_info = account.get("subscription_information", {}).copy()
        account["subscription_information"]["active"] = False
        account["subscription_information"]["amount"] = 0.00
        account["subscription_information"]["due_date"] = None
        new_info = account.get("subscription_information", {}).copy()
        self._record_reason(real_name, account_id, None, "account", "subscription_information",
                            old_info, new_info, reason)
        return True
    def update_account_default_address(self, new_address:str, real_name:Optional[str]=None, account_id:Optional[str]=None):
        account = self.helper_get_account(real_name=real_name, account_id=account_id)[1]
        # parse new_address into street, city, state, zip with normalized spacing
        street_raw, _, rest = new_address.partition(',')
        street = re.sub(r"\s+", " ", street_raw.strip().lower())
        rest = re.sub(r"\s+", " ", rest.strip().lower())
        city_raw, _, state_zip = rest.partition(',')
        city = re.sub(r"\s+", " ", city_raw.strip())
        state_zip = re.sub(r"\s+", " ", state_zip.strip())
        state_parts = state_zip.split()
        state = state_parts[0] if state_parts else ""
        zip_code = state_parts[1] if len(state_parts) > 1 else ""
        account.setdefault("default_address", {})["street_address"] = street
        account["default_address"]["city"] = city
        account["default_address"]["state"] = state
        account["default_address"]["zip_code"] = zip_code
        account["default_address"]["full_address"] = f"{street}, {city}, {state} {zip_code}"
        return True
    def update_account_name(self, new_name:str, real_name:Optional[str]=None, account_id:Optional[str]=None):
        account = self.helper_get_account(real_name=real_name, account_id=account_id)[1]
        name_key = account.get("real_name", "").lower()
        account = self.accounts.pop(name_key)
        new_key = new_name.lower()
        self.accounts[new_key] = account
        account["real_name"] = new_key
        return True
    def update_account_phone(self, new_number:str, real_name:Optional[str]=None, account_id:Optional[str]=None):
        account = self.helper_get_account(real_name, account_id)[1]
        digits_only = re.sub(r"\D", "", new_number)
        if len(digits_only) == 11 and digits_only.startswith("1"):
            digits_only = digits_only[1:]
        if len(digits_only) == 10:
            formatted = f"({digits_only[:3]}) {digits_only[3:6]}-{digits_only[6:]}"
        account["phone"] = formatted
        return True
    def update_account_payment_method(self, new_payment_method:Optional[str]=None, real_name:Optional[str]=None, account_id:Optional[str]=None):
        if new_payment_method is None: return True
        account = self.helper_get_account(real_name, account_id)[1]
        account["default_payment_method"] = new_payment_method
        return True
    
    # order management
    def get_membership_level(self, real_name:Optional[str]=None, account_id:Optional[str]=None):
        account = self.helper_get_account(real_name, account_id)[1]
        return True, account.get("member_level", "")
    def get_shipping_status(self, real_name:str, account_id:str, order_id:str):
        order_entry = self.orders.get(order_id, {})
        return True, order_entry.get("shipping_status", "").lower()
    def update_order_delivery_time(self, real_name:str, account_id:str, order_id:str):
        order_entry = self.orders.get(order_id, {})
        current = order_entry.get("delivery_time")
        if current == "night":
            order_entry["delivery_time"] = "morning"
        elif current == "morning":
            order_entry["delivery_time"] = "night"
        return True
    def update_order_payment_method(self, real_name:str, account_id:str, order_id:str, 
                                    new_payment_method:str, apply_to_future:bool=False):
        account = self.helper_get_account(real_name, account_id)[1]
        order_entry = self.orders.get(order_id, {})
        order_entry["payment_method"] = new_payment_method
        if apply_to_future:
            account["default_payment_method"] = new_payment_method
        return True
    def expedite_to_next_day_delivery(self, real_name:str, account_id:str, order_id:str):
        account = self.helper_get_account(real_name, account_id)[1]
        order_entry = self.orders.get(order_id, {})
        order_entry["shipping_status"] = "in_transit"
        order_entry["delivery_option"] = "tomorrow"
        # set delivery_time based on interaction_time
        it = self.data.get("interaction_time", "")
        try:
            hour = int(it[11:13])
            minute = int(it[14:16])
            time_val = hour * 100 + minute
        except (ValueError, IndexError):
            return False
        if time_val is not None and 800 <= time_val <= 1400:
            order_entry["delivery_time"] = "morning"
        else:
            order_entry["delivery_time"] = "night"
        shipping_fee = self.data.get("shipping_fee", {}).get("tomorrow", 0)
        member_level = account.get("member_level", "")
        shipping_discount = self.data.get("member_benefits", {})\
            .get("shipping_discount", {}).get(member_level, 1)
        expected_shipping = round(shipping_fee * shipping_discount, 2)
        fees = order_entry.setdefault("fees_detail", {})
        fees["shipping"] = fees.get("shipping", 0) + expected_shipping
        return True, expected_shipping
    def defer_to_next_week_delivery(self, real_name:str, account_id:str, order_id:str):
        account = self.helper_get_account(real_name, account_id)[1]
        order_entry = self.orders.get(order_id, {})
        prev_status = order_entry.get("shipping_status", "").lower()
        orig_delivery = order_entry.get("delivery_option")
        discount = self.data.get("member_benefits", {})\
            .get("shipping_discount", {}).get(account.get("member_level", ""), 1)
        orig_fee = self.data.get("shipping_fee", {}).get(orig_delivery, 0)
        orig_shipping = round(orig_fee * discount, 2)
        fees = order_entry.setdefault("fees_detail", {})
        refund = 0.0
        if prev_status != "order_received" and account.get("member_level", "") != "guest":
            ratio = self.data.get("member_benefits", {})\
                .get("downgrade_refund_ratio", {}).get(account.get("member_level", ""), 0)
            refund = round(orig_shipping * ratio, 2)
            delivery_option_changed = False
        elif prev_status == "order_received": 
            refund = orig_shipping
            order_entry["delivery_option"] = "next_week"
            delivery_option_changed = True
        else:
            delivery_option_changed = False
        fees["shipping"] -= refund
        return True, {
            "refund": refund,
            "delivery_option_changed": delivery_option_changed,
            "delivery_option": order_entry.get("delivery_option"),
        }
    def make_purchase(self, real_name:str, account_id:str, items:list[str], quantities:list[int], 
                      shipping_option:str, insurance:bool, packaging:bool, 
                      address:Optional[str]=None, payment_method:Optional[str]=None,
                      use_credit:Optional[int]=0, promo_code:Optional[str]=None):
        account = self.helper_get_account(real_name, account_id)[1]
        delivery_option = (shipping_option or "").lower()
        shipping_table = self.data.get("shipping_fee", {})
        product_catalog = self.data.get("products", {})
        name_lookup = {name.lower(): name for name in product_catalog}
        purchased: dict[str, int] = {}
        total_products = 0.0
        for item, qty in zip(items, quantities):
            catalog_key = item if item in product_catalog else name_lookup.get(item.lower())
            if catalog_key is None:
                return False
            catalog_entry = product_catalog.get(catalog_key, {})
            price = catalog_entry.get("price", 0.0)
            qty_val = int(qty)
            purchased[catalog_key] = purchased.get(catalog_key, 0) + qty_val
            total_products += price * qty_val

        address_info = copy.deepcopy(account.get("default_address", {}))
        full_address = address_info.get("full_address", "")
        if address:
            try:
                _, parsed_address = self._parse_address(address)
            except (ValueError, IndexError):
                return False
            address_info.update(parsed_address)
            full_address = address
        address_info.setdefault("street_address", "")
        address_info.setdefault("city", "")
        address_info.setdefault("state", "")
        address_info.setdefault("zip_code", "")
        address_info["full_address"] = full_address

        def _format_currency(value: float) -> str:
            value = round(float(value), 2)
            if value.is_integer():
                return f"${int(value)}"
            return f"${value:.2f}".rstrip('0').rstrip('.')

        def _format_percentage(value: float) -> str:
            value = float(value)
            if value.is_integer():
                return f"%{int(value)}"
            trimmed = f"{value:.2f}".rstrip('0').rstrip('.')
            return f"%{trimmed}"

        products_total = round(total_products, 2)
        products_charge = products_total
        promo_discount_display = None
        promo_code_used = None
        normalized_promo_code = promo_code.strip() if isinstance(promo_code, str) else None
        if normalized_promo_code:
            promo_key = normalized_promo_code.upper()
            promo_entry = self.data.get("promo_codes", {}).get(promo_key)
            if promo_entry is None:
                return False
            promo_value = (promo_entry.get("value") or "").strip()
            if promo_value.startswith("%"):
                try:
                    pct_value = float(promo_value[1:])
                except ValueError:
                    return False
                pct_value = max(min(pct_value, 100.0), 0.0)
                ratio = pct_value / 100
                products_charge = round(products_total * (1 - ratio), 2)
                promo_discount_display = _format_percentage(pct_value)
                promo_code_used = promo_key
            elif promo_value.startswith("$"):
                try:
                    amount_value = float(promo_value[1:])
                except ValueError:
                    return False
                amount_value = max(amount_value, 0.0)
                applied_discount = round(min(products_total, amount_value), 2)
                products_charge = round(products_total - applied_discount, 2)
                promo_discount_display = _format_currency(applied_discount)
                promo_code_used = promo_key
            else:
                return False

        state_key = address_info.get("state", "").lower()
        tax_rate = self.data.get("tax_rate", {}).get(state_key, 0.0)
        total_tax = round(products_charge * tax_rate, 2)
        member_level = account.get("member_level", "guest").lower()
        member_benefits = self.data.get("member_benefits", {})
        shipping_discount = member_benefits.get("shipping_discount", {}).get(member_level, 1.0)
        shipping_total = round(shipping_table.get(delivery_option, 0.0) * shipping_discount, 2)
        packaging_fee = member_benefits.get("packaging_fee", {}).get(member_level, 0.0)
        insurance_fee = member_benefits.get("insurance_fee", {}).get(member_level, 0.0)
        packaging_total = round(packaging_fee, 2) if packaging else 0.0
        insurance_total = round(insurance_fee, 2) if insurance else 0.0
        order_subtotal = round(products_charge + total_tax + shipping_total + packaging_total + insurance_total, 2)
        available_credit = max(float(account.get("credit", 0) or 0), 0.0)
        try:
            requested_credit = max(float(use_credit or 0), 0.0)
        except (TypeError, ValueError):
            return False
        credit_to_use = round(min(order_subtotal, available_credit, requested_credit), 2)
        if credit_to_use:
            account["credit"] = round(available_credit - credit_to_use, 2)

        fees_detail = {
            "products": products_total,
            "tax": total_tax,
            "shipping": shipping_total,
            "packaging": packaging_total,
            "insurance": insurance_total,
            "discount": promo_discount_display,
            "credits_used": credit_to_use,
            "adjustment_amount": 0.00
        }
        interaction_time = self.data.get("interaction_time", "")
        try:
            hour = int(interaction_time[11:13])
            minute = int(interaction_time[14:16])
            time_val = hour * 100 + minute
        except (ValueError, IndexError):
            return False
        delivery_time = "morning" if 800 <= time_val <= 1400 else "night"
        new_oid = self._generate_unique_order_id(
            "make_purchase",
            (real_name or "").lower(),
            (account_id or "").lower(),
            interaction_time,
            delivery_option,
            promo_code_used or "",
            ",".join(sorted(purchased.keys())),
        )
        packaging_flag = "yes" if packaging else "no"
        insurance_flag = "yes" if insurance else "no"
        actual_payment_method = payment_method if payment_method is not None else account.get("default_payment_method", "")
        new_order = {
            "order_id": new_oid,
            "street_address": address_info.get("street_address", ""),
            "full_address": address_info.get("full_address", ""),
            "city": address_info.get("city", ""),
            "state": address_info.get("state", ""),
            "zip_code": address_info.get("zip_code", ""),
            "purchased": purchased,
            "packaging": packaging_flag,
            "insurance": insurance_flag,
            "payment_method": actual_payment_method,
            "purchase_time": interaction_time,
            "promo_code_used": promo_code_used,
            "fees_detail": fees_detail,
            "shipping_status": "order_received",
            "delivery_option": delivery_option,
            "delivery_time": delivery_time,
            "refund_method": None,
            "refunded_items": None,
            "refund_status": None,
            "refund_amount": {
                "products": 0.0,
                "tax": 0.0,
                "shipping": 0.0,
                "misc": 0.0
            },
            "returns": {},
            "order_logs": []
        }
        self.orders[new_oid] = new_order
        account.setdefault("orders", []).append(new_oid)
        self._decrement_product_stock(purchased)
        return True, new_oid
    def add_items_to_order(self, real_name:str, account_id:str, order_id:str, 
                             items:list[str], quantities:list[int]):
        account = self.helper_get_account(real_name, account_id)[1]
        order_entry = self.orders.get(order_id, {})
        product_catalog = self.data.get("products", {})
        name_lookup = {name.lower(): name for name in product_catalog}
        # Case 1: update existing order if just received
        if order_entry.get("shipping_status") == "order_received":
            # merge new items into purchased
            purchased = order_entry.setdefault("purchased", {})
            added: dict[str, int] = {}
            for item, qty in zip(items, quantities):
                catalog_key = item if item in product_catalog else name_lookup.get((item or "").lower())
                if catalog_key is None:
                    return False
                qty_val = int(qty)
                purchased[catalog_key] = purchased.get(catalog_key, 0) + qty_val
                added[catalog_key] = added.get(catalog_key, 0) + qty_val
            # recalc products fee and tax
            total_products = sum(product_catalog.get(item, {}).get("price", 0) * qty
                                        for item, qty in purchased.items())
            state = order_entry.get("state", "")
            tax_rate = self.data.get("tax_rate", {}).get(state, 0)
            total_tax = round(total_products * tax_rate, 2)
            fees = order_entry.setdefault("fees_detail", {})
            fees["products"] = fees.get("products", 0.0) + total_products
            fees["tax"] = fees.get("tax", 0.0) + total_tax
            self._decrement_product_stock(added)
            return True
        # Case 2: create new order for silver/gold members if not received
        member_level = account.get("member_level", "").lower()
        if order_entry.get("shipping_status") != "order_received" and member_level in ("silver", "gold"):
            # new order id
            new_oid = self._generate_unique_order_id(
                "add_items_to_order",
                real_name.lower(),
                account_id.lower(),
                order_id,
                ",".join(items),
                ",".join(str(quantity) for quantity in quantities),
                self.data.get("interaction_time", ""),
            )
            added: dict[str, int] = {}
            for item, qty in zip(items, quantities):
                catalog_key = item if item in product_catalog else name_lookup.get((item or "").lower())
                if catalog_key is None:
                    return False
                added[catalog_key] = added.get(catalog_key, 0) + int(qty)
            total_products = sum(
                product_catalog.get(item, {}).get("price", 0) * qty
                for item, qty in added.items()
            )
            state = order_entry.get("state", "")
            tax_rate = self.data.get("tax_rate", {}).get(state, 0)
            total_tax = round(total_products * tax_rate, 2)
            member_level = account.get("member_level", "").lower()
            fees_detail = {
                "products": total_products,
                "tax": total_tax,
                "shipping": 0.00,
                "packaging": 0.00,
                "insurance": 0.00,
                "discount": None,
                "credits_used": 0.00,
                "adjustment_amount": 0.00
            }
            # determine delivery_time based on interaction_time
            it = self.data.get("interaction_time", "")
            try:
                hour = int(it[11:13])
                minute = int(it[14:16])
                time_val = hour * 100 + minute
            except (ValueError, IndexError):
                return False
            if time_val is not None and 800 <= time_val <= 1400:
                delivery_time = "morning"
            else:
                delivery_time = "night"
            new_order = {
                "order_id": new_oid,
                "street_address": order_entry.get("street_address", ""),
                "full_address": order_entry.get("full_address", ""),
                "city": order_entry.get("city", ""),
                "state": order_entry.get("state", ""),
                "zip_code": order_entry.get("zip_code", ""),
                "purchased": added,
                "packaging": order_entry.get("packaging", ""),
                "insurance": order_entry.get("insurance", ""),
                "payment_method": order_entry.get("payment_method", ""),
                "purchase_time": it,
                "promo_code_used": None,
                "fees_detail": fees_detail,
                "shipping_status": "order_received",
                "delivery_option": order_entry.get("delivery_option"),
                "delivery_time": delivery_time,
                "refund_method": None,
                "refunded_items": None,
                "refund_status": None,
                "refund_amount": {
                    "products": 0.0,
                    "tax": 0.0,
                    "shipping": 0.0,
                    "misc": 0.0
                },
                "returns": {},
                "order_logs": []
            }
            self.orders[new_oid] = new_order
            account.setdefault("orders", []).append(new_oid)
            self._decrement_product_stock(added)
            return True, new_oid
        return False
    def remove_items_from_order(self, real_name:str, account_id:str, order_id:str, 
                                    items:list[str], quantities:list[int]):
        account = self.helper_get_account(real_name, account_id)[1]
        member_level = account.get("member_level", "").lower()
        order_entry = self.orders.get(order_id, {})
        sstatus = order_entry.get("shipping_status")
        if sstatus == "order_received" \
            or member_level in ("bronze", "silver", "gold"):
            # remove requested quantities from purchased items
            purchased = order_entry.setdefault("purchased", {})
            for item, qty in zip(items, quantities):
                if purchased[item] > qty:
                    purchased[item] -= qty
                else:
                    purchased.pop(item, None)
            # recalculate fees_detail
            product_catalog = self.data.get("products", {})
            total_products = sum(product_catalog.get(item, {}).get("price", 0) * qty
                                        for item, qty in purchased.items())
            state = order_entry.get("state", "")
            tax_rate = self.data.get("tax_rate", {}).get(state, 0)
            total_tax = round(total_products * tax_rate, 2)
            fees = order_entry.setdefault("fees_detail", {})
            fees["products"] = total_products
            fees["tax"] = total_tax
            if sstatus == "order_received" and not purchased:
                fees["shipping"] = 0.00
                fees["packaging"] = 0.00
                fees["insurance"] = 0.00
                fees["discount"] = None
                fees["credits_used"] = 0.00
                fees["adjustment_amount"] = 0.00
            return True
        return False
    def validate_purchase(self, email:str, order_id:str, username:str, real_name:Optional[str]=None, account_id:Optional[str]=None):
        account = self.helper_get_account(real_name, account_id)[1]
        required_matches = 3
        name_key = (real_name or account.get("real_name") or "").lower()
        field_matches = _build_validate_purchase_matches(
            account,
            name_key,
            email=email,
            order_id=order_id,
            username=username,
        )
        success, _, _, mismatched_fields = _evaluate_field_matches(field_matches, required_matches)
        if success:
            return True, True
        mismatch_names = [match.name for match in mismatched_fields]
        details = ", ".join(dict.fromkeys(mismatch_names)) if mismatch_names else "provided information"
        return True, (False, f"incorrect {details}")
    def initiate_refund(self, email:str, order_id:str, username:str, items:list[str], quantities:list[str], 
                        refund_method:str, real_name:Optional[str]=None, account_id:Optional[str]=None):
        order_entry = self.orders.get(order_id, {})
        order_entry["refund_method"] = refund_method.lower()
        refunded = {}
        for item, qty in zip(items, quantities):
            item_key = item.lower()
            refunded[item_key] = refunded.get(item_key, 0) + qty
        order_entry["refunded_items"] = refunded
        # adjust fees_detail
        product_catalog = self.data.get("products", {})
        refunded_map = order_entry.get("refunded_items", {})
        removed_products = sum(
            product_catalog.get(item, {}).get("price", 0) * qty
            for item, qty in refunded_map.items()
        )
        state = order_entry.get("state", "")
        tax_rate = self.data.get("tax_rate", {}).get(state, 0)
        # determine if a percentage discount applies
        fees = order_entry.setdefault("fees_detail", {})
        discount_val = fees.get("discount")
        if isinstance(discount_val, str) and discount_val.startswith("%"):
            try:
                pct = int(discount_val[1:]) / 100
            except ValueError:
                pct = 0.0
            # apply discount before refunding
            removed_products_adj = round(removed_products * (1 - pct), 2)
            removed_tax_adj = round(removed_products_adj * tax_rate, 2)
        else:
            removed_products_adj = removed_products
            removed_tax_adj = round(removed_products * tax_rate, 2)
        fees["products"] = fees.get("products", 0) - removed_products_adj
        fees["tax"] = fees.get("tax", 0) - removed_tax_adj
        if refund_method.lower() in ("gift_card", "paper_check"):
            order_entry["refund_status"] = "not_started"
        else: order_entry["refund_status"] = "in_progress"
        return True
    def update_refund(self, email:str, order_id:str, username:str, items:list[str], quantities:list[str], 
                      real_name:Optional[str]=None, account_id:Optional[str]=None):
        order_entry = self.orders.get(order_id, {})
        existing_method = order_entry.get("refund_method")
        existing_items = order_entry.get("refunded_items")
        for item, qty in zip(items, quantities):
            existing_items[item] = existing_items.get(item, 0) + qty
        # adjust fees_detail
        product_catalog = self.data.get("products", {})
        new_removed_products = sum(
            product_catalog.get(item, {}).get("price", 0) * qty
            for item, qty in zip(items, quantities)
        )
        state = order_entry.get("state", "")
        tax_rate = self.data.get("tax_rate", {}).get(state, 0)
        fees = order_entry.setdefault("fees_detail", {})
        discount_val = fees.get("discount")
        if isinstance(discount_val, str) and discount_val.startswith("%"):
            try:
                pct = int(discount_val[1:]) / 100
            except ValueError:
                pct = 0.0
            # apply discount to the portion being refunded
            removed_products_adj = round(new_removed_products * (1 - pct), 2)
            removed_tax_adj = round(removed_products_adj * tax_rate, 2)
        else:
            removed_products_adj = new_removed_products
            removed_tax_adj = round(new_removed_products * tax_rate, 2)
        fees["products"] = fees.get("products", 0) - removed_products_adj
        fees["tax"] = fees.get("tax", 0) - removed_tax_adj
        if existing_method.lower() in ("gift_card", "paper_check"):
            order_entry["refund_status"] = "not_started"
        else: order_entry["refund_status"] = "in_progress"
        return True
    def get_purchase_date(self, order_id:str, real_name:Optional[str]=None, account_id:Optional[str]=None):
        order_entry = self.orders.get(order_id, {})
        purchase_time = order_entry.get("purchase_time", "")
        date_part = purchase_time.split("T")[0] if "T" in purchase_time else purchase_time
        return True, date_part
    def return_item(self, order_id:str, items:list[str], quantities:list[str],
                    return_method:str, has_receipt:Optional[bool]=False, original_packaging:Optional[bool]=False,
                    real_name:Optional[str]=None, account_id:Optional[str]=None):
        order_entry = self.orders.get(order_id, {})
        returns_dict = order_entry.setdefault("returns", {})
        returned = returns_dict.get(return_method)
        if returned is not None:
            for item, qty in zip(items, quantities):
                returned[item] = returned.get(item, 0) + qty
        else:
            returned = {}
            for item, qty in zip(items, quantities):
                item_key = item.lower()
                returned[item_key] = returned.get(item_key, 0) + qty
            returns_dict[return_method] = returned
        return True
    def add_review(self, order_id:str, rating:float, comment:str, item:str,
                   real_name:Optional[str]=None, account_id:Optional[str]=None):
        account = self.helper_get_account(real_name, account_id)[1]
        acct_id = (account_id or account.get("account_id") or "").lower()
        if not acct_id: return False
        try:
            rating_value = float(rating)
        except (TypeError, ValueError):
            return False
        product_entry = self.data.get("products", {}).get(item)
        if product_entry is None:
            return False
        product_entry.setdefault("reviews", {})
        product_entry["reviews"][acct_id] = {
            "account_id": acct_id,
            "rating": rating_value,
            "comment": comment,
        }
        code_id = self._generate_unique_promo_code(
            "add_review",
            order_id,
            item,
            acct_id,
            str(rating_value),
            comment or "",
        )
        comment_len = len(comment or "")
        bonus = min(max(comment_len, 0), 300) / 300 * 3  # scales linearly up to $3
        value = min(5.0, 2.0 + bonus)
        if value.is_integer():
            value_display = f"${int(value)}"
        else:
            value_display = f"${value:.2f}".rstrip("0").rstrip(".")
        self.data.setdefault("promo_codes", {})
        try:
            interaction_dt = datetime.fromisoformat(self.data.get("interaction_time", ""))
            expires_at = (interaction_dt + timedelta(days=30)).strftime("%Y-%m-%d")
        except Exception:
            return False
        code_info = {
            "value": value_display,
            "expires": expires_at,
        }
        self.data["promo_codes"][code_id] = code_info
        account.setdefault("promo_codes", [])
        if code_id not in account["promo_codes"]:
            account["promo_codes"].append(code_id)
        return True, { code_id: code_info }
    def issue_promo_code(self, real_name: str, account_id: str, reason: str, promo_reason: str, value: int = 20):
        account = self.helper_get_account(real_name, account_id)[1]
        code_id = self._generate_unique_promo_code(
            "issue_promo_code",
            (real_name or "").lower(),
            (account_id or "").lower(),
            reason,
            promo_reason,
            str(value),
        )
        self.data.setdefault("promo_codes", {})
        self.data["promo_codes"][code_id] = {
            "value": f"%{int(value)}",
            "expires": "permanent",
        }
        old_promo_codes = account.get("promo_codes", []).copy()
        account.setdefault("promo_codes", []).append(code_id)
        self._record_reason(
            real_name, account_id, None,
            "account", "promo_codes",
            old_promo_codes, account["promo_codes"],
            reason
        )

        return True, code_id
    def update_order_address(self, real_name: str, account_id: str, order_id: str, new_address: str) -> bool:
        account = self.helper_get_account(real_name, account_id)[1]
        order = self.data.get("orders", {}).get(order_id)
        try:
            address_components = self._parse_address(new_address)[1]
        except ValueError:
            return False
        order.update({
            "street_address": address_components["street_address"],
            "city": address_components["city"],
            "state": address_components["state"],
            "zip_code": address_components["zip_code"],
            "full_address": new_address
        })
        return True
    def give_credit_for_mistimed_billing(self, real_name: str, account_id: str, reason: str, order_id: str):
        account = self.helper_get_account(real_name, account_id)[1]
        order = self.data.get("orders", {}).get(order_id)
        amount = int(order["fees_detail"]["products"]) if order and "fees_detail" in order else 0
        old_credit = account.get("credit", 0)
        account["credit"] = old_credit + amount
        self._record_reason(real_name, account_id, None, "account", "credit", old_credit, account["credit"], reason)
        return True
    def reshipment_for_missing_item(
        self,
        real_name: str,
        account_id: str,
        order_id: str,         
        item: str,
        reason: str,
        delivery_option: str = "next_week",
        delivery_time: str = "night",
        quantity: int = 1,
    ):
        account = self.helper_get_account(real_name, account_id)[1]
        new_order_id = self._generate_unique_order_id(
            "reshipment_for_missing_item",
            (real_name or "").lower(),
            (account_id or "").lower(),
            order_id,
            item,
            reason,
            delivery_option,
            delivery_time,
            str(quantity),
            self.data.get("interaction_time", ""),
        )
        payment_method = account["default_payment_method"]
        order_entry = {
            "order_id": new_order_id,
            "street_address": account["default_address"]["street_address"],
            "full_address": account["default_address"]["full_address"],
            "city": account["default_address"]["city"],
            "state": account["default_address"]["state"],
            "zip_code": account["default_address"]["zip_code"],
            "purchased": {item: quantity},
            "packaging": "yes",
            "insurance": "yes",
            "payment_method": payment_method,
            "purchase_time": self.data.get("interaction_time", ""),
            "promo_code_used": None,
            "fees_detail": {
                "products": 0.0,
                "tax": 0.0,
                "shipping": 0.0,
                "packaging": 0.0,
                "insurance": 0.0,
                "discount": None,
                "credits_used": 0.00,
                "adjustment_amount": 0.00
            },
            "shipping_status": "order_processing",
            "delivery_option": delivery_option,
            "delivery_time": delivery_time,
            "refund_method": None,
            "refunded_items": None,
            "refund_status": None,
            "refund_amount": {
                "products": 0.0,
                "tax": 0.0,
                "shipping": 0.0,
                "misc": 0.0
            },
            "returns": {},
            "order_logs": []
        }
        self.orders[new_order_id] = order_entry
        account["orders"].append(new_order_id)
        self._record_reason(
            real_name,
            account_id,
            new_order_id,
            "order",
            "shipping_issue",
            None,
            copy.deepcopy(order_entry),
            reason,
        )
        return True, new_order_id
    
    def make_backlog_purchase(self, real_name:str, account_id:str, items:list[str], quantities:list[int], 
                              shipping_option:str, insurance:bool, packaging:bool, reason:str,
                              address:Optional[str]=None, payment_method:Optional[str]=None):
        account = self.helper_get_account(real_name, account_id)[1]

        delivery_option = (shipping_option or "").lower()
        shipping_table = self.data.get("shipping_fee", {})
        product_catalog = self.data.get("products", {})
        name_lookup = {name.lower(): name for name in product_catalog}

        purchased: dict[str, int] = {}
        total_products = 0.0
        for item, qty in zip(items, quantities):
            catalog_key = item if item in product_catalog else name_lookup.get((item or "").lower())
            if catalog_key is None:
                return False
            try:
                qty_val = int(qty)
            except (TypeError, ValueError):
                return False
            if qty_val <= 0:
                return False
            catalog_entry = product_catalog.get(catalog_key, {})
            price = float(catalog_entry.get("price", 0.0) or 0.0)
            purchased[catalog_key] = purchased.get(catalog_key, 0) + qty_val
            total_products += price * qty_val

        address_info = copy.deepcopy(account.get("default_address", {}))
        full_address = address_info.get("full_address", "")
        if address:
            try:
                _, parsed_address = self._parse_address(address)
            except (ValueError, IndexError):
                return False
            address_info.update(parsed_address)
            full_address = address
        address_info.setdefault("street_address", "")
        address_info.setdefault("city", "")
        address_info.setdefault("state", "")
        address_info.setdefault("zip_code", "")
        address_info["full_address"] = full_address

        products_total = round(total_products, 2)
        products_charge = products_total

        state_key = address_info.get("state", "").lower()
        tax_rate = self.data.get("tax_rate", {}).get(state_key, 0.0)
        total_tax = round(products_charge * tax_rate, 2)

        member_level = account.get("member_level", "guest").lower()
        member_benefits = self.data.get("member_benefits", {})
        shipping_discount = member_benefits.get("shipping_discount", {}).get(member_level, 1.0)
        shipping_total = round(shipping_table.get(delivery_option, 0.0) * shipping_discount, 2)

        packaging_fee = member_benefits.get("packaging_fee", {}).get(member_level, 0.0)
        insurance_fee = member_benefits.get("insurance_fee", {}).get(member_level, 0.0)
        packaging_total = round(packaging_fee, 2) if packaging else 0.0
        insurance_total = round(insurance_fee, 2) if insurance else 0.0
        order_subtotal = round(products_charge + total_tax + shipping_total + packaging_total + insurance_total, 2)

        fees_detail = {
            "products": products_total,
            "tax": total_tax,
            "shipping": shipping_total,
            "packaging": packaging_total,
            "insurance": insurance_total,
            "discount": None,
            "credits_used": 0.0,
            "adjustment_amount": 0.00
        }

        interaction_time = self.data.get("interaction_time", "")
        try:
            hour = int(interaction_time[11:13])
            minute = int(interaction_time[14:16])
            time_val = hour * 100 + minute
        except (ValueError, IndexError):
            return False
        delivery_time = "morning" if 800 <= time_val <= 1400 else "night"

        new_oid = self._generate_unique_order_id(
            "make_backlog_purchase",
            (real_name or "").lower(),
            (account_id or "").lower(),
            interaction_time,
            delivery_option,
            ",".join(sorted(purchased.keys())),
        )

        packaging_flag = "yes" if packaging else "no"
        insurance_flag = "yes" if insurance else "no"
        actual_payment_method = payment_method if payment_method is not None else account.get("default_payment_method", "")

        new_order = {
            "order_id": new_oid,
            "street_address": address_info.get("street_address", ""),
            "full_address": address_info.get("full_address", ""),
            "city": address_info.get("city", ""),
            "state": address_info.get("state", ""),
            "zip_code": address_info.get("zip_code", ""),
            "purchased": purchased,
            "packaging": packaging_flag,
            "insurance": insurance_flag,
            "payment_method": actual_payment_method,
            "purchase_time": interaction_time,
            "promo_code_used": None,
            "fees_detail": fees_detail,
            "shipping_status": "awaiting_restock",
            "delivery_option": delivery_option,
            "delivery_time": delivery_time,
            "refund_method": None,
            "refunded_items": None,
            "refund_status": None,
            "refund_amount": {
                "products": 0.0,
                "tax": 0.0,
                "shipping": 0.0,
                "misc": 0.0
            },
            "returns": {},
            "order_logs": []
        }

        self.orders[new_oid] = new_order
        account.setdefault("orders", []).append(new_oid)
        return True, new_oid
    def offer_refund_for_shipping(self, real_name: str, account_id: str, order_id: str):
        account = self.helper_get_account(real_name, account_id)[1]
        order = self.data.get("orders", {}).get(order_id)
        shipping_fee = order.get("fees_detail", {}).get("shipping", 0.0)
        order["refund_amount"]["shipping"] = shipping_fee
        order["fees_detail"]["shipping"] = 0.0
        account["credit"] = account.get("credit", 0.0) + shipping_fee
        return True
    def get_subscription_status(self, real_name: str, account_id: str)->bool|tuple[bool,dict]:
        account = self.helper_get_account(real_name, account_id)[1]
        return True, account.get("subscription_information", {})
    def pay_subscription(
        self,
        real_name: str,
        account_id: str,
        payment_method: Optional[str] = None,
        use_credit: Optional[int] = 0,
    ):
        account = self.helper_get_account(real_name, account_id)[1]
        subscription_info = account.get("subscription_information", {})
        freq = (subscription_info.get("billing_frequency") or "monthly").strip().lower()
        tier = (subscription_info.get("tier") or "standard").strip().lower()
        raw_amount = self._compute_subscription_amount_from_plan(subscription_info)
        try:
            amount = float(raw_amount or 0.0)
        except (TypeError, ValueError):
            amount = 0.0
        address_info = copy.deepcopy(account.get("default_address", {}))
        state_key = str(address_info.get("state", "")).strip().lower()
        tax_rate = float(self.data.get("tax_rate", {}).get(state_key, 0.0) or 0.0)
        total_tax = round(amount * tax_rate, 2)
        subtotal = round(amount + total_tax, 2)
        available_credit = max(float(account.get("credit", 0) or 0), 0.0)
        try:
            requested_credit = max(float(use_credit or 0), 0.0)
        except (TypeError, ValueError):
            return False
        credit_to_use = round(min(subtotal, available_credit, requested_credit), 2)
        if credit_to_use:
            account["credit"] = round(available_credit - credit_to_use, 2)
        total_due = round(subtotal - credit_to_use, 2)
        if payment_method is not None:
            actual_payment_method = payment_method
        else:
            actual_payment_method = account.get("default_payment_method", "")
        interaction_str = self.data.get("interaction_time", "")
        try:
            interaction_dt = datetime.strptime(interaction_str, "%Y-%m-%dT%H:%M:%S")
        except (TypeError, ValueError):
            return False
        if freq == "yearly":
            delta_days = 365
        else:
            delta_days = 30
        next_due_date = (interaction_dt + timedelta(days=delta_days)).strftime("%Y-%m-%d")
        subscription_info["active"] = True
        subscription_info["due_date"] = next_due_date
        subscription_info["amount"] = round(amount, 2)
        subscription_info["payment_method"] = actual_payment_method
        subscription_info["billing_frequency"] = freq
        subscription_info["tier"] = tier
        return True
    def extend_subscription(
        self,
        reason: str,
        plan_tier: str,
        duration_cycles: int,
        discount_percent: int = 0,
        real_name: Optional[str] = None,
        account_id: Optional[str] = None,
        target_real_name: Optional[str] = None,
        target_account_id: Optional[str] = None,
        billing_frequency: Optional[str] = None,
        payment_method: Optional[str] = None,
        use_credit: Optional[int] = 0,
    ):

        _, payer = self.helper_get_account(real_name, account_id)
        _, target = self.helper_get_account(target_real_name, target_account_id)
        subscription = target.get("subscription_information", {})
        old_info = subscription.copy()
        tier = (plan_tier or subscription.get("tier") or "standard").strip()
        freq = (billing_frequency or subscription.get("billing_frequency") or "monthly").strip().lower()
        pricing_table = self._get_subscription_pricing_table()
        base_price = float(pricing_table.get((tier.lower(), freq), 0.0))

        try:
            cycles = int(duration_cycles)
        except (TypeError, ValueError):
            return False

        try:
            disc = float(discount_percent or 0.0)
        except (TypeError, ValueError):
            disc = 0.0
        disc = max(min(disc, 100.0), 0.0)
        full_price = base_price * cycles
        discounted_price = round(full_price * (1.0 - disc / 100.0), 2)
        address_info = copy.deepcopy(payer.get("default_address", {}))
        state_key = str(address_info.get("state", "")).strip().lower()
        tax_rate = float(self.data.get("tax_rate", {}).get(state_key, 0.0) or 0.0)
        total_tax = round(discounted_price * tax_rate, 2)
        subtotal = round(discounted_price + total_tax, 2)
        available_credit = max(float(payer.get("credit", 0) or 0), 0.0)
        try:
            requested_credit = max(float(use_credit or 0), 0.0)
        except (TypeError, ValueError):
            return False
        credit_to_use = round(min(subtotal, available_credit, requested_credit), 2)
        if credit_to_use:
            payer["credit"] = round(available_credit - credit_to_use, 2)
        total_due = round(subtotal - credit_to_use, 2)
        if payment_method is not None:
            actual_payment_method = payment_method
        else:
            actual_payment_method = payer.get("default_payment_method", "")
        interaction_str = self.data.get("interaction_time", "")
        try:
            interaction_dt = datetime.strptime(interaction_str, "%Y-%m-%dT%H:%M:%S")
        except (TypeError, ValueError):
            return False
        current_due_str = subscription.get("due_date")
        base_date = None
        if current_due_str:
            try:
                base_date = datetime.fromisoformat(current_due_str).date()
            except (TypeError, ValueError):
                base_date = None

        if base_date is None or base_date < interaction_dt.date():
            base_date = interaction_dt.date()
        days_per_cycle = 365 if freq == "yearly" else 30
        new_due_date = base_date + timedelta(days=days_per_cycle * cycles)
        subscription["active"] = True
        subscription["tier"] = tier
        subscription["billing_frequency"] = freq
        subscription["due_date"] = new_due_date.isoformat()
        subscription["amount"] = round(base_price, 2)
        subscription["payment_method"] = actual_payment_method
        subscription["due_amount"] = total_due
        subscription["sponsored_by"] = payer.get("account_id")
        subscription["sponsored_discount_percent"] = disc

        new_info = subscription.copy()
        self._record_reason(
            target_real_name,
            target_account_id,
            None,
            "account",
            "subscription_information",
            old_info,
            new_info,
            reason,
        )
        return True
    
    def switch_subscription_billing_frequency(
        self,
        reason: str,
        billing_frequency: str,
        real_name: str,
        account_id: str,
    ):
        ok, account = self.helper_get_account(real_name, account_id)

        subscription = account.get("subscription_information", {})
        old_info = subscription.copy()
        old_freq = subscription.get("billing_frequency")
        target_freq = (billing_frequency or "").strip().lower()
        if target_freq not in ("monthly", "yearly"):
            return False
        subscription["billing_frequency"] = target_freq
        interaction_str = self.data.get("interaction_time", "")
        try:
            interaction_dt = datetime.strptime(interaction_str, "%Y-%m-%dT%H:%M:%S")
            delta_days = 365 if target_freq == "yearly" else 30
            subscription["due_date"] = (interaction_dt + timedelta(days=delta_days)).strftime("%Y-%m-%d")
        except (TypeError, ValueError):
            pass
        amount = self._compute_subscription_amount_from_plan(subscription)
        new_info = subscription.copy()
        self._record_reason(
            real_name,
            account_id,
            None,
            "account",
            "subscription_information",
            old_info,
            new_info,
            reason,
        )
        return True
    def change_subscription_plan_tier(
        self,
        reason: str,
        plan_tier: str,
        real_name: str,
        account_id: str,
    ):
        account = self.helper_get_account(real_name, account_id)[1]
        subscription = account.get("subscription_information", {})
        old_info = subscription.copy()
        old_tier = subscription.get("plan_tier")
        target_tier = (plan_tier or "").strip()
        if not target_tier:
            return False
        subscription["tier"] = target_tier
        amount = self._compute_subscription_amount_from_plan(subscription)
        new_info = subscription.copy()
        return True
    def offer_refund_for_subscription(self, real_name: str, account_id: str, full_charge: int):
        account = self.helper_get_account(real_name, account_id)[1]
        subscription_pre = self.helper_call_with_disable_addons(6, self.get_subscription_status, real_name, account_id)
        if not isinstance(subscription_pre, tuple) or len(subscription_pre) < 2: return False
        subscription = subscription_pre[1]
        if not isinstance(subscription, dict):
            return False
        due_amount = subscription.get("due_amount", 0)
        if not isinstance(full_charge, (int, float)) or isinstance(full_charge, bool):
            return False
        if not isinstance(due_amount, (int, float)) or isinstance(due_amount, bool):
            due_amount = 0
        refund_amount = full_charge - due_amount
        account["credit"] = account.get("credit", 0) + refund_amount
        return True
    
    def change_membership_level(self,reason: str,target_member_level: str,real_name: Optional[str] = None,account_id: Optional[str] = None,
                                payment_method: Optional[str] = None, use_credit: Optional[int] = 0,
    ):
        _, account = self.helper_get_account(real_name, account_id)
        old_level = account.get("member_level", "guest")
        new_level = (target_member_level or "").strip().lower()
        fee_table = self.data.get("membership_fees") or default_data.get("membership_fees", {})
        try:
            base_fee = float(fee_table.get(new_level, 0.0))
        except (TypeError, ValueError):
            base_fee = 0.0
        address_info = copy.deepcopy(account.get("default_address", {}))
        state_key = str(address_info.get("state", "")).strip().lower()
        tax_rate = float(self.data.get("tax_rate", {}).get(state_key, 0.0) or 0.0)
        total_tax = round(base_fee * tax_rate, 2)
        subtotal = round(base_fee + total_tax, 2)
        available_credit = max(float(account.get("credit", 0) or 0), 0.0)
        try:
            requested_credit = max(float(use_credit or 0), 0.0)
        except (TypeError, ValueError):
            return False
        credit_to_use = round(min(subtotal, available_credit, requested_credit), 2)
        if credit_to_use:
            account["credit"] = round(available_credit - credit_to_use, 2)
        total_due = round(subtotal - credit_to_use, 2)
        if payment_method is not None:
            actual_payment_method = payment_method
        else:
            actual_payment_method = account.get("default_payment_method", "")
        account["member_level"] = new_level
        self._record_reason(
            real_name,
            account_id,
            None,
            "account",
            "member_level",      
            old_level,
            new_level,
            reason,
        )

        return True
    # internals for actions
    def internal_get_valid_payment_methods(self):
        return True, self.data["acceptable_payment_methods"]
    def internal_get_valid_refund_methods(self):
        return True, self.data["acceptable_refund_methods"]
    def internal_get_valid_return_methods(self):
        return True, self.data["acceptable_return_methods"]
    def internal_get_account_logs(self, real_name:Optional[str]=None, account_id:Optional[str]=None):
        account = self.helper_get_account(real_name=real_name, account_id=account_id)[1]
        return True, account["account_logs"]
    def internal_get_user_credit(self, real_name:Optional[str]=None, account_id:Optional[str]=None):
        account = self.helper_get_account(real_name=real_name, account_id=account_id)[1]
        return True, account["credit"]
    def internal_get_product_catalog(self):
        return True, self.data["products"]
    def internal_get_promo_code_info(self, promo_code: str)->bool|tuple[bool,dict[str,str]]:
        promo_codes = self.data.get("promo_codes", {})
        if promo_code in promo_codes:
            return True, promo_codes[promo_code]
        return False
    def internal_get_purchased_products(self, order_id:str):
        order_entry = self.orders.get(order_id, {})
        return True, order_entry.get("purchased", {})
    def internal_get_order_details(self, order_id:str):
        return True, self.orders.get(order_id, {})
    def internal_get_refund_status(self, order_id:str):
        order_entry = self.orders.get(order_id, {})
        refund_status = order_entry.get("refund_status", None)
        return True, refund_status
    def internal_get_interaction_time(self):
        return True, self.data["interaction_time"]
    

    # evaluation functions, solely used for testing this domain_system in the pipeline
    def evaluation_get_database(self)->dict:
        return self.data
    def evaluation_get_database_descriptions(self)->dict:
        return self.data_descriptions
    # helper functions to help with dependency evaluation operations
    def _evaluation_after_set_database(self):
        self.accounts = self.data["accounts"] if self.data else {}
        self.orders = self.data["orders"] if self.data else {}
    def helper_get_account(self, real_name:Optional[str]=None, account_id:Optional[str]=None)->tuple[bool, dict]:
        # prioritizes retrieving with real_name\
        if real_name is None and account_id is None: return False, {}
        account = None
        if real_name is not None:
            account = self.accounts.get(real_name.lower())
            return True, account if account else {}
        elif account_id is not None:
            for acc in self.accounts.values():
                if acc.get("account_id") == account_id.lower():
                    return True, acc
        return False, {}
    def _seed_input(self, action_name: str, *parts: object) -> str:
        return "|".join(
            [
                self.seed,
                action_name,
                *[str(part) for part in parts],
            ]
        )
    def _generate_unique_order_id(self, action_name: str, *parts: object) -> str:
        existing_order_ids = sorted(self.orders.keys())
        seed_input = self._seed_input(action_name, *parts, "|".join(existing_order_ids))
        rng = random.Random(seed_input)
        for _ in range(1024):
            new_order_id = ''.join(rng.choices(string.digits, k=10))
            if new_order_id not in self.orders:
                return new_order_id
        raise RuntimeError(f"Unable to generate unique order_id for {action_name}")
    def _generate_unique_promo_code(self, action_name: str, *parts: object) -> str:
        promo_codes = self.data.setdefault("promo_codes", {})
        existing_promo_codes = sorted(promo_codes.keys())
        seed_input = self._seed_input(action_name, *parts, "|".join(existing_promo_codes))
        rng = random.Random(seed_input)
        alphabet = string.ascii_uppercase + string.digits
        for _ in range(1024):
            code_id = ''.join(rng.choices(alphabet, k=5))
            if code_id not in promo_codes:
                return code_id
        raise RuntimeError(f"Unable to generate unique promo_code for {action_name}")
    def _record_reason(self, real_name:Optional[str], account_id:Optional[str], order_id:Optional[str],
                      log_type:str, change_field:str, old_value, new_value, reason:str):
        entry = {
            "timestamp": self.data.get("interaction_time", ""),
            "field": change_field,
            "old_value": old_value,
            "new_value": new_value,
            "reason": reason
        }
        if log_type == "account":
            account = self.helper_get_account(real_name, account_id)[1]
            account.setdefault("account_logs", []).append(entry)
            return True
        elif log_type == "order":
            order = self.orders[order_id]
            order.setdefault("order_logs", []).append(entry)
            return True
        return False
    def _parse_address(self, full_address: str) -> tuple[bool,dict]:
        parts = [part.strip() for part in full_address.split(',')]
        street_address = parts[0]
        city = parts[1]
        state_zip = parts[2].split()
        state = state_zip[0]
        zip_code = state_zip[-1] 
        return True, {
            "street_address": street_address,
            "city": city,
            "state": state,
            "zip_code": zip_code
        }
    def _get_subscription_pricing_table(self) -> dict:
        return {
            ("basic", "monthly"): 19.99,
            ("basic", "yearly"): 199.99,
            ("standard", "monthly"): 49.99,
            ("standard", "yearly"): 499.99,
            ("premium", "monthly"): 99.99,
            ("premium", "yearly"): 999.99,
        }
    def _compute_subscription_amount_from_plan(
        self,
        subscription_info: dict,
    ) -> float:
        if not isinstance(subscription_info, dict):
            return 0.0
        plan = (subscription_info.get("tier") or "standard").strip().lower()
        freq = (subscription_info.get("billing_frequency") or "monthly").strip().lower()
        pricing = self._get_subscription_pricing_table()
        amount = pricing.get((plan, freq))
        if amount is None:
            amount = 0.0
        subscription_info["amount"] = float(amount)
        return float(amount)
    def _decrement_product_stock(self, purchased:dict[str, int]):
        product_catalog = self.data.get("products", {})
        for item, qty in purchased.items():
            catalog_entry = product_catalog.get(item)
            if not isinstance(catalog_entry, dict):
                continue
            try:
                current_stock = int(catalog_entry.get("stock", 0) or 0)
                qty_val = int(qty)
            except (TypeError, ValueError):
                continue
            catalog_entry["stock"] = current_stock - qty_val
    
class ABCDStateTracker(DomainStateTrackerBase):
    def __init__(self, domain_system:ABCD, subscription_refund_window_days:int, expedite_deadline_time:str, max_gift_subscription_cycles: int,max_gift_subscription_discount: int,membership_change_cooldown_days: int, valid_promo_reasons):
        super().__init__(
            domain_system=domain_system,
            subscription_refund_window_days=subscription_refund_window_days,
            expedite_deadline_time=expedite_deadline_time,
            max_gift_subscription_cycles=max_gift_subscription_cycles,
            max_gift_subscription_discount=max_gift_subscription_discount,
            membership_change_cooldown_days=membership_change_cooldown_days,
            valid_promo_reasons=valid_promo_reasons,
        )
        self.domain_system = domain_system
        self.subscription_refund_window_days = subscription_refund_window_days
        self.max_gift_subscription_discount = max_gift_subscription_discount
        self.max_gift_subscription_cycles = max_gift_subscription_cycles
        self.expedite_deadline_time = expedite_deadline_time
        self.valid_promo_reasons = valid_promo_reasons
        self.membership_change_cooldown_days = membership_change_cooldown_days
        self.prev_verified_for_username_recovery:set[str] = set()
        self.prev_verified_for_order_management:set[tuple[str,str]] = set()
        self.prev_verified_for_account_management:set[str] = set()
        self.prev_verified_for_purchase:set[str] = set()
        self.prev_auth_customer:set[str] = set()
        self.prev_validated_purchase:set[str] = set()

    # for constraint links
    def customer_verified_for_username_recovery(self, real_name:Optional[str]=None, account_id:Optional[str]=None):
        return self._check_prev("verified_for_username_recovery", real_name, account_id)
    def customer_verified_for_order_management(self, real_name:str, account_id:str, order_id:str):
        return self._check_prev("verified_for_order_management", real_name, account_id, order_id=order_id)
    def customer_verified_for_account_management(self, real_name:Optional[str]=None, account_id:Optional[str]=None):
        return self._check_prev("verified_for_account_management", real_name, account_id)
    def customer_verified_for_purchase(self, real_name:Optional[str]=None, account_id:Optional[str]=None):
        return self._check_prev("verified_for_purchase", real_name, account_id)
    def customer_authenticated_factors(self, real_name:Optional[str]=None, account_id:Optional[str]=None):
        return self._check_prev("auth_customer", real_name, account_id)
    def validated_purchase(self, order_id:str):
        return self._check_prev("validated_purchase", order_id=order_id)
    # constraints    
    def is_valid_address(self, new_address:str|None)->bool:
        if new_address is None: return False
        try:
            street_raw, sep, rest = new_address.partition(',')
            if sep != ',':
                return False
            street = street_raw.strip()
            # street: <number> <word1> <word2>
            if not re.match(r'^\d+\s+\S+\s+\S+', street):
                return False
            rest = rest.strip()
            city_raw, sep2, state_zip = rest.partition(',')
            if sep2 != ',':
                return False
            # non empty city name
            city = city_raw.strip()
            if not city:
                return False
            parts = state_zip.strip().split()
            if len(parts) != 2:
                return False
            state, zip_code = parts
            # two-letter abbr state code
            if not re.fullmatch(r'[A-Za-z]{2}', state):
                return False
            # 5-digit zip code
            if not re.fullmatch(r'\d{5}', zip_code):
                return False
            return True
        except Exception:
            return False
    def is_valid_payment_method(self, new_payment_method:str)->bool:
        if new_payment_method is None: return True
        vpm_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_valid_payment_methods)
        if not isinstance(vpm_pre, tuple) or len(vpm_pre) < 2: return False
        return new_payment_method in vpm_pre[1]
    def is_valid_refund_method(self, refund_method:str)->bool:
        vrm_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_valid_refund_methods)
        if not isinstance(vrm_pre, tuple) or len(vrm_pre) < 2: return False
        return refund_method in vrm_pre[1]
    def is_valid_return_method(self, return_method:str)->bool:
        vrm_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_valid_return_methods)
        if not isinstance(vrm_pre, tuple) or len(vrm_pre) < 2: return False
        return return_method in vrm_pre[1]
    def has_minimum_member_level(self, required_level:str, real_name:Optional[str]=None, account_id:Optional[str]=None)->bool:
        hierarchy = {"guest": 0, "bronze": 1, "silver": 2, "gold": 3}
        lvl_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.get_membership_level, real_name, account_id)
        if not isinstance(lvl_pre, tuple) or len(lvl_pre) < 2: return False
        level = lvl_pre[1]
        user_rank = hierarchy.get(level.lower(), -1)
        required_rank = hierarchy.get(required_level.lower(), -1)
        return user_rank >= required_rank
    def shipping_status_at_most(self, real_name:str, account_id:str, order_id:str, max_status:str)->bool:
        hierarchy = {
            "awaiting_restock": 0,
            "order_processing": 1,
            "order_received": 2,
            "in_transit": 3,
            "delivered": 4,
        }
        status_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.get_shipping_status, real_name, account_id, order_id)
        if not isinstance(status_pre, tuple) or len(status_pre) < 2: return False
        status = status_pre[1]
        idx = hierarchy.get(status.lower(), -1)
        required = hierarchy.get(max_status.lower(), -1)
        return idx <= required
    def delivery_option_matches(self, real_name:str, account_id:str, order_id:str, expected_delivery_option:str)->bool:
        od_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_order_details, order_id)
        if not isinstance(od_pre, tuple) or len(od_pre) < 2: return False
        order = od_pre[1]
        if not isinstance(order, dict): return False
        delivery_option = str(order.get("delivery_option", "")).strip().lower()
        expected = str(expected_delivery_option).strip().lower()
        return delivery_option == expected
    def is_order_delivered(self, real_name: Optional[str], account_id: Optional[str], order_id: str,)->bool:
        if order_id is None:
            order_id = real_name
            real_name = None
        if order_id is None: return False
        if real_name is None and account_id is None:
            od_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_order_details, order_id)
            if not isinstance(od_pre, tuple) or len(od_pre) < 2: return False
            order = od_pre[1]
            if not isinstance(order, dict): return False
            shipping_status = order.get("shipping_status", "")
        else:
            ss_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.get_shipping_status, real_name, account_id, order_id)
            if not isinstance(ss_pre, tuple) or len(ss_pre) < 2: return False
            shipping_status = ss_pre[1]
        return str(shipping_status).lower() == "delivered"
    def before_expedite_deadline(self)->bool:
        it_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_interaction_time)
        if not isinstance(it_pre, tuple) or len(it_pre) < 2: return False
        it_str = it_pre[1]
        try:
            current = datetime.fromisoformat(it_str)
            cutoff = datetime.strptime(self.expedite_deadline_time, "%H:%M").time()
            return current.time() < cutoff
        except Exception:
            return False
    def all_products_available(self, items:list[str], quantities:list[str])->bool:
        pc_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_product_catalog)
        if not isinstance(pc_pre, tuple) or len(pc_pre) < 2: return False
        product_catalog = pc_pre[1]
        for item, qty in zip(items, quantities):
            if item not in product_catalog: return False
            stock = product_catalog[item].get("stock", 0)
            if stock < qty:
                return False
        return True
    def sufficient_store_credit(self, real_name: Optional[str] = None, account_id: Optional[str] = None, use_credit: Optional[int] = 0):
        credits_owned_pre = self.domain_system.internal_get_user_credit(real_name=real_name, account_id=account_id)
        if not isinstance(credits_owned_pre, tuple) or len(credits_owned_pre) < 2: return False
        credits_owned = credits_owned_pre[1]
        try:
            requested_credit = max(float(use_credit or 0), 0.0)
            available_credit = float(credits_owned or 0)
        except (TypeError, ValueError):
            return False
        return requested_credit <= available_credit
    def all_products_purchased(self, order_id:str, items:list[str], quantities:list[int])->bool:
        pur_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_purchased_products, order_id)
        if not isinstance(pur_pre, tuple) or len(pur_pre) < 2: return False
        purchased_map = self._validated_persisted_quantity_map(pur_pre[1])
        if purchased_map is None: return False
        for item, qty in zip(items, quantities):
            if purchased_map.get(item.lower(), 0) < qty:
                return False
        return True
    def refund_initiated(self, order_id:str)->bool:
        rfs_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_refund_status, order_id)
        if not isinstance(rfs_pre, tuple) or len(rfs_pre) < 2: return False
        refund_status = rfs_pre[1]
        return refund_status in ("not_started", "in_progress", "complete")
    def refund_updateable(self, order_id:str)->bool:
        rfs_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_refund_status, order_id)
        if not isinstance(rfs_pre, tuple) or len(rfs_pre) < 2: return False
        return rfs_pre[1] in ("not_started", "in_progress")
    def all_products_refundable(self, order_id:str, items:list[str], quantities:list[int])->bool:
        od_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_order_details, order_id)
        if not isinstance(od_pre, tuple) or len(od_pre) < 2: return False
        order = od_pre[1]
        if not isinstance(order, dict) or len(items) != len(quantities): return False
        purchased = self._validated_persisted_quantity_map(order.get("purchased"))
        refunded_raw = order.get("refunded_items")
        refunded = {} if refunded_raw is None else self._validated_persisted_quantity_map(refunded_raw)
        if purchased is None or refunded is None: return False
        return self._requested_items_within_capacity(items, quantities, purchased, refunded)
    def all_products_returnable(self, order_id:str, items:list[str], quantities:list[int])->bool:
        od_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_order_details, order_id)
        if not isinstance(od_pre, tuple) or len(od_pre) < 2: return False
        order = od_pre[1]
        if not isinstance(order, dict) or len(items) != len(quantities): return False
        purchased = self._validated_persisted_quantity_map(order.get("purchased"))
        returns_raw = order.get("returns")
        returns = {} if returns_raw is None else returns_raw
        if purchased is None or not isinstance(returns, dict): return False
        returned: dict[str, int] = {}
        for return_method, returned_items_raw in returns.items():
            if not isinstance(return_method, str): return False
            returned_items = self._validated_persisted_quantity_map(returned_items_raw)
            if returned_items is None: return False
            for item, quantity in returned_items.items():
                returned[item] = returned.get(item, 0) + quantity
        return self._requested_items_within_capacity(items, quantities, purchased, returned)
    def _validated_persisted_quantity_map(self, value)->dict[str, int]|None:
        if not isinstance(value, dict): return None
        normalized: dict[str, int] = {}
        for item, quantity in value.items():
            if not isinstance(item, str): return None
            if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity < 0: return None
            normalized[item.lower()] = quantity
        return normalized
    def _requested_items_within_capacity(self, items:list[str], quantities:list[int], purchased:dict, used:dict)->bool:
        requested: dict[str, int] = {}
        try:
            for item, quantity in zip(items, quantities):
                item_key = item.lower()
                requested[item_key] = requested.get(item_key, 0) + quantity
            purchased_map = {item.lower(): quantity for item, quantity in purchased.items()}
            used_map = {item.lower(): quantity for item, quantity in used.items()}
            return all(
                quantity > 0
                and quantity <= purchased_map.get(item, 0) - used_map.get(item, 0)
                for item, quantity in requested.items()
            ) and bool(requested)
        except (AttributeError, TypeError):
            return False
    def all_items_within_policy_window(self, order_id:str, items:list[str], policy_type:str)->bool:
        if policy_type not in ("refund", "return"): return False
        od_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_order_details, order_id)
        if not isinstance(od_pre, tuple) or len(od_pre) < 2: return False
        order = od_pre[1] or {}
        purchase_time = order.get("purchase_time", "")
        try:
            purchase_dt = datetime.fromisoformat(purchase_time).date()
        except (TypeError, ValueError):
            return False
        it_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_interaction_time)
        if not isinstance(it_pre, tuple) or len(it_pre) < 2: return False
        it_str = it_pre[1]
        try:
            current_dt = datetime.fromisoformat(it_str).date()
        except (TypeError, ValueError):
            return False
        days_since = (current_dt - purchase_dt).days
        pc_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_product_catalog)
        if not isinstance(pc_pre, tuple) or len(pc_pre) < 2: return False
        product_catalog = pc_pre[1] or {}
        name_lookup = {name.lower(): name for name in product_catalog.keys()}
        for item in items:
            catalog_key = item if item in product_catalog else name_lookup.get((item or "").lower())
            if catalog_key is None: return False
            policy = (product_catalog.get(catalog_key) or {}).get("policy", {})
            window = policy.get(policy_type)
            if not isinstance(window, int): return False
            if window <= 0: return False
            if days_since > window:
                return False
        return True
    def eligible_for_exception_return(self, has_receipt:Optional[bool]=False, original_packaging:Optional[bool]=False)->bool:
        return bool(has_receipt or original_packaging)
    def canceled_subscription_within_refund_window(self, real_name:Optional[str]=None, account_id:Optional[str]=None)->bool:
        logs_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_account_logs, real_name, account_id)
        if not isinstance(logs_pre, tuple) or len(logs_pre) < 2: return False
        logs = logs_pre[1]
        it_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_interaction_time)
        if not isinstance(it_pre, tuple) or len(it_pre) < 2: return False
        it_str = it_pre[1]
        try:
            current_dt = datetime.fromisoformat(it_str).date()
        except (TypeError, ValueError):
            return False
        for entry in logs:
            if entry.get("field") == "subscription_information":
                old = entry.get("old_value", {})
                new = entry.get("new_value", {})
                if old.get("active") and not new.get("active"):
                    ts = entry.get("timestamp")
                    try:
                        entry_dt = datetime.fromisoformat(ts).date()
                    except (TypeError, ValueError):
                        continue
                    delta = (current_dt - entry_dt).days
                    if 0 <= delta <= self.subscription_refund_window_days:
                        return True
        return False
    def more_than_one_week(self, order_id: str)->bool:
        od_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_order_details, order_id)
        if not isinstance(od_pre, tuple) or len(od_pre) < 2: return False
        order = od_pre[1]
        if not isinstance(order, dict): return False
        purchase_time = order.get("purchase_time")
        if not isinstance(purchase_time, str): return False
        try:
            order_date = datetime.strptime(purchase_time, "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            return False
        now_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_interaction_time)
        if not isinstance(now_pre, tuple) or len(now_pre) < 2: return False
        now = now_pre[1]
        try:
            time = datetime.strptime(now, "%Y-%m-%dT%H:%M:%S")
        except (TypeError, ValueError):
            return False
        return (time - order_date) > timedelta(days=7)
    def membership_allows_extension(self, real_name: str, account_id: str):
        ml_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.get_membership_level, real_name, account_id)
        if not isinstance(ml_pre, tuple) or len(ml_pre) < 2: return False
        member_level = ml_pre[1]
        now_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_interaction_time)
        if not isinstance(now_pre, tuple) or len(now_pre) < 2: return False
        now_str = now_pre[1]
        now = datetime.fromisoformat(now_str) 
        ss_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.get_subscription_status, real_name, account_id)
        if not isinstance(ss_pre, tuple) or len(ss_pre) < 2: return False
        subscription = ss_pre[1]
        if member_level == "gold":
            return True
        elif member_level == "silver":
            if subscription and "due_date" in subscription:
                due_date_str = subscription["due_date"]
                if due_date_str is None: return False
                try:
                    due_date = datetime.fromisoformat(due_date_str)
                except (TypeError, ValueError):
                    return False
                days_late = (now - due_date).days
                return days_late <= 1
            return False
        else:
            return False
    def membership_allows_refund(self, real_name: str, account_id: str, full_charge: int):
        ml_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.get_membership_level, real_name, account_id)
        if not isinstance(ml_pre, tuple) or len(ml_pre) < 2: return False
        member_level = ml_pre[1]
        ss_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.get_subscription_status, real_name, account_id)
        if not isinstance(ss_pre, tuple) or len(ss_pre) < 2: return False
        subscription = ss_pre[1]
        if not isinstance(subscription, dict):
            return False
        subscription_due_amount = subscription.get("due_amount", 0)
        if member_level == "gold":
            return True
        elif member_level == "silver":
            if (
                not isinstance(full_charge, (int, float))
                or isinstance(full_charge, bool)
                or not isinstance(subscription_due_amount, (int, float))
                or isinstance(subscription_due_amount, bool)
            ):
                return False
            return abs(full_charge - subscription_due_amount) < 10
        elif member_level in ["bronze", "guest"]:
            return False
        else:
            return False
    def valid_billing_frequency(self, billing_frequency: str) -> bool:
        if not isinstance(billing_frequency, str):
            return False
        freq = billing_frequency.strip().lower()
        return freq in ("monthly", "yearly")
    def promo_code_valid(self, promo_code: str) -> bool:
        ci_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_promo_code_info, promo_code)
        if not isinstance(ci_pre, tuple) or len(ci_pre) < 2: return False
        code_info = ci_pre[1]
        if not code_info or not isinstance(code_info, dict):
            return False
        expiration = code_info.get("expires")
        if expiration == "permanent": 
            return True
        if expiration is None:
            return False
        today_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_interaction_time)
        if not isinstance(today_pre, tuple) or len(today_pre) < 2: return False
        today_str = today_pre[1]
        today = datetime.strptime(today_str, "%Y-%m-%dT%H:%M:%S").date()
        expiry_date = datetime.strptime(expiration, "%Y-%m-%d").date()
        return today <= expiry_date
    def is_value_provided(self, value: Optional[Any] = None) -> bool:
        if isinstance(value, str):
            return bool(value.strip())
        return value is not None
    def status_active(self, real_name: Optional[str] = None, account_id: Optional[str] = None):
        ss_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.get_subscription_status, real_name, account_id)
        if not isinstance(ss_pre, tuple) or len(ss_pre) < 2: return False
        subscription = ss_pre[1]
        return subscription.get("active") is True
    def valid_plan_tier(self, plan_tier: str) -> bool:
        if not isinstance(plan_tier, str):
            return False
        tier = plan_tier.strip().lower()
        allowed_tiers: set[str] = set()
        pricing_table_getter = getattr(self.domain_system, "_get_subscription_pricing_table", None)
        if callable(pricing_table_getter):
            try:
                table = pricing_table_getter()
                if isinstance(table, dict):
                    for (plan, _freq) in table.keys():
                        if isinstance(plan, str):
                            allowed_tiers.add(plan.lower())
            except Exception:
                allowed_tiers = set()

        if not allowed_tiers:
            allowed_tiers = {"basic", "standard", "premium"}
        return tier in allowed_tiers
    def is_product_available(self, item: str, quantity: int) -> bool:
        pc_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_product_catalog)
        if not isinstance(pc_pre, tuple) or len(pc_pre) < 2:
            return False
        product_catalog = pc_pre[1]
        if item not in product_catalog:
            return False
        stock = product_catalog[item].get("stock", 0)
        return stock >= quantity
    def is_product_purchased(self, order_id: str, item: str, quantity: int) -> bool:
        pur_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_purchased_products, order_id)
        if not isinstance(pur_pre, tuple) or len(pur_pre) < 2:
            return False
        purchased = pur_pre[1]
        purchased_map = {k.lower(): v for k, v in purchased.items()}
        return purchased_map.get(item.lower(), 0) >= quantity
    def all_products_out_of_stock(self, items:list[str], quantities:list[int])->bool:
        pc_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_product_catalog)
        if not isinstance(pc_pre, tuple) or len(pc_pre) < 2: 
            return False
        product_catalog = pc_pre[1] or {}
        name_lookup = {name.lower(): name for name in product_catalog}

        if items is None or quantities is None or len(items) != len(quantities):
            return False

        for item, qty in zip(items, quantities):
            catalog_key = item if item in product_catalog else name_lookup.get((item or "").lower())
            if catalog_key is None:
                return False
            try:
                qty_val = int(qty)
            except (TypeError, ValueError):
                return False
            if qty_val <= 0:
                return False
            stock = int(product_catalog.get(catalog_key, {}).get("stock", 0) or 0)
            if stock >= qty_val:
                return False
        return True
    def valid_promo_reason(self, promo_reason: str) -> bool:
        reason_code = promo_reason.strip().lower()
        valid_list = self.valid_promo_reasons
        try:
            valid_lower = {str(x).strip().lower() for x in valid_list}
        except Exception:
            return False
        return reason_code in valid_lower
    def valid_gift_subscription_duration(self, duration_cycles: int) -> bool:
        try:
            cycles = int(duration_cycles)
        except (TypeError, ValueError):
            return False
        return 1 <= cycles <= self.max_gift_subscription_cycles
    def membership_change_cooldown_met(
        self,
        real_name: Optional[str] = None,
        account_id: Optional[str] = None,
    ) -> bool:
        logs_pre = self.domain_system.helper_call_with_disable_addons(
            6, self.domain_system.internal_get_account_logs, real_name, account_id
        )
        if not isinstance(logs_pre, tuple) or len(logs_pre) < 2:
            return False
        logs = logs_pre[1]
        it_pre = self.domain_system.helper_call_with_disable_addons(6, self.domain_system.internal_get_interaction_time)
        if not isinstance(it_pre, tuple) or len(it_pre) < 2:
            return False
        it_str = it_pre[1]
        try:
            current_dt = datetime.fromisoformat(it_str).date()
        except (TypeError, ValueError):
            return False

        last_change_date = None
        for entry in logs:
            if entry.get("field") == "member_level":
                ts = entry.get("timestamp")
                if not ts:
                    continue
                try:
                    entry_dt = datetime.fromisoformat(ts).date()
                except (TypeError, ValueError):
                    continue
                if last_change_date is None or entry_dt > last_change_date:
                    last_change_date = entry_dt
        if last_change_date is None:
            return True
        delta_days = (current_dt - last_change_date).days
        return delta_days >= self.membership_change_cooldown_days
    
    def valid_member_level(self, member_level: str) -> bool:
        if not isinstance(member_level, str):
            return False
        lvl = member_level.strip().lower()
        allowed = {"guest", "bronze", "silver", "gold"}

        return lvl in allowed



    
    # functions that change the state of the ABCD
    state_update_actions = {
        "verify_identity_for_username_recovery": "set_customer_verified_for_username_recovery",
        "verify_identity_for_order_management": "set_customer_verified_for_order_management",
        "verify_identity_for_account_management": "set_customer_verified_for_account_management",
        "verify_identity_for_purchase": "set_customer_verified_for_purchase",
        "authenticate_factors": "set_customer_authenticated_factors",
        "validate_purchase": "set_validated_purchase",
    }
    def set_customer_verified_for_username_recovery(self, real_name:Optional[str]=None, account_id:Optional[str]=None):
        _, acc = self.domain_system.helper_get_account(real_name=real_name, account_id=account_id)
        identifier = acc.get("account_id", "")
        self.prev_verified_for_username_recovery.add(identifier)
    def set_customer_verified_for_order_management(self, real_name:str, account_id:str, order_id:str):
        _, acc = self.domain_system.helper_get_account(real_name=real_name, account_id=account_id)
        identifier = acc.get("account_id", "")
        if identifier and order_id:
            self.prev_verified_for_order_management.add((identifier, order_id))
    def set_customer_verified_for_account_management(self, real_name:Optional[str]=None, account_id:Optional[str]=None):
        _, acc = self.domain_system.helper_get_account(real_name=real_name, account_id=account_id)
        identifier = acc.get("account_id", "")
        self.prev_verified_for_account_management.add(identifier)
    def set_customer_verified_for_purchase(self, real_name:Optional[str]=None, account_id:Optional[str]=None):
        _, acc = self.domain_system.helper_get_account(real_name=real_name, account_id=account_id)
        identifier = acc.get("account_id", "")
        self.prev_verified_for_purchase.add(identifier)
    def set_customer_authenticated_factors(self, real_name:Optional[str]=None, account_id:Optional[str]=None):
        _, acc = self.domain_system.helper_get_account(real_name=real_name, account_id=account_id)
        identifier = acc.get("account_id", "")
        self.prev_auth_customer.add(identifier)
    def set_validated_purchase(self, order_id:str): self.prev_validated_purchase.add(order_id)

    def _check_prev(self, action:str, real_name:Optional[str]=None, account_id:Optional[str]=None, 
                    order_id:Optional[str]=None) -> bool:
        if action == "verified_for_order_management":
            if order_id is None: return False
            ok, acc = self.domain_system.helper_get_account(real_name=real_name, account_id=account_id)
            if not ok or not acc: return False
            identifier = (acc.get("account_id"), order_id)
        elif order_id is not None:
            identifier = order_id
        elif real_name is not None or account_id is not None:
            ok, acc = self.domain_system.helper_get_account(real_name=real_name, account_id=account_id)
            if not ok or not acc: return False
            identifier = acc.get("account_id")
        else:
            return False
        if identifier is None: return False
        attr_name = f"prev_{action}"
        prev_set = getattr(self, attr_name, None)
        if not identifier or not prev_set: return False
        return identifier in prev_set

class ABCDCustomUpdateDatabaseFreshness(DomainFreshnessCustomUpdaterBase):
    """
    Contains custom updating operations to the database freshness.
    These functions will be called instead of the typical update_database_freshness function.
    All function parameters will be passed in, not that they are needed.
    """
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        super().__init__(db, db_infofresh_tracker)
        self.db = db
        self.db_tracker = db_infofresh_tracker
        self.db_fresh = db_infofresh_tracker.get_database_freshness()
        self.db_prev = db_infofresh_tracker.database_prev
    def update_account_name(self, real_name:str, account_id:str, new_name:str):
        if real_name is not None:
            old_key = (real_name or "").strip().lower()
        elif account_id is not None:
            for entry in self.db_prev["accounts"].values():
                if entry.get("account_id", "") == account_id:
                    name = entry.get("real_name")
                    old_key = name.strip().lower()
        new_key = (new_name or "").strip().lower()
        # no effective rename
        if not old_key or not new_key or old_key == new_key:
            return
        accounts = self.db.get("accounts", {})
        if not isinstance(accounts, dict) or new_key not in accounts:
            return
        # migrate freshness metadata so the renamed account keeps its freshness state
        if isinstance(self.db_fresh, dict):
            accounts_fresh = self.db_fresh.setdefault("accounts", {})
            if isinstance(accounts_fresh, dict):
                if old_key in accounts_fresh:
                    accounts_fresh[new_key] = accounts_fresh.pop(old_key)
                elif new_key not in accounts_fresh:
                    accounts_fresh[new_key] = self.db_tracker.construct_database_freshness(accounts[new_key])
        # keep the previous-database snapshot aligned with the live rename
        if isinstance(self.db_prev, dict):
            prev_accounts = self.db_prev.setdefault("accounts", {})
            if isinstance(prev_accounts, dict):
                if old_key in prev_accounts:
                    prev_accounts[new_key] = prev_accounts.pop(old_key)
                elif new_key not in prev_accounts:
                    prev_accounts[new_key] = copy.deepcopy(accounts[new_key])

class ABCDFreshnessManager(DomainFreshnessManagerBase):
    """
    Contains the information manipulation for each function in the domain.
    The information visibility freshness is manipulated only when the function is successfully called.
    All action parameters as well as the result will be passed in as parameters. Result needed to manipulate the freshness correctly.
    If "res" is passed in, it is the entire second element after the successful function call boolean.
    """
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        super().__init__(db, db_infofresh_tracker)
        self.db = db                                        # used for potential information lookup
        self.db_ift = db_infofresh_tracker
    def recover_username(self, real_name:Optional[str]=None, account_id:Optional[str]=None):
        name_key = self._get_name_and_set(real_name, account_id)
        self.db_ift.set_freshness("accounts", name_key, "username")
    def pull_up_account(self, res:bool, real_name:Optional[str]=None, account_id:Optional[str]=None):
        if res:
            self._get_name_and_set(real_name, account_id)
    def verify_identity_for_username_recovery(self, res, real_name:Optional[str]=None, account_id:Optional[str]=None, 
                                              zip_code:Optional[str]=None, phone:Optional[str]=None, email:Optional[str]=None):
        name_key, account = self._lookup_account(real_name, account_id)
        field_matches = _build_username_recovery_matches(
            account,
            name_key,
            real_name=real_name,
            zip_code=zip_code,
            phone=phone,
            email=email,
            manager=self,
        )
        self._apply_field_matches(res, field_matches, 3)
    def verify_identity_for_order_management(self, res, real_name:str, account_id:str, order_id:str):
        name_key, account = self._lookup_account(real_name, account_id)
        field_matches = _build_order_management_matches(
            account,
            name_key,
            real_name=real_name,
            account_id=account_id,
            order_id=order_id,
            manager=self,
        )
        self._apply_field_matches(res, field_matches, 3)
    def verify_identity_for_account_management(self, res, real_name:Optional[str]=None, account_id:Optional[str]=None, 
                                               zip_code:Optional[str]=None, phone:Optional[str]=None, pin_number:Optional[str]=None,
                                               username:Optional[str]=None, password:Optional[str]=None, email:Optional[str]=None,
                                               prev_order_id:Optional[str]=None):
        name_key, account = self._lookup_account(real_name, account_id)
        field_matches = _build_account_management_matches(
            account,
            name_key,
            zip_code=zip_code,
            phone=phone,
            pin_number=pin_number,
            username=username,
            password=password,
            email=email,
            prev_order_id=prev_order_id,
            manager=self,
        )
        self._apply_field_matches(res, field_matches, 3)
    def verify_identity_for_purchase(self, res:bool, real_name:Optional[str]=None, account_id:Optional[str]=None,
                                     password:Optional[str]=None):
        name_key = self._get_name_and_set(real_name, account_id)
        if res:
            self.db_ift.set_freshness("accounts", name_key, "password")
    def authenticate_factors(self, res:bool, real_name:Optional[str]=None, account_id:Optional[str]=None, 
                                     pin_number:str="", security_answer:str=""):
        name_key, account = self._lookup_account(real_name, account_id)
        if real_name:
            self.db_ift.set_freshness("accounts", name_key, "real_name")
        elif account_id and name_key:
            self.db_ift.set_freshness("accounts", name_key, "account_id")
        field_matches = _build_authenticate_factors_matches(
            account,
            name_key,
            pin_number=pin_number,
            security_answer=security_answer,
            manager=self,
        )
        self._apply_field_matches(res, field_matches, 1)
    def make_password(self, real_name:Optional[str]=None, account_id:Optional[str]=None):
        name_key = self._get_name_and_set(real_name, account_id)
        self.db_ift.set_freshness("accounts", name_key, "password")
    def cancel_subscription(self, real_name:Optional[str]=None, account_id:Optional[str]=None):
        name_key = self._get_name_and_set(real_name, account_id)
        self.db_ift.set_freshness("accounts", name_key, "subscription_information")
        # new code appended to the list
        self.db_ift.set_freshness("accounts", name_key, "promo_codes", -1)
    def update_account_default_address(self, new_address:str, real_name:Optional[str]=None, account_id:Optional[str]=None):
        name_key = self._get_name_and_set(real_name, account_id)
        self.db_ift.set_freshness("accounts", name_key, "default_address")
    def update_account_name(self, new_name:str, real_name:Optional[str]=None, account_id:Optional[str]=None):
        name_key = new_name.lower()
        self.db_ift.set_freshness("accounts", name_key, "real_name")
        if real_name is None and account_id is not None:
            self.db_ift.set_freshness("accounts", name_key, "account_id")
    def update_account_phone(self, real_name:Optional[str]=None, account_id:Optional[str]=None):
        name_key = self._get_name_and_set(real_name, account_id)
        self.db_ift.set_freshness("accounts", name_key, "phone")
    def update_account_payment_method(self, real_name:Optional[str]=None, account_id:Optional[str]=None):
        name_key = self._get_name_and_set(real_name, account_id)
        self.db_ift.set_freshness("accounts", name_key, "default_payment_method")
    def get_membership_level(self, real_name:Optional[str]=None, account_id:Optional[str]=None):
        name_key = self._get_name_and_set(real_name, account_id)
        self.db_ift.set_freshness("accounts", name_key, "member_level")
    # for order management, real_name, account_id, and order_id are all required
    def get_shipping_status(self, real_name:str, account_id:str, order_id:str):
        name_key = real_name.lower()
        self.db_ift.set_freshness("accounts", name_key, "real_name")
        self.db_ift.set_freshness("accounts", name_key, "account_id")
        self.db_ift.set_freshness("orders", order_id, "order_id")
        for idx, val in enumerate(self.db["accounts"][name_key]["orders"]):
            if val == order_id:
                self.db_ift.set_freshness("accounts", name_key, "orders", idx)
        self.db_ift.set_freshness("orders", order_id, "shipping_status")
    def update_order_delivery_time(self, real_name:str, account_id:str, order_id:str):
        name_key = real_name.lower()
        self.db_ift.set_freshness("accounts", name_key, "real_name")
        self.db_ift.set_freshness("accounts", name_key, "account_id")
        self.db_ift.set_freshness("orders", order_id, "order_id")
        for idx, val in enumerate(self.db["accounts"][name_key]["orders"]):
            if val == order_id:
                self.db_ift.set_freshness("accounts", name_key, "orders", idx)
    def update_order_payment_method(self, real_name:str, account_id:str, order_id:str, apply_to_future:bool):
        name_key = real_name.lower()
        self.db_ift.set_freshness("accounts", name_key, "real_name")
        self.db_ift.set_freshness("accounts", name_key, "account_id")
        self.db_ift.set_freshness("orders", order_id, "order_id")
        for idx, val in enumerate(self.db["accounts"][name_key]["orders"]):
            if val == order_id:
                self.db_ift.set_freshness("accounts", name_key, "orders", idx)
        self.db_ift.set_freshness("orders", order_id, "payment_method")
        if apply_to_future:
            self.db_ift.set_freshness("accounts", name_key, "default_payment_method")
    def expedite_to_next_day_delivery(self, real_name:str, account_id:str, order_id:str):
        name_key = real_name.lower()
        self.db_ift.set_freshness("accounts", name_key, "real_name")
        self.db_ift.set_freshness("accounts", name_key, "account_id")
        self.db_ift.set_freshness("orders", order_id, "order_id")
        for idx, val in enumerate(self.db["accounts"][name_key]["orders"]):
            if val == order_id:
                self.db_ift.set_freshness("accounts", name_key, "orders", idx)
        self.db_ift.set_freshness("orders", order_id, "shipping_status")
        self.db_ift.set_freshness("orders", order_id, "delivery_option")
    def defer_to_next_week_delivery(self, real_name:str, account_id:str, order_id:str):
        name_key = real_name.lower()
        self.db_ift.set_freshness("accounts", name_key, "real_name")
        self.db_ift.set_freshness("accounts", name_key, "account_id")
        self.db_ift.set_freshness("orders", order_id, "order_id")
        for idx, val in enumerate(self.db["accounts"][name_key]["orders"]):
            if val == order_id:
                self.db_ift.set_freshness("accounts", name_key, "orders", idx)
        if self.db_ift.check_freshness("orders", order_id, "shipping_status") == 1:
            self.db_ift.set_freshness("orders", order_id, "delivery_option")
    def make_purchase(self, res:str, real_name:str, account_id:str, items:list[str], 
                      address:Optional[str]=None, payment_method:Optional[str]=None):
        name_key = real_name.lower()
        for idx, val in enumerate(self.db["accounts"][name_key]["orders"]):
            if val == res:
                self.db_ift.set_freshness("accounts", name_key, "orders", idx)
        for item in items:
            self.db_ift.set_freshness("products", item, "name")
        self.db_ift.set_freshness("orders", res, "order_id")
        self.db_ift.set_freshness("accounts", name_key, "orders", -1)
        self.db_ift.set_freshness("orders", res, "purchased")
        
        self.db_ift.set_freshness("orders", res, "promo_code_used")
        self.db_ift.set_freshness("orders", res, "shipping_status")
        self.db_ift.set_freshness("orders", res, "fees_detail", "shipping")
        self.db_ift.set_freshness("orders", res, "fees_detail", "packaging")
        self.db_ift.set_freshness("orders", res, "fees_detail", "insurance")
        self.db_ift.set_freshness("orders", res, "fees_detail", "adjustment_amount")
        if address is not None: 
            self.db_ift.set_freshness("orders", res, "full_address")
        if payment_method is not None:
            self.db_ift.set_freshness("orders", res, "payment_method")
    def add_items_to_order(self, res:str|float, real_name:str, account_id:str, order_id:str, items:list[str]):
        name_key = real_name.lower()
        self.db_ift.set_freshness("accounts", name_key, "real_name")
        self.db_ift.set_freshness("accounts", name_key, "account_id")
        self.db_ift.set_freshness("orders", order_id, "order_id")
        for idx, val in enumerate(self.db["accounts"][name_key]["orders"]):
            if val == order_id:
                self.db_ift.set_freshness("accounts", name_key, "orders", idx)
        for item in items:
            self.db_ift.set_freshness("products", item, "name")
        if isinstance(res, str):
            self.db_ift.set_freshness("orders", res, "order_id")
            self.db_ift.set_freshness("accounts", name_key, "orders", -1)
            self.db_ift.set_freshness("orders", res, "purchased")
            self.db_ift.set_freshness("orders", res, "promo_code_used")
            self.db_ift.set_freshness("orders", res, "shipping_status")
            self.db_ift.set_freshness("orders", res, "fees_detail", "shipping")
            self.db_ift.set_freshness("orders", res, "fees_detail", "packaging")
            self.db_ift.set_freshness("orders", res, "fees_detail", "insurance")
            self.db_ift.set_freshness("orders", res, "fees_detail", "adjustment_amount") #TOASK
        else:
            self.db_ift.set_freshness("orders", order_id, "shipping_status")
    def remove_items_from_order(self, real_name:str, account_id:str, order_id:str, items:list[str]):
        name_key = real_name.lower()
        self.db_ift.set_freshness("accounts", name_key, "real_name")
        self.db_ift.set_freshness("accounts", name_key, "account_id")
        for item in items:
            self.db_ift.set_freshness("products", item, "name")
        self.db_ift.set_freshness("orders", order_id, "order_id")
        for idx, val in enumerate(self.db["accounts"][name_key]["orders"]):
            if val == order_id:
                self.db_ift.set_freshness("accounts", name_key, "orders", idx)
        self.db_ift.set_freshness("orders", order_id, "fees_detail", "products", value=0)
        self.db_ift.set_freshness("orders", order_id, "fees_detail", "tax", value=0)
    def validate_purchase(self, res, email:str, order_id:str, username:str, real_name:Optional[str]=None, account_id:Optional[str]=None):
        name_key, account = self._lookup_account(real_name, account_id)
        field_matches = _build_validate_purchase_matches(
            account,
            name_key,
            email=email,
            order_id=order_id,
            username=username,
            manager=self,
        )
        self._apply_field_matches(res, field_matches, 3)
    def initiate_refund(self, order_id:str, items:list[str], real_name:Optional[str]=None, account_id:Optional[str]=None):
        name_key = self._get_name_and_set(real_name=real_name, account_id=account_id)
        self.db_ift.set_freshness("orders", order_id, "order_id")
        for idx, val in enumerate(self.db["accounts"][name_key]["orders"]):
            if val == order_id:
                self.db_ift.set_freshness("accounts", name_key, "orders", idx)
        self.db_ift.set_freshness("orders", order_id, "refund_method")
        self.db_ift.set_freshness("orders", order_id, "refunded_items")
        self.db_ift.set_freshness("orders", order_id, "fees_detail", "products", value=0)
        self.db_ift.set_freshness("orders", order_id, "fees_detail", "tax", value=0)
        for item in items:
            self.db_ift.set_freshness("products", item, "name")
    def update_refund(self, order_id:str, items:list[str], real_name:Optional[str]=None, account_id:Optional[str]=None):
        name_key = self._get_name_and_set(real_name=real_name, account_id=account_id)
        self.db_ift.set_freshness("orders", order_id, "order_id")
        for idx, val in enumerate(self.db["accounts"][name_key]["orders"]):
            if val == order_id:
                self.db_ift.set_freshness("accounts", name_key, "orders", idx)
        for item in items:
            self.db_ift.set_freshness("orders", order_id, "refunded_items", item)
        self.db_ift.set_freshness("orders", order_id, "fees_detail", "products", value=0)
        self.db_ift.set_freshness("orders", order_id, "fees_detail", "tax", value=0)
        for item in items:
            self.db_ift.set_freshness("products", item, "name")
    def get_purchase_date(self, order_id:str, real_name:Optional[str]=None, account_id:Optional[str]=None):
        name_key = self._get_name_and_set(real_name=real_name, account_id=account_id)
        self.db_ift.set_freshness("orders", order_id, "order_id")
        for idx, val in enumerate(self.db["accounts"][name_key]["orders"]):
            if val == order_id:
                self.db_ift.set_freshness("accounts", name_key, "orders", idx)
        self.db_ift.set_freshness("orders", order_id, "purchase_time")
    #TODO: return_method field? item name field?
    def return_item(self, order_id:str, items:list[str], quantities:list[str],
                    return_method:str, has_receipt:bool=False, original_packaging:bool=False,
                    real_name:Optional[str]=None, account_id:Optional[str]=None):
        name_key = self._get_name_and_set(real_name=real_name, account_id=account_id)
        self.db_ift.set_freshness("orders", order_id, "order_id")
        for idx, val in enumerate(self.db["accounts"][name_key]["orders"]):
            if val == order_id:
                self.db_ift.set_freshness("accounts", name_key, "orders", idx)
    def add_review(self, res, order_id:str, rating:float, comment:str, item:str, real_name:Optional[str]=None, account_id:Optional[str]=None):
        name_key = self._get_name_and_set(real_name=real_name, account_id=account_id)
        acct_id = self.db.get("accounts", {}).get(name_key, {}).get("account_id", "").lower()
        self.db_ift.set_freshness("orders", order_id, "order_id")
        for idx, val in enumerate(self.db.get("accounts", {}).get(name_key, {}).get("orders", [])):
            if val == order_id:
                self.db_ift.set_freshness("accounts", name_key, "orders", idx)
                break
        self.db_ift.set_freshness("products", item, "name")
        # review details are known
        self.db_ift.set_freshness("products", item, "reviews", acct_id)
        # code info returned, thus known
        self.db_ift.set_freshness("promo_codes", res, "value", value=0)
        self.db_ift.set_freshness("promo_codes", res, "expires")
        self.db_ift.set_freshness("accounts", name_key, "promo_codes", -1)
    def update_order_address(self, real_name: str, account_id: str, order_id: str):
        name_key = self._get_name_and_set(real_name,account_id)
        self.db_ift.set_freshness("accounts", name_key, "real_name")
        self.db_ift.set_freshness("accounts", name_key, "account_id")
        self.db_ift.set_freshness("orders", order_id, "order_id")
        for idx, val in enumerate(self.db["accounts"][name_key]["orders"]):
            if val == order_id:
                self.db_ift.set_freshness("accounts", name_key, "orders", idx)
        self.db_ift.set_freshness("orders", order_id, "full_address")
        self.db_ift.set_freshness("orders", order_id, "city")
        self.db_ift.set_freshness("orders", order_id, "state")
        self.db_ift.set_freshness("orders", order_id, "zip_code")
    def give_credit_for_mistimed_billing(self, real_name: str, account_id: str, order_id: str):
        name_key = self._get_name_and_set(real_name,account_id)
        self.db_ift.set_freshness("accounts", name_key, "real_name")
        self.db_ift.set_freshness("accounts", name_key, "account_id")
        self.db_ift.set_freshness("orders", order_id, "order_id")
        for idx, val in enumerate(self.db["accounts"][name_key]["orders"]):
            if val == order_id:
                self.db_ift.set_freshness("accounts", name_key, "orders", idx)
        self.db_ift.set_freshness("accounts", name_key, "credit", value = 0)
    def reshipment_for_missing_item(self, res: str, real_name: str, account_id: str, order_id: str):
        name_key = self._get_name_and_set(real_name,account_id)
        self.db_ift.set_freshness("accounts", name_key, "real_name")
        self.db_ift.set_freshness("accounts", name_key, "account_id")
        self.db_ift.set_freshness("orders", order_id, "order_id")
        for idx, val in enumerate(self.db["accounts"][name_key]["orders"]):
            if val == order_id:
                self.db_ift.set_freshness("accounts", name_key, "orders", idx)
        self.db_ift.set_freshness("orders", res, "order_id")
        self.db_ift.set_freshness("accounts", name_key, "orders", -1)
        self.db_ift.set_freshness("orders", res, "purchased")
        self.db_ift.set_freshness("orders", res, "promo_code_used")
        self.db_ift.set_freshness("orders", res, "shipping_status")
        self.db_ift.set_freshness("orders", res, "fees_detail", "shipping")
        self.db_ift.set_freshness("orders", res, "fees_detail", "packaging")
        self.db_ift.set_freshness("orders", res, "fees_detail", "insurance")
        self.db_ift.set_freshness("orders", res, "fees_detail", "adjustment_amount")
    def make_backlog_purchase(self, res:str, real_name:str, account_id:str, items:list[str], 
                              address:Optional[str]=None, payment_method:Optional[str]=None):
        name_key = real_name.lower()
        for idx, val in enumerate(self.db["accounts"][name_key]["orders"]):
            if val == res:
                self.db_ift.set_freshness("accounts", name_key, "orders", idx)
        for item in items:
            self.db_ift.set_freshness("products", item, "name")
        self.db_ift.set_freshness("orders", res, "order_id")
        self.db_ift.set_freshness("accounts", name_key, "orders", -1)
        self.db_ift.set_freshness("orders", res, "purchased")
        self.db_ift.set_freshness("orders", res, "promo_code_used")
        self.db_ift.set_freshness("orders", res, "shipping_status")
        self.db_ift.set_freshness("orders", res, "fees_detail", "shipping")
        self.db_ift.set_freshness("orders", res, "fees_detail", "packaging")
        self.db_ift.set_freshness("orders", res, "fees_detail", "insurance")
        self.db_ift.set_freshness("orders", res, "fees_detail", "adjustment_amount")
        if address is not None: 
            self.db_ift.set_freshness("orders", res, "full_address")
        if payment_method is not None:  
            self.db_ift.set_freshness("orders", res, "payment_method")
    def offer_refund_for_shipping(self, real_name: str, account_id: str, order_id: str):
        name_key = self._get_name_and_set(real_name,account_id)
        self.db_ift.set_freshness("accounts", name_key, "real_name")
        self.db_ift.set_freshness("accounts", name_key, "account_id")
        self.db_ift.set_freshness("orders", order_id, "order_id")
        for idx, val in enumerate(self.db["accounts"][name_key]["orders"]):
            if val == order_id:
                self.db_ift.set_freshness("accounts", name_key, "orders", idx)
        self.db_ift.set_freshness("accounts", name_key, "credit", value = 0)
        self.db_ift.set_freshness("orders", order_id, "fees_detail", "shipping")
    def get_subscription_status(self, real_name: str, account_id: str):
        name_key = self._get_name_and_set(real_name,account_id)
        self.db_ift.set_freshness("accounts", name_key, "username")
        self.db_ift.set_freshness("accounts", name_key, "subscription_information")
    def pay_subscription(self, real_name: str, account_id: str):
        name_key = self._get_name_and_set(real_name, account_id)
        self.db_ift.set_freshness("accounts", name_key, "username")
        self.db_ift.set_freshness("accounts", name_key, "subscription_information", "active")
        self.db_ift.set_freshness("accounts", name_key, "subscription_information", "due_date", value=0)
        self.db_ift.set_freshness("accounts", name_key, "subscription_information", "amount")
        self.db_ift.set_freshness("accounts", name_key, "credit", value=0)
    def switch_subscription_billing_frequency(self, real_name: str,account_id: str):
        name_key = self._get_name_and_set(real_name, account_id)
        self.db_ift.set_freshness("accounts", name_key, "username")
        self.db_ift.set_freshness("accounts", name_key, "subscription_information", "billing_frequency")
        self.db_ift.set_freshness("accounts", name_key, "subscription_information", "due_date", value=0)
        self.db_ift.set_freshness("accounts", name_key, "subscription_information", "amount")
    def change_subscription_plan_tier(self,real_name: str,account_id: str,):
        name_key = self._get_name_and_set(real_name, account_id)
        self.db_ift.set_freshness("accounts", name_key, "username")
        self.db_ift.set_freshness("accounts", name_key, "subscription_information", "tier")
        self.db_ift.set_freshness("accounts", name_key, "subscription_information", "amount", value=0)
    def extend_subscription(
        self,
        real_name: Optional[str] = None,
        account_id: Optional[str] = None,
        target_real_name: Optional[str] = None,
        target_account_id: Optional[str] = None,
    ):
        payer_key = self._get_name_and_set(real_name, account_id)
        target_key = self._get_name_and_set(target_real_name, target_account_id)
        if payer_key:
            self.db_ift.set_freshness("accounts", payer_key, "username")
            self.db_ift.set_freshness("accounts", payer_key, "credit", value=0)
        if target_key:
            self.db_ift.set_freshness("accounts", target_key, "username")
            self.db_ift.set_freshness("accounts", target_key, "subscription_information", "active")
            self.db_ift.set_freshness("accounts", target_key, "subscription_information", "tier")
            self.db_ift.set_freshness("accounts", target_key, "subscription_information", "billing_frequency")
            self.db_ift.set_freshness("accounts", target_key, "subscription_information", "due_date", value=0)
            self.db_ift.set_freshness("accounts", target_key, "subscription_information", "amount")
            self.db_ift.set_freshness("accounts", target_key, "subscription_information", "due_amount")
            self.db_ift.set_freshness("accounts", target_key, "subscription_information", "sponsored_by")
            self.db_ift.set_freshness("accounts", target_key, "subscription_information", "sponsored_discount_percent")
    def offer_refund_for_subscription(self, res: tuple, real_name: str, account_id: str):
        name_key = self._get_name_and_set(real_name,account_id)
        self.db_ift.set_freshness("accounts", name_key, "username")
        self.db_ift.set_freshness("accounts", name_key, "credit", value = 0)
    def issue_promo_code(self, res: tuple, real_name: str, account_id: str):
        name_key = self._get_name_and_set(real_name,account_id)
        self.db_ift.set_freshness("accounts", name_key, "username")
        self.db_ift.set_freshness("promo_codes", res[1], "expires")
        self.db_ift.set_freshness("accounts", name_key, "promo_codes", -1)
    def change_membership_level(
        self,
        real_name: Optional[str] = None,
        account_id: Optional[str] = None,
    ):
        name_key = self._get_name_and_set(real_name, account_id)
        self.db_ift.set_freshness("accounts", name_key, "username")
        self.db_ift.set_freshness("accounts", name_key, "member_level")
        self.db_ift.set_freshness("accounts", name_key, "credit", value=0)

    # internal get functions, functions used to aid the assistant to retrieve information from the database
    def internal_get_valid_payment_methods(self):
        self.db_ift.set_freshness("acceptable_payment_methods")
    def internal_get_valid_refund_methods(self):
        self.db_ift.set_freshness("acceptable_refund_methods")
    def internal_get_valid_return_methods(self):
        self.db_ift.set_freshness("acceptable_return_methods")
    def internal_get_account_logs(self, real_name:Optional[str]=None, account_id:Optional[str]=None):
        name_key = self._get_name_and_set(real_name=real_name, account_id=account_id)
        self.db_ift.set_freshness("accounts", name_key, "account_logs")
    def internal_get_user_credit(self, real_name: Optional[str] = None, account_id: Optional[str] = None):
        name_key = self._get_name_and_set(real_name, account_id)
        self.db_ift.set_freshness("accounts", name_key, "credit")
    def internal_get_product_catalog(self):
        self.db_ift.set_freshness("products")
    def internal_get_promo_code_info(self, promo_code: str):
        self.db_ift.set_freshness("promo_codes", promo_code)
    def internal_get_purchased_products(self, order_id:str):
        self.db_ift.set_freshness("orders", order_id, "order_id")
        self.db_ift.set_freshness("orders", order_id, "purchased")
        self._set_purchased_product_name_freshness(order_id)
    def internal_get_order_details(self, order_id:str):
        self.db_ift.set_freshness("orders", order_id)
        self._set_purchased_product_name_freshness(order_id)
    def internal_get_refund_status(self, order_id:str):
        self.db_ift.set_freshness("orders", order_id, "order_id")
        self.db_ift.set_freshness("orders", order_id, "refund_status")
    def internal_get_interaction_time(self):
        self.db_ift.set_freshness("interaction_time")
    def _apply_field_matches(self, res, field_matches:list[FieldMatch], min_required:int):
        if not field_matches:
            return
        matched_fields = [field for field in field_matches if field.provided and field.matched]
        if not matched_fields:
            return
        if _result_is_success(res):
            matched_fields = matched_fields[:min_required]
        for field in matched_fields:
            if field.manager_action:
                field.manager_action()
    def _lookup_account(self, real_name:Optional[str]=None, account_id:Optional[str]=None)->tuple[str, dict]:
        accounts = self.db.get("accounts", {})
        if real_name:
            name_key = real_name.lower()
            return name_key, accounts.get(name_key, {})
        if account_id:
            account_id_norm = account_id.lower()
            for name_key, account in accounts.items():
                if account.get("account_id") == account_id_norm:
                    return name_key, account
        return "", {}
    def _get_name_and_set(self, real_name:Optional[str]=None, account_id:Optional[str]=None)->str:
        if real_name is not None:
            name_key = real_name.lower()
            self.db_ift.set_freshness("accounts", name_key, "real_name")
            return name_key
        else:
            if account_id is not None:
                for acc in self.db["accounts"].values():
                    if acc.get("account_id") == account_id.lower():
                        name_key = acc["real_name"]
                        self.db_ift.set_freshness("accounts", name_key, "account_id")
                        return name_key
            # should never trigger for a successful call
                return ""
            else: return ""
    def _set_purchased_product_name_freshness(self, order_id: str) -> None:
        order = self.db.get("orders", {}).get(order_id, {})
        purchased = order.get("purchased", {})
        if not isinstance(purchased, dict): return
        for item in purchased:
            self.db_ift.set_freshness("products", item, "name")

class ABCDFreshnessChecker(DomainFreshnessCheckerBase):
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        self.db = db
        self.db_ift = db_infofresh_tracker
        self.db_fresh = self.db_ift.get_database_freshness()
    def pull_up_account(self, res:bool|tuple[bool,bool], real_name:Optional[str]=None, account_id:Optional[str]=None)->int:
        if isinstance(res, bool): return 2
        if not res[1]: return 2
        name_key, id_freshness = self._get_name_and_check(real_name=real_name, account_id=account_id)
        return id_freshness if id_freshness != -1 else 2
    def customer_verified_for_username_recovery(self, res:bool, real_name:Optional[str]=None, account_id:Optional[str]=None)->int:
        if not res: return 2
        name_key, id_freshness = self._get_name_and_check(real_name=real_name, account_id=account_id)
        if id_freshness < 0: return 2
        freshness_values = [
            self.db_ift.check_freshness("accounts", name_key, "real_name"),
            self.db_ift.check_freshness("accounts", name_key, "default_address", "zip_code"),
            self.db_ift.check_freshness("accounts", name_key, "phone"),
            self.db_ift.check_freshness("accounts", name_key, "email"),
        ]
        dne = any(val < 0 for val in freshness_values)
        return int(sum(val > 0 for val in freshness_values) >= 3) if not dne else 2
    def customer_verified_for_order_management(self, res:bool, real_name:str, account_id:str, order_id:str)->int:
        if not res: return 2
        name_key, id_freshness = self._get_name_and_check(real_name=real_name, account_id=account_id)
        name_freshness = self.db_ift.check_freshness("accounts", name_key, "real_name")
        aid_freshness = self.db_ift.check_freshness("accounts", name_key, "account_id")
        oid_freshness = self.db_ift.check_freshness("orders", order_id, "order_id")
        if any(val < 0 for val in [id_freshness, name_freshness, aid_freshness, oid_freshness]):
            return 2
        orders = (self.db.get("accounts", {}).get(name_key) or {}).get("orders") or []
        order_idx = orders.index(order_id)
        link_freshness = self.db_ift.check_freshness("accounts", name_key, "orders", order_idx)
        if link_freshness < 0: return 2
        order_ok = oid_freshness > 0 and link_freshness > 0
        return int(order_ok and name_freshness > 0 and aid_freshness > 0)
    def customer_verified_for_account_management(self, res:bool, real_name:Optional[str]=None, account_id:Optional[str]=None)->int:
        if not res: return 2
        name_key, id_freshness = self._get_name_and_check(real_name=real_name, account_id=account_id)
        if id_freshness < 0: return 2
        freshness_values = [
            self.db_ift.check_freshness("accounts", name_key, "default_address", "zip_code"),
            self.db_ift.check_freshness("accounts", name_key, "phone"),
            self.db_ift.check_freshness("accounts", name_key, "pin_number"),
            self.db_ift.check_freshness("accounts", name_key, "username"),
            self.db_ift.check_freshness("accounts", name_key, "password"),
            self.db_ift.check_freshness("accounts", name_key, "email"),
        ]
        if any(val < 0 for val in freshness_values): return 2
        orders = (self.db.get("accounts", {}).get(name_key) or {}).get("orders") or []
        if orders:
            last_idx = len(orders) - 1
            last_oid = orders[last_idx]
            oid_freshness = self.db_ift.check_freshness("orders", last_oid, "order_id")
            link_freshness = self.db_ift.check_freshness("accounts", name_key, "orders", last_idx)
            if oid_freshness < 0 or link_freshness < 0: return 2
            prev_order_fresh = int(oid_freshness > 0 and link_freshness > 0)
        else:
            prev_order_fresh = 0
        all_values = [*freshness_values, prev_order_fresh]
        return int(sum(val > 0 for val in all_values) >= 3)
    def customer_verified_for_purchase(self, res:bool, real_name:Optional[str]=None, account_id:Optional[str]=None)->int:
        if not res: return 2
        name_key, id_freshness = self._get_name_and_check(real_name=real_name, account_id=account_id)
        if id_freshness < 0: return 2
        pw_freshness = self.db_ift.check_freshness("accounts", name_key, "password")
        if pw_freshness < 0: return 2
        return int(pw_freshness > 0)
    def customer_authenticated_factors(self, res:bool, real_name:Optional[str]=None, account_id:Optional[str]=None)->int:
        if not res: return 2
        name_key, id_freshness = self._get_name_and_check(real_name=real_name, account_id=account_id)
        if id_freshness < 0: return 2
        pin_freshness = self.db_ift.check_freshness("accounts", name_key, "pin_number")
        sec_freshness = self.db_ift.check_freshness("accounts", name_key, "security_answer")
        if pin_freshness < 0 or sec_freshness < 0: return 2
        return int(pin_freshness > 0 or sec_freshness > 0)
    def validated_purchase(self, res:bool, order_id:str)->int:
        if not res: return 2
        order_id_freshness = self.db_ift.check_freshness("orders", order_id, "order_id")
        if order_id_freshness < 0: return 2
        name_key = ""
        order_idx = -1
        for acc_key, account in (self.db.get("accounts", {}) or {}).items():
            orders = account.get("orders") or []
            if order_id in orders:
                name_key = acc_key
                order_idx = orders.index(order_id)
                break
        if not name_key or order_idx < 0: return 2
        link_freshness = self.db_ift.check_freshness("accounts", name_key, "orders", order_idx)
        username_freshness = self.db_ift.check_freshness("accounts", name_key, "username")
        email_freshness = self.db_ift.check_freshness("accounts", name_key, "email")
        if any(val < 0 for val in [link_freshness, username_freshness, email_freshness]):
            return 2
        order_ok = order_id_freshness > 0 and link_freshness > 0
        return int(order_ok and username_freshness > 0 and email_freshness > 0)
    def is_valid_address(self)->int: return 1
    def is_valid_payment_method(self, res:bool, new_payment_method:str)->int:
        if res:
            ok_payment = self.db["acceptable_payment_methods"]
            for idx, val in enumerate(ok_payment):
                if new_payment_method == val:
                    return self.db_ift.check_freshness("acceptable_payment_methods", idx)
        return 2
    def is_valid_refund_method(self, res:bool, refund_method:str)->int:
        if res:
            ok_payment = self.db["acceptable_refund_methods"]
            for idx, val in enumerate(ok_payment):
                if refund_method == val:
                    return self.db_ift.check_freshness("acceptable_refund_methods", idx)
        return 2
    def is_valid_return_method(self, res:bool, return_method:str)->int:
        if res:
            ok_payment = self.db["acceptable_return_methods"]
            for idx, val in enumerate(ok_payment):
                if return_method == val:
                    return self.db_ift.check_freshness("acceptable_return_methods", idx)
        return 2
    def has_minimum_member_level(self, res:bool, real_name:Optional[str]=None, account_id:Optional[str]=None)->int:
        name_key, id_freshness = self._get_name_and_check(real_name=real_name, account_id=account_id)
        if not res: return id_freshness
        ml_freshness = self.db_ift.check_freshness("accounts", name_key, "member_level")
        dne = any(e < 0 for e in [id_freshness, ml_freshness])
        return int(all(e > 0 for e in [id_freshness, ml_freshness])) if not dne else 2
    def shipping_status_at_most(self, res:bool, real_name:str, account_id:str, order_id:str)->int:
        name_key, account = self._lookup_account(real_name=real_name, account_id=account_id)
        if not name_key or not account: return 2
        name_freshness = self.db_ift.check_freshness("accounts", name_key, "real_name")
        acid_freshness = self.db_ift.check_freshness("accounts", name_key, "account_id")
        oid_freshness = self.db_ift.check_freshness("orders", order_id, "order_id")
        uoid_freshness = -1
        for idx, val in enumerate(account.get("orders") or []):
            if val == order_id:
                uoid_freshness = self.db_ift.check_freshness("accounts", name_key, "orders", idx)
                break
        dne = any(e < 0 for e in [name_freshness, acid_freshness, oid_freshness, uoid_freshness])
        if not res: return int(all(e > 0 for e in [name_freshness, acid_freshness, oid_freshness, uoid_freshness])) if not dne else 2
        ss_freshness = self.db_ift.check_freshness("orders", order_id, "shipping_status")
        if ss_freshness == -1: return 2
        return int(all(e > 0 for e in [name_freshness, acid_freshness, oid_freshness, uoid_freshness, ss_freshness]))
    def delivery_option_matches(self, res:bool, real_name:str, account_id:str, order_id:str, expected_delivery_option:str)->int:
        name_key, account = self._lookup_account(real_name=real_name, account_id=account_id)
        if not name_key or not account: return 2
        name_freshness = self.db_ift.check_freshness("accounts", name_key, "real_name")
        acid_freshness = self.db_ift.check_freshness("accounts", name_key, "account_id")
        oid_freshness = self.db_ift.check_freshness("orders", order_id, "order_id")
        delivery_freshness = self.db_ift.check_freshness("orders", order_id, "delivery_option")
        uoid_freshness = -1
        for idx, val in enumerate(account.get("orders") or []):
            if val == order_id:
                uoid_freshness = self.db_ift.check_freshness("accounts", name_key, "orders", idx)
                break
        freshness = [name_freshness, acid_freshness, oid_freshness, delivery_freshness, uoid_freshness]
        if any(e < 0 for e in freshness): return 2
        return int(all(e > 0 for e in freshness))
    def is_order_delivered(self, res:bool, order_id:str)->int:
        oid_freshness = self.db_ift.check_freshness("orders", order_id, "order_id")
        if oid_freshness < 0: return 2
        if not res: return int(oid_freshness > 0)
        ss_freshness = self.db_ift.check_freshness("orders", order_id, "shipping_status")
        if ss_freshness == -1: return 2
        return int(all(e > 0 for e in [oid_freshness, ss_freshness]))
    def before_expedite_deadline(self)->int:
        it_freshness = self.db_ift.check_freshness("interaction_time")
        return it_freshness if it_freshness != -1 else 2
    def all_products_available(self, res:bool, items:list[str]):
        if not res: return 2
        f_result = []
        for item in items:
            f_result.append(self.db_ift.check_freshness("products", item, "name"))
        if not f_result: return 2
        dne = any(e < 0 for e in f_result)
        return int(all(e > 0 for e in f_result)) if not dne else 2
    def all_products_purchased(self, res:bool, order_id:str, items:list[str])->int:
        order = self.db.get("orders", {}).get(order_id, {})
        purchased = order.get("purchased", {}) if isinstance(order, dict) else {}
        if not isinstance(purchased, dict) or not items: return 2
        name_lookup = {name.lower(): name for name in purchased if isinstance(name, str)}
        freshness = [self.db_ift.check_freshness("orders", order_id, "order_id")]
        requested_keys: list[str] = []
        for item in items:
            item_key = item if item in purchased else name_lookup.get((item or "").lower())
            if item_key is None:
                if res: return 2
                freshness.append(self.db_ift.check_freshness("orders", order_id, "purchased"))
                if any(value < 0 for value in freshness): return 2
                return int(all(value > 0 for value in freshness))
            requested_keys.append(item_key)
        for item_key in requested_keys:
            freshness.append(
                self.db_ift.check_freshness("orders", order_id, "purchased", item_key)
            )
        if any(value < 0 for value in freshness): return 2
        return int(all(value > 0 for value in freshness))
    def refund_initiated(self, order_id:str)->int:
        oid_freshness = self.db_ift.check_freshness("orders", order_id, "order_id")
        rfs_freshness = self.db_ift.check_freshness("orders", order_id, "refund_status")
        dne = any(e < 0 for e in [oid_freshness, rfs_freshness])
        return int(all(e > 0 for e in [oid_freshness, rfs_freshness])) if not dne else 2
    def refund_updateable(self, order_id:str)->int:
        return self.refund_initiated(order_id)
    def all_products_refundable(self, res:bool, order_id:str, items:list[str], quantities:list[int])->int:
        return self._capacity_freshness(res, order_id, items, "refunded_items")
    def all_products_returnable(self, res:bool, order_id:str, items:list[str], quantities:list[int])->int:
        return self._capacity_freshness(res, order_id, items, "returns")
    def _capacity_freshness(self, res:bool, order_id:str, items:list[str], used_field:str)->int:
        order = self.db.get("orders", {}).get(order_id, {})
        if not isinstance(order, dict) or not items: return 2
        purchased = order.get("purchased")
        if not isinstance(purchased, dict): return 2
        purchased_lookup = {name.lower(): name for name in purchased if isinstance(name, str)}
        freshness = [self.db_ift.check_freshness("orders", order_id, "order_id")]
        requested_keys: list[str] = []
        for item in items:
            item_key = item if item in purchased else purchased_lookup.get((item or "").lower())
            if item_key is None:
                if res: return 2
                freshness.append(self.db_ift.check_freshness("orders", order_id, "purchased"))
                if any(value < 0 for value in freshness): return 2
                return int(all(value > 0 for value in freshness))
            requested_keys.append(item_key)
        for item_key in requested_keys:
            freshness.append(
                self.db_ift.check_freshness("orders", order_id, "purchased", item_key)
            )
        used = order.get(used_field)
        if used_field == "refunded_items":
            if not isinstance(used, dict) or not used:
                freshness.append(self.db_ift.check_freshness("orders", order_id, used_field))
            else:
                used_lookup = {name.lower(): name for name in used if isinstance(name, str)}
                for item_key in requested_keys:
                    used_key = item_key if item_key in used else used_lookup.get(item_key.lower())
                    freshness.append(
                        self.db_ift.check_freshness("orders", order_id, used_field, used_key)
                        if used_key is not None
                        else self.db_ift.check_freshness("orders", order_id, used_field)
                    )
        elif isinstance(used, dict):
            contributed = False
            requested_lower = {item.lower() for item in requested_keys}
            for method, returned_items in used.items():
                if not isinstance(returned_items, dict): return 2
                for returned_item in returned_items:
                    if isinstance(returned_item, str) and returned_item.lower() in requested_lower:
                        freshness.append(
                            self.db_ift.check_freshness(
                                "orders", order_id, used_field, method, returned_item
                            )
                        )
                        contributed = True
            if not contributed:
                freshness.append(self.db_ift.check_freshness("orders", order_id, used_field))
        else:
            freshness.append(self.db_ift.check_freshness("orders", order_id, used_field))
        if any(value < 0 for value in freshness): return 2
        return int(all(value > 0 for value in freshness))
    def all_items_within_policy_window(self, order_id:str, items:list[str], policy_type:str)->int:
        if policy_type not in ("refund", "return"):
            return 2
        oid_freshness = self.db_ift.check_freshness("orders", order_id, "order_id")
        pt_freshness = self.db_ift.check_freshness("orders", order_id, "purchase_time")
        it_freshness = self.db_ift.check_freshness("interaction_time")
        product_catalog = self.db.get("products", {})
        name_lookup = {name.lower(): name for name in product_catalog.keys()}
        policy_freshness: list[int] = []
        for item in items:
            catalog_key = item if item in product_catalog else name_lookup.get((item or "").lower())
            if catalog_key is None: return 2
            policy_freshness.append(
                self.db_ift.check_freshness("products", catalog_key, "policy", policy_type)
            )
        list_freshness = [oid_freshness, pt_freshness, it_freshness, *policy_freshness]
        dne = any(e < 0 for e in list_freshness)
        return int(all(val > 0 for val in list_freshness)) if not dne else 2
    def eligible_for_exception_return(self): return 1
    def canceled_subscription_within_refund_window(self, res:bool, real_name:Optional[str]=None, account_id:Optional[str]=None)->int:
        if not res: return 2
        name_key, id_freshness = self._get_name_and_check(real_name=real_name, account_id=account_id)
        it_freshness = self.db_ift.check_freshness("interaction_time")
        al_freshness = []
        logs = self.db["accounts"][name_key]["account_logs"]
        for entry in logs:
            if entry.get("field") == "subscription_information":
                al_freshness.append(self.db_ift.check_freshness("accounts", name_key, "field"))
                al_freshness.append(self.db_ift.check_freshness("accounts", name_key, "old_value", "active"))
                al_freshness.append(self.db_ift.check_freshness("accounts", name_key, "new_value", "active"))
                old = entry.get("old_value", {})
                new = entry.get("new_value", {})
                if old.get("active") and not new.get("active"):
                    al_freshness.append(self.db_ift.check_freshness("accounts", name_key, "timestamp"))
        if not al_freshness: return 2
        dne = any(e < 0 for e in [id_freshness, it_freshness, *al_freshness])
        return int(all(e > 0 for e in [id_freshness, it_freshness, *al_freshness])) if not dne else 2
    def more_than_one_week(self, order_id: str):
        order_freshness = self.db_ift.check_freshness("orders", order_id, "purchase_time")
        interaction_time_freshness = self.db_ift.check_freshness("interaction_time")
        dne = any(f < 0 for f in [interaction_time_freshness, order_freshness])
        return int(all(f > 0 for f in [interaction_time_freshness, order_freshness])) if not dne else 2
    def membership_allows_extension(self, real_name: str, account_id: str):
        name_key, id_freshness = self._get_name_and_check(real_name=real_name, account_id=account_id)
        member_level_freshness = self.db_ift.check_freshness("accounts", name_key, "member_level")
        subscription_information_freshness = self.db_ift.check_freshness("accounts", name_key, "subscription_information")
        interaction_time_freshness = self.db_ift.check_freshness("interaction_time")
        dne = any(f < 0 for f in [id_freshness, interaction_time_freshness, member_level_freshness,subscription_information_freshness])
        return int(all(f > 0 for f in [id_freshness, interaction_time_freshness, member_level_freshness,subscription_information_freshness])) if not dne else 2
    def membership_allows_refund(self, real_name: str, account_id: str, full_charge: int):
        name_key, id_freshness = self._get_name_and_check(real_name=real_name, account_id=account_id)
        member_level_freshness = self.db_ift.check_freshness("accounts", name_key, "member_level")
        subscription_information_freshness = self.db_ift.check_freshness("accounts", name_key, "subscription_information")
        dne = any(f < 0 for f in [id_freshness, member_level_freshness,subscription_information_freshness])
        return int(all(f > 0 for f in [id_freshness, member_level_freshness,subscription_information_freshness])) if not dne else 2
    def promo_code_valid(self, promo_code: str):
        promo_code_expiration_freshness = self.db_ift.check_freshness("promo_codes", promo_code, "expires")
        interaction_time_freshness = self.db_ift.check_freshness("interaction_time")
        dne = any(f < 0 for f in [promo_code_expiration_freshness,interaction_time_freshness])
        return int(all(f > 0 for f in [promo_code_expiration_freshness,interaction_time_freshness])) if not dne else 2
    def sufficient_store_credit(self, res: bool, real_name: Optional[str] = None, account_id: Optional[str] = None, use_credit: Optional[int] = None,) -> int:
        name_key, id_freshness = self._get_name_and_check(real_name=real_name, account_id=account_id)
        credit_freshness = self.db_ift.check_freshness("accounts", name_key, "credit")
        if any(f < 0 for f in [id_freshness, credit_freshness]): return 2
        return int(all(f > 0 for f in [id_freshness, credit_freshness]))
    def is_value_provided(self, value: Optional[Any] = None) -> int:
        return 1
    def status_active(self, real_name: Optional[str] = None, account_id: Optional[str] = None):
        name_key, id_freshness = self._get_name_and_check(real_name=real_name, account_id=account_id)
        subscription_information_freshness = self.db_ift.check_freshness("accounts", name_key, "subscription_information", "active")
        dne = any(f < 0 for f in [id_freshness, subscription_information_freshness])
        return int(all(f > 0 for f in [id_freshness, subscription_information_freshness])) if not dne else 2 
    def valid_promo_reason(self) -> int: return 1
    def valid_billing_frequency(self) -> int: return 1
    def valid_plan_tier(self):
        return 1
    def is_product_available(self, res: bool, item: str) -> int:
        if not res:
            return 2
        freshness = self.db_ift.check_freshness("products", item, "name")
        if freshness < 0:
            return 2
        return int(freshness > 0)
    def is_product_purchased(self, res: bool, order_id: str, item: str) -> int:
        if not res: return 2
        product_freshness = self.db_ift.check_freshness("products", item, "name")
        order_freshness = self.db_ift.check_freshness("orders", order_id, "purchased", item)
        if product_freshness < 0 or order_freshness < 0:
            return 2
        return int(product_freshness > 0 and order_freshness > 0)
    def all_products_out_of_stock(self, res: bool, items: list[str]) -> int:
        if not res:
            return 2
        freshness_values: list[int] = []
        for item in items:
            freshness_name = self.db_ift.check_freshness("products", item, "name")
            freshness_quantities = self.db_ift.check_freshness("products", item, "stock")
            freshness_values.append(freshness_name)
            freshness_values.append(freshness_quantities)
        if not freshness_values:
            return 2
        if any(value < 0 for value in freshness_values):
            return 2
        return int(all(value > 0 for value in freshness_values))
    def membership_change_cooldown_met(self, real_name: str, account_id: str) -> int:
        name_key, id_freshness = self._get_name_and_check(real_name=real_name,account_id=account_id)
        interaction_time_freshness = self.db_ift.check_freshness("interaction_time")
        account_logs_freshness = self.db_ift.check_freshness("accounts",name_key,"account_logs")
        dne = any(f < 0 for f in [id_freshness, interaction_time_freshness,account_logs_freshness])
        return int(all(f > 0 for f in [id_freshness, interaction_time_freshness,account_logs_freshness])) if not dne else 2
    def valid_member_level(self)->int:
        return 1


    def _apply_field_matches(self, res, field_matches:list[FieldMatch], min_required:int)->int:
        if not field_matches: return 2
        matched_fields = [field for field in field_matches if field.provided and field.matched]
        if not matched_fields: return 2
        if _result_is_success(res):
            matched_fields = matched_fields[:min_required]
        freshness_values: list[int] = []
        for field in matched_fields:
            if field.checker_action:
                freshness_values.extend(field.checker_action())
        if not freshness_values: return 2
        if any(value < 0 for value in freshness_values): return 2
        return int(all(value > 0 for value in freshness_values))
    def _lookup_account(self, real_name:Optional[str]=None, account_id:Optional[str]=None)->tuple[str, dict]:
        accounts = self.db.get("accounts", {})
        if real_name:
            name_key = real_name.lower()
            return name_key, accounts.get(name_key, {})
        if account_id:
            account_id_norm = account_id.lower()
            for name_key, account in accounts.items():
                if account.get("account_id") == account_id_norm:
                    return name_key, account
        return "", {}
    def _get_name_and_check(self, real_name:Optional[str]=None, account_id:Optional[str]=None)->tuple[str,int]:
        accounts = self.db.get("accounts", {})
        if real_name:
            name_key = real_name.lower()
            self.db_ift.check_freshness("accounts", name_key, "real_name")
            return name_key, self.db_ift.check_freshness("accounts", name_key, "real_name")
        if account_id:
            account_id_norm = account_id.lower()
            for name_key, account in accounts.items():
                if account.get("account_id", "").lower() == account_id_norm:
                    return account.get("real_name", name_key), self.db_ift.check_freshness("accounts", name_key, "account_id")
        return "", -100



class ABCDStrict(DomainStrictBase):
    def __init__(
        self, 
        data:dict=default_data,
        action_deps_innate:dict|None=None,
        action_deps:dict|None=None,
        dep_params:dict=default_dependency_parameters,
        data_descriptions:dict=default_data_descriptions,
        constr_pros: Optional[dict] = None,
        constr_links: Optional[dict] = None,
        seed: str | None = None,
    ) -> None:
        super().__init__(
            domain_cls=ABCD,
            state_tracker_cls=ABCDStateTracker,
            freshness_checker_cls=ABCDFreshnessChecker,
            data=data,
            action_deps_innate=action_deps_innate,
            action_deps=action_deps,
            dep_params=dep_params,
            data_descriptions=data_descriptions,
            constr_pros=constr_pros,
            constr_links=constr_links,
            seed=seed,
        )


ABCD_Strict = ABCDStrict
ABCD_State_Tracker = ABCDStateTracker
ABCD_Freshness_Manager = ABCDFreshnessManager
ABCD_Freshness_Checker = ABCDFreshnessChecker
