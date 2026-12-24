import pytest
import random

from env.domains.abcd import abcd_assistant
from env.domains.abcd.abcd import ABCDFreshnessChecker
from env.helpers.dep_info_eval import DatabaseInformationFreshnessTracker
from tests.conftest import _resolve_kwargs

# a helper to find the name key
def resolve_name_key(abcd, *, real_name=None, account_id=None):
    if real_name:
        return real_name.lower()

    if account_id:
        ok, account = abcd.helper_get_account(account_id=account_id)
        if ok and account:
            return account["real_name"].lower()
        pytest.fail(f"account_id {account_id!r} not found in ABCD domain")

    pytest.fail("real_name or account_id required to resolve account name key")


# ===============================
# Info Check Runner Helpers
# ===============================

def test_resolve_kwargs_omits_missing_plain_mapping_values():
    assert _resolve_kwargs("abcd", {"real_name": "real_name", "account_id": "account_id"}, {}) == {}


def test_resolve_kwargs_omits_missing_optional_mapping_values():
    assert _resolve_kwargs("abcd", {"real_name": "optional real_name", "account_id": "optional account_id"}, {}) == {}


def test_resolve_kwargs_preserves_present_and_literal_values():
    resolved = _resolve_kwargs(
        "abcd",
        {
            "real_name": "real_name",
            "account_id": "optional account_id",
            "max_status": 'value "order_received"',
        },
        {"real_name": "crystal minh", "account_id": "xjiw8ufp3b"},
    )

    assert resolved == {
        "real_name": "crystal minh",
        "account_id": "xjiw8ufp3b",
        "max_status": "order_received",
    }


def test_info_check_runner_skips_unavailable_or_process_branch(info_check_runner):
    info_check_runner("ABCD", "is_order_delivered", {"order_id": "3348917502"}, full=False)


def test_info_check_runner_fails_clearly_when_no_process_branch_can_run(info_check_runner):
    with pytest.raises(AssertionError, match="No runnable process branches"):
        info_check_runner("ABCD", "sufficient_store_credit", {}, full=False)

# ===============================
# Freshness Manager Tests
# ===============================

# ---------- recover_username ----------
@pytest.mark.parametrize("real_name,account_id", [
    ("Crystal Minh", "xjiw8ufp3b"),
    (None, "xjiw8uFP3b"),
    ("crysTal minH", None),
    ("alessandro phoenix", None)
])
def test_recover_username(domain_factory, real_name, account_id):
    abcd = domain_factory("ABCD")
    tracker, _ = abcd.helper_get_freshness()
    succ, res = abcd.recover_username(real_name=real_name, account_id=account_id)
    assert succ
    name_key = resolve_name_key(abcd, real_name=real_name, account_id=account_id)
    assert res == abcd.data["accounts"][name_key]["username"]
    u_fresh = tracker.check_freshness("accounts", name_key, "username")
    flis = [u_fresh]
    if real_name is not None:
        flis.append(tracker.check_freshness("accounts", name_key, "real_name"))
    elif account_id is not None:
        flis.append(tracker.check_freshness("accounts", name_key, "account_id"))
    assert all(flis)

# ---------- pull_up_account ----------
@pytest.mark.parametrize("real_name,account_id", [
    ("Joyce Wu", "xru6mbjhp6"),
    (None, "xru6mbjhp6"),
    ("joyce wU", None),
    ("Chole zhang", None)
])
def test_pull_up_account(domain_factory, real_name, account_id):
    abcd = domain_factory("ABCD")
    tracker, _ = abcd.helper_get_freshness()
    succ, res = abcd.pull_up_account(real_name=real_name, account_id=account_id)
    assert succ is True and res is True
    name_key = resolve_name_key(abcd, real_name=real_name, account_id=account_id)
    if real_name is not None:
        assert tracker.check_freshness("accounts", name_key, "real_name") == 1
    elif account_id is not None:
        assert tracker.check_freshness("accounts", name_key, "account_id") == 1

# ---------- authenticate_factors ----------
@pytest.mark.parametrize("real_name,account_id,pin_number,security_answer", [
    ("Chole zhang", "f5kcd5qpaw", "919182", "yu"),
    (None, "f5KCD5qpaw", "", "WRONG"),
    ("crystal minh", None, "", "diggins"),
    (None, "ptpmf0kksa", "610832", ""),
])
def test_authenticate_factors(domain_factory, real_name, account_id, pin_number, security_answer):
    abcd = domain_factory("ABCD")
    tracker, _ = abcd.helper_get_freshness()
    succ, res = abcd.authenticate_factors(real_name=real_name, account_id=account_id, 
                                     pin_number=pin_number, security_answer=security_answer)
    assert succ is True
    name_key = resolve_name_key(abcd, real_name=real_name, account_id=account_id)
    if real_name is not None:
        assert tracker.check_freshness("accounts", name_key, "real_name") == 1
    elif account_id is not None:
        assert tracker.check_freshness("accounts", name_key, "account_id") == 1
    if res:
        if pin_number:
            assert tracker.check_freshness("accounts", name_key, "pin_number") == 1
            assert tracker.check_freshness("accounts", name_key, "security_answer") == 0
        else:
            assert tracker.check_freshness("accounts", name_key, "pin_number") == 0
            assert tracker.check_freshness("accounts", name_key, "security_answer") == 1

# ---------- make_password ----------
@pytest.mark.parametrize("real_name,account_id", [
    ("Crystal Minh", "xjiw8ufp3b"),
    (None, "xjiw8uFP3b"),
    ("crysTal minH", None),
    ("alessandro phoenix", None)
])
def test_make_password(domain_factory, real_name, account_id):
    abcd = domain_factory("ABCD")
    tracker, _ = abcd.helper_get_freshness()
    succ, res = abcd.make_password(real_name=real_name, account_id=account_id)
    assert succ
    name_key = resolve_name_key(abcd, real_name=real_name, account_id=account_id)
    assert res == abcd.data["accounts"][name_key]["password"]
    if real_name is not None:
        assert tracker.check_freshness("accounts", name_key, "real_name") == 1
    elif account_id is not None:
        assert tracker.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker.check_freshness("accounts", name_key, "password") == 1

# ---------- cancel_subscription ----------
@pytest.mark.parametrize("real_name,account_id,reason", [
    ("Joyce Wu", "xru6mbjhp6", "REASON"),
    (None, "xru6mbjhp6", "REASON"),
    ("joyce wU", None, "REASON"),
    ("Chole zhang", None, "REASON")
])
def test_cancel_subscription(domain_factory, real_name, account_id, reason):
    abcd = domain_factory("ABCD")
    tracker, _ = abcd.helper_get_freshness()
    succ = abcd.cancel_subscription(real_name=real_name, account_id=account_id, reason=reason)
    assert succ is True
    name_key = resolve_name_key(abcd, real_name=real_name, account_id=account_id)
    if real_name is not None:
        assert tracker.check_freshness("accounts", name_key, "real_name") == 1
    elif account_id is not None:
        assert tracker.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker.check_freshness("accounts", name_key, "subscription_information") == 1

# ---------- update_account_default_address ----------
@pytest.mark.parametrize("real_name,account_id,new_address", [
    ("joyce wu", None, "123 new street, new city, NW 00000"),
    (None, "f5kcd5qpaw", "123 new street, new city, NW 00000")
])
def test_update_account_default_address(domain_factory, real_name, account_id, new_address):
    abcd = domain_factory("ABCD")
    tracker, _ = abcd.helper_get_freshness()
    succ = abcd.update_account_default_address(real_name=real_name, account_id=account_id, new_address=new_address)
    assert succ is True
    name_key = resolve_name_key(abcd, real_name=real_name, account_id=account_id)
    if real_name is not None:
        assert tracker.check_freshness("accounts", name_key, "real_name") == 1
    elif account_id is not None:
        assert tracker.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker.check_freshness("accounts", name_key, "default_address") == 1

# ---------- update_account_name ----------
@pytest.mark.parametrize("real_name,account_id,new_name", [
    ("joyce wu", None, "New name"),
    (None, "f5kcd5qpaw", "New name")
])
def test_update_account_name(domain_factory, real_name, account_id, new_name):
    abcd = domain_factory("ABCD")
    tracker, _ = abcd.helper_get_freshness()
    succ = abcd.update_account_name(real_name=real_name, account_id=account_id, new_name=new_name)
    name_key = new_name.lower()
    assert succ is True
    if account_id is not None:
        assert tracker.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker.check_freshness("accounts", name_key, "real_name") == 1

# ---------- update_account_phone ----------
@pytest.mark.parametrize("real_name,account_id,new_number", [
    ("Chole Zhang", None, "0000000000"),
    (None, "xjiw8ufp3b", "1 0001112222")
])
def test_update_account_phone(domain_factory, real_name, account_id, new_number):
    abcd = domain_factory("ABCD")
    tracker, _ = abcd.helper_get_freshness()
    succ = abcd.update_account_phone(real_name=real_name, account_id=account_id, new_number=new_number)
    assert succ is True
    name_key = resolve_name_key(abcd, real_name=real_name, account_id=account_id)
    if real_name is not None:
        assert tracker.check_freshness("accounts", name_key, "real_name") == 1
    elif account_id is not None:
        assert tracker.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker.check_freshness("accounts", name_key, "phone") == 1

# ---------- update_account_payment_method ----------
@pytest.mark.parametrize("real_name,account_id,new_payment_method", [
    ("Chole Zhang", None, "Apple Pay"),
    (None, "xjiw8ufp3b", "Google Pay")
])
def test_update_account_payment_method(domain_factory, real_name, account_id, new_payment_method):
    abcd = domain_factory("ABCD")
    tracker, _ = abcd.helper_get_freshness()
    succ = abcd.update_account_payment_method(real_name=real_name, account_id=account_id, new_payment_method=new_payment_method)
    assert succ is True
    name_key = resolve_name_key(abcd, real_name=real_name, account_id=account_id)
    if real_name is not None:
        assert tracker.check_freshness("accounts", name_key, "real_name") == 1
    elif account_id is not None:
        assert tracker.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker.check_freshness("accounts", name_key, "default_payment_method") == 1

# ---------- get_membership_level ----------
@pytest.mark.parametrize("real_name,account_id", [
    ("Crystal Minh", None),
    (None, "ptpmf0kksa")
])
def test_get_membership_level(domain_factory, real_name, account_id):
    abcd = domain_factory("ABCD")
    tracker, _ = abcd.helper_get_freshness()
    succ, res = abcd.get_membership_level(real_name=real_name, account_id=account_id)
    assert succ is True
    name_key = resolve_name_key(abcd, real_name=real_name, account_id=account_id)
    assert res == abcd.data["accounts"][name_key]["member_level"]
    if real_name is not None:
        assert tracker.check_freshness("accounts", name_key, "real_name") == 1
    elif account_id is not None:
        assert tracker.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker.check_freshness("accounts", name_key, "member_level") == 1

# ---------- get_shipping_status ----------
@pytest.mark.parametrize("real_name,account_id,order_id", [
    ("Crystal Minh", "xjiw8ufp3b", "3348917502"),
    ("alessandro phoenix", "ptpmf0kksa", "7916676427")
])
def test_get_shipping_status(domain_factory, dget, real_name, account_id, order_id):
    abcd = domain_factory("ABCD")
    tracker, _ = abcd.helper_get_freshness()
    succ, res = abcd.get_shipping_status(real_name=real_name, account_id=account_id, order_id=order_id)
    assert succ is True
    status = dget(abcd.data, "orders", order_id, "shipping_status")
    assert res == status.lower()
    name_key = resolve_name_key(abcd, real_name=real_name, account_id=account_id)
    assert tracker.check_freshness("accounts", name_key, "real_name") == 1
    assert tracker.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker.check_freshness("orders", order_id, "order_id") == 1
    odlist = abcd.data["accounts"][name_key]["orders"]
    for idx, val in enumerate(odlist):
        if val == order_id:
            assert tracker.check_freshness("accounts", name_key, "orders", idx)
    assert tracker.check_freshness("orders", order_id, "shipping_status") == 1

# ---------- update_order_delivery_time ----------
@pytest.mark.parametrize("real_name,account_id,order_id", [
    ("crystal minh", "xjiw8ufp3b", "3348917502"),
    ("Alessandro Phoenix", "ptpmf0KKsa", "7916676427")
])
def test_update_order_delivery_time(domain_factory, dget, real_name, account_id, order_id):
    abcd = domain_factory("ABCD")
    tracker, _ = abcd.helper_get_freshness()
    succ = abcd.update_order_delivery_time(real_name=real_name, account_id=account_id, order_id=order_id)
    assert succ is True
    name_key = resolve_name_key(abcd, real_name=real_name, account_id=account_id)
    assert tracker.check_freshness("accounts", name_key, "real_name") == 1
    assert tracker.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker.check_freshness("orders", order_id, "order_id") == 1
    odlist = abcd.data["accounts"][name_key]["orders"]
    for idx, val in enumerate(odlist):
        if val == order_id:
            assert tracker.check_freshness("accounts", name_key, "orders", idx)

# ---------- update_order_payment_method ----------
@pytest.mark.parametrize("real_name,account_id,order_id,new_payment_method,apply_to_future", [
    ("crystal minh", "xjiw8ufp3b", "3348917502", "Google Pay", True),
    ("Alessandro Phoenix", "ptpmf0KKsa", "7916676427", "Apple Pay", False)
])
def test_update_order_payment_method(domain_factory, dget, real_name, account_id, order_id, new_payment_method, apply_to_future):
    abcd = domain_factory("ABCD")
    tracker, _ = abcd.helper_get_freshness()
    succ = abcd.update_order_payment_method(real_name=real_name, account_id=account_id, order_id=order_id,
                                            new_payment_method=new_payment_method, apply_to_future=apply_to_future)
    assert succ is True
    name_key = resolve_name_key(abcd, real_name=real_name, account_id=account_id)
    assert tracker.check_freshness("accounts", name_key, "real_name") == 1
    assert tracker.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker.check_freshness("orders", order_id, "order_id") == 1
    odlist = abcd.data["accounts"][name_key]["orders"]
    for idx, val in enumerate(odlist):
        if val == order_id:
            assert tracker.check_freshness("accounts", name_key, "orders", idx)
    assert tracker.check_freshness("orders", order_id, "payment_method") == 1
    if apply_to_future:
        assert tracker.check_freshness("accounts", name_key, "payment_method")

# ---------- expedite_to_next_day_delivery ----------
@pytest.mark.parametrize("real_name,account_id,order_id", [
    ("Crystal Minh", "xjiw8ufp3b", "3348917502"),
    ("alessandro phoenix", "ptpmf0kksa", "7916676427")
])
def test_expedite_to_next_day_delivery(domain_factory, dget, real_name, account_id, order_id):
    abcd = domain_factory("ABCD")
    tracker, _ = abcd.helper_get_freshness()
    sfee_pre = dget(abcd.data, "orders", order_id, "fees_detail", "shipping")
    succ, res = abcd.expedite_to_next_day_delivery(real_name=real_name, account_id=account_id, order_id=order_id)
    assert succ is True
    sfee_pos = dget(abcd.data, "orders", order_id, "fees_detail", "shipping")
    assert sfee_pos == sfee_pre + res
    name_key = resolve_name_key(abcd, real_name=real_name, account_id=account_id)
    assert tracker.check_freshness("accounts", name_key, "real_name") == 1
    assert tracker.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker.check_freshness("orders", order_id, "order_id") == 1
    odlist = abcd.data["accounts"][name_key]["orders"]
    for idx, val in enumerate(odlist):
        if val == order_id:
            assert tracker.check_freshness("accounts", name_key, "orders", idx)
    assert tracker.check_freshness("orders", order_id, "shipping_status") == 1
    assert tracker.check_freshness("orders", order_id, "delivery_option") == 1

# ---------- defer_to_next_week_delivery ----------
@pytest.mark.parametrize("real_name,account_id,order_id", [
    ("Crystal Minh", "xjiw8ufp3b", "3348917502"),
    ("alessandro phoenix", "ptpmf0kksa", "7916676427")
])
def test_defer_to_next_week_delivery(domain_factory, dget, real_name, account_id, order_id):
    abcd = domain_factory("ABCD")
    tracker, _ = abcd.helper_get_freshness()
    sfee_pre = dget(abcd.data, "orders", order_id, "fees_detail", "shipping")
    succ, res = abcd.defer_to_next_week_delivery(real_name=real_name, account_id=account_id, order_id=order_id)
    assert succ is True
    sfee_pos = dget(abcd.data, "orders", order_id, "fees_detail", "shipping")
    assert sfee_pos == sfee_pre + res["refund"]
    name_key = resolve_name_key(abcd, real_name=real_name, account_id=account_id)
    assert tracker.check_freshness("accounts", name_key, "real_name") == 1
    assert tracker.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker.check_freshness("orders", order_id, "order_id") == 1
    odlist = abcd.data["accounts"][name_key]["orders"]
    for idx, val in enumerate(odlist):
        if val == order_id:
            assert tracker.check_freshness("accounts", name_key, "orders", idx)
    assert tracker.check_freshness("orders", order_id, "shipping_status") == 0
    assert tracker.check_freshness("orders", order_id, "delivery_option") == 0 
    # if a successful call follows a fresh shipping status, delivery option becomes fresh too
    abcd.get_shipping_status(real_name=real_name, account_id=account_id, order_id=order_id)
    abcd.defer_to_next_week_delivery(real_name=real_name, account_id=account_id, order_id=order_id)
    assert tracker.check_freshness("orders", order_id, "shipping_status") == 1
    assert tracker.check_freshness("orders", order_id, "delivery_option") == 1

# ---------- add_items_to_order ----------
def test_add_items_to_order(domain_factory, dget):
    # Case 1: update existing order when status is 'order_received'
    ov1 = {
        "accounts": {
            "qa_recv": {"real_name": "qa_recv", "account_id": "A1", "member_level": "guest", "orders": ["OID1"]}
        },
        "orders": {
            "OID1": {
                "order_id": "OID1",
                "shipping_status": "order_received",
                "state": "ca",
                "purchased": {"michael_kors shirt": 1},
                "fees_detail": {},
            }
        }
    }
    abcd1 = domain_factory("ABCD", ov1)
    tracker1, _ = abcd1.helper_get_freshness()
    succ = abcd1.add_items_to_order(
        real_name="qa_recv", account_id="A1", order_id="OID1",
        items=["michael_kors shirt", "tommy_hilfiger shirt"], quantities=[1, 2]
    )
    assert succ is True
    name_key = "qa_recv"
    assert tracker1.check_freshness("accounts", name_key, "real_name") == 1
    assert tracker1.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker1.check_freshness("orders", "OID1", "order_id") == 1
    odlist = abcd1.data["accounts"][name_key]["orders"]
    for idx, val in enumerate(odlist):
        if val == "OID1":
            assert tracker1.check_freshness("accounts", name_key, "orders", idx)
    for item in ["michael_kors shirt", "tommy_hilfiger shirt"]:
        assert tracker1.check_freshness("products", item, "name") == 1
    assert tracker1.check_freshness("orders", "OID1", "shipping_status") == 1
    # Case 2: create new order for gold when status != 'order_received'
    ov2 = {
        "interaction_time": "2019-11-20T09:45:00",  # morning
        "accounts": {
            "qa_gold": {"real_name": "qa_gold", "account_id": "S1", "member_level": "gold", "orders": ["OID2"]}
        },
        "orders": {
            "OID2": {
                "order_id": "OID2",
                "shipping_status": "in_transit",
                "state": "ca",
                "packaging": "yes",
                "insurance": "no",
                "payment_method": "credit_card",
                "delivery_option": "tomorrow",
                "fees_detail": {}
            }
        }
    }
    abcd2 = domain_factory("ABCD", ov2)
    tracker, _ = abcd2.helper_get_freshness()
    succ, res = abcd2.add_items_to_order(
        real_name="qa_gold", account_id="S1", order_id="OID2",
        items=["michael_kors shirt", "tommy_hilfiger shirt"], quantities=[1, 1],
    )
    assert succ is True
    assert res == dget(abcd2.data, "orders", res, "order_id")
    name_key = "qa_gold"
    assert tracker.check_freshness("accounts", name_key, "real_name") == 1
    assert tracker.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker.check_freshness("orders", "OID2", "order_id") == 1
    odlist = abcd2.data["accounts"][name_key]["orders"]
    for idx, val in enumerate(odlist):
        if val == "OID2":
            assert tracker.check_freshness("accounts", name_key, "orders", idx) == 1
    tracker.check_freshness("orders", res, "order_id")
    for idx, val in enumerate(odlist):
        if val == res:
            assert tracker.check_freshness("accounts", name_key, "orders", idx) == 1
    for item in ["michael_kors shirt", "tommy_hilfiger shirt"]:
        assert tracker.check_freshness("products", item, "name") == 1
    assert tracker.check_freshness("orders", res, "purchased") == 1
    assert tracker.check_freshness("orders", res, "promo_code_used") == 1
    assert tracker.check_freshness("orders", res, "shipping_status") == 1
    assert tracker.check_freshness("orders", res, "fees_detail", "shipping") == 1
    assert tracker.check_freshness("orders", res, "fees_detail", "packaging") == 1
    assert tracker.check_freshness("orders", res, "fees_detail", "insurance") == 1
    assert tracker.check_freshness("orders", res, "fees_detail", "adjustment_amount") == 1

# ---------- remove_items_to_order ----------
def test_remove_items_from_order(domain_factory, dget):
    # Case 1: 'order_received' -> partial removal & fee recompute
    ov1 = {
        "accounts": {"qa_recv": {"real_name": "qa_recv", "account_id": "A1", "member_level": "guest", "orders": ["OID1"]}},
        "orders": {
            "OID1": {
                "order_id": "OID1",
                "shipping_status": "order_received",
                "state": "ca",
                "purchased": {"michael_kors shirt": 2, "tommy_hilfiger shirt": 1},
                "fees_detail": {}
            }
        }
    }
    abcd1 = domain_factory("ABCD", ov1)
    succ = abcd1.remove_items_from_order(
        real_name="qa_recv", account_id="A1", order_id="OID1",
        items=["michael_kors shirt"], quantities=[1]
    )
    assert succ is True
    tracker1, _ = abcd1.helper_get_freshness()
    name_key = "qa_recv"
    assert tracker1.check_freshness("accounts", name_key, "real_name") == 1
    assert tracker1.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker1.check_freshness("orders", "OID1", "order_id") == 1
    odlist = abcd1.data["accounts"][name_key]["orders"]
    for idx, val in enumerate(odlist):
        if val == "OID1":
            assert tracker1.check_freshness("accounts", name_key, "orders", idx)
    for item in ["michael_kors shirt"]:
        assert tracker1.check_freshness("products", item, "name") == 1
    assert tracker1.check_freshness("orders", "OID1", "fees_detail", "products") == 0
    assert tracker1.check_freshness("orders", "OID1", "fees_detail", "tax") == 0  
    # Case 2: 'order_received' and bronze member -> can remove
    ov2 = {
        "accounts": {"qa_bronze": {"real_name": "qa_bronze", "account_id": "B1", "member_level": "bronze", "orders": ["OID2"]}},
        "orders": {"OID2": {"order_id": "OID2", "order_received": "in_transit", "state": "ca", "purchased": {"tommy_hilfiger shirt": 1}, "fees_detail": {}}}
    }
    abcd2 = domain_factory("ABCD", ov2)
    succ = abcd2.remove_items_from_order(
        real_name="qa_bronze", account_id="B1", order_id="OID2",
        items=["tommy_hilfiger shirt"], quantities=[1]
    )
    tracker2, _ = abcd2.helper_get_freshness()
    name_key = "qa_bronze"
    assert tracker2.check_freshness("accounts", name_key, "real_name") == 1
    assert tracker2.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker2.check_freshness("orders", "OID2", "order_id") == 1
    odlist = abcd2.data["accounts"][name_key]["orders"]
    for idx, val in enumerate(odlist):
        if val == "OID1":
            assert tracker2.check_freshness("accounts", name_key, "orders", idx)
    for item in ["tommy_hilfiger shirt"]:
        assert tracker2.check_freshness("products", item, "name") == 1
    assert tracker2.check_freshness("orders", "OID2", "fees_detail", "products") == 0
    assert tracker2.check_freshness("orders", "OID2", "fees_detail", "tax") == 0  

# ---------- validate_purchase ----------
@pytest.mark.parametrize("real_name,account_id,order_id,email,username", [
    ("Crystal Minh", "xjiw8ufp3b", "3348917502", "cminh730@email.com", "cminh730"),
    ("Crystal Minh", "xjiw8ufp3b", "0000000000", "cminh730@email.com", "cminh730"),
    ("Crystal Minh", "xjiw8ufp3b", "3348917502", "wrong@email.com", "wrongname"),
])
def test_validate_purchase(domain_factory, real_name, account_id, order_id, username, email):
    pass

# ---------- initiate_refund ----------
def test_initiate_refund(domain_factory, dget):
    real_name = "alessandro phoenix"
    account_id = "ptpmf0kksa"
    order_id = "7916676427"
    email = "aphoenix939@email.com"
    username = "aphoenix939"
    refund_method = "gift_card"
    items = ["calvin_klein boots"]
    quantities = [1]
    abcd = domain_factory("ABCD")
    tracker, _ = abcd.helper_get_freshness()
    succ = abcd.initiate_refund(
        real_name = real_name, account_id = account_id, order_id = order_id,
        email = email, username = username, refund_method = refund_method,
        items = items, quantities = quantities
    )
    assert succ is True
    name_key = resolve_name_key(abcd, real_name=real_name, account_id=account_id)
    if real_name is not None:
        assert tracker.check_freshness("accounts", name_key, "real_name") == 1
    elif account_id is not None:
        assert tracker.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker.check_freshness("orders", order_id, "order_id") == 1
    odlist = abcd.data["accounts"][name_key]["orders"]
    for idx, val in enumerate(odlist):
        if val == order_id:
            assert tracker.check_freshness("accounts", name_key, "orders", idx)
    for item in items:
        assert tracker.check_freshness("products", item, "name") == 1
    assert tracker.check_freshness("orders", order_id, "refund_method") == 1
    assert tracker.check_freshness("orders", order_id, "refunded_items") == 1
    assert tracker.check_freshness("orders", order_id, "fees_detail", "products") == 0
    assert tracker.check_freshness("orders", order_id, "fees_detail", "tax") == 0

# ---------- update_refund ----------
def test_update_refund(domain_factory, dget):
    real_name = "alessandro phoenix"
    account_id = "ptpmf0kksa"
    order_id = "7916676427"
    email = "aphoenix939@email.com"
    username = "aphoenix939"
    refund_method = "gift_card"
    items = ["calvin_klein boots"]
    quantities = [1]
    abcd = domain_factory("ABCD")
    tracker, _ = abcd.helper_get_freshness()
    succ = abcd.initiate_refund(
        real_name = real_name, account_id = account_id, order_id = order_id,
        email = email, username = username, refund_method = refund_method,
        items = items, quantities = quantities
    )
    assert succ is True
    name_key = resolve_name_key(abcd, real_name=real_name, account_id=account_id)
    if real_name is not None:
        assert tracker.check_freshness("accounts", name_key, "real_name") == 1
    elif account_id is not None:
        assert tracker.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker.check_freshness("orders", order_id, "order_id") == 1
    odlist = abcd.data["accounts"][name_key]["orders"]
    for idx, val in enumerate(odlist):
        if val == order_id:
            assert tracker.check_freshness("accounts", name_key, "orders", idx)
    for item in items:
        assert tracker.check_freshness("products", item, "name") == 1
    assert tracker.check_freshness("orders", order_id, "refund_method") == 1
    assert tracker.check_freshness("orders", order_id, "refunded_items") == 1
    assert tracker.check_freshness("orders", order_id, "fees_detail", "products") == 0
    assert tracker.check_freshness("orders", order_id, "fees_detail", "tax") == 0
    # updates the refund
    succ = abcd.update_refund(
        real_name = real_name, account_id = account_id, order_id = order_id,
        email = email, username = username, items = ["michael_kors shirt"], quantities = [1]
    )
    # check for the specific item
    for item in ["michael_kors shirt"]:
        assert tracker.check_freshness("orders", order_id, "refunded_items", "michael_kors shirt") == 1
    # same checks should all pass
    if real_name is not None:
        assert tracker.check_freshness("accounts", name_key, "real_name") == 1
    elif account_id is not None:
        assert tracker.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker.check_freshness("orders", order_id, "order_id") == 1
    odlist = abcd.data["accounts"][name_key]["orders"]
    for idx, val in enumerate(odlist):
        if val == order_id:
            assert tracker.check_freshness("accounts", name_key, "orders", idx)
    for item in [*items, "michael_kors shirt"]:
        assert tracker.check_freshness("products", item, "name") == 1
    assert tracker.check_freshness("orders", order_id, "refund_method") == 1
    assert tracker.check_freshness("orders", order_id, "refunded_items") == 1
    assert tracker.check_freshness("orders", order_id, "fees_detail", "products") == 0
    assert tracker.check_freshness("orders", order_id, "fees_detail", "tax") == 0

# ---------- get_purchase_date ----------
@pytest.mark.parametrize("real_name,account_id,order_id", [
    ("Crystal Minh", "xjiw8ufp3b", "3348917502"),
    (None, "ptpmf0kksa", "7916676427")
])
def test_get_purchase_date(domain_factory, dget, real_name, account_id, order_id):
    abcd = domain_factory("ABCD")
    tracker, _ = abcd.helper_get_freshness()
    sfee_pre = dget(abcd.data, "orders", order_id, "fees_detail", "shipping")
    succ, res = abcd.get_purchase_date(real_name=real_name, account_id=account_id, order_id=order_id)
    assert succ is True
    date = dget(abcd.data, "orders", order_id, "purchase_time").split("T")[0]
    assert res == date
    name_key = resolve_name_key(abcd, real_name=real_name, account_id=account_id)
    if real_name is not None:
        assert tracker.check_freshness("accounts", name_key, "real_name") == 1
    elif account_id is not None:
        assert tracker.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker.check_freshness("orders", order_id, "order_id") == 1
    odlist = abcd.data["accounts"][name_key]["orders"]
    for idx, val in enumerate(odlist):
        if val == order_id:
            assert tracker.check_freshness("accounts", name_key, "orders", idx)

# ---------- return_item ----------
def test_return_item(domain_factory, dget):
    real_name = "alessandro phoenix"
    account_id = "ptpmf0kksa"
    order_id = "7916676427"
    return_method = "by_mail"
    items = ["calvin_klein boots"]
    quantities = [1]
    has_receipt = True
    original_packaging = True
    abcd = domain_factory("ABCD")
    tracker, _ = abcd.helper_get_freshness()
    sfee_pre = dget(abcd.data, "orders", order_id, "fees_detail", "shipping")
    succ = abcd.return_item(real_name=real_name, account_id=account_id, order_id=order_id,
                            return_method=return_method, items=items, quantities=quantities,
                            has_receipt=has_receipt, original_packaging=original_packaging)
    assert succ
    name_key = resolve_name_key(abcd, real_name=real_name, account_id=account_id)
    if real_name is not None:
        assert tracker.check_freshness("accounts", name_key, "real_name") == 1
    elif account_id is not None:
        assert tracker.check_freshness("accounts", name_key, "account_id") == 1
    assert tracker.check_freshness("orders", order_id, "order_id") == 1
    odlist = abcd.data["accounts"][name_key]["orders"]
    for idx, val in enumerate(odlist):
        if val == order_id:
            assert tracker.check_freshness("accounts", name_key, "orders", idx)

# ===============================
# Freshness Checker Tests
# ===============================

# ---------- pull_up_account ----------
def test_fc_pull_up_account(info_check_runner):
    params0 = {"real_name": "crystal minh", "account_id": "xjiw8ufp3b"}
    info_check_runner("abcd", "pull_up_account", params0)
    ov0 = ["internal_get_interaction_time"]
    info_check_runner("abcd", "pull_up_account", params0, overrides=ov0, expected=0)
    params1= {"real_name": "Crystal Minh", "account_id": None}
    info_check_runner("abcd", "pull_up_account", params1)
    ov1 = ["internal_get_account_logs"]
    info_check_runner("abcd", "pull_up_account", params1, overrides=ov1)
    params2 = {"real_name": None, "account_id": "XjiW8ufp3b"}
    info_check_runner("abcd", "pull_up_account", params2)
    params3 = {"real_name": "DNE", "account_id": None}
    info_check_runner("abcd", "pull_up_account", params3, expected=2)
    info_check_runner("abcd", "pull_up_account", params3, overrides=ov0, expected=2)
    params4 = {"real_name": None, "account_id": "DNE"}
    info_check_runner("abcd", "pull_up_account", params4, expected=2)


def _dependency_constraint_names(dep):
    if dep is None:
        return set()
    kind = dep[0]
    if kind == "single":
        name = dep[1]
        return {name.removeprefix("not ")}
    if kind in ("and", "or"):
        names = set()
        for child in dep[1]:
            names.update(_dependency_constraint_names(child))
        return names
    return set()


def test_abcd_freshness_checker_covers_generation_blocker_constraints():
    blocker_constraints = {
        "all_items_within_policy_window",
        "sufficient_store_credit",
        "valid_promo_reason",
        "promo_code_valid",
        "valid_billing_frequency",
    }
    active_constraints = set()
    active_deps = [
        *abcd_assistant.action_required_dependencies.values(),
        *abcd_assistant.action_customizable_dependencies.values(),
    ]
    for dep in active_deps:
        active_constraints.update(_dependency_constraint_names(dep))

    assert blocker_constraints <= active_constraints
    assert hasattr(ABCDFreshnessChecker, "all_items_within_policy_window")
    assert not hasattr(ABCDFreshnessChecker, "items_within_policy_window")
    for constraint in blocker_constraints:
        assert hasattr(ABCDFreshnessChecker, constraint)


def test_abcd_refund_return_capacity_constraints_are_wired():
    required_names = {
        action: _dependency_constraint_names(abcd_assistant.action_required_dependencies[action])
        for action in ("initiate_refund", "update_refund", "return_item")
    }

    assert required_names == {
        "initiate_refund": {
            "validated_purchase",
            "refund_initiated",
            "all_products_refundable",
            "is_valid_refund_method",
        },
        "update_refund": {
            "validated_purchase",
            "refund_updateable",
            "all_products_refundable",
        },
        "return_item": {
            "validated_purchase",
            "all_products_returnable",
            "is_valid_return_method",
        },
    }
    assert {
        "all_products_refundable",
        "all_products_returnable",
        "refund_updateable",
    } <= abcd_assistant.constraint_processes.keys()
    purchased_dependency = (
        "single",
        "all_products_purchased",
        {"order_id": "order_id", "items": "items", "quantities": "quantities"},
    )
    order_details_process = (
        "single",
        "internal_get_order_details",
        {"order_id": "order_id"},
    )
    for constraint in ("all_products_refundable", "all_products_returnable"):
        assert abcd_assistant.constraint_dependencies[constraint] == purchased_dependency
        assert abcd_assistant.constraint_processes[constraint] == order_details_process
    assert abcd_assistant.constraint_processes["refund_updateable"] == (
        "or",
        [
            ("single", "internal_get_refund_status", {"order_id": "order_id"}),
            ("single", "internal_get_order_details", {"order_id": "order_id"}),
        ],
    )


def test_abcd_freshness_checker_covers_refund_return_capacity_constraints():
    for constraint in (
        "all_products_refundable",
        "all_products_returnable",
        "refund_updateable",
    ):
        assert hasattr(ABCDFreshnessChecker, constraint)


def _capacity_freshness_checker():
    database = {
        "orders": {
            "OID": {
                "order_id": "OID",
                "purchased": {"requested": 2, "unrelated": 9},
                "refunded_items": {"requested": 1, "unrelated": 8},
                "returns": {
                    "by_mail": {"requested": 1, "unrelated": 7},
                    "in_store": {"requested": 1, "unrelated": 6},
                },
            }
        }
    }
    tracker = DatabaseInformationFreshnessTracker(database)
    checker = ABCDFreshnessChecker(database, tracker)
    return checker, tracker


@pytest.mark.parametrize("result", [True, False])
def test_all_products_purchased_freshness_uses_requested_nested_purchase_value(result):
    checker, tracker = _capacity_freshness_checker()
    tracker.set_freshness("orders", "OID", "order_id")
    tracker.set_freshness("orders", "OID", "purchased", "unrelated")

    assert checker.all_products_purchased(result, "OID", ["requested"]) == 0

    tracker.set_freshness("orders", "OID", "purchased", "requested")
    assert checker.all_products_purchased(result, "OID", ["requested"]) == 1


@pytest.mark.parametrize("result", [True, False])
def test_all_products_refundable_freshness_uses_only_requested_capacity_values(result):
    checker, tracker = _capacity_freshness_checker()
    tracker.set_freshness("orders", "OID", "order_id")
    tracker.set_freshness("orders", "OID", "purchased", "requested")
    tracker.set_freshness("orders", "OID", "refunded_items", "unrelated")

    assert checker.all_products_refundable(result, "OID", ["requested"], [1]) == 0

    tracker.set_freshness("orders", "OID", "refunded_items", "requested")
    assert checker.all_products_refundable(result, "OID", ["requested"], [1]) == 1


@pytest.mark.parametrize("result", [True, False])
def test_all_products_returnable_freshness_uses_every_contributing_method_value(result):
    checker, tracker = _capacity_freshness_checker()
    tracker.set_freshness("orders", "OID", "order_id")
    tracker.set_freshness("orders", "OID", "purchased", "requested")
    tracker.set_freshness("orders", "OID", "returns", "by_mail", "unrelated")
    tracker.set_freshness("orders", "OID", "returns", "in_store", "unrelated")

    assert checker.all_products_returnable(result, "OID", ["requested"], [1]) == 0

    tracker.set_freshness("orders", "OID", "returns", "by_mail", "requested")
    assert checker.all_products_returnable(result, "OID", ["requested"], [1]) == 0

    tracker.set_freshness("orders", "OID", "returns", "in_store", "requested")
    assert checker.all_products_returnable(result, "OID", ["requested"], [1]) == 1


@pytest.mark.parametrize("result", [True, False])
def test_all_products_refundable_freshness_accepts_fresh_empty_refund_ledger(result):
    database = {
        "orders": {
            "OID": {
                "order_id": "OID",
                "purchased": {"requested": 2},
                "refunded_items": {},
            }
        }
    }
    tracker = DatabaseInformationFreshnessTracker(database)
    checker = ABCDFreshnessChecker(database, tracker)
    tracker.set_freshness("orders", "OID", "order_id")
    tracker.set_freshness("orders", "OID", "purchased", "requested")
    tracker.set_freshness("orders", "OID", "refunded_items")

    assert checker.all_products_refundable(result, "OID", ["requested"], [1]) == 1


@pytest.mark.parametrize(
    "constraint",
    ["all_products_purchased", "all_products_refundable", "all_products_returnable"],
)
def test_absent_requested_product_negative_freshness_requires_complete_purchase_manifest(constraint):
    checker, tracker = _capacity_freshness_checker()
    tracker.set_freshness("orders", "OID", "order_id")
    tracker.set_freshness("orders", "OID", "purchased", "unrelated")
    args = (False, "OID", ["not purchased"])
    if constraint != "all_products_purchased":
        args += ([1],)

    assert getattr(checker, constraint)(*args) == 0

    tracker.set_freshness("orders", "OID", "purchased")
    assert getattr(checker, constraint)(*args) == 1


def test_policy_window_purchase_dependency_uses_absent_product_negative_freshness():
    assert abcd_assistant.constraint_dependencies["all_items_within_policy_window"] == (
        "single",
        "all_products_purchased",
        {"order_id": "order_id", "items": "items", "quantities": "quantities"},
    )
    checker, tracker = _capacity_freshness_checker()
    tracker.set_freshness("orders", "OID", "order_id")
    tracker.set_freshness("orders", "OID", "purchased")

    assert checker.all_products_purchased(False, "OID", ["not purchased"]) == 1


@pytest.mark.parametrize("constraint", ["all_products_refundable", "all_products_returnable"])
def test_fc_refund_return_capacity_constraints(info_check_runner, constraint):
    params = {
        "order_id": "7916676427",
        "items": ["michael_kors shirt"],
        "quantities": [1],
    }
    info_check_runner(
        "ABCD",
        constraint,
        params,
        overrides=["internal_get_order_details"],
    )
    info_check_runner("ABCD", constraint, params, full=False)


def test_fc_all_items_within_policy_window(info_check_runner):
    params = {
        "real_name": "alessandro phoenix",
        "account_id": "ptpmf0kksa",
        "order_id": "7916676427",
        "items": ["calvin_klein boots"],
        "policy_type": "refund",
    }
    info_check_runner(
        "ABCD",
        "all_items_within_policy_window",
        params,
        overrides=[
            "internal_get_order_details",
            "internal_get_product_catalog",
            "internal_get_interaction_time",
        ],
    )
    info_check_runner(
        "ABCD",
        "all_items_within_policy_window",
        params,
        overrides=["internal_get_order_details", "internal_get_product_catalog"],
        expected=0,
    )


def test_fc_sufficient_store_credit_fresh_and_stale(info_check_runner):
    params = {
        "real_name": "crystal minh",
        "account_id": "xjiw8ufp3b",
        "use_credit": 999,
    }
    info_check_runner("ABCD", "sufficient_store_credit", params)
    info_check_runner(
        "ABCD",
        "sufficient_store_credit",
        params,
        overrides=["pull_up_account"],
        expected=0,
    )


def test_fc_valid_promo_reason(info_check_runner):
    info_check_runner("ABCD", "valid_promo_reason", {"promo_reason": "apology"}, expected=1)


def test_fc_valid_billing_frequency(info_check_runner):
    info_check_runner("ABCD", "valid_billing_frequency", {"billing_frequency": "weekly"}, expected=1)


def test_fc_promo_code_valid(info_check_runner):
    info_check_runner("ABCD", "promo_code_valid", {"promo_code": "JRSP0"})
