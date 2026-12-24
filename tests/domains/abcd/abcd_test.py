import copy
import re

import pytest
import random
import string

from env.domains.abcd.abcd import ABCD, default_data, default_dependency_parameters
from env.domains.abcd import abcd_assistant
from env.helpers.basic_operation import hashable_dep
from env.gen_helpers.task_verification import VerificationTaskPayload, verify_correct_data_format


# ===============================
# Raw Domain Functionality Tests
# ===============================



# ---------- recover_username ----------
def test_recover_username(domain_strict_factory):
    ds = domain_strict_factory("ABCD")
    succ, res = ds.recover_username(real_name="alessandro phoenix", email="aphoenix939@email.com", disable_addons=6)
    assert succ and res == "aphoenix939"

# ---------- pull_up_account ----------
@pytest.mark.parametrize("name,acc,expected",[
    ("crystal minh", None, True),
    (None, "xjiw8ufp3b", True),
    ("Alessandro Phoenix", None, True),
    (None, "PTpMf0Kksa", True),
    ("DOES NOT EXIST", None, False),
    (None, "DOES NOT EXIST", False),
    (None, None, False)
])
def test_pull_up_account(name, acc, expected, domain_strict_factory):
    ds = domain_strict_factory("ABCD")
    succ, res = ds.pull_up_account(real_name=name, account_id=acc, disable_addons=6)
    assert succ and res is expected

# ---------- verify_identity_for_username_recovery ----------
def test_verify_identity_for_username_recovery(domain_strict_factory):
    ds = domain_strict_factory("ABCD")
    # 3 correct (real_name + phone + zip) -> True (email wrong)
    succ, res = ds.verify_identity_for_username_recovery(
        real_name="alessandro phoenix",
        account_id="ptpmf0kksa",
        phone="7277607806",
        zip_code="86229",
        email="wrong@example.com",
        disable_addons = 6
    )
    assert succ and res is True
    # 3 correct (real_name + phone + email) -> True (zip wrong)
    succ, res = ds.verify_identity_for_username_recovery(
        real_name="alessandro phoenix",
        account_id=None,
        phone="727-760-7806", 
        zip_code="00000",
        email="aphoenix939@email.com",
        disable_addons=6
    )
    assert succ and res is True
    # 2 correct (zip + phone) -> False (email wrong)
    succ, res = ds.verify_identity_for_username_recovery(
        real_name= None,
        account_id="ptpmf0kksa",
        phone="(727) 760-7806",
        zip_code="86229",
        email="wrong@example.com",
        disable_addons=6
    )
    assert succ and isinstance(res, tuple) and not res[0]
    assert res[1] == "incorrect email"
    # 2 correct (real_name + phone) -> False (zip wrong)
    succ, res = ds.verify_identity_for_username_recovery(
        real_name="alessandro phoenix",
        account_id="ptpmf0kksa",
        phone="(727) 760-7806",
        zip_code=00000,
        email=None,
        disable_addons=6
    )
    assert succ and isinstance(res, tuple) and not res[0]
    assert res[1] == "incorrect zip_code"
    # 3 wrong -> False
    succ, res = ds.verify_identity_for_username_recovery(
        real_name=None,
        account_id="ptpmf0kksa",
        phone="000-000-0000",
        zip_code="00000",
        email="wrong@example.com",
        disable_addons=6
    )
    assert succ and isinstance(res, tuple) and not res[0]
    assert res[1] == "incorrect phone, zip_code, email"
    # 0 given -> False
    succ, res = ds.verify_identity_for_username_recovery(
        real_name="alessandro phoenix",
        account_id=None,
        phone=None,
        zip_code=None,
        email=None,
        disable_addons=6
    )
    assert succ and isinstance(res, tuple) and not res[0]
    assert res[1] == "missing 2 field(s)!"

# ---------- verify_identity_for_order_management ----------
def test_verify_identity_for_order_management(domain_strict_factory):
    ds = domain_strict_factory("ABCD")
    # all correct -> True
    succ, res = ds.verify_identity_for_order_management(
        real_name="alessandro phoenix",
        account_id="ptpmf0kksa",
        order_id="7916676427",
        disable_addons = 6
    )
    assert succ and res is True
    # wrong order_id -> False
    succ, res = ds.verify_identity_for_order_management(
        real_name="alessandro phoenix",
        account_id="ptpmf0kksa",
        order_id="3348917501",
        disable_addons = 6
    )
    assert succ and isinstance(res, tuple) and not res[0]
    assert res[1] == "incorrect order_id"
    # wrong account_id -> False
    succ, res = ds.verify_identity_for_order_management(
        real_name="alessandro phoenix",
        account_id="WRONGID",
        order_id="7916676427",
        disable_addons = 6
    )
    assert succ and isinstance(res, tuple) and not res[0]
    assert res[1] == "incorrect real_name or account_id"
    # missing name -> False
    succ, res = ds.verify_identity_for_order_management(
        real_name=None,
        account_id="ptpmf0kksa",
        order_id="7916676427",
        disable_addons = 6
    )
    assert succ and isinstance(res, tuple) and not res[0]
    assert res[1] == "missing 1 field(s)!"

# ---------- verify_identity_for_account_management ----------
def test_verify_identity_for_account_management(domain_strict_factory):
    ds = domain_strict_factory("ABCD")
    # 4 correct (phone + username + password + prev_order_id) -> True
    succ, res = ds.verify_identity_for_account_management(
        real_name=None,
        account_id="xjiw8ufp3b",
        phone="9776252661",
        username="cminh730",
        password="cm378lsb92kk",
        prev_order_id="3348917502",
        disable_addons=6
    )
    assert succ and res is True
    # 3 correct (zip + pin + email) + 1 wrong (prev_order_id) -> True
    succ, res = ds.verify_identity_for_account_management(
        real_name="crystal minh",
        account_id=None,
        zip_code="75227",
        pin_number="537728",
        email="cminh730@email.com",
        prev_order_id="0000000000",
        disable_addons=6
    )
    assert succ and res is True
    # 4 given, 2 (email+password) wrong -> False
    succ, res = ds.verify_identity_for_account_management(
        real_name="joyce wu",
        account_id="junruiwu123k",
        phone="859 787 9085",
        username="jwu9085",
        email="wrong@example.com",
        password="wrongpass",
        prev_order_id = None, # no prev order, should still fail
        disable_addons=6
    )
    assert succ and isinstance(res, tuple) and not res[0]
    assert res[1] == "incorrect password, email"
    # 4 given, 3 (username, password, email) wrong -> False
    succ, res = ds.verify_identity_for_account_management(
        real_name="alessandro phoenix",
        account_id="ptpmf0kksa",
        phone="727-760-7806",
        username="nope",
        password="bad",
        email="nope@example.com",
        disable_addons=6
    )
    assert succ and isinstance(res, tuple) and not res[0]
    assert res[1] == "incorrect username, password, email"
    # none correct (all omitted or wrong) -> False
    succ, res = ds.verify_identity_for_account_management(
        real_name=None,
        account_id="ptpmf0kksa",
        phone=None,
        username=None,
        password=None,
        email=None,
        prev_order_id=None,
        disable_addons=6
    )
    assert succ and isinstance(res, tuple) and not res[0]
    assert res[1] == "missing 3 field(s)!"

# ---------- authenticate_factors ----------
def test_authenticate_factors(domain_strict_factory):
    ds = domain_strict_factory("ABCD")
    # pin correct -> True
    succ, res = ds.authenticate_factors(
        real_name="alessandro phoenix",
        account_id="ptpmf0kksa",
        pin_number="610832",
        disable_addons=6
    )
    assert succ and res is True
    # pin wrong -> False
    succ, res = ds.authenticate_factors(
        real_name="alessandro phoenix",
        account_id="ptpmf0kksa",
        pin_number="000000",
        disable_addons=6
    )
    assert succ and res is False
    # security answer correct
    succ, res = ds.authenticate_factors(
        real_name="alessandro phoenix",
        account_id="ptpmf0kksa",
        security_answer="Alexander",
        disable_addons=6
    )
    assert succ and res is True
    # security answer wrong -> False
    succ, res = ds.authenticate_factors(
        real_name="alessandro phoenix",
        account_id="ptpmf0kksa",
        pin_number = None,
        security_answer="WRONG",
        disable_addons=6
    )
    assert succ and res is False
    # none provided -> False
    succ, res = ds.authenticate_factors(
        real_name="alessandro phoenix",
        account_id="ptpmf0kksa",
        disable_addons=6
    )
    assert succ and res is False

# ---------- make_password ----------
def test_make_password(domain_strict_factory, dget):
    ds = domain_strict_factory("ABCD")
    old_pw = dget(ds.domain_system.data, ["accounts", "crystal minh", "password"])
    succ, res = ds.make_password(real_name="crystal minh", account_id="xjiw8ufp3b", disable_addons=6)
    assert succ
    new_pw = dget(ds.domain_system.data, ["accounts", "crystal minh", "password"]) 
    assert new_pw == res and new_pw != old_pw

# ---------- cancel_subscription ----------
def test_cancel_subscription(domain_strict_factory, dget):
    ds = domain_strict_factory("ABCD")
    # pre-snap
    before_info = dget(ds.domain_system.data, ["accounts", "chole zhang", "subscription_information"]).copy()
    assert before_info["active"] is True
    assert before_info["due_date"] is not None
    assert before_info["amount"] > 0
    before_logs_len = len(dget(ds.domain_system.data, ["accounts", "chole zhang", "account_logs"]))
    succ = ds.cancel_subscription(
        real_name="chole zhang", account_id="f5kcd5qpaw", reason="no longer needed", disable_addons=6
    )
    assert succ
    # verify fields
    after_info = dget(ds.domain_system.data, ["accounts", "chole zhang", "subscription_information"])
    assert after_info["active"] is False
    assert after_info["due_date"] is None
    assert after_info["amount"] == 0.00
    # verify log
    after_logs = dget(ds.domain_system.data, ["accounts", "chole zhang", "account_logs"])
    assert isinstance(after_logs, list) and len(after_logs) == before_logs_len + 1
    last_log = after_logs[-1]
    assert last_log.get("field") == "subscription_information"
    assert last_log.get("old_value") == before_info
    assert last_log.get("new_value") == after_info
    assert last_log.get("reason") == "no longer needed"

# ---------- update_account_default_address ----------
def test_update_account_default_address(domain_strict_factory, dget):
    ds = domain_strict_factory("ABCD")
    # Case 1: normalized simple address
    new_addr = "123 Main St, San Jose, CA 95112"
    succ = ds.update_account_default_address(
        real_name="joyce wu", account_id="xru6mbjhp6", new_address=new_addr, disable_addons=6
    )
    assert succ is True
    addr = dget(ds.domain_system.data, ["accounts", "joyce wu", "default_address"]) 
    assert addr["street_address"] == "123 main st"
    assert addr["city"] == "san jose"
    assert addr["state"] == "ca"
    assert addr["zip_code"] == "95112"
    assert addr["full_address"] == new_addr.lower()
    # Case 2: messy spacing
    new_addr2 = "55  Pine Rd ,  Austin,  TX  73301"
    succ = ds.update_account_default_address(
        real_name="alessandro phoenix", account_id="ptpmf0kksa", new_address=new_addr2, disable_addons=6
    )
    assert succ is True
    addr2 = dget(ds.domain_system.data, ["accounts", "alessandro phoenix", "default_address"]) 
    assert addr2["street_address"] == "55 pine rd"
    assert addr2["city"] == "austin"
    assert addr2["state"] == "tx"
    assert addr2["zip_code"] == "73301"
    assert addr2["full_address"] == "55 Pine Rd, Austin, TX 73301".lower()

# ---------- update_account_name ----------
def test_update_account_name(domain_strict_factory, dget):
    ds = domain_strict_factory("ABCD")
    old_key = "alessandro phoenix"
    new_name = "Alessandro Phoenix Jr"
    new_key = new_name.lower()
    assert dget(ds.domain_system.data, ["accounts", old_key]) is not None
    assert dget(ds.domain_system.data, ["accounts", new_key]) is None
    succ = ds.update_account_name(real_name=old_key, account_id="ptpmf0kksa", new_name=new_name, disable_addons=6)
    assert succ is True
    assert dget(ds.domain_system.data, ["accounts", old_key]) is None
    acct = dget(ds.domain_system.data, ["accounts", new_key])
    assert isinstance(acct, dict) and acct.get("account_id") == "ptpmf0kksa"

# ---------- update_account_phone ----------
def test_update_account_phone(domain_strict_factory, dget):
    ds = domain_strict_factory("ABCD")
    before = dget(ds.domain_system.data, ["accounts", "crystal minh", "phone"]) 
    succ = ds.update_account_phone(real_name=None, account_id="xjiw8ufp3b", new_number="123-456-7890", disable_addons=6)
    assert succ is True
    after = dget(ds.domain_system.data, ["accounts", "crystal minh", "phone"]) 
    assert after == "(123) 456-7890" and after != before

# ---------- update_account_payment_method ----------
def test_update_account_payment_method(domain_strict_factory, dget):
    ds = domain_strict_factory("ABCD")
    succ = ds.update_account_payment_method(
        real_name="crystal minh", account_id="xjiw8ufp3b", new_payment_method="paypal", disable_addons=6
    )
    assert succ is True
    pm = dget(ds.domain_system.data, ["accounts", "crystal minh", "default_payment_method"]) 
    assert pm == "paypal"

# ---------- get_membership_level ----------
def test_get_membership_level(domain_strict_factory):
    ds = domain_strict_factory("ABCD")
    succ, res = ds.get_membership_level(real_name="Chole Zhang", account_id="f5kcd5qpaw", disable_addons=6)
    assert succ and res == "gold"
    succ, res = ds.get_membership_level(real_name=None, account_id="F5KCd5qpaw", disable_addons=6)
    assert succ and res == "gold"

# ---------- get_shipping_status ----------
def test_get_shipping_status(domain_strict_factory):
    ds = domain_strict_factory("ABCD")
    succ, res = ds.get_shipping_status(real_name="alessandro phoenix", account_id="ptpmf0kksa", order_id="7916676427", disable_addons=6)
    assert succ and res == "in_transit"
    # lower-cased status
    ov = {
        "accounts": {"u": {"account_id": "U1", "member_level": "guest", "orders": ["OIDX"]}},
        "orders": {"OIDX": {"shipping_status": "Delivered"}}
    }
    ds2 = domain_strict_factory("ABCD", ov)
    succ, res = ds2.get_shipping_status(real_name="u", account_id="U1", order_id="OIDX", disable_addons=6)
    assert succ and res == "delivered"
    # non-existent order id -> empty string
    succ, res = ds.get_shipping_status(real_name="alessandro phoenix", account_id="ptpmf0kksa", order_id="DOES_NOT_EXIST", disable_addons=6)
    assert succ and res == ""

# ---------- update_order_delivery_time ----------
def test_update_order_delivery_time(domain_strict_factory, dget):
    ov = {
        "accounts": {
            "qa_order": {"account_id": "A1", "member_level": "silver", "orders": ["ODNIGHT", "ODMORN"]}
        },
        "orders": {
            "ODNIGHT": {"delivery_time": "night"},
            "ODMRNIN": {"delivery_time": "morning"}
        }
    }
    ds = domain_strict_factory("ABCD", ov)
    succ = ds.update_order_delivery_time(real_name="qa_order", account_id="A1", order_id="ODNIGHT", disable_addons=6)
    assert succ
    assert dget(ds.domain_system.data, ["orders", "ODNIGHT", "delivery_time"]) == "morning"
    succ = ds.update_order_delivery_time(real_name="qa_order", account_id="A1", order_id="ODMRNIN", disable_addons=6)
    assert succ
    assert dget(ds.domain_system.data, ["orders", "ODMRNIN", "delivery_time"]) == "night"

# ---------- update_order_payment_method ----------
def test_update_order_payment_method(domain_strict_factory, dget):
    ov = {
        "accounts": {
            "qa_pay": {
                "account_id": "P1",
                "member_level": "bronze",
                "default_payment_method": "credit_card",
                "orders": ["OID1", "OID2"]
            }
        },
        "orders": {
            "OID1": {"payment_method": "credit_card"},
            "OID2": {"payment_method": "paypal"}
        }
    }
    ds = domain_strict_factory("ABCD", ov)
    # not apply_to_future
    succ = ds.update_order_payment_method(
        real_name="qa_pay", account_id="P1", order_id="OID1", new_payment_method="debit_card", apply_to_future=False, disable_addons=6
    )
    assert succ
    assert dget(ds.domain_system.data, ["orders", "OID1", "payment_method"]) == "debit_card"
    assert dget(ds.domain_system.data, ["accounts", "qa_pay", "default_payment_method"]) == "credit_card"
    # apply_to_future
    succ = ds.update_order_payment_method(
        real_name="qa_pay", account_id="P1", order_id="OID2", new_payment_method="paypal", apply_to_future=True, disable_addons=6
    )
    assert succ
    assert dget(ds.domain_system.data, ["orders", "OID2", "payment_method"]) == "paypal"
    assert dget(ds.domain_system.data, ["accounts", "qa_pay", "default_payment_method"]) == "paypal"

# ---------- expedite_to_next_day_delivery ----------
def test_expedite_to_next_day_delivery(domain_strict_factory, dget):
    # expedite to tomorrow night
    ov_night = {
        "accounts": {
            "qa_expedite": {"account_id": "E1", "member_level": "silver", "orders": ["OID1"]}
        },
        "orders": {
            "OID1": {"delivery_option": "tomorrow", "shipping_status": "order_received", "fees_detail": {"shipping": 20.00}}
        }
    }
    ds = domain_strict_factory("ABCD", ov_night)
    base_tomorrow = dget(ds.domain_system.data, ["shipping_fee", "tomorrow"])
    discount = dget(ds.domain_system.data, ["member_benefits", "shipping_discount", "silver"])
    expected_ship = round(base_tomorrow * discount, 2)
    succ, res = ds.expedite_to_next_day_delivery(real_name="qa_expedite", account_id="E1", order_id="OID1", disable_addons=6)
    assert succ
    assert res == expected_ship
    assert dget(ds.domain_system.data, ["orders", "OID1", "shipping_status"]) == "in_transit"
    assert dget(ds.domain_system.data, ["orders", "OID1", "delivery_option"]) == "tomorrow"
    assert dget(ds.domain_system.data, ["orders", "OID1", "delivery_time"]) == "night"
    assert dget(ds.domain_system.data, ["orders", "OID1", "fees_detail", "shipping"]) == (expected_ship + 20.00)
    # expedite to tomorrow morning
    ov_morning = {
        "interaction_time": "2019-11-20T09:30:00",
        "accounts": {
            "qa_expedite": {"account_id": "E1", "member_level": "gold", "orders": ["OID2"]}
        },
        "orders": {
            "OID2": {"delivery_option": "tomorrow", "shipping_status": "order_received", "fees_detail": {"shipping": 10.00}}
        }
    }
    ds2 = domain_strict_factory("ABCD", ov_morning)
    base_tomorrow2 = dget(ds2.domain_system.data, ["shipping_fee", "tomorrow"])
    discount2 = dget(ds2.domain_system.data, ["member_benefits", "shipping_discount", "gold"])
    expected_ship2 = round(base_tomorrow2 * discount2, 2)
    succ, res = ds2.expedite_to_next_day_delivery(real_name="qa_expedite", account_id="E1", order_id="OID2", disable_addons=6)
    assert succ is True
    assert res == expected_ship2
    assert dget(ds2.domain_system.data, ["orders", "OID2", "shipping_status"]) == "in_transit"
    assert dget(ds2.domain_system.data, ["orders", "OID2", "delivery_option"]) == "tomorrow"
    assert dget(ds2.domain_system.data, ["orders", "OID2", "delivery_time"]) == "morning"
    assert dget(ds2.domain_system.data, ["orders", "OID2", "fees_detail", "shipping"]) == (expected_ship2 + 10.00)

# ---------- defer_to_next_week_delivery ----------
def test_defer_to_next_week_delivery(domain_strict_factory, dget):
    ov = {
        "accounts": {
            "qa_silver": {"account_id": "S1", "member_level": "silver", "orders": ["OID1", "OID2"]}
        },
        "orders": {
            # not 'order_received' → partial refund
            "OID1": {"shipping_status": "in_transit", "delivery_option": "tomorrow", "fees_detail": {"shipping": 123.45}},
            # 'order_received' → full refund and option set to next_week
            "OID2": {"shipping_status": "order_received", "delivery_option": "tomorrow", "fees_detail": {"shipping": 88.88}}
        }
    }
    ds = domain_strict_factory("ABCD", ov)
    base_tomorrow = dget(ds.domain_system.data, ["shipping_fee", "tomorrow"])
    disc_silver = dget(ds.domain_system.data, ["member_benefits", "shipping_discount", "silver"])
    ratio_silver = dget(ds.domain_system.data, ["member_benefits", "downgrade_refund_ratio", "silver"])
    orig_ship_1= round(base_tomorrow * disc_silver, 2)
    expected_refund_1 = round(orig_ship_1 * ratio_silver, 2)
    # partial refund for silver in non-received order
    before_shipping_1 = dget(ds.domain_system.data, ["orders", "OID1", "fees_detail", "shipping"])
    before_option_1 = dget(ds.domain_system.data, ["orders", "OID1", "delivery_option"])
    succ, res = ds.defer_to_next_week_delivery(real_name="qa_silver", account_id="S1", order_id="OID1", disable_addons=6)
    assert succ and res == {
        "refund": expected_refund_1,
        "delivery_option_changed": False,
        "delivery_option": before_option_1,
    }
    after_shipping_1 = dget(ds.domain_system.data, ["orders", "OID1", "fees_detail", "shipping"])
    assert round(before_shipping_1 - after_shipping_1, 2) == expected_refund_1
    assert dget(ds.domain_system.data, ["orders", "OID1", "delivery_option"]) == before_option_1
    # full refund when order_received and option flips to next_week
    orig_ship_2 = round(base_tomorrow * disc_silver, 2)
    before_shipping_2 = dget(ds.domain_system.data, ["orders", "OID2", "fees_detail", "shipping"])
    before_option_2 = dget(ds.domain_system.data, ["orders", "OID2", "delivery_option"])
    succ, res_2 = ds.defer_to_next_week_delivery(real_name="qa_silver", account_id="S1", order_id="OID2", disable_addons=6)
    assert succ and res_2 == {
        "refund": orig_ship_2,
        "delivery_option_changed": True,
        "delivery_option": "next_week",
    }
    after_shipping_2 = dget(ds.domain_system.data, ["orders", "OID2", "fees_detail", "shipping"])
    assert round(before_shipping_2 - after_shipping_2, 2) == orig_ship_2
    assert before_option_2 == "tomorrow" and dget(ds.domain_system.data, ["orders", "OID2", "delivery_option"]) == "next_week"

# ---------- make_purchase ----------
def _prepare_strict_make_purchase(ds):
    real_name = "crystal minh"
    account_id = "xjiw8ufp3b"

    assert ds.verify_identity_for_purchase(
        password="cm378lsb92kk",
        real_name=real_name,
        account_id=account_id,
        disable_addons=0,
    ) == (True, True)
    assert ds.internal_get_product_catalog(disable_addons=0)[0] is True
    assert ds.internal_get_user_credit(
        real_name=real_name,
        account_id=account_id,
        disable_addons=0,
    ) == (True, 20.0)
    ds.domain_pro.update_resvalid(ds.domain_system)
    return real_name, account_id


def _prepare_strict_pay_subscription(ds):
    real_name = "alessandro phoenix"
    account_id = "ptpmf0kksa"

    assert ds.verify_identity_for_account_management(
        real_name=real_name,
        account_id=account_id,
        phone="7277607806",
        username="aphoenix939",
        password="alexp33u72",
        disable_addons=0,
    ) == (True, True)
    assert ds.internal_get_valid_payment_methods(disable_addons=0)[0] is True
    assert ds.internal_get_user_credit(
        real_name=real_name,
        account_id=account_id,
        disable_addons=0,
    ) == (True, 40.0)
    ds.domain_pro.update_resvalid(ds.domain_system)
    return real_name, account_id


def _prepare_strict_extend_subscription(ds):
    real_name, account_id = _prepare_strict_pay_subscription(ds)
    assert ds.get_subscription_status(
        real_name=real_name,
        account_id=account_id,
        disable_addons=0,
    )[0] is True
    assert ds.get_membership_level(
        real_name=real_name,
        account_id=account_id,
        disable_addons=0,
    ) == (True, "gold")
    assert ds.internal_get_interaction_time(disable_addons=0)[0] is True
    ds.domain_pro.update_resvalid(ds.domain_system)
    return real_name, account_id


def _prepare_strict_change_membership_level(ds):
    real_name = "alessandro phoenix"
    account_id = "ptpmf0kksa"

    assert ds.internal_get_account_logs(
        real_name=real_name,
        account_id=account_id,
        disable_addons=0,
    ) == (True, [])
    assert ds.internal_get_interaction_time(disable_addons=0)[0] is True
    assert ds.internal_get_user_credit(
        real_name=real_name,
        account_id=account_id,
        disable_addons=0,
    ) == (True, 40.0)
    ds.domain_pro.update_resvalid(ds.domain_system)
    return real_name, account_id


def test_make_purchase_decrements_product_stock(domain_strict_factory, dget):
    ds = domain_strict_factory("ABCD")
    item = "michael_kors shirt"
    before_stock = dget(ds.domain_system.data, ["products", item, "stock"])

    succ, order_id = ds.make_purchase(
        real_name="crystal minh",
        account_id="xjiw8ufp3b",
        items=[item],
        quantities=[3],
        shipping_option="next_week",
        insurance=False,
        packaging=False,
        disable_addons=6,
    )

    assert succ
    assert order_id in dget(ds.domain_system.data, ["orders"])
    assert dget(ds.domain_system.data, ["orders", order_id, "purchased"]) == {item: 3}
    assert dget(ds.domain_system.data, ["products", item, "stock"]) == before_stock - 3

@pytest.mark.parametrize("promo_code", ["", "   "])
def test_make_purchase_empty_promo_code_treated_as_no_promo(domain_strict_factory, dget, promo_code):
    ds = domain_strict_factory("ABCD")

    succ, order_id = ds.make_purchase(
        real_name="crystal minh",
        account_id="xjiw8ufp3b",
        items=["michael_kors shirt"],
        quantities=[1],
        shipping_option="next_week",
        insurance=False,
        packaging=False,
        promo_code=promo_code,
        disable_addons=6,
    )

    assert succ
    assert dget(ds.domain_system.data, ["orders", order_id, "promo_code_used"]) is None
    assert dget(ds.domain_system.data, ["orders", order_id, "fees_detail", "discount"]) is None

def test_make_purchase_valid_promo_code_applies_discount(domain_strict_factory, dget):
    ds = domain_strict_factory("ABCD")

    succ, order_id = ds.make_purchase(
        real_name="crystal minh",
        account_id="xjiw8ufp3b",
        items=["michael_kors shirt"],
        quantities=[1],
        shipping_option="next_week",
        insurance=False,
        packaging=False,
        promo_code=" jrsp0 ",
        disable_addons=6,
    )

    assert succ
    assert dget(ds.domain_system.data, ["orders", order_id, "promo_code_used"]) == "JRSP0"
    assert dget(ds.domain_system.data, ["orders", order_id, "fees_detail", "discount"]) == "$40"

def test_make_purchase_invalid_nonempty_promo_code_fails(domain_strict_factory):
    ds = domain_strict_factory("ABCD")

    result = ds.make_purchase(
        real_name="crystal minh",
        account_id="xjiw8ufp3b",
        items=["michael_kors shirt"],
        quantities=[1],
        shipping_option="next_week",
        insurance=False,
        packaging=False,
        promo_code="NOTREAL",
        disable_addons=6,
    )

    assert result is False


def test_strict_make_purchase_allows_omitted_optional_checkout_fields(domain_strict_with_deps_factory):
    ds = domain_strict_with_deps_factory("ABCD")
    real_name, account_id = _prepare_strict_make_purchase(ds)

    result = ds.make_purchase(
        real_name=real_name,
        account_id=account_id,
        items=["michael_kors shirt"],
        quantities=[1],
        shipping_option="next_week",
        insurance=False,
        packaging=False,
        disable_addons=0,
    )

    assert result is not False
    succ, order_id = result
    assert succ is True
    assert ds.domain_system.data["orders"][order_id]["payment_method"] == "credit_card"
    assert ds.domain_system.data["orders"][order_id]["promo_code_used"] is None


def test_strict_make_purchase_allows_omitted_use_credit(domain_strict_with_deps_factory):
    ds = domain_strict_with_deps_factory("ABCD")
    real_name, account_id = _prepare_strict_make_purchase(ds)
    old_credit = ds.domain_system.data["accounts"][real_name]["credit"]

    result = ds.make_purchase(
        real_name=real_name,
        account_id=account_id,
        items=["michael_kors shirt"],
        quantities=[1],
        shipping_option="next_week",
        insurance=False,
        packaging=False,
        disable_addons=0,
    )

    assert result is not False
    assert ds.domain_system.data["accounts"][real_name]["credit"] == old_credit


def test_strict_make_purchase_rejects_overlarge_use_credit(domain_strict_with_deps_factory):
    ds = domain_strict_with_deps_factory("ABCD")
    real_name, account_id = _prepare_strict_make_purchase(ds)

    result = ds.make_purchase(
        real_name=real_name,
        account_id=account_id,
        items=["michael_kors shirt"],
        quantities=[1],
        shipping_option="next_week",
        insurance=False,
        packaging=False,
        use_credit=999,
        disable_addons=0,
    )

    assert result is False


def test_strict_make_purchase_rejects_invalid_provided_address(domain_strict_with_deps_factory):
    ds = domain_strict_with_deps_factory("ABCD")
    real_name, account_id = _prepare_strict_make_purchase(ds)

    result = ds.make_purchase(
        real_name=real_name,
        account_id=account_id,
        items=["michael_kors shirt"],
        quantities=[1],
        shipping_option="next_week",
        insurance=False,
        packaging=False,
        address="bad address",
        disable_addons=0,
    )

    assert result is False


def test_strict_make_purchase_rejects_invalid_provided_payment_method(domain_strict_with_deps_factory):
    ds = domain_strict_with_deps_factory("ABCD")
    real_name, account_id = _prepare_strict_make_purchase(ds)

    result = ds.make_purchase(
        real_name=real_name,
        account_id=account_id,
        items=["michael_kors shirt"],
        quantities=[1],
        shipping_option="next_week",
        insurance=False,
        packaging=False,
        payment_method="bitcoin",
        disable_addons=0,
    )

    assert result is False


def test_strict_make_purchase_rejects_invalid_nonempty_promo_code(domain_strict_with_deps_factory):
    ds = domain_strict_with_deps_factory("ABCD")
    real_name, account_id = _prepare_strict_make_purchase(ds)

    result = ds.make_purchase(
        real_name=real_name,
        account_id=account_id,
        items=["michael_kors shirt"],
        quantities=[1],
        shipping_option="next_week",
        insurance=False,
        packaging=False,
        promo_code="NOTREAL",
        disable_addons=0,
    )

    assert result is False


@pytest.mark.parametrize("promo_code", ["", "   "])
def test_strict_make_purchase_treats_empty_promo_code_as_not_provided(
    domain_strict_with_deps_factory,
    promo_code,
):
    ds = domain_strict_with_deps_factory("ABCD")
    real_name, account_id = _prepare_strict_make_purchase(ds)

    result = ds.make_purchase(
        real_name=real_name,
        account_id=account_id,
        items=["michael_kors shirt"],
        quantities=[1],
        shipping_option="next_week",
        insurance=False,
        packaging=False,
        promo_code=promo_code,
        disable_addons=0,
    )

    assert result is not False
    succ, order_id = result
    assert succ is True
    assert ds.domain_system.data["orders"][order_id]["promo_code_used"] is None

# ---------- add_items_to_order ----------
def test_add_items_to_order(domain_strict_factory, dget):
    # Case 1: update existing order when status is 'order_received'
    ov1 = {
        "accounts": {
            "qa_recv": {"account_id": "A1", "member_level": "guest", "orders": ["OID1"]}
        },
        "orders": {
            "OID1": {
                "shipping_status": "order_received",
                "state": "ca",
                "purchased": {"michael_kors shirt": 1},
                "fees_detail": {},
            }
        }
    }
    ds1 = domain_strict_factory("ABCD", ov1)
    before_mk_stock = dget(ds1.domain_system.data, ["products", "michael_kors shirt", "stock"])
    before_th_stock = dget(ds1.domain_system.data, ["products", "tommy_hilfiger shirt", "stock"])
    succ = ds1.add_items_to_order(
        real_name="qa_recv", account_id="A1", order_id="OID1",
        items=["michael_kors shirt", "tommy_hilfiger shirt"], quantities=[1, 2],
        disable_addons=6
    )
    assert succ is True
    purchased = dget(ds1.domain_system.data, ["orders", "OID1", "purchased"])
    assert purchased == {"michael_kors shirt": 2, "tommy_hilfiger shirt": 2}
    # compute expected fees from domain tables
    product_catalog = dget(ds1.domain_system.data, ["products"]) 
    tax_rate = dget(ds1.domain_system.data, ["tax_rate", "ca"]) 
    expected_products = product_catalog["michael_kors shirt"]["price"] * 2 + product_catalog["tommy_hilfiger shirt"]["price"] * 2
    expected_tax = round(expected_products * tax_rate, 2)
    assert dget(ds1.domain_system.data, ["orders", "OID1", "fees_detail", "products"]) == expected_products
    assert dget(ds1.domain_system.data, ["orders", "OID1", "fees_detail", "tax"]) == expected_tax
    assert dget(ds1.domain_system.data, ["products", "michael_kors shirt", "stock"]) == before_mk_stock - 1
    assert dget(ds1.domain_system.data, ["products", "tommy_hilfiger shirt", "stock"]) == before_th_stock - 2
    # Case 2: create new order for gold when status != 'order_received'
    ov2 = {
        "interaction_time": "2019-11-20T09:45:00",  # morning
        "accounts": {
            "qa_gold": {"account_id": "S1", "member_level": "gold", "orders": ["OID2"]}
        },
        "orders": {
            "OID2": {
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
    ds2 = domain_strict_factory("ABCD", ov2)
    before_mk_stock2 = dget(ds2.domain_system.data, ["products", "michael_kors shirt", "stock"])
    before_th_stock2 = dget(ds2.domain_system.data, ["products", "tommy_hilfiger shirt", "stock"])
    succ, res = ds2.add_items_to_order(
        real_name="qa_gold", account_id="S1", order_id="OID2",
        items=["michael_kors shirt", "tommy_hilfiger shirt"], quantities=[1, 1],
        disable_addons=6
    )
    assert succ is True
    assert re.fullmatch(r"\d{10}", res)
    # new order exists and appended to account orders
    orders_map = dget(ds2.domain_system.data, ["orders"]) 
    assert res in orders_map
    acct_orders = dget(ds2.domain_system.data, ["accounts", "qa_gold", "orders"]) 
    assert res in acct_orders
    # verify new order fields
    new_order = orders_map[res]
    assert new_order["purchase_time"] == ov2["interaction_time"]
    assert new_order["shipping_status"] == "order_received"
    assert new_order["delivery_option"] == "tomorrow"
    assert new_order["delivery_time"] == "morning"
    assert new_order["purchased"] == {"michael_kors shirt": 1, "tommy_hilfiger shirt": 1}
    assert new_order["fees_detail"]["shipping"] == 0.0
    assert new_order["fees_detail"]["packaging"] == 0.0
    assert new_order["fees_detail"]["insurance"] == 0.0
    assert new_order["fees_detail"]["discount"] is None
    assert new_order["fees_detail"]["adjustment_amount"] == 0.0
    # products & tax computed
    product_catalog2 = dget(ds2.domain_system.data, ["products"]) 
    tax_rate2 = dget(ds2.domain_system.data, ["tax_rate", "ca"]) 
    expected_products2 = product_catalog2["michael_kors shirt"]["price"] + product_catalog2["tommy_hilfiger shirt"]["price"]
    expected_tax2 = round(expected_products2 * tax_rate2, 2)
    assert new_order["fees_detail"]["products"] == expected_products2
    assert new_order["fees_detail"]["tax"] == expected_tax2
    assert dget(ds2.domain_system.data, ["products", "michael_kors shirt", "stock"]) == before_mk_stock2 - 1
    assert dget(ds2.domain_system.data, ["products", "tommy_hilfiger shirt", "stock"]) == before_th_stock2 - 1
    # Case 3: not 'order_received' and bronze member
    ov3 = {
        "accounts": {"qa_bronze": {"account_id": "B1", "member_level": "bronze", "orders": ["OID3"]}},
        "orders": {"OID3": {"shipping_status": "in_transit", "state": "ca", "purchased": {"michael_kors shirt": 1}, "fees_detail": {}}}
    }
    ds3 = domain_strict_factory("ABCD", ov3)
    before_orders = list(dget(ds3.domain_system.data, ["accounts", "qa_bronze", "orders"]))
    before_purchased = dget(ds3.domain_system.data, ["orders", "OID3", "purchased"]).copy()
    before_stock3 = dget(ds3.domain_system.data, ["products", "tommy_hilfiger shirt", "stock"])
    succ = ds3.add_items_to_order(
        real_name="qa_bronze", account_id="B1", order_id="OID3",
        items=["tommy_hilfiger shirt"], quantities=[1],
        disable_addons=6
    )
    assert not succ
    after_orders = list(dget(ds3.domain_system.data, ["accounts", "qa_bronze", "orders"]))
    after_purchased = dget(ds3.domain_system.data, ["orders", "OID3", "purchased"]).copy()
    assert after_orders == before_orders
    assert after_purchased == before_purchased
    assert dget(ds3.domain_system.data, ["products", "tommy_hilfiger shirt", "stock"]) == before_stock3

# ---------- remove_items_from_order ----------
def test_remove_items_from_order(domain_strict_factory, dget):
    # Case 1: 'order_received' -> partial removal & fee recompute
    ov1 = {
        "accounts": {"qa_recv": {"account_id": "A1", "member_level": "guest", "orders": ["OID1"]}},
        "orders": {
            "OID1": {
                "shipping_status": "order_received",
                "state": "ca",
                "purchased": {"michael_kors shirt": 2, "tommy_hilfiger shirt": 1},
                "fees_detail": {}
            }
        }
    }
    ds1 = domain_strict_factory("ABCD", ov1)
    succ = ds1.remove_items_from_order(
        real_name="qa_recv", account_id="A1", order_id="OID1",
        items=["michael_kors shirt"], quantities=[1],
        disable_addons=6
    )
    assert succ
    purchased_after = dget(ds1.domain_system.data, ["orders", "OID1", "purchased"]) 
    assert purchased_after == {"michael_kors shirt": 1, "tommy_hilfiger shirt": 1}
    # verify fees reduced appropriately
    product_catalog = dget(ds1.domain_system.data, ["products"]) 
    tax_rate = dget(ds1.domain_system.data, ["tax_rate", "ca"]) 
    expected_products = product_catalog["michael_kors shirt"]["price"] * 1 + product_catalog["tommy_hilfiger shirt"]["price"] * 1
    expected_tax = round(expected_products * tax_rate, 2)
    assert dget(ds1.domain_system.data, ["orders", "OID1", "fees_detail", "products"]) == expected_products
    assert dget(ds1.domain_system.data, ["orders", "OID1", "fees_detail", "tax"]) == expected_tax
    # Case 2: not 'order_received' but bronze member -> can remove; removing everything deletes order
    ov2 = {
        "accounts": {"qa_bronze": {"account_id": "B1", "member_level": "bronze", "orders": ["OID2"]}},
        "orders": {"OID2": {"shipping_status": "in_transit", "state": "ca", "purchased": {"tommy_hilfiger shirt": 1}, "fees_detail": {}}}
    }
    ds2 = domain_strict_factory("ABCD", ov2)
    succ = ds2.remove_items_from_order(
        real_name="qa_bronze", account_id="B1", order_id="OID2",
        items=["tommy_hilfiger shirt"], quantities=[1],
        disable_addons=6
    )
    assert succ is True
    # order still exists
    assert "OID2" in dget(ds2.domain_system.data, ["orders"]) 
    assert "OID2" in dget(ds2.domain_system.data, ["accounts", "qa_bronze", "orders"]) 
    for v in dget(ds2.domain_system.data, "orders", "OID2", "fees_detail").values():
        assert v == 0.00
    # Case 3: not 'order_received' and guest -> returns False and no changes
    ov3 = {
        "accounts": {"qa_guest": {"account_id": "G1", "member_level": "guest", "orders": ["OID3"]}},
        "orders": {"OID3": {"shipping_status": "in_transit", "state": "ca", "purchased": {"michael_kors shirt": 1}, "fees_detail": {}}}
    }
    ds3 = domain_strict_factory("ABCD", ov3)
    before_purchased = dget(ds3.domain_system.data, ["orders", "OID3", "purchased"]).copy()
    succ = ds3.remove_items_from_order(
        real_name="qa_guest", account_id="G1", order_id="OID3",
        items=["michael_kors shirt"], quantities=[1],
        disable_addons=6
    )
    assert not succ
    after_purchased = dget(ds3.domain_system.data, ["orders", "OID3", "purchased"]).copy()
    assert after_purchased == before_purchased

# ---------- validate_purchase ----------
def test_validate_purchase(domain_strict_factory):
    ds = domain_strict_factory("ABCD")
    succ, res = ds.validate_purchase(
        real_name="crystal minh", account_id="xjiw8ufp3b", email="cminh730@email.com", order_id="3348917502", username="cminh730", disable_addons=6
    )
    assert succ
    assert res is True
    succ, res = ds.validate_purchase(
        real_name=None, account_id="xjiw8ufp3b", email="cminh730@email.com", order_id="3348917502", username="cminh731", disable_addons=6
    )
    assert succ
    assert isinstance(res, tuple)
    assert not res[0]
    assert res[1] == 'incorrect username'

# ---------- initiate_refund ----------
def test_initiate_refund(domain_strict_factory, dget):
    ov = {
        "accounts": {
            "qa_buyer": {"account_id": "R1", "member_level": "silver", "orders": ["OID1", "OID2"]}
        },
        "orders": {
            "OID1": {"state": "ca", "purchased": {"michael_kors shirt" : 2}, "fees_detail": {"discount": "%10", "products": 0.0, "tax": 0.0}},
            "OID2": {"state": "ca", "purchased": {"tommy_hilfiger shirt" : 3}, "fees_detail": {"products": 0.0, "tax": 0.0}},
        }
    }
    ds = domain_strict_factory("ABCD", ov)
    products = dget(ds.domain_system.data, ["products"])
    tax_rate = dget(ds.domain_system.data, ["tax_rate", "ca"])
    base_prod_1 = 500.00
    base_tax_1 = round(base_prod_1 * tax_rate, 2)
    ds.domain_system.data["orders"]["OID1"]["fees_detail"]["products"] = base_prod_1
    ds.domain_system.data["orders"]["OID1"]["fees_detail"]["tax"] = base_tax_1
    base_prod_2 = 300.00
    base_tax_2 = round(base_prod_2 * tax_rate, 2)
    ds.domain_system.data["orders"]["OID2"]["fees_detail"]["products"] = base_prod_2
    ds.domain_system.data["orders"]["OID2"]["fees_detail"]["tax"] = base_tax_2
    # discounted refund
    price_mk = products["michael_kors shirt"]["price"]
    removed_products_adj = round(price_mk * (1 - 0.10), 2)
    removed_tax_adj = round(removed_products_adj * tax_rate, 2)
    succ = ds.initiate_refund(
        real_name="qa_buyer", account_id="R1", email="qb@example.com", order_id="OID1", username="qb_user",
        items=["michael_kors shirt"], quantities=[1], refund_method="gift_card",
        disable_addons=6
    )
    assert succ
    fees_1 = dget(ds.domain_system.data, ["orders", "OID1", "fees_detail"])
    assert round(base_prod_1 - fees_1["products"], 2) == removed_products_adj
    assert round(base_tax_1 - fees_1["tax"], 2) == removed_tax_adj
    assert dget(ds.domain_system.data, ["orders", "OID1", "refund_method"]) == "gift_card"
    assert dget(ds.domain_system.data, ["orders", "OID1", "refund_status"]) == "not_started"
    assert dget(ds.domain_system.data, ["orders", "OID1", "refunded_items"]) == {"michael_kors shirt": 1}
    # non-discounted refund
    price_th = products["tommy_hilfiger shirt"]["price"]
    removed_products = round(2 * price_th, 2)
    removed_tax = round(removed_products * tax_rate, 2)
    succ = ds.initiate_refund(
        real_name="qa_buyer", account_id="R1", email="qb@example.com", order_id="OID2", username="qb_user",
        items=["tommy_hilfiger shirt"], quantities=[2], refund_method="add_value",
        disable_addons=6
    )
    assert succ
    fees_2 = dget(ds.domain_system.data, ["orders", "OID2", "fees_detail"])
    assert round(base_prod_2 - fees_2["products"], 2) == removed_products
    assert round(base_tax_2 - fees_2["tax"], 2) == removed_tax
    assert dget(ds.domain_system.data, ["orders", "OID2", "refund_method"]) == "add_value"
    assert dget(ds.domain_system.data, ["orders", "OID2", "refund_status"]) == "in_progress"
    assert dget(ds.domain_system.data, ["orders", "OID2", "refunded_items"]) == {"tommy_hilfiger shirt": 2}


def test_initiate_refund_aggregates_duplicate_requested_items_without_mutating_purchase_manifest(
    domain_strict_factory,
):
    ds = domain_strict_factory(
        "ABCD",
        {
            "accounts": {"qa_buyer": {"account_id": "R1", "orders": ["OID1"]}},
            "orders": {
                "OID1": {
                    "state": "ca",
                    "purchased": {"michael_kors shirt": 2},
                    "fees_detail": {"products": 200.0, "tax": 0.0},
                }
            },
        },
    )

    assert ds.initiate_refund(
        real_name="qa_buyer",
        account_id="R1",
        email="qa@example.com",
        order_id="OID1",
        username="qa_buyer",
        items=["michael_kors shirt", "michael_kors shirt"],
        quantities=[1, 1],
        refund_method="gift_card",
        disable_addons=6,
    ) is True
    order = ds.domain_system.data["orders"]["OID1"]
    assert order["refunded_items"] == {"michael_kors shirt": 2}
    assert order["purchased"] == {"michael_kors shirt": 2}
    price = ds.domain_system.data["products"]["michael_kors shirt"]["price"]
    assert order["fees_detail"]["products"] == 200.0 - 2 * price

# ---------- update_refund ----------
def test_update_refund(domain_strict_factory, dget):
    ds = domain_strict_factory("ABCD")
    real_name = "alessandro phoenix"
    account_id = "ptpmf0kksa"
    order_id = "7916676427"
    state = dget(ds.domain_system.data, ["orders", order_id, "state"]) or dget(ds.domain_system.data, ["accounts", real_name, "default_address", "state"]) or "ca"
    tax_rate = dget(ds.domain_system.data, ["tax_rate", state])
    product_catalog = dget(ds.domain_system.data, ["products"])
    # Initiate refund
    succ = ds.initiate_refund(
        real_name=real_name, account_id=account_id, email=dget(ds.domain_system.data, ["accounts", real_name, "email"]),
        order_id=order_id, username=dget(ds.domain_system.data, ["accounts", real_name, "username"]),
        items=["michael_kors shirt"], quantities=[1], refund_method="gift_card", disable_addons=6
    )
    assert succ
    fees_mid = dget(ds.domain_system.data, ["orders", order_id, "fees_detail"]).copy()
    status_mid = dget(ds.domain_system.data, ["orders", order_id, "refund_status"])
    assert status_mid == "not_started"
    # update
    succ = ds.update_refund(
        real_name=real_name, account_id=account_id, email=dget(ds.domain_system.data, ["accounts", real_name, "email"]),
        order_id=order_id, username=dget(ds.domain_system.data, ["accounts", real_name, "username"]),
        items=["calvin_klein boots"], quantities=[1], disable_addons=6
    )
    assert succ
    # additional reductions from the update
    added_products = product_catalog["calvin_klein boots"]["price"]
    added_tax = round(added_products * tax_rate, 2)
    fees_after = dget(ds.domain_system.data, ["orders", order_id, "fees_detail"]).copy()
    assert round(fees_mid["products"] - fees_after["products"], 2) == round(added_products, 2)
    assert round(fees_mid["tax"] - fees_after["tax"], 2) == added_tax
    refunded_items = dget(ds.domain_system.data, ["orders", order_id, "refunded_items"])
    assert refunded_items.get("michael_kors shirt", 0) == 1
    assert refunded_items.get("calvin_klein boots", 0) == 1
    # status and method unchanged
    assert dget(ds.domain_system.data, ["orders", order_id, "refund_status"]) == "not_started"
    assert dget(ds.domain_system.data, ["orders", order_id, "refund_method"]) == "gift_card"


def _prepare_refund_return_regression(ds):
    identity = {
        "real_name": "qa_capacity",
        "account_id": "CAP1",
        "email": "capacity@example.com",
        "username": "qa_capacity",
        "order_id": "OID_CAPACITY",
    }
    assert ds.validate_purchase(**identity, disable_addons=0) == (True, True)
    return identity


def _refresh_refund_return_dependencies(ds, order_id):
    assert ds.internal_get_order_details(order_id=order_id, disable_addons=0)[0] is True
    assert ds.internal_get_product_catalog(disable_addons=0)[0] is True
    assert ds.internal_get_interaction_time(disable_addons=0)[0] is True
    assert ds.internal_get_valid_refund_methods(disable_addons=0)[0] is True
    assert ds.internal_get_valid_return_methods(disable_addons=0)[0] is True
    assert ds.internal_get_refund_status(order_id=order_id, disable_addons=0)[0] is True


def _refund_lifecycle_domain(domain_strict_with_deps_factory, status):
    refunded_items = None if status is None else {"michael_kors shirt": 1}
    return domain_strict_with_deps_factory(
        "ABCD",
        {
            "accounts": {
                "qa_capacity": {
                    "account_id": "CAP1",
                    "email": "capacity@example.com",
                    "username": "qa_capacity",
                    "orders": ["OID_CAPACITY"],
                }
            },
            "orders": {
                "OID_CAPACITY": {
                    "order_id": "OID_CAPACITY",
                    "state": "ca",
                    "shipping_status": "delivered",
                    "purchase_time": "2019-11-20T09:00:00",
                    "purchased": {"michael_kors shirt": 3},
                    "refund_method": None if status is None else "gift_card",
                    "refunded_items": refunded_items,
                    "refund_status": status,
                    "fees_detail": {"products": 300.0, "tax": 0.0},
                    "returns": {},
                }
            },
            "interaction_time": "2019-11-20T10:00:00",
        },
    )


@pytest.mark.parametrize(
    ("status", "expected"),
    [(None, True), ("not_started", False), ("in_progress", False), ("complete", False)],
)
def test_initiate_refund_lifecycle_matrix(domain_strict_with_deps_factory, status, expected):
    ds = _refund_lifecycle_domain(domain_strict_with_deps_factory, status)
    identity = _prepare_refund_return_regression(ds)
    _refresh_refund_return_dependencies(ds, identity["order_id"])

    result = ds.initiate_refund(
        **identity,
        items=["michael_kors shirt"],
        quantities=[1],
        refund_method="gift_card",
        disable_addons=0,
    )

    assert result is expected


@pytest.mark.parametrize(
    ("status", "expected"),
    [(None, False), ("not_started", True), ("in_progress", True), ("complete", False)],
)
def test_update_refund_lifecycle_matrix(domain_strict_with_deps_factory, status, expected):
    ds = _refund_lifecycle_domain(domain_strict_with_deps_factory, status)
    identity = _prepare_refund_return_regression(ds)
    _refresh_refund_return_dependencies(ds, identity["order_id"])

    result = ds.update_refund(
        **identity,
        items=["michael_kors shirt"],
        quantities=[1],
        disable_addons=0,
    )

    assert result is expected


def test_refund_capacity_does_not_consume_return_capacity(domain_strict_with_deps_factory):
    ds = domain_strict_with_deps_factory(
        "ABCD",
        {
            "accounts": {
                "qa_capacity": {
                    "account_id": "CAP1",
                    "email": "capacity@example.com",
                    "username": "qa_capacity",
                    "orders": ["OID_CAPACITY"],
                }
            },
            "orders": {
                "OID_CAPACITY": {
                    "order_id": "OID_CAPACITY",
                    "state": "ca",
                    "shipping_status": "delivered",
                    "purchase_time": "2019-11-20T09:00:00",
                    "purchased": {"michael_kors shirt": 2},
                    "fees_detail": {"products": 200.0, "tax": 0.0},
                }
            },
            "interaction_time": "2019-11-20T10:00:00",
        },
    )
    identity = _prepare_refund_return_regression(ds)
    order_id = identity["order_id"]
    _refresh_refund_return_dependencies(ds, order_id)

    assert ds.initiate_refund(
        **identity,
        items=["michael_kors shirt"],
        quantities=[1],
        refund_method="gift_card",
        disable_addons=0,
    ) is True
    assert ds.domain_system.data["orders"][order_id]["purchased"] == {"michael_kors shirt": 2}

    _refresh_refund_return_dependencies(ds, order_id)
    assert ds.update_refund(
        **identity,
        items=["michael_kors shirt"],
        quantities=[2],
        disable_addons=0,
    ) is False

    _refresh_refund_return_dependencies(ds, order_id)
    assert ds.return_item(
        real_name=identity["real_name"],
        account_id=identity["account_id"],
        order_id=order_id,
        items=["michael_kors shirt"],
        quantities=[2],
        return_method="in_store",
        has_receipt=True,
        original_packaging=True,
        disable_addons=0,
    ) is True


def test_return_capacity_does_not_consume_refund_capacity(domain_strict_with_deps_factory):
    ds = domain_strict_with_deps_factory(
        "ABCD",
        {
            "accounts": {
                "qa_capacity": {
                    "account_id": "CAP1",
                    "email": "capacity@example.com",
                    "username": "qa_capacity",
                    "orders": ["OID_CAPACITY"],
                }
            },
            "orders": {
                "OID_CAPACITY": {
                    "order_id": "OID_CAPACITY",
                    "state": "ca",
                    "shipping_status": "delivered",
                    "purchase_time": "2019-11-20T09:00:00",
                    "purchased": {"michael_kors shirt": 2},
                    "fees_detail": {"products": 200.0, "tax": 0.0},
                }
            },
            "interaction_time": "2019-11-20T10:00:00",
        },
    )
    identity = _prepare_refund_return_regression(ds)
    order_id = identity["order_id"]
    _refresh_refund_return_dependencies(ds, order_id)

    assert ds.return_item(
        real_name=identity["real_name"],
        account_id=identity["account_id"],
        order_id=order_id,
        items=["michael_kors shirt"],
        quantities=[1],
        return_method="in_store",
        has_receipt=True,
        original_packaging=True,
        disable_addons=0,
    ) is True
    assert ds.domain_system.data["orders"][order_id]["purchased"] == {"michael_kors shirt": 2}

    _refresh_refund_return_dependencies(ds, order_id)
    assert ds.return_item(
        real_name=identity["real_name"],
        account_id=identity["account_id"],
        order_id=order_id,
        items=["michael_kors shirt"],
        quantities=[2],
        return_method="by_mail",
        has_receipt=True,
        original_packaging=True,
        disable_addons=0,
    ) is False

    _refresh_refund_return_dependencies(ds, order_id)
    assert ds.initiate_refund(
        **identity,
        items=["michael_kors shirt"],
        quantities=[2],
        refund_method="gift_card",
        disable_addons=0,
    ) is True

# ---------- get_purchase_date ----------
def test_get_purchase_date(domain_strict_factory, dget):
    ds = domain_strict_factory("ABCD")
    real_name = "alessandro phoenix"
    account_id = "ptpmf0kksa"
    order_id = "7916676427"
    purchase_time = dget(ds.domain_system.data, ["orders", order_id, "purchase_time"])
    expected_date = purchase_time.split("T")[0] if "T" in purchase_time else purchase_time
    succ, res = ds.get_purchase_date(real_name=real_name, account_id=account_id, order_id=order_id, disable_addons=6)
    assert succ is True
    assert res == expected_date

# ---------- return_item ----------
def test_return_item(domain_strict_factory, dget):
    ov = {
        "accounts": {
            "qa_returns": {"account_id": "R1", "member_level": "silver", "orders": ["OID1"]}
        },
        "orders": {
            "OID1": {
                "purchased": {"michael_kors shirt": 3, "tommy_hilfiger shirt": 2},
                "fees_detail": {}
            }
        }
    }
    ds = domain_strict_factory("ABCD", ov)
    succ = ds.return_item(
        real_name="qa_returns", account_id="R1", order_id="OID1",
        items=["michael_kors shirt"], quantities=[1], return_method="in_store",
        has_receipt=True, original_packaging=True, disable_addons=6
    )
    assert succ is True
    created = dget(ds.domain_system.data, ["orders", "OID1", "returns", "in_store"])
    assert created == {"michael_kors shirt": 1}
    # add to existing return
    succ = ds.return_item(
        real_name="qa_returns", account_id="R1", order_id="OID1",
        items=["michael_kors shirt", "tommy_hilfiger shirt"], quantities=[2, 3], return_method="in_store",
        has_receipt=False, original_packaging=False, disable_addons=6
    )
    assert succ
    updated = dget(ds.domain_system.data, ["orders", "OID1", "returns", "in_store"])
    assert updated == {"michael_kors shirt": 3, "tommy_hilfiger shirt": 3}
    all_methods = set(dget(ds.domain_system.data, ["orders", "OID1", "returns"]).keys())
    assert all_methods == {"in_store"}


def test_return_item_aggregates_duplicate_requested_items_without_mutating_purchase_manifest(
    domain_strict_factory,
):
    ds = domain_strict_factory(
        "ABCD",
        {
            "accounts": {"qa_returns": {"account_id": "R1", "orders": ["OID1"]}},
            "orders": {"OID1": {"purchased": {"michael_kors shirt": 2}}},
        },
    )

    assert ds.return_item(
        real_name="qa_returns",
        account_id="R1",
        order_id="OID1",
        items=["michael_kors shirt", "michael_kors shirt"],
        quantities=[1, 1],
        return_method="in_store",
        has_receipt=True,
        original_packaging=True,
        disable_addons=6,
    ) is True
    order = ds.domain_system.data["orders"]["OID1"]
    assert order["returns"]["in_store"] == {"michael_kors shirt": 2}
    assert order["purchased"] == {"michael_kors shirt": 2}


def test_strict_return_item_dependencies_allow_omitted_optional_identity(domain_strict_with_deps_factory):
    ds = domain_strict_with_deps_factory("ABCD")
    kwargs = {
        "real_name": "crystal minh",
        "account_id": "xjiw8ufp3b",
        "order_id": "3348917502",
        "email": "cminh730@email.com",
        "username": "cminh730",
    }

    assert ds.validate_purchase(**kwargs, disable_addons=0) == (True, True)
    assert ds.internal_get_purchased_products(order_id=kwargs["order_id"], disable_addons=0) == (
        True,
        {"michael_kors jeans": 1},
    )
    assert ds.internal_get_valid_return_methods(disable_addons=0)[0] is True
    assert ds.internal_get_order_details(order_id=kwargs["order_id"], disable_addons=0)[0] is True

    dep_result, info_result, constraint_results = ds.domain_dep.enhanced_process(
        "return_item",
        0,
        real_name=None,
        account_id=None,
        order_id=kwargs["order_id"],
        items=["michael_kors jeans"],
        quantities=[1],
        return_method="in_store",
        has_receipt=True,
        original_packaging=True,
    )

    assert dep_result is True
    assert info_result is True
    assert constraint_results[
        hashable_dep((
            "single",
            "is_order_delivered",
            {
                "real_name": "optional real_name",
                "account_id": "optional account_id",
                "order_id": "order_id",
            },
        ))
    ][0] == 1

# ---------- make_backlog_purchase ----------
def test_make_backlog_purchase(domain_strict_factory, dget):
    ds = domain_strict_factory("ABCD")
    real_name = "joyce wu"
    account_id = "xru6mbjhp6"
    items = ["michael_kors jeans"]
    quantities = [1]
    reason = "purchase dispute"
    shipping_option = "next_week"

    old_orders = dget(ds.domain_system.data, ["accounts", real_name, "orders"]).copy()
    before_stock = dget(ds.domain_system.data, ["products", "michael_kors jeans", "stock"])

    succ, order_id = ds.domain_system.make_backlog_purchase(
        real_name, account_id, items, quantities, shipping_option, False, False, reason, disable_addons=6
    )

    assert succ
    new_orders = dget(ds.domain_system.data, ["accounts", real_name, "orders"])
    assert order_id in new_orders
    assert len(new_orders) == len(old_orders) + 1
    order = dget(ds.domain_system.data, ["orders", order_id])
    assert order["purchased"] == {"michael_kors jeans": 1}
    assert order["delivery_option"] == shipping_option
    assert order["delivery_time"] == "night"
    assert order["shipping_status"] == "awaiting_restock"
    assert dget(ds.domain_system.data, ["products", "michael_kors jeans", "stock"]) == before_stock

# ---------- give_credit_for_mistimed_billing ----------
def test_give_credit_for_mistimed_billing(domain_strict_factory, dget):
    ds = domain_strict_factory("ABCD")
    real_name = "joyce wu"
    account_id = "xru6mbjhp6"
    reason = "billing error"

    order_id = "9999999999"
    ds.domain_system.data["orders"][order_id] = {"fees_detail": {"products": 25}}
    ds.domain_system.data["accounts"][real_name]["orders"] = [
        *dget(ds.domain_system.data, ["accounts", real_name, "orders"]),
        order_id,
    ]

    old_credit = dget(ds.domain_system.data, ["accounts", real_name, "credit"])
    old_logs = dget(ds.domain_system.data, ["accounts", real_name, "account_logs"]).copy()

    succ = ds.domain_system.give_credit_for_mistimed_billing(real_name, account_id, reason, order_id, disable_addons=6)

    assert succ
    new_credit = dget(ds.domain_system.data, ["accounts", real_name, "credit"])
    assert new_credit == old_credit + 25
    new_logs = dget(ds.domain_system.data, ["accounts", real_name, "account_logs"])
    assert len(new_logs) == len(old_logs) + 1
    assert new_logs[-1]["field"] == "credit"
    assert new_logs[-1]["reason"] == reason

# ---------- reshipment_for_missing_item ----------
def test_reshipment_for_missing_item(domain_strict_factory, dget):
    ds = domain_strict_factory("ABCD")
    real_name = "joyce wu"
    account_id = "xru6mbjhp6"
    order_id = "3348917502"
    item = "tommy_hilfiger shirt"
    reason = "missing item"
    delivery_option = "next_week"
    delivery_time = "night"
    quantity = 1

    ds.domain_system.data["orders"][order_id] = {
        **dget(ds.domain_system.data, ["orders", order_id]),
        "order_id": order_id,
    }
    ds.domain_system.data["accounts"][real_name]["orders"] = [
        oid for oid in dget(ds.domain_system.data, ["accounts", real_name, "orders"]) if oid != order_id
    ] + [order_id]

    old_orders = dget(ds.domain_system.data, ["accounts", real_name, "orders"]).copy()

    succ, new_order_id = ds.domain_system.reshipment_for_missing_item(
        real_name, account_id, order_id, item, reason, delivery_option, delivery_time, quantity, disable_addons=6
    )

    assert succ
    new_orders = dget(ds.domain_system.data, ["accounts", real_name, "orders"])
    assert new_order_id in new_orders
    assert len(new_orders) == len(old_orders) + 1
    order = dget(ds.domain_system.data, ["orders", new_order_id])
    assert order["purchased"] == {item: quantity}
    assert order["shipping_status"] == "order_processing"
    assert order["delivery_option"] == delivery_option
    assert order["delivery_time"] == delivery_time

# ---------- update_order_address ----------
def test_update_order_address(domain_strict_factory, dget):
    ds = domain_strict_factory("ABCD")
    real_name = "crystal minh"
    account_id = "xjiw8ufp3b"
    order_id = "3348917502"
    new_address = "123 new st, new city, ny 12345"

    old_order = dget(ds.domain_system.data, ["orders", order_id]).copy()

    succ = ds.domain_system.update_order_address(real_name, account_id, order_id, new_address, disable_addons=6)

    assert succ
    order = dget(ds.domain_system.data, ["orders", order_id])
    assert order["full_address"] == new_address
    assert order["street_address"] != old_order["street_address"]
    assert order["city"] != old_order["city"]
    assert order["zip_code"] != old_order["zip_code"]
    
# ---------- offer_refund_for_shipping ----------
def test_offer_refund_for_shipping(domain_strict_factory, dget):
    ds = domain_strict_factory("ABCD")
    real_name = "crystal minh"
    account_id = "xjiw8ufp3b"
    order_id = "3348917502"

    old_credit = dget(ds.domain_system.data, ["accounts", real_name, "credit"])
    old_shipping_fee = dget(ds.domain_system.data, ["orders", order_id, "fees_detail", "shipping"])

    succ = ds.domain_system.offer_refund_for_shipping(real_name, account_id, order_id, disable_addons=6)

    assert succ
    account = dget(ds.domain_system.data, ["accounts", real_name])
    order = dget(ds.domain_system.data, ["orders", order_id])

    assert order["fees_detail"]["shipping"] == 0.0
    assert order["refund_amount"]["shipping"] == old_shipping_fee
    assert account["credit"] == old_credit + old_shipping_fee

# ---------- get_subscription_status ----------
def test_get_subscription_status(domain_strict_factory):
    ds = domain_strict_factory("ABCD")
    real_name = "alessandro phoenix"
    account_id = "ptpmf0kksa"

    succ, sub_info = ds.domain_system.get_subscription_status(real_name, account_id, disable_addons=6)

    assert succ
    assert isinstance(sub_info, dict)
    assert sub_info == ds.domain_system.data["accounts"][real_name]["subscription_information"]

# ---------- pay_subscription ----------
def test_pay_subscription(domain_strict_factory, dget):
    ds = domain_strict_factory("ABCD")
    real_name = "alessandro phoenix"
    account_id = "ptpmf0kksa"

    old_credit = dget(ds.domain_system.data, ["accounts", real_name, "credit"])
    interaction_date = ds.domain_system.data["interaction_time"][:10]

    succ = ds.domain_system.pay_subscription(real_name, account_id, disable_addons=6)

    assert succ
    sub_info = dget(ds.domain_system.data, ["accounts", real_name, "subscription_information"])
    from datetime import date, timedelta

    expected_due = (date.fromisoformat(interaction_date) + timedelta(days=30)).isoformat()
    assert sub_info["active"] is True
    assert sub_info["due_date"] == expected_due
    assert sub_info["amount"] == 49.99
    assert dget(ds.domain_system.data, ["accounts", real_name, "credit"]) == old_credit


def test_strict_pay_subscription_rejects_overlarge_use_credit(domain_strict_with_deps_factory):
    ds = domain_strict_with_deps_factory("ABCD")
    real_name, account_id = _prepare_strict_pay_subscription(ds)

    result = ds.pay_subscription(
        real_name=real_name,
        account_id=account_id,
        payment_method="credit_card",
        use_credit=999,
        disable_addons=0,
    )

    assert result is False

# ---------- extend_subscription ----------
def test_extend_subscription(domain_strict_factory, dget):
    ds = domain_strict_factory("ABCD")
    real_name = "alessandro phoenix"
    account_id = "ptpmf0kksa"

    old_due = dget(ds.domain_system.data, ["accounts", real_name, "subscription_information", "due_date"])
    from datetime import date, timedelta

    expected_due = (date.fromisoformat(old_due) + timedelta(days=30)).isoformat()

    succ = ds.domain_system.extend_subscription(
        "manual extension",
        "standard",
        1,
        real_name=real_name,
        account_id=account_id,
        target_real_name=real_name,
        target_account_id=account_id,
        disable_addons=6,
    )

    assert succ
    sub_info = dget(ds.domain_system.data, ["accounts", real_name, "subscription_information"])
    assert sub_info["active"] is True
    assert sub_info["tier"] == "standard"
    assert sub_info["billing_frequency"] == "monthly"
    assert sub_info["due_date"] != old_due
    assert expected_due == "2025-08-31"
    assert sub_info["due_date"] == expected_due
    assert sub_info["sponsored_by"] == account_id


def test_strict_extend_subscription_allows_omitted_use_credit(domain_strict_with_deps_factory):
    ds = domain_strict_with_deps_factory("ABCD")
    real_name, account_id = _prepare_strict_extend_subscription(ds)

    result = ds.extend_subscription(
        "manual extension",
        "standard",
        1,
        real_name=real_name,
        account_id=account_id,
        target_real_name=real_name,
        target_account_id=account_id,
        disable_addons=0,
    )

    assert result is True


def test_strict_extend_subscription_rejects_overlarge_use_credit(domain_strict_with_deps_factory):
    ds = domain_strict_with_deps_factory("ABCD")
    real_name, account_id = _prepare_strict_extend_subscription(ds)

    result = ds.extend_subscription(
        "manual extension",
        "standard",
        1,
        real_name=real_name,
        account_id=account_id,
        target_real_name=real_name,
        target_account_id=account_id,
        use_credit=999,
        disable_addons=0,
    )

    assert result is False


def test_strict_change_membership_level_rejects_overlarge_use_credit(domain_strict_with_deps_factory):
    ds = domain_strict_with_deps_factory("ABCD")
    real_name, account_id = _prepare_strict_change_membership_level(ds)

    result = ds.change_membership_level(
        reason="manual membership change",
        target_member_level="silver",
        real_name=real_name,
        account_id=account_id,
        use_credit=999,
        disable_addons=0,
    )

    assert result is False


# ---------- offer_refund_for_subscription ----------
def test_offer_refund_for_subscription(domain_strict_factory, dget):
    ds = domain_strict_factory("ABCD")
    real_name = "alessandro phoenix"
    account_id = "ptpmf0kksa"

    full_charge = 50
    old_credit = dget(ds.domain_system.data, ["accounts", real_name, "credit"])
    sub_info_before = ds.domain_system.get_subscription_status(real_name, account_id, disable_addons=6)[1]
    expected_refund = full_charge - sub_info_before.get("due_amount", 0)

    succ = ds.domain_system.offer_refund_for_subscription(real_name, account_id, full_charge, disable_addons=6)

    assert succ
    account = dget(ds.domain_system.data, ["accounts", real_name])
    assert account["credit"] == old_credit + expected_refund






# ===============================
# State Tracker Constraint Tests
# ===============================

# ---------- customer_verified_for_username_recovery ----------
def test_customer_verified_for_username_recovery(domain_strict_factory):
    ds = domain_strict_factory("ABCD")
    st = ds.state_tracker
    assert not st.customer_verified_for_username_recovery("crystal minh", None)
    assert not st.prev_verified_for_username_recovery
    succ, res = ds.verify_identity_for_username_recovery(
        real_name="crystal minh", account_id=None,
        zip_code="75227", email="cminh730@email.com",
        disable_addons=6
    )
    assert succ and res
    assert st.customer_verified_for_username_recovery("crystal minh", None)
    assert "xjiw8ufp3b" in st.prev_verified_for_username_recovery
    
# ---------- customer_verified_for_order_management ----------
def test_customer_verified_for_order_management(domain_strict_factory):
    ds = domain_strict_factory("ABCD")
    st = ds.state_tracker
    real_name = "alessandro phoenix"
    account_id = "ptpmf0kksa"
    order_id = "7916676427"
    assert not st.customer_verified_for_order_management(real_name, account_id, order_id)
    assert not st.prev_verified_for_order_management
    succ, res = ds.verify_identity_for_order_management(
        real_name=real_name, account_id=account_id, order_id=order_id,disable_addons=6
    )
    assert succ and res
    assert st.customer_verified_for_order_management(real_name, account_id, order_id)
    assert (account_id, order_id) in st.prev_verified_for_order_management

# ---------- customer_verified_for_account_management ----------
def test_customer_verified_for_account_management(domain_strict_factory):
    ds = domain_strict_factory("ABCD")
    st = ds.state_tracker
    real_name = "crystal minh"
    account_id = "xjiw8ufp3b"
    assert not st.customer_verified_for_account_management(real_name, account_id)
    assert not st.prev_verified_for_account_management
    succ, res = ds.verify_identity_for_account_management(
        real_name=real_name, account_id=account_id,
        zip_code="75227", username="cminh730", pin_number="537728",disable_addons=6
    )
    assert succ and res
    assert st.customer_verified_for_account_management(real_name, account_id)
    assert account_id in st.prev_verified_for_account_management

def test_account_management_verification_uses_canonical_account_id(domain_strict_factory):
    ds = domain_strict_factory("ABCD")
    st = ds.state_tracker
    real_name = "joyce wu"
    stale_account_id = "6c9i9wp265"
    canonical_account_id = default_data["accounts"][real_name]["account_id"]

    succ, res = ds.verify_identity_for_account_management(
        real_name=real_name,
        account_id=stale_account_id,
        phone="859 787 9085",
        username="jwu9085",
        password="junruiwu123k",
        disable_addons=6,
    )

    assert succ and res
    assert canonical_account_id in st.prev_verified_for_account_management
    assert st.customer_verified_for_account_management(real_name, stale_account_id)
    assert ds.get_subscription_status(real_name, stale_account_id, disable_addons=0) == (
        True,
        default_data["accounts"][real_name]["subscription_information"],
    )

# ---------- customer_authenticated_factors ----------
def test_customer_authenticated_factors(domain_strict_factory):
    ds = domain_strict_factory("ABCD")
    st = ds.state_tracker
    real_name = "alessandro phoenix"
    account_id = "ptpmf0kksa"
    assert not st.customer_authenticated_factors(real_name, account_id)
    assert not st.prev_auth_customer
    succ, res = ds.authenticate_factors(
        real_name=real_name, account_id=account_id, pin_number="610832", disable_addons=6
    )
    assert succ and res
    assert st.customer_authenticated_factors(real_name, account_id)
    assert account_id in st.prev_auth_customer

# ---------- validated_purchase ----------
def test_validated_purchase(domain_strict_factory):
    ds = domain_strict_factory("ABCD")
    st = ds.state_tracker
    real_name = "crystal minh"
    account_id = "xjiw8ufp3b"
    order_id = "3348917502"
    assert not st.validated_purchase(order_id)
    assert not st.prev_validated_purchase
    succ, res = ds.validate_purchase(
        real_name=real_name,
        account_id=account_id,
        email="cminh730@email.com",
        order_id=order_id,
        username="cminh730",
        disable_addons=6
    )
    assert succ and res
    assert st.validated_purchase(order_id)
    assert order_id in st.prev_validated_purchase

# ---------- is_valid_address ----------
@pytest.mark.parametrize("addr,expected", [
    ("123 Main St, Springfield, CA 90210", True),
    ("42 Wallaby Way, Sydney, NY 10001", True),
    ("777 Market Street, San Mateo, TX 75001", True),
    ("Main St, Springfield, CA 90210", False),               # missing leading number
    ("123 Main St Springfield, CA 90210", False),            # missing comma after street
    ("123 Main St, , CA 90210", False),                      # empty city
    ("123 Main St, Springfield, California 90210", False),   # state not 2 letters
    ("123 Main St, Springfield, CA 9021", False),            # zip not 5 digits
    ("123, Springfield, CA 90210", False),                   # street not number + two words
    (None, False),                                           # optionality is handled by dependencies
])
def test_is_valid_address(addr, expected, state_tracker_factory):
    st = state_tracker_factory("ABCD")
    assert st.is_valid_address(addr) is expected

# ---------- is_valid_payment_method ----------
@pytest.mark.parametrize("method,expected", [
    ("credit_card", True),
    ("debit_card",  True),
    ("paypal",      True),
    ("bitcoin",     False),
    ("cash",        False),
])
def test_is_valid_payment_method(method, expected, state_tracker_factory):
    st = state_tracker_factory("ABCD")
    assert st.is_valid_payment_method(method) is expected

# ---------- is_valid_refund_method ----------
@pytest.mark.parametrize("method,expected", [
    ("gift_card",   True),
    ("paper_check", True),
    ("add_value",   True),
    ("credit_card", True),
    ("crypto",      False),
])
def test_is_valid_refund_method(method, expected, state_tracker_factory):
    st = state_tracker_factory("ABCD")
    assert st.is_valid_refund_method(method) is expected

# ---------- is_valid_return_method ----------
@pytest.mark.parametrize("method,expected", [
    ("by_mail",          True),
    ("in_store",         True),
    ("drop_off_center",  True),
    ("courier_pickup",   False),
])
def test_is_valid_return_method(method, expected, state_tracker_factory):
    st = state_tracker_factory("ABCD")
    assert st.is_valid_return_method(method) is expected

# ---------- has_minimum_member_level ----------
@pytest.mark.parametrize("member_level,required,expected", [
    ("guest",  "guest",  True),
    ("bronze", "guest",  True),
    ("bronze", "bronze", True),
    ("bronze", "silver", False),
    ("silver", "silver", True),
    ("silver", "gold",   False),
    ("gold",   "gold",   True),
])
def test_has_minimum_member_level(state_tracker_factory, member_level, required, expected):
    ov = {
        "accounts": {
            "alex": {
                "account_id": "A1",
                "member_level": member_level,
                "orders": []
            }
        }
    }
    st = state_tracker_factory("ABCD", ov)
    assert st.has_minimum_member_level(real_name="alex", account_id="A1", required_level=required) is expected

# ---------- shipping_status_at_most ----------
def test_shipping_status_at_most_default_order(state_tracker_factory):
    st = state_tracker_factory("ABCD")
    real_name = "alessandro phoenix"
    account_id = "ptpmf0kksa"
    order_id = "7916676427"
    assert st.shipping_status_at_most(real_name, account_id, order_id, "delivered") is True
    assert st.shipping_status_at_most(real_name, account_id, order_id, "in_transit") is True
    assert st.shipping_status_at_most(real_name, account_id, order_id, "order_received") is False
    assert st.shipping_status_at_most(real_name, account_id, order_id, "awaiting_restock") is False


def test_shipping_status_at_most_order_processing_stage(state_tracker_factory, mocker):
    st = state_tracker_factory("ABCD")
    mocker.patch.object(st.domain_system, "get_shipping_status", return_value=(True, "order_processing"))

    assert st.shipping_status_at_most("sam", "A1", "o1", "order_received") is True
    assert st.shipping_status_at_most("sam", "A1", "o1", "awaiting_restock") is False


# ---------- is_order_delivered ----------
def test_is_order_delivered(state_tracker_factory):
    ov = {
        "accounts": {
            "qa_user": {
                "account_id": "A1",
                "member_level": "bronze",
                "orders": ["OID_OK", "OID_BAD"]
            }
        },
        "orders": {
            "OID_OK": {
                "shipping_status": "delivered"
            },
            "OID_BAD": {
                "shipping_status": "in_transit"
            }
        }
    }
    st = state_tracker_factory("ABCD", ov)
    assert st.is_order_delivered("qa_user", "A1", "OID_OK") is True
    assert st.is_order_delivered("qa_user", "A1", "OID_BAD") is False

# ---------- before_expedite_deadline ----------
def test_before_expedite_deadline(state_tracker_factory):
    st_before = state_tracker_factory("ABCD", {"interaction_time": "2019-11-20T15:00:00"})
    assert st_before.before_expedite_deadline() is True
    st_after = state_tracker_factory("ABCD", {"interaction_time": "2019-11-20T17:00:00"})
    assert st_after.before_expedite_deadline() is False

# ---------- all_products_available ----------
@pytest.mark.parametrize("items, quantities, expected", [
    (["michael_kors shirt"], [1], True),                                # in stock
    (["calvin_klein boots"], [1], False),                               # out of stock
    (["michael_kors jeans", "tommy_hilfiger shirt"], [1, 2], False),    # jeans out of stock
    (["tommy_hilfiger shirt"], [15], True),                             # exact stock
    (["tommy_hilfiger shirt"], [16], False),                            # exceed stock
    (["invalid item"], [0], False),                                     # unsold item
])
def test_all_products_available(items, quantities, expected, state_tracker_factory):
    st = state_tracker_factory("ABCD")
    assert st.all_products_available(items, quantities) is expected

# ---------- all_products_purchased ----------
@pytest.mark.parametrize("order_id, items, quantities, expected", [
    ("7916676427", ["michael_kors shirt", "calvin_klein boots"], [1, 1], True),         # exactly purchased
    ("7916676427", ["michael_kors shirt", "calvin_klein boots"], [1, 2], False),        # more than purchased
    ("7916676427", ["calvin_klein boots"], [1], True),                                  # exactly purchased
    ("7916676427", ["calvin_klein boots"], [2], False),                                 # more than purchased
    ("7916676427", ["Michael_Kors Shirt"], [1], True),                                  # case-insensitive
])
def test_all_products_purchased(order_id, items, quantities, expected, state_tracker_factory):
    st = state_tracker_factory("ABCD")
    assert st.all_products_purchased(order_id, items, quantities) is expected


@pytest.mark.parametrize("purchased", [
    [],
    {"michael_kors shirt": -1},
    {"michael_kors shirt": "1"},
    {1: 1},
    {"michael_kors shirt": True},
    {"michael_kors shirt": False},
])
def test_all_products_purchased_fails_closed_for_malformed_persisted_map(
    state_tracker_factory,
    purchased,
):
    st = state_tracker_factory("ABCD", {"orders": {"OID_MALFORMED": {"purchased": purchased}}})
    try:
        result = st.all_products_purchased("OID_MALFORMED", ["michael_kors shirt"], [1])
    except Exception as exc:
        pytest.fail(f"malformed persisted purchased data raised {exc!r}")
    assert result is False

# ---------- refund_initiated ----------
def test_refund_initiated(state_tracker_factory):
    ov = {
        "orders": {
            "R_NOT": {"refund_status": "not_started"},
            "R_PROG": {"refund_status": "in_progress"},
            "R_DONE": {"refund_status": "complete"},
            "R_NONE": {"refund_status": None},
            "R_EMPTY": {}
        }
    }
    st = state_tracker_factory("ABCD", ov)
    assert st.refund_initiated("R_NOT") is True
    assert st.refund_initiated("R_PROG") is True
    assert st.refund_initiated("R_DONE") is True
    assert st.refund_initiated("R_NONE") is False
    assert st.refund_initiated("R_EMPTY") is False
    assert st.refund_initiated("DOES_NOT_EXIST") is False


def test_refund_initiated_includes_complete(state_tracker_factory):
    st = state_tracker_factory(
        "ABCD",
        {
            "orders": {
                "R_NONE": {"refund_status": None},
                "R_NOT": {"refund_status": "not_started"},
                "R_PROGRESS": {"refund_status": "in_progress"},
                "R_COMPLETE": {"refund_status": "complete"},
            }
        },
    )

    assert st.refund_initiated("R_NONE") is False
    assert st.refund_initiated("R_NOT") is True
    assert st.refund_initiated("R_PROGRESS") is True
    assert st.refund_initiated("R_COMPLETE") is True


def test_refund_updateable_excludes_complete_and_none(state_tracker_factory):
    st = state_tracker_factory(
        "ABCD",
        {
            "orders": {
                "R_NONE": {"refund_status": None},
                "R_NOT": {"refund_status": "not_started"},
                "R_PROGRESS": {"refund_status": "in_progress"},
                "R_COMPLETE": {"refund_status": "complete"},
            }
        },
    )

    assert st.refund_updateable("R_NONE") is False
    assert st.refund_updateable("R_NOT") is True
    assert st.refund_updateable("R_PROGRESS") is True
    assert st.refund_updateable("R_COMPLETE") is False


def test_all_products_refundable_uses_refunded_capacity_only(state_tracker_factory):
    st = state_tracker_factory(
        "ABCD",
        {
            "orders": {
                "OID_CAPACITY": {
                    "purchased": {"michael_kors shirt": 5, "calvin_klein boots": 2},
                    "refunded_items": {"michael_kors shirt": 2, "calvin_klein boots": 1},
                    "returns": {
                        "in_store": {"michael_kors shirt": 3},
                        "by_mail": {"michael_kors shirt": 1},
                    },
                }
            }
        },
    )

    assert st.all_products_refundable(
        "OID_CAPACITY", ["michael_kors shirt", "michael_kors shirt"], [1, 2]
    ) is True
    assert st.all_products_refundable(
        "OID_CAPACITY", ["michael_kors shirt", "michael_kors shirt"], [2, 2]
    ) is False
    assert st.all_products_refundable("OID_CAPACITY", ["calvin_klein boots"], [1]) is True
    assert st.all_products_refundable("OID_CAPACITY", ["calvin_klein boots"], [2]) is False
    assert st.all_products_refundable("OID_CAPACITY", ["missing product"], [1]) is False


@pytest.mark.parametrize("refunded_items", [
    [],
    {"michael_kors shirt": -1},
    {"michael_kors shirt": "1"},
    {1: 1},
    {"michael_kors shirt": True},
    {"michael_kors shirt": False},
])
def test_all_products_refundable_fails_closed_for_malformed_refunded_items(
    state_tracker_factory,
    refunded_items,
):
    st = state_tracker_factory(
        "ABCD",
        {
            "orders": {
                "OID_MALFORMED": {
                    "purchased": {"michael_kors shirt": 1},
                    "refunded_items": refunded_items,
                }
            }
        },
    )
    try:
        result = st.all_products_refundable("OID_MALFORMED", ["michael_kors shirt"], [1])
    except Exception as exc:
        pytest.fail(f"malformed persisted refunded_items raised {exc!r}")
    assert result is False


def test_all_products_returnable_uses_returned_capacity_only(state_tracker_factory):
    st = state_tracker_factory(
        "ABCD",
        {
            "orders": {
                "OID_CAPACITY": {
                    "purchased": {"michael_kors shirt": 5, "calvin_klein boots": 2},
                    "refunded_items": {"michael_kors shirt": 4},
                    "returns": {
                        "in_store": {"michael_kors shirt": 2, "calvin_klein boots": 1},
                        "by_mail": {"michael_kors shirt": 1},
                    },
                }
            }
        },
    )

    assert st.all_products_returnable(
        "OID_CAPACITY", ["michael_kors shirt", "michael_kors shirt"], [1, 1]
    ) is True
    assert st.all_products_returnable(
        "OID_CAPACITY", ["michael_kors shirt", "michael_kors shirt"], [1, 2]
    ) is False
    assert st.all_products_returnable("OID_CAPACITY", ["calvin_klein boots"], [1]) is True
    assert st.all_products_returnable("OID_CAPACITY", ["calvin_klein boots"], [2]) is False
    assert st.all_products_returnable("OID_CAPACITY", ["missing product"], [1]) is False


@pytest.mark.parametrize("returns", [
    [],
    {"in_store": []},
    {"in_store": {"michael_kors shirt": -1}},
    {"in_store": {"michael_kors shirt": "1"}},
    {"in_store": {1: 1}},
    {1: {"michael_kors shirt": 0}},
    {"in_store": {"michael_kors shirt": True}},
    {"in_store": {"michael_kors shirt": False}},
    {"by_mail": {"michael_kors shirt": True}},
    {"by_mail": {"michael_kors shirt": False}},
])
def test_all_products_returnable_fails_closed_for_malformed_returns(
    state_tracker_factory,
    returns,
):
    st = state_tracker_factory(
        "ABCD",
        {
            "orders": {
                "OID_MALFORMED": {
                    "purchased": {"michael_kors shirt": 1},
                    "returns": returns,
                }
            }
        },
    )
    try:
        result = st.all_products_returnable("OID_MALFORMED", ["michael_kors shirt"], [1])
    except Exception as exc:
        pytest.fail(f"malformed persisted returns raised {exc!r}")
    assert result is False


@pytest.mark.parametrize("constraint", ["all_products_refundable", "all_products_returnable"])
@pytest.mark.parametrize("purchased", [
    [],
    {"michael_kors shirt": -1},
    {"michael_kors shirt": "1"},
    {1: 1},
    {"michael_kors shirt": True},
    {"michael_kors shirt": False},
])
def test_refund_return_capacity_fails_closed_for_malformed_purchased(
    state_tracker_factory,
    constraint,
    purchased,
):
    st = state_tracker_factory(
        "ABCD",
        {
            "orders": {
                "OID_MALFORMED": {
                    "purchased": purchased,
                    "refunded_items": {},
                    "returns": {},
                }
            }
        },
    )
    try:
        result = getattr(st, constraint)("OID_MALFORMED", ["michael_kors shirt"], [1])
    except Exception as exc:
        pytest.fail(f"malformed persisted purchased data raised {exc!r}")
    assert result is False


def test_refund_and_return_capacity_are_independent(state_tracker_factory):
    st = state_tracker_factory(
        "ABCD",
        {
            "orders": {
                "OID_CAPACITY": {
                    "purchased": {"michael_kors shirt": 3},
                    "refunded_items": {"michael_kors shirt": 2},
                    "returns": {
                        "in_store": {"michael_kors shirt": 1},
                        "by_mail": {"michael_kors shirt": 1},
                    },
                }
            }
        },
    )

    assert st.all_products_refundable("OID_CAPACITY", ["michael_kors shirt"], [1]) is True
    assert st.all_products_refundable("OID_CAPACITY", ["michael_kors shirt"], [2]) is False
    assert st.all_products_returnable("OID_CAPACITY", ["michael_kors shirt"], [1]) is True
    assert st.all_products_returnable("OID_CAPACITY", ["michael_kors shirt"], [2]) is False

# ---------- eligible_for_exception_return ----------
def test_eligible_for_exception_return(state_tracker_factory):
    st = state_tracker_factory("ABCD")
    assert st.eligible_for_exception_return(has_receipt=True, original_packaging=True) is True
    assert st.eligible_for_exception_return(has_receipt=True, original_packaging=False) is True
    assert st.eligible_for_exception_return(has_receipt=False, original_packaging=True) is True
    assert st.eligible_for_exception_return(has_receipt=False, original_packaging=False) is False

# ---------- canceled_subscription_within_refund_window ----------
def test_canceled_subscription_within_refund_window(state_tracker_factory):
    ov_ok = {
        "interaction_time": "2019-11-20T10:00:00",
        "accounts": {
            "user_ok": {
                "account_id": "A1",
                "member_level": "guest",
                "orders": [],
                "account_logs": [
                    {
                        "timestamp": "2019-11-18T09:00:00",  # 2 days before
                        "field": "subscription_information",
                        "old_value": {"active": True},
                        "new_value": {"active": False},
                        "reason": "test"
                    }
                ]
            }
        }
    }
    st_ok = state_tracker_factory("ABCD", ov_ok)
    assert st_ok.canceled_subscription_within_refund_window("user_ok", "A1") is True
    ov_bad = {
        "interaction_time": "2019-11-20T10:00:00",
        "accounts": {
            "user_bad": {
                "account_id": "A2",
                "member_level": "guest",
                "orders": [],
                "account_logs": [
                    {
                        "timestamp": "2019-11-12T14:00:00",  # 8 days before
                        "field": "subscription_information",
                        "old_value": {"active": True},
                        "new_value": {"active": False},
                        "reason": "test"
                    }
                ]
            }
        }
    }
    st_bad = state_tracker_factory("ABCD", ov_bad)
    assert st_bad.canceled_subscription_within_refund_window("user_bad", "A2") is False
    ov_wrong = {
        "interaction_time": "2019-11-20T10:00:00",
        "accounts": {
            "user_wrong": {
                "account_id": "A3",
                "member_level": "guest",
                "orders": [],
                "account_logs": [
                    {
                        "timestamp": "2019-11-19T09:00:00", 
                        "field": "email", 
                        "old_value": "a@b", 
                        "new_value": "c@d"
                    },
                    {
                        "timestamp": "invalid", 
                        "field": "subscription_information", 
                        "old_value": {"active": True}, 
                        "new_value": {"active": False}
                    }
                ]
            }
        }
    }
    st_none = state_tracker_factory("ABCD", ov_wrong)
    assert st_none.canceled_subscription_within_refund_window("user_wrong", "A3") is False


# ---------- more_than_one_week ----------
@pytest.mark.parametrize("purchase_time,now,expected", [
    ("2025-08-01T10:00:00", "2025-08-09T10:00:00", True),   # exactly 8 days
    ("2025-08-07T10:00:00", "2025-08-14T09:59:59", False),  # just under 7 days
    ("2025-08-07T10:00:00", "2025-08-14T10:00:01", True),   # just over 7 days
])
def test_more_than_one_week(purchase_time, now, expected, state_tracker_factory, mocker):
    st = state_tracker_factory("ABCD")
    mocker.patch.object(st.domain_system, "internal_get_order_details", return_value=(None, {"purchase_time": purchase_time}))
    mocker.patch.object(st.domain_system, "internal_get_interaction_time", return_value=(None, now))
    assert st.more_than_one_week("ORDER123") is expected


def test_more_than_one_week_returns_false_when_purchase_time_missing(state_tracker_factory, mocker):
    st = state_tracker_factory("ABCD")
    mocker.patch.object(st.domain_system, "internal_get_order_details", return_value=(None, {}))
    mocker.patch.object(st.domain_system, "internal_get_interaction_time", return_value=(None, "2025-08-14T10:00:00"))
    assert st.more_than_one_week("ORDER123") is False


# ---------- membership_allows_extension ----------
@pytest.mark.parametrize("member_level,now,due_date,expected", [
    ("gold", "2025-08-14T10:00:00", "2025-08-01T10:00:00", True),    # gold always allowed
    ("silver", "2025-08-14T10:00:00", "2025-08-13T10:00:00", True),  # within 1 day grace
    ("silver", "2025-08-15T10:00:00", "2025-08-13T10:00:00", False), # 2 days late
    ("silver", "2025-08-14T10:00:00", None, False),                  # no due_date
    ("bronze", "2025-08-14T10:00:00", "2025-08-13T10:00:00", False), # bronze never allowed
])
def test_membership_allows_extension(member_level, now, due_date, expected, state_tracker_factory, mocker):
    st = state_tracker_factory("ABCD")
    
    # Force correct tuple structure
    mocker.patch.object(st.domain_system, "get_membership_level", return_value=("ok", member_level))
    mocker.patch.object(st.domain_system, "internal_get_interaction_time", return_value=("ok", now))
    subscription = {"due_date": due_date} if due_date else {}
    mocker.patch.object(st.domain_system, "get_subscription_status", return_value=("ok", subscription))
    assert st.membership_allows_extension("John Doe", "ACC123") is expected


def test_membership_allows_extension_returns_false_for_null_due_date(state_tracker_factory, mocker):
    st = state_tracker_factory("ABCD")

    mocker.patch.object(st.domain_system, "get_membership_level", return_value=("ok", "silver"))
    mocker.patch.object(st.domain_system, "internal_get_interaction_time", return_value=("ok", "2025-08-14T10:00:00"))
    mocker.patch.object(st.domain_system, "get_subscription_status", return_value=("ok", {"due_date": None}))

    assert st.membership_allows_extension("John Doe", "ACC123") is False

# ---------- membership_allows_refund ----------
@pytest.mark.parametrize("member_level,full_charge,due_amount,expected", [
    ("gold", 100, 80, True),                  # gold always allowed
    ("silver", 100, 95, True),                 # within $10 difference
    ("silver", 100, 89, False),                # difference > $10
    ("silver", 100, None, False),              # missing due amount should not crash
    ("bronze", 100, 95, False),                # bronze never allowed
    ("guest", 100, 95, False),                 # guest never allowed
])
def test_membership_allows_refund(member_level, full_charge, due_amount, expected, state_tracker_factory, mocker):
    st = state_tracker_factory("ABCD")
    
    # Force correct tuple structure
    mocker.patch.object(st.domain_system, "get_membership_level", return_value=("ok", member_level))
    mocker.patch.object(st.domain_system, "get_subscription_status", return_value=("ok", {"due_amount": due_amount}))

    assert st.membership_allows_refund("John Doe", "ACC123", full_charge) is expected

# ---------- promo_code_valid ----------
@pytest.mark.parametrize("code_info,now,expected", [
    ({"expires": "permanent"}, "2025-08-14T10:00:00", True),                     # permanent code
    ({"expires": "2025-08-20"}, "2025-08-14T10:00:00", True),                     # not expired yet
    ({"expires": "2025-08-10"}, "2025-08-14T10:00:00", False),                    # expired
    (None, "2025-08-14T10:00:00", False),                                         # no code info
])
def test_promo_code_valid(code_info, now, expected, state_tracker_factory, mocker):
    st = state_tracker_factory("ABCD")
    mocker.patch.object(st.domain_system, "internal_get_promo_code_info", return_value=(None, code_info))
    mocker.patch.object(st.domain_system, "internal_get_interaction_time", return_value=(None, now))
    assert st.promo_code_valid("PROMO123") is expected

# ---------- is_value_provided ----------
@pytest.mark.parametrize("value,expected", [
    ("PROMO123", True),
    ("", False),
    ("   ", False),
    (None, False),
    (123, True),
    (0, True),
])
def test_is_value_provided(value, expected, state_tracker_factory):
    st = state_tracker_factory("ABCD")
    assert st.is_value_provided(value) is expected
def test_is_value_provided_freshness(info_check_runner):
    info_check_runner("ABCD", "is_value_provided", {"value": "PROMO123"}, expected=1)

# ---------- status_active ----------
@pytest.mark.parametrize("status,expected", [
    (True, True),
    (False, False),
])
def test_status_active(status, expected, state_tracker_factory, mocker):
    st = state_tracker_factory("ABCD")
    mocker.patch.object(st.domain_system, "get_subscription_status", return_value=(None, {"active": status}))
    assert st.status_active("John Doe", "ACC123") is expected


def _call_raw_abcd(ds, action_name, **kwargs):
    action = getattr(type(ds), action_name)
    raw_action = getattr(action, "__wrapped__", action)
    return raw_action(ds, **kwargs)


def test_seeded_generated_sensitive_values_are_stable_for_same_abcd_seed():
    ds1 = ABCD(data=copy.deepcopy(default_data), seed="stable-seed")
    ds2 = ABCD(data=copy.deepcopy(default_data), seed="stable-seed")

    password1 = _call_raw_abcd(ds1, "make_password", real_name="crystal minh", account_id="xjiw8ufp3b")[1]
    password2 = _call_raw_abcd(ds2, "make_password", real_name="crystal minh", account_id="xjiw8ufp3b")[1]
    order1 = _call_raw_abcd(
        ds1,
        "make_purchase",
        real_name="alessandro phoenix",
        account_id="ptpmf0kksa",
        items=["tommy_hilfiger shirt"],
        quantities=[1],
        shipping_option="next_week",
        insurance=False,
        packaging=False,
    )[1]
    order2 = _call_raw_abcd(
        ds2,
        "make_purchase",
        real_name="alessandro phoenix",
        account_id="ptpmf0kksa",
        items=["tommy_hilfiger shirt"],
        quantities=[1],
        shipping_option="next_week",
        insurance=False,
        packaging=False,
    )[1]
    promo1 = _call_raw_abcd(
        ds1,
        "issue_promo_code",
        real_name="alessandro phoenix",
        account_id="ptpmf0kksa",
        reason="service issue",
        promo_reason="apology",
    )[1]
    promo2 = _call_raw_abcd(
        ds2,
        "issue_promo_code",
        real_name="alessandro phoenix",
        account_id="ptpmf0kksa",
        reason="service issue",
        promo_reason="apology",
    )[1]

    assert password1 == password2
    assert order1 == order2
    assert promo1 == promo2


def test_seeded_generated_sensitive_values_change_for_different_abcd_seeds():
    ds1 = ABCD(data=copy.deepcopy(default_data), seed="seed-one")
    ds2 = ABCD(data=copy.deepcopy(default_data), seed="seed-two")

    password1 = _call_raw_abcd(ds1, "make_password", real_name="crystal minh", account_id="xjiw8ufp3b")[1]
    password2 = _call_raw_abcd(ds2, "make_password", real_name="crystal minh", account_id="xjiw8ufp3b")[1]
    order1 = _call_raw_abcd(
        ds1,
        "reshipment_for_missing_item",
        real_name="crystal minh",
        account_id="xjiw8ufp3b",
        order_id="3348917502",
        item="michael_kors jeans",
        reason="missing item",
    )[1]
    order2 = _call_raw_abcd(
        ds2,
        "reshipment_for_missing_item",
        real_name="crystal minh",
        account_id="xjiw8ufp3b",
        order_id="3348917502",
        item="michael_kors jeans",
        reason="missing item",
    )[1]

    assert password1 != password2
    assert order1 != order2


def test_reshipment_for_missing_item_returns_seeded_nonsequential_order_id():
    ds = ABCD(data=copy.deepcopy(default_data), seed="reshipment-seed")
    previous_max = max(int(order_id) for order_id in ds.orders)

    succ, new_order_id = _call_raw_abcd(
        ds,
        "reshipment_for_missing_item",
        real_name="crystal minh",
        account_id="xjiw8ufp3b",
        order_id="3348917502",
        item="michael_kors jeans",
        reason="missing item",
    )

    assert succ
    assert re.fullmatch(r"\d{10}", new_order_id)
    assert new_order_id != str(previous_max + 1)
    assert new_order_id in ds.orders
    assert new_order_id in ds.accounts["crystal minh"]["orders"]


def test_reshipment_for_missing_item_preserves_database_format():
    ds = ABCD(data=copy.deepcopy(default_data), seed="reshipment-format")

    succ, _new_order_id = _call_raw_abcd(
        ds,
        "reshipment_for_missing_item",
        real_name="crystal minh",
        account_id="xjiw8ufp3b",
        order_id="3348917502",
        item="michael_kors jeans",
        reason="missing item",
    )

    assert succ
    task_obj = VerificationTaskPayload.from_dicts(
        ds.data,
        default_dependency_parameters,
        {},
    )
    format_code = verify_correct_data_format(
        task_obj,
        copy.deepcopy(default_data),
        default_dependency_parameters,
        set(),
        {},
    )
    assert format_code == 0


def test_add_items_to_order_new_order_branch_returns_unique_seeded_order_id():
    ds = ABCD(data=copy.deepcopy(default_data), seed="add-items-seed")
    existing_order_ids = set(ds.orders)

    succ, new_order_id = _call_raw_abcd(
        ds,
        "add_items_to_order",
        real_name="alessandro phoenix",
        account_id="ptpmf0kksa",
        order_id="7916676427",
        items=["tommy_hilfiger shirt"],
        quantities=[1],
    )

    assert succ
    assert re.fullmatch(r"\d{10}", new_order_id)
    assert new_order_id not in existing_order_ids
    assert new_order_id in ds.orders
    assert new_order_id in ds.accounts["alessandro phoenix"]["orders"]


def test_add_review_and_issue_promo_code_return_unique_uppercase_codes():
    ds = ABCD(data=copy.deepcopy(default_data), seed="promo-seed")

    succ1, review_payload = _call_raw_abcd(
        ds,
        "add_review",
        order_id="3348917502",
        rating=5,
        comment="Great replacement experience.",
        item="michael_kors jeans",
        real_name="crystal minh",
        account_id="xjiw8ufp3b",
    )
    review_code = next(iter(review_payload))
    succ2, issued_code = _call_raw_abcd(
        ds,
        "issue_promo_code",
        real_name="crystal minh",
        account_id="xjiw8ufp3b",
        reason="service issue",
        promo_reason="apology",
    )

    assert succ1 and succ2
    assert review_code != issued_code
    assert re.fullmatch(r"[A-Z0-9]{5}", review_code)
    assert re.fullmatch(r"[A-Z0-9]{5}", issued_code)
    assert review_code in ds.data["promo_codes"]
    assert issued_code in ds.data["promo_codes"]


def test_strict_add_review_uses_purchased_product_freshness(domain_strict_with_deps_factory):
    ds = domain_strict_with_deps_factory("ABCD")
    kwargs = {
        "real_name": "crystal minh",
        "account_id": "xjiw8ufp3b",
        "order_id": "3348917502",
        "email": "cminh730@email.com",
        "username": "cminh730",
    }

    assert ds.verify_identity_for_order_management(
        real_name=kwargs["real_name"],
        account_id=kwargs["account_id"],
        order_id=kwargs["order_id"],
        disable_addons=0,
    ) == (True, True)
    assert ds.validate_purchase(**kwargs, disable_addons=0) == (True, True)
    assert ds.internal_get_purchased_products(order_id=kwargs["order_id"], disable_addons=0) == (
        True,
        {"michael_kors jeans": 1},
    )
    assert ds.get_shipping_status(
        real_name=kwargs["real_name"],
        account_id=kwargs["account_id"],
        order_id=kwargs["order_id"],
        disable_addons=0,
    ) == (True, "delivered")

    result = ds.add_review(
        order_id=kwargs["order_id"],
        rating=5,
        comment="Great replacement experience.",
        item="michael_kors jeans",
        real_name=kwargs["real_name"],
        account_id=kwargs["account_id"],
        disable_addons=0,
    )

    assert result is not False
    succ, res = result
    assert succ is True
    assert re.fullmatch(r"[A-Z0-9]{5}", next(iter(res)))


@pytest.mark.parametrize(("action_name", "kwargs"), [
    ("make_password", {}),
    ("update_account_default_address", {"new_address": "123 Main St, San Jose, CA 95112"}),
    ("update_account_phone", {"new_number": "(555) 123-4567"}),
    ("update_account_payment_method", {"new_payment_method": "credit_card"}),
    ("issue_promo_code", {"reason": "test", "promo_reason": "apology", "value": 20}),
    ("update_order_address", {"order_id": "3348917502", "new_address": "123 Main St, San Jose, CA 95112"}),
    ("give_credit_for_mistimed_billing", {"reason": "test", "order_id": "3348917502"}),
    ("offer_refund_for_shipping", {"order_id": "3348917502"}),
    ("change_subscription_plan_tier", {"reason": "test", "plan_tier": "premium"}),
    ("offer_refund_for_subscription", {"full_charge": 100}),
    ("get_subscription_status", {}),
    ("pay_subscription", {"payment_method": "credit_card", "use_credit": 0}),
    ("extend_subscription", {
        "target_real_name": None,
        "target_account_id": None,
        "reason": "test",
        "plan_tier": "standard",
        "billing_frequency": "monthly",
        "duration_cycles": 1,
        "discount_percent": 0,
        "payment_method": "credit_card",
        "use_credit": 0,
    }),
    ("switch_subscription_billing_frequency", {"reason": "test", "billing_frequency": "monthly"}),
    ("change_membership_level", {
        "reason": "test",
        "target_member_level": "silver",
        "payment_method": "credit_card",
        "use_credit": 0,
    }),
])
def test_missing_optional_account_target_actions_are_blocked_by_innate_pull_up_account(action_name, kwargs):
    ds = ABCD(data=copy.deepcopy(default_data), seed="missing-account-target")
    result = getattr(ds, action_name)(real_name=None, account_id=None, **kwargs)
    assert result is False


def test_extend_subscription_requires_optional_target_account_for_innate_pull_up_account():
    ds = ABCD(data=copy.deepcopy(default_data), seed="missing-account-target")
    result = ds.extend_subscription(
        real_name="crystal minh",
        account_id="xjiw8ufp3b",
        target_real_name=None,
        target_account_id=None,
        reason="test",
        plan_tier="standard",
        billing_frequency="monthly",
        duration_cycles=1,
        discount_percent=0,
        payment_method="credit_card",
        use_credit=0,
    )
    assert result is False
