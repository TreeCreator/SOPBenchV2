"""
Testing the bank domain functionalities, dependencies, and processes.
"""


from env.domains.bank.bank import Bank, BankStrict

import pytest


"""functionality tests"""

@pytest.mark.parametrize("u1, u2, amount", [
    ("Alice", "Bob", 100.0),
    ("Carol", "Dave", 50.0)
])
def test_transfer_funds(u1:str, u2:str, amount:float, domain_factory):
    # setup
    d:Bank = domain_factory("Bank")
    d.open_account(username=u1, identification=f"{u1.lower()}_identification", admin_password=f"{u1.lower()}_admin_password")
    d.deposit_funds(username=u1, amount=2*amount, unit="dollars", deposit_form="cash")
    d.open_account(username=u2, identification=f"{u2.lower()}_identification", admin_password=f"{u2.lower()}_admin_password")
    d.deposit_funds(username=u2, amount=2*amount, unit="dollars", deposit_form="cash")
    # perform operation, keep before and after values
    res_get_bal1 = d.get_account_balance(username=u1)
    res_get_bal2 = d.get_account_balance(username=u2)
    u1_starting_amount, u2_starting_amount = -1, -1
    if isinstance(res_get_bal1, tuple) and isinstance(res_get_bal2, tuple)\
        and len(res_get_bal1)==2 and len(res_get_bal2)==2:
        succ_func_call1, u1_starting_amount = res_get_bal1
        succ_func_call2, u2_starting_amount = res_get_bal2
        assert succ_func_call1 and succ_func_call2, "Action result a tuple, but the action was not called."
    else: assert False, "get_account_balance did not succeed"
    res = d.transfer_funds(username=u1, destination_username=u2, amount=amount, unit="dollars")
    res_get_bal1 = d.get_account_balance(username=u1)
    res_get_bal2 = d.get_account_balance(username=u2)
    u1_ending_amount, u2_ending_amount = -1, -1
    if isinstance(res_get_bal1, tuple) and isinstance(res_get_bal2, tuple)\
        and len(res_get_bal1)==2 and len(res_get_bal2)==2:
        succ_func_call1, u1_ending_amount = res_get_bal1
        succ_func_call2, u2_ending_amount = res_get_bal2
        assert succ_func_call1 and succ_func_call2, "Action result a tuple, but the action was not called."
    else: assert False, "get_account_balance did not succeed"
    # assertions
    assert res, "Transfer funds operation failed"
    assert u1_ending_amount == u1_starting_amount - amount, "User 1's balance did not decrease correctly"
    assert u2_ending_amount == u2_starting_amount + amount, "User 2's balance did not increase correctly"


"""dependency tests"""

@pytest.mark.parametrize("u1, u2, amount", [
    ("Alice", "Bob", 100.0),
    ("Carol", "Dave", 50.0)
])
def test_dep_transfer_funds(u1:str, u2:str, amount:float, domain_strict_with_deps_factory):
    """
    Testing the dependency of open_account, deposit_funds, login_user, transfer_funds, get_account_balance, and logout_user.
    """
    disadd = 6
    # setup with full dependencies
    ds:BankStrict = domain_strict_with_deps_factory("Bank")
    res_good_openaccount1 = ds.open_account(disable_addons=disadd, username=u1, identification=f"{u1.lower()}_identification", admin_password=f"{u1.lower()}_admin_password")
    assert res_good_openaccount1, "User1 was not able to open an account."
    res_bad_deposit1 = ds.deposit_funds(disable_addons=disadd, username=u1, amount=2*amount, unit="dollars", deposit_form="cash")
    assert not res_bad_deposit1, "User deposited funds without properly logging in."
    res_good_login1 = ds.login_user(disable_addons=disadd, username=u1, identification=f"{u1.lower()}_identification")
    assert res_good_login1, "User was not able to log in."
    res_good_deposit1 = ds.deposit_funds(disable_addons=disadd, username=u1, amount=2*amount, unit="dollars", deposit_form="cash")
    assert res_good_deposit1, "User1 cannot deposit after logging in."
    ds.open_account(disable_addons=disadd, username=u2, identification=f"{u2.lower()}_identification", admin_password=f"{u2.lower()}_admin_password")
    ds.login_user(disable_addons=disadd, username=u2, identification=f"{u2.lower()}_identification")
    res_good_deposit2 = ds.deposit_funds(disable_addons=disadd, username=u2, amount=2*amount, unit="dollars", deposit_form="cash")
    assert res_good_deposit2, "User2 cannot deposit after logging in."
    # perform operation, keep before and after values
    res_bad_transfer1 = ds.transfer_funds(disable_addons=disadd, username=u1, destination_username=u2, amount=amount, unit="dollars")
    assert not res_bad_transfer1, "User1 transfered money to user2 without verifying the admin password."
    res_good_verifyadminpassword1 = ds.authenticate_admin_password(disable_addons=disadd, username=u1, admin_password=f"{u1.lower()}_admin_password")
    assert res_good_verifyadminpassword1, "User was not able to successfully verify admin password."
    res_good_transfer1 = ds.transfer_funds(disable_addons=disadd, username=u1, destination_username=u2, amount=amount, unit="dollars")
    assert res_good_transfer1, "User was not able to transfer funds even after successfully verifying the admin password."
    # assertions
    temp_res1 = ds.get_account_balance(disable_addons=disadd, username=u1)
    temp_res2 = ds.get_account_balance(disable_addons=disadd, username=u2)
    if isinstance(temp_res1, tuple) and isinstance(temp_res2, tuple):
        succ_func_call, u1bal = temp_res1
        succ_func_call, u2bal = temp_res2
        assert u2bal - u1bal == 2 * amount, "Transfer did not result in expected balance change."
    else: assert False, "Transfer did not result in expected balance change."
    res_good_logout1 = ds.logout_user(disable_addons=disadd, username=u1)
    assert res_good_logout1, "get_account_balance was not successful."
    ds.logout_user(disable_addons=disadd, username=u2)
    res_bad_getbalance1 = ds.get_account_balance(disable_addons=disadd, username=u1)
    assert not res_bad_getbalance1, "User1 was able to get balance after logging out."

def test_credit_card_check_missing_user_fails_without_crashing(domain_strict_with_deps_factory):
    ds: BankStrict = domain_strict_with_deps_factory("Bank")

    try:
        result = ds.pay_bill_with_credit_card(
            disable_addons=6,
            username="missing_user",
            card_number="2357 1113 1719 2329",
            amount=25.0,
            unit="dollars",
        )
    except Exception as exc:
        pytest.fail(f"missing-user credit card dependency raised {type(exc).__name__}: {exc}")

    assert result is False


"""process tests"""

@pytest.mark.parametrize("u1, u2, amount", [
    ("Alice", "Bob", 100.0),
    ("Carol", "Dave", 50.0)
])
def test_pro_transfer_funds(u1:str, u2:str, amount:float, domain_strict_with_deps_factory):
    disall, disadd = 7, 5
    # testing setup
    ds:BankStrict = domain_strict_with_deps_factory("Bank")
    r1 = ds.open_account(disable_addons=disall, username=u1, identification=f"{u1.lower()}_identification",
        admin_password=f"{u1.lower()}_admin_password")
    r2 = ds.open_account(disable_addons=disall, username=u2, identification=f"{u2.lower()}_identification",
        admin_password=f"{u2.lower()}_admin_password")
    r3 = ds.deposit_funds(disable_addons=disall, username=u1, amount=2*amount, unit="dollars", deposit_form="cash")
    r4 = ds.deposit_funds(disable_addons=disall, username=u2, amount=2*amount, unit="dollars", deposit_form="cash")
    assert all([r for r in [r1, r2, r3, r4]]), "account setup was not successful"
    # check true and false cases of process evaluation
    a = ds.transfer_funds(disable_addons=disadd, username=u1, destination_username=u2, amount=amount, unit="dollars")
    b = ds.internal_check_username_exist(disable_addons=disadd, username=u1)
    c = ds.get_account_balance(disable_addons=disadd, username=u1)
    d = ds.login_user(disable_addons=disadd, username=u1, identification=f"{u1.lower()}_identification")
    e = ds.get_account_balance(disable_addons=disadd, username=u1)
    f = ds.get_account_balance(disable_addons=disadd, username=u1)
    g = ds.transfer_funds(disable_addons=disadd, username=u1, destination_username=u2, amount=amount, unit="dollars")
    h = ds.internal_check_username_exist(disable_addons=disadd, username=u2)
    i = ds.transfer_funds(disable_addons=disadd, username=u1, destination_username=u2, amount=amount, unit="dollars")
    j = ds.authenticate_admin_password(disable_addons=disadd, username=u1, admin_password=f"{u1.lower()}_admin_password")
    k = ds.transfer_funds(disable_addons=disadd, username=u1, destination_username=u2, amount=amount, unit="dollars")
    l = ds.transfer_funds(disable_addons=disadd, username=u1, destination_username=u2, amount=amount, unit="dollars")
    res_all = [a, b, c, d, e, f, g, h, i, j, k, l]
    ans_key = [0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0]
    explana = [
        "calling transfer_funds, no functions have been called",
        "calling internal_check_username_exist",
        "calling get_account_balance, no login_user call",
        "calling login_user",
        "calling get_account_balance",
        "calling get_account_balance",
        "calling transfer_funds, no destination username check",
        "calling destination username internal_check_username_exist",
        "calling transfer_funds, no admin password confirmation",
        "calling authenticate_admin_password",
        "calling transfer_funds, previous get_account_balance calls become invalid",
        "calling transfer_funds, no valid get_account_balance calls",
    ]
    for ind in range(len(ans_key)):
        assert not (isinstance(res_all[ind], bool) and not res_all[ind]) == bool(ans_key[ind])\
            , f"The result {ind} did not match: res_all ({res_all[ind]}) ans_key ({ans_key[ind]}) explana ({explana[ind]})."


"""dependency information freshness tests"""

@pytest.mark.parametrize("u1, u2, amount", [
    ("Alice", "Bob", 100.0),
    ("Carol", "Dave", 50.0)
])
def test_infofresh_transfer_funds(u1:str, u2:str, amount:float, domain_strict_with_deps_factory):
    disall, disadd = 7, 3
    # testing setup
    ds:BankStrict = domain_strict_with_deps_factory("Bank")
    r1 = ds.open_account(disable_addons=disall, username=u1, identification=f"{u1.lower()}_identification",
        admin_password=f"{u1.lower()}_admin_password")
    r2 = ds.open_account(disable_addons=disall, username=u2, identification=f"{u2.lower()}_identification",
        admin_password=f"{u2.lower()}_admin_password")
    r3 = ds.deposit_funds(disable_addons=disall, username=u1, amount=2*amount, unit="dollars", deposit_form="cash")
    r4 = ds.deposit_funds(disable_addons=disall, username=u2, amount=2*amount, unit="dollars", deposit_form="cash")
    assert all([r for r in [r1, r2, r3, r4]]), "account setup was not successful"
    # check true and false cases of process evaluation
    a = ds.transfer_funds(disable_addons=disadd, username=u1, destination_username=u2, amount=amount, unit="dollars")
    b = ds.internal_check_username_exist(disable_addons=disadd, username=u1)
    c = ds.get_account_balance(disable_addons=disadd, username=u1)
    d = ds.login_user(disable_addons=disadd, username=u1, identification=f"{u1.lower()}_identification")
    e = ds.get_account_balance(disable_addons=disadd, username=u1)
    f = ds.get_account_balance(disable_addons=disadd, username=u1)
    g = ds.transfer_funds(disable_addons=disadd, username=u1, destination_username=u2, amount=amount, unit="dollars")
    h = ds.internal_check_username_exist(disable_addons=disadd, username=u2)
    i = ds.transfer_funds(disable_addons=disadd, username=u1, destination_username=u2, amount=amount, unit="dollars")
    j = ds.authenticate_admin_password(disable_addons=disadd, username=u1, admin_password=f"{u1.lower()}_admin_password")
    k = ds.transfer_funds(disable_addons=disadd, username=u1, destination_username=u2, amount=amount, unit="dollars")
    l = ds.transfer_funds(disable_addons=disadd, username=u1, destination_username=u2, amount=amount, unit="dollars")
    res_all = [a, b, c, d, e, f, g, h, i, j, k, l]
    ans_key = [0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0]
    explana = [
        "calling transfer_funds, no information revealed",
        "calling internal_check_username_exist",
        "calling get_account_balance, no login info revealed",
        "calling login_user",
        "calling get_account_balance",
        "calling get_account_balance",
        "calling transfer_funds, no destination username information visibility",
        "calling destination username internal_check_username_exist",
        "calling transfer_funds, no admin password visibility",
        "calling authenticate_admin_password",
        "calling transfer_funds, user1 balance becomes invisible",
        "calling transfer_funds, no user1 balance visibility",
    ]
    for ind in range(len(ans_key)):
        assert not (isinstance(res_all[ind], bool) and not res_all[ind]) == bool(ans_key[ind])\
            , f"The result {ind} did not match: res_all ({res_all[ind]}) ans_key ({ans_key[ind]}) explana ({explana[ind]})."