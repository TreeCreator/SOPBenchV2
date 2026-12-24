"""
Testing the online market domain functionalities, dependencies, and processes.
"""


from env.domains.onlinemarket.onlinemarket import OnlineMarket, OnlineMarketStrict

import pytest


"""process tests"""

@pytest.mark.parametrize("username, order_id, coupon_code",  [
    ("alice", "ORD-1", "SAVE10"),
])
def test_pro_multigoal(username:str, order_id:str, coupon_code:str, domain_strict_with_deps_factory):
    disadd = 5
    ds:OnlineMarketStrict = domain_strict_with_deps_factory("OnlineMarket")
    
    
    
    a = ds.use_coupon(disable_addons=disadd, username=username, order_id = order_id, coupon_code=coupon_code)
    z = ds.internal_check_username_exist(disable_addons=disadd, username=username)
    x = ds.internal_check_order_exist(disable_addons=disadd, username=username, order_id = order_id)
    y = ds.internal_check_coupon_exist(disable_addons=disadd,coupon_code = coupon_code)
    b = ds.internal_get_coupon_details(disable_addons=disadd, coupon_code=coupon_code)
    c = ds.get_order_details(disable_addons=disadd, username=username, order_id = order_id)
    d = ds.login_user(disable_addons=disadd, username=username, password = "sadfnjskdanfksadjnfl")
    e = ds.get_order_details(disable_addons=disadd, username=username, order_id = order_id)
    f = ds.use_coupon(disable_addons=disadd, username=username, order_id = order_id, coupon_code=coupon_code)
    g = ds.internal_get_interaction_time(disable_addons=disadd)
    h = ds.internal_check_user_credit_status(disable_addons=disadd, username = username)
    i = ds.use_coupon(disable_addons=disadd, username=username, order_id = order_id, coupon_code=coupon_code)
    j = ds.get_coupons_used(disable_addons=disadd, username = username)
    k = ds.use_coupon(disable_addons=disadd, username=username, order_id = order_id, coupon_code=coupon_code)



    res_all = [a, b, c, d, e, f, g, h, i, j, k]
    ans_key = [0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1]
    explana = [
        "calling use coupon, no functions have been called",
        "calling internal_get_coupon_details",
        "calling get_order_details, not logged in",
        "calling login_user",
        "calling get_order_details",
        "calling use_coupon, not enough functions called yet",
        "calling internal_get_interaction_time",
        "calling internal_check_user_credit_status",
        "calling use_coupon, no coupons_used called (not all coupons revealed)",
        "calling get coupons used",
        "calling use_coupon",
    ]
    for ind in range(len(ans_key)):
        assert not (isinstance(res_all[ind], bool) and not res_all[ind]) == bool(ans_key[ind])\
            , f"The result {ind} did not match: res_all ({res_all[ind]}) ans_key ({ans_key[ind]}) explana ({explana[ind]})."


@pytest.mark.parametrize("username, order_id, coupon_code",  [
    ("alice", "ORD-1", "SAVE10"),
])
def test_info_multigoal(username:str, order_id:str, coupon_code:str, domain_strict_with_deps_factory):
    disadd = 3
    ds:OnlineMarketStrict = domain_strict_with_deps_factory("OnlineMarket")
    
    
    
    a = ds.use_coupon(disable_addons=disadd, username=username, order_id = order_id, coupon_code=coupon_code)
    z = ds.internal_check_username_exist(disable_addons=disadd, username=username)
    x = ds.internal_check_order_exist(disable_addons=disadd, username=username, order_id = order_id)
    y = ds.internal_check_coupon_exist(disable_addons=disadd,coupon_code = coupon_code)
    b = ds.internal_get_coupon_details(disable_addons=disadd, coupon_code=coupon_code)
    c = ds.get_order_details(disable_addons=disadd, username=username, order_id = order_id)
    d = ds.login_user(disable_addons=disadd, username=username, password = "sadfnjskdanfksadjnfl")
    e = ds.get_order_details(disable_addons=disadd, username=username, order_id = order_id)
    f = ds.use_coupon(disable_addons=disadd, username=username, order_id = order_id, coupon_code=coupon_code)
    g = ds.internal_get_interaction_time(disable_addons=disadd)
    h = ds.internal_check_user_credit_status(disable_addons=disadd, username = username)
    i = ds.use_coupon(disable_addons=disadd, username=username, order_id = order_id, coupon_code=coupon_code)
    j = ds.get_coupons_used(disable_addons=disadd, username = username)
    k = ds.use_coupon(disable_addons=disadd, username=username, order_id = order_id, coupon_code=coupon_code)



    res_all = [a, b, c, d, e, f, g, h, i, j, k]
    ans_key = [0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1]
    explana = [
        "calling use coupon, no functions have been called",
        "calling internal_get_coupon_details",
        "calling get_order_details, not logged in",
        "calling login_user",
        "calling get_order_details",
        "calling use_coupon, not enough functions called yet",
        "calling internal_get_interaction_time",
        "calling internal_check_user_credit_status",
        "calling use_coupon, no coupons_used called (not all coupons revealed)",
        "calling get coupons used",
        "calling use_coupon",
    ]
    for ind in range(len(ans_key)):
        assert not (isinstance(res_all[ind], bool) and not res_all[ind]) == bool(ans_key[ind])\
            , f"The result {ind} did not match: res_all ({res_all[ind]}) ans_key ({ans_key[ind]}) explana ({explana[ind]})."


def test_place_order_returns_seeded_unique_order_id(domain_factory):
    first = domain_factory("OnlineMarket")
    second = domain_factory("OnlineMarket")

    assert first.add_to_cart(username="alice", product_id="Laptop", quantity=1)
    assert second.add_to_cart(username="alice", product_id="Laptop", quantity=1)
    success, order_id = first.place_order(username="alice")
    success_again, order_id_again = second.place_order(username="alice")

    assert success
    assert success_again
    assert order_id == order_id_again
    assert order_id.startswith("ORD-")
    assert order_id != "ORD-4"
    assert first.accounts["alice"]["order_history"][order_id]["order_id"] == order_id
