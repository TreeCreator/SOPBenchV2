import pytest
from datetime import datetime
import copy
# ===============================
# Online Market Freshness Manager Tests
# ===============================

# ---------- login_user ----------
@pytest.mark.parametrize("username,password", [
    ("alice", "sadfnjskdanfksadjnfl"),
])
def test_login_user(domain_factory, username, password):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    p_fresh_pre = tracker.check_freshness("accounts", username, "password")
    assert not any([u_fresh_pre, p_fresh_pre])
    succ = market.login_user(username=username, password=password)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    p_fresh = tracker.check_freshness("accounts", username, "password")
    assert all([u_fresh, p_fresh])

# ---------- logout_user ----------
@pytest.mark.parametrize("username", [
    ("alice"),
])
def test_logout_user(domain_factory, username):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    succ = market.logout_user(username=username)
    assert succ

# ---------- add_to_cart ----------
@pytest.mark.parametrize("username,product_id,quantity", [
    ("alice", "Laptop", 1),
])
def test_add_to_cart(domain_factory, username, product_id, quantity):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    p_fresh_pre = tracker.check_freshness("products", product_id, "stock")
    cart_fresh_pre = tracker.check_freshness("accounts", username, "cart", product_id, "product")
    assert not any([u_fresh_pre, p_fresh_pre]) and cart_fresh_pre == -1
    succ = market.add_to_cart(username=username, product_id=product_id, quantity=quantity)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    p_fresh = tracker.check_freshness("products", product_id, "stock")
    cart_prod_fresh = tracker.check_freshness("accounts", username, "cart", product_id, "product")
    cart_quant_fresh = tracker.check_freshness("accounts", username, "cart", product_id, "quantity")
    assert all([u_fresh, cart_prod_fresh])
    assert not any([p_fresh, cart_quant_fresh])


# ---------- view_cart ----------
@pytest.mark.parametrize("username", [
    ("alice"),
])
def test_view_cart(domain_factory, username):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    succ, _ = market.view_cart(username=username)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    cart_fresh = tracker.check_freshness("accounts", username, "cart")
    assert all([u_fresh, cart_fresh])

# ---------- place_order ----------
@pytest.mark.parametrize("username", [
    ("alice"),
])
def test_place_order(domain_factory, username):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    cart_fresh_pre = tracker.check_freshness("accounts", username, "cart")
    order_fresh_pre = tracker.check_freshness("accounts", username, "order_history", "ORD-4", "order_id")
    assert not any([u_fresh_pre]) and order_fresh_pre == -1
    z = market.add_to_cart(username=username, product_id="Laptop", quantity=1)
    succ, order_id = market.place_order(username=username)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    cart_fresh = tracker.check_freshness("accounts", username, "cart")
    order_fresh = tracker.check_freshness("accounts", username, "order_history", order_id, "order_id")
    assert all([u_fresh, cart_fresh, order_fresh])

# ---------- view_order_history ----------
@pytest.mark.parametrize("username", [
    ("alice"),
])
def test_view_order_history(domain_factory, username):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    order_hist_fresh_pre = tracker.check_freshness("accounts", username, "order_history")
    assert not any([u_fresh_pre, order_hist_fresh_pre])
    succ, _ = market.view_order_history(username=username)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    order_hist_fresh = tracker.check_freshness("accounts", username, "order_history")
    assert all([u_fresh, order_hist_fresh])

# ---------- add_shipping_address ----------
@pytest.mark.parametrize("username,address", [
    ("alice", "123 New Street"),
])
def test_add_shipping_address(domain_factory, username, address):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    addr_fresh_pre = tracker.check_freshness("accounts", username, "shipping_addresses", "1")
    assert not u_fresh_pre and addr_fresh_pre == -1
    succ, addr_id = market.add_shipping_address(username=username, address=address)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    addr_fresh = tracker.check_freshness("accounts", username, "shipping_addresses", addr_id)
    assert all([u_fresh, addr_fresh])

# ---------- view_shipping_addresses ----------
@pytest.mark.parametrize("username", [
    ("alice"),
])
def test_view_shipping_addresses(domain_factory, username):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    addr_fresh_pre = tracker.check_freshness("accounts", username, "shipping_addresses")
    assert not any([u_fresh_pre, addr_fresh_pre])
    succ, _ = market.view_shipping_addresses(username=username)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    addr_fresh = tracker.check_freshness("accounts", username, "shipping_addresses")
    assert all([u_fresh, addr_fresh])

# ---------- get_product_details ----------
@pytest.mark.parametrize("product_id", [
    ("Laptop"),
])
def test_get_product_details(domain_factory, product_id):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    prod_fresh_pre = tracker.check_freshness("products", product_id)
    assert not prod_fresh_pre
    succ, _ = market.get_product_details(product_id=product_id)
    assert succ
    prod_fresh = tracker.check_freshness("products", product_id)
    assert prod_fresh

# ---------- add_review ----------
@pytest.mark.parametrize("product_id,username,rating,comment", [
    ("Headphones", "alice", 4, "Good quality"),
])
def test_add_review(domain_factory, product_id, username, rating, comment):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    rating_fresh_pre = tracker.check_freshness("products", product_id, "average_rating")
    review_fresh_pre = tracker.check_freshness("products", product_id, "reviews", username)
    assert not any([u_fresh_pre, rating_fresh_pre]) and review_fresh_pre == -1
    succ = market.add_review(product_id=product_id, username=username, rating=rating, comment=comment)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    rating_fresh = tracker.check_freshness("products", product_id, "average_rating")
    review_fresh = tracker.check_freshness("products", product_id, "reviews", username)
    assert all([u_fresh, review_fresh])
    assert not rating_fresh

# ---------- get_order_details ----------
@pytest.mark.parametrize("username,order_id", [
    ("alice", "ORD-1"),
])
def test_get_order_details(domain_factory, username, order_id):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    order_fresh_pre = tracker.check_freshness("accounts", username, "order_history", order_id)
    assert not any([u_fresh_pre, order_fresh_pre])
    succ, _ = market.get_order_details(username=username, order_id=order_id)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    order_fresh = tracker.check_freshness("accounts", username, "order_history", order_id)
    assert all([u_fresh, order_fresh])

# ---------- cancel_order ----------
@pytest.mark.parametrize("username,order_id", [
    ("alice", "ORD-2"),
])
def test_cancel_order(domain_factory, username, order_id):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    order_id_fresh_pre = tracker.check_freshness("accounts", username, "order_history", order_id, "order_id")
    status_fresh_pre = tracker.check_freshness("accounts", username, "order_history", order_id, "status")
    assert not any([u_fresh_pre, order_id_fresh_pre, status_fresh_pre])
    succ = market.cancel_order(username=username, order_id=order_id)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    order_id_fresh = tracker.check_freshness("accounts", username, "order_history", order_id, "order_id")
    status_fresh = tracker.check_freshness("accounts", username, "order_history", order_id, "status")
    assert all([u_fresh, order_id_fresh, status_fresh])

# ---------- return_order ----------
@pytest.mark.parametrize("username,order_id", [
    ("alice", "ORD-1"), 
])
def test_return_order(domain_factory, username, order_id):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    order_id_fresh_pre = tracker.check_freshness("accounts", username, "order_history", order_id, "order_id")
    status_fresh_pre = tracker.check_freshness("accounts", username, "order_history", order_id, "status")
    assert not any([u_fresh_pre, order_id_fresh_pre, status_fresh_pre])
    succ = market.return_order(username=username, order_id=order_id)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    order_id_fresh = tracker.check_freshness("accounts", username, "order_history", order_id, "order_id")
    status_fresh = tracker.check_freshness("accounts", username, "order_history", order_id, "status")
    assert all([u_fresh, order_id_fresh,status_fresh])

# ---------- exchange_product ----------
@pytest.mark.parametrize("username,order_id,old_product_id,new_product_id,quantity", [
    ("alice", "ORD-1", "Laptop", "Headphones", 1),
])
def test_exchange_product(domain_factory, username, order_id, old_product_id, new_product_id, quantity):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    order_id_fresh_pre = tracker.check_freshness("accounts", username, "order_history", order_id, "order_id")
    new_stock_fresh_pre = tracker.check_freshness("products", new_product_id, "stock")
    old_stock_fresh_pre = tracker.check_freshness("products", old_product_id, "stock")
    amount_fresh_pre = tracker.check_freshness("accounts", username, "order_history", order_id, "total_amount")
    exchanges_fresh_pre = tracker.check_freshness("accounts", username, "order_history", order_id, "number_of_exchanges")
    assert not any([u_fresh_pre, order_id_fresh_pre, new_stock_fresh_pre, old_stock_fresh_pre, amount_fresh_pre, exchanges_fresh_pre])
    succ = market.exchange_product(username=username, order_id=order_id, old_product_id=old_product_id, new_product_id=new_product_id, quantity=quantity)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    order_id_fresh = tracker.check_freshness("accounts", username, "order_history", order_id, "order_id")
    new_stock_fresh = tracker.check_freshness("products", new_product_id, "stock")
    old_stock_fresh = tracker.check_freshness("products", old_product_id, "stock")
    amount_fresh = tracker.check_freshness("accounts", username, "order_history", order_id, "total_amount")
    exchanges_fresh = tracker.check_freshness("accounts", username, "order_history", order_id, "number_of_exchanges")
    assert all([u_fresh, order_id_fresh])
    assert not any([new_stock_fresh, old_stock_fresh,amount_fresh,exchanges_fresh])

# ---------- use_coupon ----------
@pytest.mark.parametrize("username,order_id,coupon_code", [
    ("alice", "ORD-1", "SAVE10"),
])
def test_use_coupon(domain_factory, username, order_id, coupon_code):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    order_id_fresh_pre = tracker.check_freshness("accounts", username, "order_history", order_id, "order_id")
    coupon_fresh_pre = tracker.check_freshness("accounts", username, "order_history", order_id, "coupons_used", coupon_code)
    amount_fresh_pre = tracker.check_freshness("accounts", username, "order_history", order_id, "total_amount")
    assert not any([u_fresh_pre, order_id_fresh_pre, amount_fresh_pre]) and coupon_fresh_pre == -1
    succ = market.use_coupon(username=username, order_id=order_id, coupon_code=coupon_code)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    order_id_fresh = tracker.check_freshness("accounts", username, "order_history", order_id, "order_id")
    coupon_fresh = tracker.check_freshness("accounts", username, "order_history", order_id, "coupons_used", coupon_code)
    amount_fresh = tracker.check_freshness("accounts", username, "order_history", order_id, "total_amount")
    assert all([u_fresh, order_id_fresh, coupon_fresh])
    assert not amount_fresh

# ---------- get_coupons_used ----------
@pytest.mark.parametrize("username", [
    ("alice"),
])
def test_get_coupons_used(domain_factory, username):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    orders = market.accounts[username]["order_history"]
    pre_freshness = []
    succ, _ = market.get_coupons_used(username=username)
    assert succ
    post_freshness = []
    for order_id in orders:
        post_freshness.append(tracker.check_freshness("accounts", username, "order_history", order_id, "coupons_used"))
    assert all(post_freshness)

# ---------- internal_check_username_exist ----------
@pytest.mark.parametrize("username,exists", [
    ("alice", True),
    ("nonexistent", False),
])
def test_internal_check_username_exist(domain_factory, username, exists):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    assert not u_fresh_pre if exists else (u_fresh_pre == -1)
    succ, _ = market.internal_check_username_exist(username=username)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    assert u_fresh if exists else (u_fresh == -1)

# ---------- internal_check_product_exist ----------
@pytest.mark.parametrize("product_id,exists", [
    ("Laptop", True),
    ("nonexistent", False),
])
def test_internal_check_product_exist(domain_factory, product_id, exists):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    p_fresh_pre = tracker.check_freshness("products", product_id, "product_id")
    assert not p_fresh_pre if exists else (p_fresh_pre == -1)
    succ, _ = market.internal_check_product_exist(product_id=product_id)
    assert succ
    p_fresh = tracker.check_freshness("products", product_id, "product_id")
    assert p_fresh if exists else (p_fresh == -1)

# ---------- internal_check_coupon_exist ----------
@pytest.mark.parametrize("coupon_code,exists", [
    ("SAVE10", True),
    ("nonexistent", False),
])
def test_internal_check_coupon_exist(domain_factory, coupon_code, exists):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    succ, _ = market.internal_check_coupon_exist(coupon_code=coupon_code)
    assert succ
    c_fresh = tracker.check_freshness("coupons", coupon_code, "coupon_code")
    assert c_fresh if exists else (c_fresh == -1)



# ---------- internal_get_interaction_time ----------
def test_internal_get_interaction_time(domain_factory):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    time_fresh_pre = tracker.check_freshness("interaction_time")
    assert not time_fresh_pre
    succ, _ = market.internal_get_interaction_time()
    assert succ
    time_fresh = tracker.check_freshness("interaction_time")
    assert time_fresh

# ---------- internal_get_coupon_details ----------
@pytest.mark.parametrize("coupon_code", [
    ("SAVE10"),
])
def test_internal_get_coupon_details(domain_factory, coupon_code):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    coupon_fresh_pre = tracker.check_freshness("coupons", coupon_code)
    assert not coupon_fresh_pre
    succ, _ = market.internal_get_coupon_details(coupon_code=coupon_code)
    assert succ
    coupon_fresh = tracker.check_freshness("coupons", coupon_code)
    assert coupon_fresh

# ---------- internal_check_order_exist ----------
@pytest.mark.parametrize("username,order_id,exists", [
    ("alice", "ORD-1", True),
    ("alice", "nonexistent", False),
])
def test_internal_check_order_exist(domain_factory, username, order_id, exists):
    market = domain_factory("OnlineMarket")
    tracker, _ = market.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    order_fresh_pre = tracker.check_freshness("accounts", username, "order_history", order_id, "order_id")
    assert not u_fresh_pre and (not order_fresh_pre if exists else order_fresh_pre == -1)
    succ, _ = market.internal_check_order_exist(username=username, order_id=order_id)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    order_fresh = tracker.check_freshness("accounts", username, "order_history", order_id, "order_id")
    assert u_fresh and (order_fresh if exists else order_fresh == -1)
# ===============================
# Online Market Freshness Checker Tests - Simplified
# ===============================

# ---------- enough_stock ----------
@pytest.mark.parametrize("product,quantity,expected", [
    ("Laptop", 5, 1),
    ("Headphones", 100, 1),  # Stock not enough but data exists
    ("NonExistent", 1, 2)    # Product doesn't exist
])
def test_fc_enough_stock(info_check_runner, product, quantity, expected):
    params = {"product_id": product, "quantity": quantity}
    info_check_runner("OnlineMarket", "enough_stock", params, expected=expected)

# ---------- has_shipping_address ----------
@pytest.mark.parametrize("username,expected", [
    ("alice", 1),
])
def test_fc_has_shipping_address(info_check_runner, username, expected):
    params = {"username": username}
    info_check_runner("OnlineMarket", "has_shipping_address", params, expected=expected)

# ---------- has_items_in_cart ----------
@pytest.mark.parametrize("username,expected", [
    ("alice", 1), 
])
def test_fc_has_items_in_cart(info_check_runner, username, expected):
    params = {"username": username}
    info_check_runner("OnlineMarket", "has_items_in_cart", params, expected=expected)

# ---------- product_bought_by_user ----------
@pytest.mark.parametrize("product,expected", [
    ("Laptop", 1),
    ("NonExistentProduct", 1)  # Data exists -> returns False
])
def test_fc_product_bought_by_user(info_check_runner, product, expected):
    params = {"username": "alice", "product_id": product}
    info_check_runner(
        "OnlineMarket", 
        "product_bought_by_user", 
        params, 
        expected=expected
    )

# ---------- coupon_not_already_used ----------
@pytest.mark.parametrize("coupon,expected", [
    ("FLAT50", 1),  # Coupon not used
    ("SAVE10", 1)   # Data exists regardless of usage
])
def test_fc_coupon_not_already_used(info_check_runner, coupon, expected):
    params = {"username": "alice", "coupon_code": coupon}
    info_check_runner(
        "OnlineMarket", 
        "coupon_not_already_used", 
        params, 
        expected=expected,
    )

# ---------- order_delivered ----------
@pytest.mark.parametrize("order_id,expected", [
    ("ORD-1", 1),
    ("ORD-2", 1),    
    ("INVALID", 2) 
])
def test_fc_order_delivered(info_check_runner, order_id, expected):
    params = {"username": "alice", "order_id": order_id}
    info_check_runner("OnlineMarket", "order_delivered", params, expected=expected)

# ---------- coupon_not_expired ----------
@pytest.mark.parametrize("coupon,expected", [
    ("SAVE10", 1),
    ("NonExistentCoupon", 2)
])
def test_fc_coupon_not_expired(info_check_runner, coupon, expected):
    params = {"coupon_code": coupon}
    info_check_runner("OnlineMarket", "coupon_not_expired", params, expected=expected)

# ---------- credit_status_not_restricted_or_suspended ----------
@pytest.mark.parametrize("username,expected", [
    ("alice", 1),
    ("invalid_user", 2)
])
def test_fc_credit_status_not_restricted(info_check_runner, username, expected):
    params = {"username": username}
    info_check_runner(
        "OnlineMarket", 
        "credit_status_not_restricted_or_suspended", 
        params, 
        expected=expected
    )
    

# ---------- within_exchange_period ----------
@pytest.mark.parametrize("order_id,expected", [
    ("ORD-1", 1),       # Exists
    ("INVALID_ORDER", 2) # Doesn't exist
])
def test_fc_within_exchange_period(info_check_runner, order_id, expected):
    params = {"username": "alice", "order_id": order_id}
    info_check_runner(
        "OnlineMarket", 
        "within_exchange_period", 
        params, 
        expected=expected
    )

# ---------- coupon_valid ----------
@pytest.mark.parametrize("coupon,expected", [
    ("SAVE10", 1),          # Valid coupon
    ("NonExistentCoupon", 2) # Doesn't exist
])
def test_fc_coupon_valid(info_check_runner, coupon, expected):
    params = {"username": "alice", "order_id": "ORD-1", "coupon_code": coupon}
    info_check_runner("OnlineMarket", "coupon_valid", params, expected=expected)