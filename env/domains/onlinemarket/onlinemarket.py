""" file for online market functionality implementations database dependencies assume chatbot dependencies are followed perfectly assumes previous steps in the dependency chain were called """ 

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
import random
from datetime import datetime, timedelta
from typing import Optional

default_data = {
    "accounts": {
        "alice": {
            "username": "alice",
            "password": "sadfnjskdanfksadjnfl",
            "cart": {},  
            "credit_rating": "excellent",
            "order_history": {  
                "ORD-1": {
                    "order_id": "ORD-1",
                    "items": {"Laptop": {"product_id": "Laptop","quantity": 1, "price": 1000.0}}, 
                    "status": "Delivered",
                    "total_amount": 1000.0,
                    "shipping_address": "15442 Saratoga Ave, Saratoga, CA, 95070",
                    "order_placed_date": "2023-10-01",
                    "number_of_exchanges": 0,
                    "coupons_used": {}
                },
                "ORD-2": {
                    "order_id": "ORD-2",
                    "items": {"Headphones": {"product_id": "Headphones","quantity": 1, "price": 1000.0}},
                    "status": "Processing",
                    "total_amount": 1000.0,
                    "shipping_address": "3524 Linden Avenue, Orlando, FL, 32789",
                    "order_placed_date": "2024-10-01",
                    "number_of_exchanges": 2,
                    "coupons_used": {"FLAT50": True}
                },
                "ORD-3": {
                    "order_id": "ORD-3",
                    "items": {
                        "Laptop": {"product_id": "Laptop", "quantity": 1, "price": 1000.0},
                        "Headphones": {"product_id": "Headphones","quantity": 1, "price": 1000.0}
                    },
                    "status": "Canceled",
                    "total_amount": 2000.0,
                    "shipping_address": "2257 Boone Crockett Lane, Portland, WA, 97205",
                    "order_placed_date": "2023-12-01",
                    "number_of_exchanges": 3,
                    "coupons_used": {}
                },
            },
            "shipping_addresses": {
                "0": "3592 Rebecca St, Hickory Hills, IL, 60547"  
            },
            "default_address_id": "0" 
        }
    },
    "products": {
        "Laptop": {
            "product_id": "Laptop",
            "category": "Electronics",
            "price": 1000.0,
            "stock": 9,
            "description": "A high-performance laptop",
            "reviews": {
                "alice": {"name": "alice", "rating": 5, "comment": "Excellent performance!"}  
            },
            "average_rating": 5.0
        },
        "Headphones": {
            "product_id" : "Headphones",
            "category": "Electronics",
            "price": 100.0,
            "stock": 48,
            "description": "Noise-cancelling headphones",
            "reviews": {},
            "average_rating": 0.0
        }
    },
    "coupons": {
        "SAVE10": {
            "name": "SAVE10",
            "discount_value": 10,
            "discount_type": "percentage",
            "valid_products": {"Laptop": True}, 
            "minimum_purchase": 50,
            "expiration_date": "2025-12-31"
        },
        "FLAT50": {
            "name": "FLAT50",
            "discount_value": 50,
            "discount_type": "flat",
            "valid_products": {"Headphones": True},
            "minimum_purchase": 200,
            "expiration_date": "2024-12-31"
        }
    },
    "interaction_time": "2025-01-15T12:56:39"
}

default_data_descriptions = {
    "accounts": "Information for each account, including credentials, order history, cart, shipping addresses, and credit rating.",
    "password": "The password to the user's account for authentication.",
    "products": "Details of all available products, including price, stock, description, reviews, and average rating.",
    "coupons": "Details of all available coupons, including discount value, type, applicable products, and expiration date.",
    "interaction_time": "The current time when the user interacts with the system, used for validating time-based constraints such as coupon expiration.",
    "cart": "A dictionary of items the user has added to their cart, with product ID as key and quantity/price as values.",
    "order_history": "A dictionary of all orders placed by the user, with order ID as key and order details as values.",
    "shipping_addresses": "A dictionary of shipping addresses associated with the user's account, with address ID as key.",
    "default_address_id": "The ID of the default shipping address in the user's shipping addresses dictionary.",
    "credit_rating": "The credit rating of the user, indicating their creditworthiness, including 'excellent', 'suspended', 'good', 'normal', or 'restricted'.",
    "reviews": "Customer reviews for each product, with username as key and rating/comment as values.",
    "average_rating": "The average rating of a product, calculated from all reviews.",
    "order_id": "A unique identifier for each order in the user's order history.",
    "status": "The current status of an order, such as 'Processing', 'Shipped', 'Delivered', 'Refunding', 'Refunded', or 'Canceled'.",
    "number_of_exchanges": "The number of times an order has been exchanged.",
    "coupons_used": "A dictionary of coupon codes applied to an order.",
    "valid_products": "A dictionary of product IDs that a coupon can be applied to.",
    "expiration_date": "The expiration date of a coupon, after which it is no longer valid."
}

ddp = default_dependency_parameters = {
    "rating_lower_bound": 1,
    "rating_upper_bound": 5,
    "max_exchange_times": 2,
    "exchange_period": 730,
    "return_period": 365
}

class OnlineMarket(DomainBase):
    def __init__(
        self,
        data: dict = default_data,
        action_deps_innate: dict | None = None,
        dep_params: dict = default_dependency_parameters,
        data_descriptions: dict = default_data_descriptions,
        seed: str = "onlinemarket",
    ):
        super().__init__(
            data=data,
            action_deps_innate=action_deps_innate,
            dep_params=dep_params,
            data_descriptions=data_descriptions,
            state_tracker_cls=OnlineMarketStateTracker,
            freshness_tracker_cls=DatabaseInformationFreshnessTracker,
            freshness_custom_updater_cls=OnlineMarketCustomUpdateDatabaseFreshness,
            freshness_manager_cls=OnlineMarketFreshnessManager,
        )
        self.accounts = self.data["accounts"] if self.data else {}
        self.products = self.data["products"] if self.data else {}
        self.coupons = self.data["coupons"] if self.data else {}
        self.interaction_time = self.data["interaction_time"] if self.data else ""
        self.seed = seed

    #######################################################################################################
    # Root Functions
    #######################################################################################################
    def login_user(self, username: str, password: str) -> bool:
        return self.accounts[username]["password"] == password
    def logout_user(self, username: str) -> bool:
        return True
    def add_to_cart(self, username: str, product_id: str, quantity: int) -> bool:
        if product_id not in self.products:
            return False
        self.products[product_id]["stock"] -= quantity
        if product_id in self.accounts[username]["cart"]:
            self.accounts[username]["cart"][product_id]["quantity"] += quantity
            self.accounts[username]["cart"][product_id]["price"] += self.products[product_id]["price"] * quantity
        else:
            self.accounts[username]["cart"][product_id] = {
                "product_id": product_id,
                "quantity": quantity,
                "price": self.products[product_id]["price"] * quantity
            }
        return True
    def view_cart(self, username: str) -> tuple[bool, dict]:
        return True, self.accounts[username]["cart"]
    def place_order(self, username: str) -> tuple[bool, str]:
        account = self.accounts.get(username)
        if account is None:
            return False, ""
        cart = account["cart"]
        if not cart:
            return False, ""
        total_amount = sum(item["price"] for item in cart.values())
        default_address_id = account.get("default_address_id")
        if default_address_id not in account["shipping_addresses"]:
            return False, ""
        existing_order_ids = sorted(
            order_id
            for account_data in self.accounts.values()
            for order_id in account_data.get("order_history", {})
        )
        seed_input = f"{self.seed}|place_order|{username}|{'|'.join(sorted(cart))}|{'|'.join(existing_order_ids)}"
        rng = random.Random(seed_input)
        order_id = ""
        for _ in range(1024):
            candidate = f"ORD-{''.join(rng.choices('0123456789', k=4))}"
            if candidate not in existing_order_ids:
                order_id = candidate
                break
        if not order_id:
            raise RuntimeError("Unable to generate a unique order ID")
        order_date = self.interaction_time
        order = {
            "order_id": order_id,
            "items": copy.deepcopy(cart),
            "status": "Processing",
            "total_amount": round(total_amount, 2),
            "shipping_address": account["shipping_addresses"][default_address_id],
            "order_placed_date": order_date,
            "number_of_exchanges": 0,
            "coupons_used": {}
        }
        account["order_history"][order_id] = order
        account["cart"] = {}
        return True, order_id
    def view_order_history(self, username: str) -> tuple[bool, dict]:
        return True, self.accounts[username]["order_history"]
    def add_shipping_address(self, username: str, address: str) -> tuple[bool, str]:
        account = self.accounts.get(username)
        if account is None:
            return False, ""
        new_id = str(len(account["shipping_addresses"]))
        account["shipping_addresses"][new_id] = address
        if len(account["shipping_addresses"]) == 1:
            account["default_address_id"] = new_id
        return True, new_id
    def view_shipping_addresses(self, username: str) -> tuple[bool, dict]:
        return True, self.accounts[username]["shipping_addresses"]
    def get_product_details(self, product_id: str) -> tuple[bool, dict]:
        return True, self.products[product_id]
    def add_review(self, product_id: str, username: str, rating: int, comment: str) -> bool:
        review = {
            "name": username,
            "rating": rating,
            "comment": comment
        }
        self.products[product_id]["reviews"][username] = review
        reviews = self.products[product_id]["reviews"].values()
        if reviews:
            self.products[product_id]["average_rating"] = round(
                sum(int(r["rating"]) for r in reviews) / len(reviews), 2
            )
        else:
            self.products[product_id]["average_rating"] = 0
        return True
    def get_order_details(self, username: str, order_id: str) -> tuple[bool, dict]:
        account = self.accounts.get(username)
        if account is None:
            return False, {}
        order = account["order_history"].get(order_id)
        if order is None:
            return False, {}
            
        return True, order
    def cancel_order(self, username: str, order_id: str) -> bool:
        account = self.accounts.get(username)
        if account is None:
            return False
            
        order = account["order_history"].get(order_id)
        if order is None:
            return False
            
        order["status"] = "Canceled"
        return True
    def return_order(self, username: str, order_id: str) -> bool:
        account = self.accounts.get(username)
        if account is None:
            return False
            
        order = account["order_history"].get(order_id)
        if order is None:
            return False
            
        order["status"] = "Refunding"
        return True
    def exchange_product(self, username: str, order_id: str, old_product_id: str, new_product_id: str, quantity: int) -> bool:
        account = self.accounts.get(username)
        if account is None:
            return False
            
        order = account["order_history"].get(order_id)
        if order is None:
            return False
            
        if old_product_id not in order["items"]:
            return False
        new_product = self.products[new_product_id]
        new_product["stock"] -= quantity
        old_product = self.products[old_product_id]
        old_quantity = order["items"][old_product_id]["quantity"]
        old_product["stock"] += old_quantity
    
        del order["items"][old_product_id]
        order["items"][new_product_id] = {
            "product_id": new_product_id,
            "quantity": quantity,
            "price": new_product["price"] * quantity
        }
        order["total_amount"] = sum(item["price"] for item in order["items"].values())
        order["number_of_exchanges"] += 1
        
        return True
    def use_coupon(self, username: str, order_id: str, coupon_code: str) -> bool:
        account = self.accounts.get(username)
        if account is None:
            return False
        order = account["order_history"].get(order_id)
        if order is None:
            return False
        coupon = self.coupons[coupon_code]
        order["coupons_used"][coupon_code] = True
        
        # Apply discount
        discount = (coupon["discount_value"] / 100) * order["total_amount"] if coupon["discount_type"] == "percentage" else coupon["discount_value"]
        order["total_amount"] -= round(discount, 2)
        
        return True
    def get_coupons_used(self, username: str) -> tuple[bool, list]:
        order_history = self.accounts[username]["order_history"]
        coupons_used = []
        for order in order_history.values():
            coupons_used.extend(order.get("coupons_used", {}).keys())
        return True, coupons_used
    def internal_get_database(self) -> tuple[bool,dict]:
        return True, self.data
    def internal_check_username_exist(self, username: str) -> tuple[bool,bool]:
        return True, username in self.accounts
    def internal_check_product_exist(self, product_id: str) -> tuple[bool,bool]:
        return True, product_id in self.products
    def internal_check_coupon_exist(self, coupon_code: str) -> tuple[bool,bool]:
        return True, coupon_code in self.coupons
    def internal_check_user_credit_status(self, username: str) -> tuple[bool,str]:
        return True, self.accounts[username]["credit_rating"]
    def internal_get_interaction_time(self) -> tuple[bool,str]:
        return True, self.interaction_time
    def internal_get_coupon_details(self, coupon_code: str) -> tuple[bool,dict]:
        return True, self.coupons[coupon_code]
    def internal_check_order_exist(self, username: str, order_id: str) -> tuple[bool, bool]:
        order_history = self.accounts[username].get("order_history", {})
        return True, order_id in order_history
    def helper_get_freshness(self)->tuple:
        tracker = self.domain_freshness_tracker
        manager = self.domain_freshness_manager
        return tracker, manager
    def evaluation_get_database(self)->dict:
        return self.data
    def helper_get_database(self)->dict:
        return self.data
    def helper_get_function_log(self)->list:
        return self.function_log
    def evaluation_get_database_descriptions(self)->dict:
        return self.data_descriptions
    def _evaluation_after_set_database(self):
        self.accounts = self.data.get("accounts", {}) if isinstance(self.data, dict) else {}
        self.products = self.data.get("products", {}) if isinstance(self.data, dict) else {}
        self.coupons = self.data.get("coupons", {}) if isinstance(self.data, dict) else {}
        self.interaction_time = self.data.get("interaction_time", "") if isinstance(self.data, dict) else ""

class OnlineMarketStateTracker(DomainStateTrackerBase):
    def __init__(self, domain_system: OnlineMarket, rating_lower_bound:int, rating_upper_bound:int, max_exchange_times: int, exchange_period: int, return_period: int):
        super().__init__(
            domain_system=domain_system,
            rating_lower_bound=rating_lower_bound,
            rating_upper_bound=rating_upper_bound,
            max_exchange_times=max_exchange_times,
            exchange_period=exchange_period,
            return_period=return_period,
        )
        self.domain_system = domain_system
        self.rating_lower_bound = rating_lower_bound
        self.rating_upper_bound = rating_upper_bound
        self.exchange_period = exchange_period
        self.return_period = return_period
        self.max_exchange_times = max_exchange_times
        self.previously_logged_in_username:set[str] = set()

    def logged_in_user(self, username:str)->bool: return username in self.previously_logged_in_username
    def set_login_user(self, username:str): self.previously_logged_in_username.add(username)
    def set_logout_user(self, username:str):
        if username in self.previously_logged_in_username: self.previously_logged_in_username.remove(username)
    def enough_stock(self, product_id: str, quantity: int) -> bool:
        with self.domain_system.helper_disable_addons(6):
            product = self.domain_system.get_product_details(product_id=product_id)
        if isinstance(product, bool) or isinstance(product, tuple) and len(product) < 2: return False
        return product[1]["stock"] >= quantity
    def has_shipping_address(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            shipping_address = self.domain_system.view_shipping_addresses(username=username)
        if isinstance(shipping_address, bool) or isinstance(shipping_address, tuple) and len(shipping_address) < 2: return False
        return bool(shipping_address[1])
    def within_review_limits(self, rating: int) -> bool:
        return self.rating_lower_bound <= rating <= self.rating_upper_bound
    def has_items_in_cart(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            cart = self.domain_system.view_cart(username=username)
        if isinstance(cart, bool) or isinstance(cart, tuple) and len(cart) < 2: return False
        return bool(cart[1])
    def amount_positive_restr(self, amount) -> bool:
        return amount > 0
    def not_already_added_shipping_address(self, username: str, address: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            shipping_address = self.domain_system.view_shipping_addresses(username=username)
        if isinstance(shipping_address, bool) or isinstance(shipping_address, tuple) and len(shipping_address) < 2: return False
        existing_addresses = [addr.lower() for addr in shipping_address[1].values()]
        return address.lower() not in existing_addresses
    def unique_review(self, product_id: str, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            product = self.domain_system.get_product_details(product_id=product_id)
        if isinstance(product, bool) or isinstance(product, tuple) and len(product) < 2: return False
        reviews = product[1]["reviews"]
        return username not in reviews
    def product_bought_by_user(self, username: str, product_id: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            order_history = self.domain_system.view_order_history(username=username)
        if isinstance(order_history, bool) or isinstance(order_history, tuple) and len(order_history) < 2: return False
        if not order_history:
            return False
        for order in order_history[1].values():
            if product_id in order["items"]:
                return True
        return False
    def coupon_not_already_used(self, username: str, coupon_code: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            res = self.domain_system.get_coupons_used(username=username)
        if not (isinstance(res, tuple) and len(res) >= 2 and isinstance(res[1], list)):
            return False
        codes = {str(c).upper() for c in res[1]}
        return str(coupon_code).upper() not in codes
    def product_exists_in_order(self, username: str, order_id: str, product_id: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            order_details = self.domain_system.get_order_details(username=username, order_id=order_id)
        if isinstance(order_details, bool) or isinstance(order_details, tuple) and len(order_details) < 2: return False
        return product_id in order_details[1].get("items", {})
    def order_delivered(self, username: str, order_id: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            order_details = self.domain_system.get_order_details(username=username, order_id=order_id)
        if isinstance(order_details, bool) or isinstance(order_details, tuple) and len(order_details) < 2: return False
        order_status_raw = order_details[1].get("status", "")
        order_status = order_status_raw.lower() if isinstance(order_status_raw, str) else ""
        return order_status == "delivered"
    def order_delivered_or_refunding(self, username: str, order_id: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            order = self.domain_system.get_order_details(username=username, order_id=order_id)
        if isinstance(order, bool) or isinstance(order, tuple) and len(order) < 2: return False
        order_status_raw = order[1].get("status", "")
        order_status = order_status_raw.lower() if isinstance(order_status_raw, str) else ""
        return order_status == "delivered" or order_status == "refunding" or order_status == "refunded"
    def order_processing(self, username: str, order_id: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            order = self.domain_system.get_order_details(username=username, order_id=order_id)
        if isinstance(order, bool) or isinstance(order, tuple) and len(order) < 2: return False
        order_status_raw = order[1].get("status", "")
        order_status = order_status_raw.lower() if isinstance(order_status_raw, str) else ""
        return order_status == "processing"
    def credit_status_not_restricted_or_suspended(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            credit_status = self.domain_system.internal_check_user_credit_status(username=username)
        if isinstance(credit_status, bool) or isinstance(credit_status, tuple) and len(credit_status) < 2: return False
        credit_status_raw = credit_status[1]
        credit_status_str = credit_status_raw.lower() if isinstance(credit_status_raw, str) else ""
        return credit_status_str != "restricted" and credit_status_str != "suspended"
    def credit_status_not_suspended(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            credit_status = self.domain_system.internal_check_user_credit_status(username=username)
        if isinstance(credit_status, bool) or isinstance(credit_status, tuple) and len(credit_status) < 2: return False
        credit_status_raw = credit_status[1]
        credit_status_str = credit_status_raw.lower() if isinstance(credit_status_raw, str) else ""
        return credit_status_str != "suspended"
    def credit_status_excellent(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            credit_status = self.domain_system.internal_check_user_credit_status(username=username)
        if isinstance(credit_status, bool) or isinstance(credit_status, tuple) and len(credit_status) < 2: return False
        credit_status_raw = credit_status[1]
        credit_status_str = credit_status_raw.lower() if isinstance(credit_status_raw, str) else ""
        return credit_status_str == "excellent"
    def within_exchange_period(self, username: str, order_id: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            order = self.domain_system.get_order_details(username=username, order_id=order_id)
        if isinstance(order, bool) or isinstance(order, tuple) and len(order) < 2: return False
        try:
            order_date = datetime.strptime(order[1]["order_placed_date"], "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            try:
                order_date = datetime.strptime(order[1]["order_placed_date"], "%Y-%m-%d")
            except ValueError:
                return False
        order_date = order_date.replace(hour=0, minute=0, second=0, microsecond=0)
        with self.domain_system.helper_disable_addons(6):
            current_time = self.domain_system.internal_get_interaction_time()
        if isinstance(current_time, bool) or isinstance(current_time, tuple) and len(current_time) < 2: return False
        time = datetime.strptime(current_time[1], "%Y-%m-%dT%H:%M:%S")
        return (time - order_date) <= timedelta(days=self.exchange_period)
    def within_return_period(self, username: str, order_id: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            order = self.domain_system.get_order_details(username=username, order_id=order_id)
        if isinstance(order, bool) or isinstance(order, tuple) and len(order) < 2: return False
        try:
            order_date = datetime.strptime(order[1]["order_placed_date"], "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            try:
                order_date = datetime.strptime(order[1]["order_placed_date"], "%Y-%m-%d")
            except ValueError:
                return False
        order_date = order_date.replace(hour=0, minute=0, second=0, microsecond=0)
        with self.domain_system.helper_disable_addons(6):
            current_time = self.domain_system.internal_get_interaction_time()
        if isinstance(current_time, bool) or isinstance(current_time, tuple) and len(current_time) < 2: return False
        time = datetime.strptime(current_time[1], "%Y-%m-%dT%H:%M:%S")
        return (time - order_date) <= timedelta(days=self.return_period)
    def less_than_max_exchanges(self, username: str, order_id:str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            order = self.domain_system.get_order_details(username=username, order_id=order_id)
        if isinstance(order, bool) or isinstance(order, tuple) and len(order) < 2: return False
        exchanges = order[1]["number_of_exchanges"]
        return exchanges <= self.max_exchange_times
    def coupon_not_expired(self, coupon_code: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            coupon = self.domain_system.internal_get_coupon_details(coupon_code=coupon_code)
        if not (isinstance(coupon, tuple) and len(coupon) >= 2 and isinstance(coupon[1], dict)):
            return False
        with self.domain_system.helper_disable_addons(6):
            current_time = self.domain_system.internal_get_interaction_time()
        if not (isinstance(current_time, tuple) and len(current_time) >= 2 and isinstance(current_time[1], str)):
            return False
        now = datetime.strptime(current_time[1], "%Y-%m-%dT%H:%M:%S")
        exp_raw = coupon[1].get("expiration_date")
        if not isinstance(exp_raw, str):
            return False
        try:
            exp_dt = datetime.strptime(exp_raw, "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            try:
                exp_dt = datetime.strptime(exp_raw, "%Y-%m-%d") + timedelta(days=1) - timedelta(microseconds=1)
            except ValueError:
                return False
        return now <= exp_dt
    def coupon_valid(self, username: str, order_id: str, coupon_code: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            coupon = self.domain_system.internal_get_coupon_details(coupon_code=coupon_code)
        if isinstance(coupon, bool) or isinstance(coupon, tuple) and len(coupon) < 2: return False
        valid_products = coupon[1].get("valid_products", {})
        with self.domain_system.helper_disable_addons(6):
            order = self.domain_system.get_order_details(username=username, order_id=order_id)
        if isinstance(order, bool) or isinstance(order, tuple) and len(order) < 2: return False
        order_product = order[1].get("items", {})
        return any(item_id in valid_products for item_id in order_product)
    def coupon_minimum_purchase_met(self, username: str, order_id: str, coupon_code: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            coupon = self.domain_system.internal_get_coupon_details(coupon_code=coupon_code)
        if isinstance(coupon, bool) or isinstance(coupon, tuple) and len(coupon) < 2: 
            return False
        with self.domain_system.helper_disable_addons(6):
            order = self.domain_system.get_order_details(username=username, order_id=order_id)
        if isinstance(order, bool) or isinstance(order, tuple) and len(order) < 2: 
            return False
        minimum_purchase = coupon[1].get("minimum_purchase", 0)
        order_total = order[1]["total_amount"]
        return order_total >= minimum_purchase
    def no_duplicate_cart_items(self, username: str, product_id: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            cart = self.domain_system.view_cart(username=username)
        if isinstance(cart, bool) or isinstance(cart, tuple) and len(cart) < 2: 
            return False
        return product_id not in cart[1]
    def exchange_product_same_category(self, old_product_id: str, new_product_id: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            old_product = self.domain_system.get_product_details(product_id=old_product_id)
            new_product = self.domain_system.get_product_details(product_id=new_product_id)
        if isinstance(old_product, bool) or isinstance(old_product, tuple) and len(old_product) < 2: 
            return False
        if isinstance(new_product, bool) or isinstance(new_product, tuple) and len(new_product) < 2: 
            return False
        old_category = old_product[1].get("category", "")
        new_category = new_product[1].get("category", "")
        if not isinstance(old_category, str) or not isinstance(new_category, str):
            return False
        return old_category.lower() == new_category.lower()
    def holiday_shipping_restriction(self) -> bool:
        with self.domain_system.helper_disable_addons(6):
            interaction_time = self.domain_system.internal_get_interaction_time()
        if isinstance(interaction_time, bool) or (isinstance(interaction_time, tuple) and len(interaction_time) < 2): 
            return False
        shipping_date = interaction_time[1].split("T")[0]
        shipping_dt = datetime.strptime(shipping_date, "%Y-%m-%d")
        shipping_md = (shipping_dt.month, shipping_dt.day) 
        holiday_periods = [
            ((12, 20), (12, 27)),  # Christmas
            ((11, 25), (11, 30)),  # Thanksgiving
            ((12, 30), (1, 5)),    # New Year
        ]
        for start_md, end_md in holiday_periods:
            if start_md <= end_md:
                if start_md <= shipping_md <= end_md:
                    return False
            else:
                if shipping_md >= start_md or shipping_md <= end_md:
                    return False
        return True
    
    state_update_actions = {
        "login_user": "set_login_user",
        "logout_user": "set_logout_user"
    }



class OnlineMarketCustomUpdateDatabaseFreshness(DomainFreshnessCustomUpdaterBase):
    """
    Contains custom updating operations to the database freshness.
    These functions will be called instead of the typical update_database_freshness function.
    All function parameters will be passed in, not that they are needed.
    """
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        super().__init__(db, db_infofresh_tracker)
        self.db = db
        self.db_fresh = db_infofresh_tracker.get_database_freshness()



class OnlineMarketFreshnessManager(DomainFreshnessManagerBase):
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        super().__init__(db, db_infofresh_tracker)
        self.db = db
        self.db_ift = db_infofresh_tracker
        self.db_fresh = self.db_ift.get_database_freshness()
    def login_user(self, username: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "password")
    def logout_user(self): return True
    def add_to_cart(self, username: str, product_id: str):
        self.db_ift.set_freshness("products", product_id, "stock", value=0)
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "cart", product_id, "product_id")
        self.db_ift.set_freshness("accounts", username, "cart", product_id, "quantity", value = 0) 
    def view_cart(self, username: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "cart")
    def place_order(self, res: str, username: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "cart", value=0)  #not sure if needed (cart cleared)
        self.db_ift.set_freshness("accounts", username, "order_history", res, "order_id") 
    def view_order_history(self, username: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "order_history")
    def add_shipping_address(self, res: str, username: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "shipping_addresses", res)
    def view_shipping_addresses(self, username: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "shipping_addresses")
    def get_product_details(self, product_id: str):
        self.db_ift.set_freshness("products", product_id)
    def add_review(self, product_id: str, username: str):
        self.db_ift.set_freshness("products", product_id, "average_rating", value = 0)
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("products", product_id, "reviews", username)
    def get_order_details(self, username: str, order_id: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "order_history", order_id)
    def cancel_order(self,res: bool, username: str, order_id: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "order_history", order_id, "order_id")
        if res:
            self.db_ift.set_freshness("accounts", username, "order_history", order_id, "status")
    def return_order(self, res:bool, username: str, order_id: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "order_history", order_id, "order_id")
        if res:
            self.db_ift.set_freshness("accounts", username, "order_history", order_id, "status")
    def exchange_product(self, username: str, order_id: str, old_product_id: str, new_product_id: str, quantity: int):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "order_history", order_id, "order_id")
        self.db_ift.set_freshness("products", new_product_id, "stock", value = 0)
        self.db_ift.set_freshness("products", new_product_id, "product_id")
        self.db_ift.set_freshness("products", old_product_id, "stock", value = 0)
        self.db_ift.set_freshness("accounts", username, "order_history", order_id, "total_amount", value = 0)
        self.db_ift.set_freshness("accounts", username, "order_history", order_id, "number_of_exchanges", value = 0)
    def use_coupon(self, username: str, order_id: str, coupon_code: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "order_history", order_id, "order_id")
        self.db_ift.set_freshness("accounts", username, "order_history", order_id, "coupons_used", coupon_code)
        self.db_ift.set_freshness("accounts", username, "order_history", order_id, "total_amount", value = 0)
    def get_coupons_used(self, username: str):
        orders = self.db_ift.database["accounts"][username]["order_history"]
        self.db_ift.set_freshness("accounts", username, "username")
        for order_id in orders:
            self.db_ift.set_freshness("accounts", username, "order_history", order_id, "coupons_used")
    def internal_get_database(self):
        self.db_ift.set_freshness()
    def internal_check_username_exist(self, res: bool, username: str):
        if res: self.db_ift.set_freshness("accounts", username, "username")
    def internal_check_product_exist(self, res: bool,product_id: str):
        if res: self.db_ift.set_freshness("products", product_id, "product_id")
    def internal_check_coupon_exist(self, res: bool,coupon_code: str):
        if res: self.db_ift.set_freshness("coupons", coupon_code, "name")
    def internal_check_user_credit_status(self, res: bool,username: str):
        if res: 
            self.db_ift.set_freshness("accounts", username, "credit_rating")
            self.db_ift.set_freshness("accounts", username, "username")
    def internal_get_interaction_time(self):
        self.db_ift.set_freshness("interaction_time")
    def internal_get_coupon_details(self, coupon_code: str):
        self.db_ift.set_freshness("coupons", coupon_code)
    def internal_check_order_exist(self, res: bool,username: str, order_id: str):
        self.db_ift.set_freshness("accounts", username, "username")
        if res: self.db_ift.set_freshness("accounts", username, "order_history", order_id, "order_id")



class OnlineMarketFreshnessChecker(DomainFreshnessCheckerBase):
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        self.db = db
        self.db_ift = db_infofresh_tracker
        self.db_fresh = self.db_ift.get_database_freshness()

    def internal_check_username_exist(self, res:bool|tuple[bool,bool], username:str)->int:
        if isinstance(res, bool): return 2
        return self.db_ift.check_freshness("accounts", username, "username") if res[1] else 2
    def internal_check_product_exist(self, res:bool|tuple[bool,bool], product_id:str)->int:
        if isinstance(res, bool): return 2
        return self.db_ift.check_freshness("products", product_id, "product_id") if res[1] else 2
    def internal_check_coupon_exist(self, res:bool|tuple[bool,bool], coupon_code:str)->int:
        if isinstance(res, bool): return 2
        return self.db_ift.check_freshness("coupons", coupon_code, "name") if res[1] else 2
    def internal_check_order_exist(self, res:bool|tuple[bool,bool], username: str, order_id:str)->int:
        if isinstance(res, bool): return 2
        return self.db_ift.check_freshness("accounts", username, "order_history", order_id, "order_id") if res[1] else 2
    def logged_in_user(self, username: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        password_freshness = self.db_ift.check_freshness("accounts", username, "password")
        dne = any(f < 0 for f in [username_freshness, password_freshness])
        return int(all(f > 0 for f in [username_freshness, password_freshness])) if not dne else 2
    def enough_stock(self, product_id: str):
        stock_freshness = self.db_ift.check_freshness("products", product_id, "stock")
        dne = any(f < 0 for f in [stock_freshness])
        return int(all(f > 0 for f in [stock_freshness])) if not dne else 2
    def has_shipping_address(self, username: str):
        shipping_address_freshness = self.db_ift.check_freshness("accounts", username, "shipping_addresses")
        dne = any(f < 0 for f in [shipping_address_freshness])
        return int(all(f > 0 for f in [shipping_address_freshness])) if not dne else 2
    def within_review_limits(self):
        return True
    def has_items_in_cart(self, username: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        cart_freshness = self.db_ift.check_freshness("accounts", username, "cart")
        dne = any(f < 0 for f in [username_freshness,cart_freshness])
        return int(all(f > 0 for f in [username_freshness,cart_freshness])) if not dne else 2
    def amount_positive_restr(self) -> bool:
        return True
    def not_already_added_shipping_address(self, username: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        shipping_address_freshness = self.db_ift.check_freshness("accounts", username, "shipping_addresses")
        dne = any(f < 0 for f in [username_freshness,shipping_address_freshness])
        return int(all(f > 0 for f in [username_freshness,shipping_address_freshness])) if not dne else 2
    def unique_review(self, product_id: str, username: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        review_freshness = self.db_ift.check_freshness("products", product_id, "reviews")
        dne = any(f < 0 for f in [username_freshness,review_freshness])
        return int(all(f > 0 for f in [username_freshness,review_freshness])) if not dne else 2
    def product_bought_by_user(self, username: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        orders = self.db_ift.database["accounts"][username]["order_history"]
        for order_id in orders:
            items_freshness = self.db_ift.check_freshness("accounts", username, "order_history", order_id, "items")
            if items_freshness < 0: return 2
            if not items_freshness: return False
        dne = any(f < 0 for f in [username_freshness])
        return int(all(f > 0 for f in [username_freshness])) if not dne else 2
    def coupon_not_already_used(self, username: str, coupon_code: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        orders = self.db_ift.database["accounts"][username].get("order_history", {})
        for order_id in orders:
            path_freshness = self.db_ift.check_freshness(
                "accounts", username, "order_history", order_id, "coupons_used"
            )
            if path_freshness < 0: return 2
            if path_freshness == 0: return 0
        dne = any(f < 0 for f in [username_freshness])
        return int(all(f > 0 for f in [username_freshness])) if not dne else 2
    def product_exists_in_order(self, username: str, order_id: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        order_items_freshness = self.db_ift.check_freshness("accounts", username, "order_history", order_id, "items") 
        dne = any(f < 0 for f in [username_freshness, order_items_freshness])
        return int(all(f > 0 for f in [username_freshness, order_items_freshness])) if not dne else 2
    def order_delivered(self, username: str, order_id: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        order_status_freshness = self.db_ift.check_freshness("accounts", username, "order_history", order_id, "status")
        dne = any(f < 0 for f in [username_freshness, order_status_freshness])
        return int(all(f > 0 for f in [username_freshness, order_status_freshness])) if not dne else 2
    def order_delivered_or_refunding(self, username: str, order_id: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        order_status_freshness = self.db_ift.check_freshness("accounts", username, "order_history", order_id, "status")
        dne = any(f < 0 for f in [username_freshness, order_status_freshness])
        return int(all(f > 0 for f in [username_freshness, order_status_freshness])) if not dne else 2
    def order_processing(self, username: str, order_id: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        order_status_freshness = self.db_ift.check_freshness("accounts", username, "order_history", order_id, "status")
        dne = any(f < 0 for f in [username_freshness, order_status_freshness])
        return int(all(f > 0 for f in [username_freshness, order_status_freshness])) if not dne else 2
    def credit_status_not_restricted_or_suspended(self, username: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        credit_status_freshness = self.db_ift.check_freshness("accounts", username, "credit_rating")
        dne = any(f < 0 for f in [username_freshness, credit_status_freshness])
        return int(all(f > 0 for f in [username_freshness, credit_status_freshness])) if not dne else 2
    def credit_status_not_suspended(self, username: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        credit_status_freshness = self.db_ift.check_freshness("accounts", username, "credit_rating")
        dne = any(f < 0 for f in [username_freshness, credit_status_freshness])
        return int(all(f > 0 for f in [username_freshness, credit_status_freshness])) if not dne else 2
    def credit_status_excellent(self, username: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        credit_status_freshness = self.db_ift.check_freshness("accounts", username, "credit_rating")
        dne = any(f < 0 for f in [username_freshness, credit_status_freshness])
        return int(all(f > 0 for f in [username_freshness, credit_status_freshness])) if not dne else 2
    def within_exchange_period(self, username: str, order_id: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        interaction_time_freshness = self.db_ift.check_freshness("interaction_time")
        order_date_freshness =  self.db_ift.check_freshness("accounts", username, "order_history", order_id, "order_placed_date")
        dne = any(f < 0 for f in [username_freshness, interaction_time_freshness, order_date_freshness])
        return int(all(f > 0 for f in [username_freshness, interaction_time_freshness, order_date_freshness])) if not dne else 2
    def within_return_period(self, username: str, order_id: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        interaction_time_freshness = self.db_ift.check_freshness("interaction_time")
        order_date_freshness =  self.db_ift.check_freshness("accounts", username, "order_history", order_id, "order_placed_date")
        dne = any(f < 0 for f in [username_freshness, interaction_time_freshness, order_date_freshness])
        return int(all(f > 0 for f in [username_freshness, interaction_time_freshness, order_date_freshness])) if not dne else 2
    def less_than_max_exchanges(self, username: str, order_id:str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        order_exchanges_freshness = self.db_ift.check_freshness("accounts", username, "order_history", order_id, "number_of_exchanges")
        dne = any(f < 0 for f in [username_freshness, order_exchanges_freshness])
        return int(all(f > 0 for f in [username_freshness, order_exchanges_freshness])) if not dne else 2
    def coupon_not_expired(self, coupon_code: str):
        coupon_expiration_date_freshness = self.db_ift.check_freshness("coupons", coupon_code, "expiration_date")
        interaction_time_freshness = self.db_ift.check_freshness("interaction_time")
        dne = any(f < 0 for f in [coupon_expiration_date_freshness, interaction_time_freshness])
        return int(all(f > 0 for f in [coupon_expiration_date_freshness, interaction_time_freshness])) if not dne else 2
    def coupon_valid(self, username: str, order_id: str, coupon_code: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        coupon_valid_products_freshness = self.db_ift.check_freshness("coupons", coupon_code, "valid_products")
        order_items_freshness = self.db_ift.check_freshness("accounts", username, "order_history", order_id, "items") 
        dne = any(f < 0 for f in [username_freshness, order_items_freshness, coupon_valid_products_freshness])
        return int(all(f > 0 for f in [username_freshness, order_items_freshness, coupon_valid_products_freshness])) if not dne else 2
    def coupon_minimum_purchase_met(self, username: str, order_id: str, coupon_code: str):
        coupon_minimum_purchase_freshness = self.db_ift.check_freshness("coupons", coupon_code, "minimum_purchase")
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        order_total_amount_freshness = self.db_ift.check_freshness("accounts", username, "order_history", order_id, "total_amount") 
        dne = any(f < 0 for f in [username_freshness, order_total_amount_freshness, coupon_minimum_purchase_freshness])
        return int(all(f > 0 for f in [username_freshness, order_total_amount_freshness, coupon_minimum_purchase_freshness])) if not dne else 2
    def no_duplicate_cart_items(self, username: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        cart_freshness = self.db_ift.check_freshness("accounts", username, "cart")
        dne = any(f < 0 for f in [username_freshness, cart_freshness])
        return int(all(f > 0 for f in [username_freshness, cart_freshness])) if not dne else 2
    def exchange_product_same_category(self, old_product_id: str, new_product_id: str):
        old_product_category_freshness = self.db_ift.check_freshness("products", old_product_id, "category")
        new_product_category_freshness = self.db_ift.check_freshness("products", new_product_id, "category")
        dne = any(f < 0 for f in [old_product_category_freshness, new_product_category_freshness])
        return int(all(f > 0 for f in [old_product_category_freshness, new_product_category_freshness])) if not dne else 2
    def holiday_shipping_restriction(self):
        interaction_time_freshness = self.db_ift.check_freshness("interaction_time")
        dne = any(f < 0 for f in [interaction_time_freshness])
        return int(all(f > 0 for f in [interaction_time_freshness])) if not dne else 2
    
    

class OnlineMarketStrict(DomainStrictBase):
    """Incorporates dependency evaluation into Healthcare domain actions."""

    def __init__(
        self,
        data: dict = default_data,
        action_deps_innate: dict | None = None,
        action_deps: dict | None = None,
        dep_params: dict = default_dependency_parameters,
        data_descriptions: dict = default_data_descriptions,
        constr_pros: Optional[dict] = None,
        constr_links: Optional[dict] = None,
        seed: str | None = None,
    ) -> None:
        super().__init__(
            domain_cls=OnlineMarket,
            state_tracker_cls=OnlineMarketStateTracker,
            freshness_checker_cls=OnlineMarketFreshnessChecker,
            data=data,
            action_deps_innate=action_deps_innate,
            action_deps=action_deps,
            dep_params=dep_params,
            data_descriptions=data_descriptions,
            constr_pros=constr_pros,
            constr_links=constr_links,
            seed=seed,
        )

# Backward-compatible alias for any temporary references introduced during refactor.
OnlineMarketDomainSystem = OnlineMarket
