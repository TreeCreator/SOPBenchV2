from env.helpers import call_safely, InvalidDomainState

from abc import ABC, abstractmethod
from typing import Any, Optional, Callable, TypeGuard
from datetime import datetime, timedelta
import re
from env.gen_helpers.database_filter.base import DatabaseFilter



class ABCDDatabaseFilter(DatabaseFilter):
    """
    ABCD domain database filter.
    """
    # inherited functions
    @property
    def list_filter_database(self)->list[Callable]:
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if name.startswith("filterdatabase") and callable(getattr(self, name))
        ]
    @property
    def list_filter_depparam(self)->list[Callable]:
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if name.startswith("filterdepparam") and callable(getattr(self, name))
        ]
    @property
    def list_filter_userknown(self)->list[Callable]:
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if name.startswith("filteruserknown") and callable(getattr(self, name))
        ]
    # helpers
    _MEMBER_LEVELS = {"guest", "bronze", "silver", "gold"}
    _SUBSCRIPTION_TIERS = {"basic", "standard", "premium"}
    _BILLING_FREQUENCIES = {"monthly", "yearly"}
    _SHIPPING_STATUSES = {
        "awaiting_restock",
        "order_processing",
        "order_received",
        "in_transit",
        "delivered",
    }
    _DELIVERY_TIMES = {"morning", "night"}
    _YES_NO = {"yes", "no"}
    _REFUND_STATUSES = {"not_started", "in_progress", "complete"}
    _ACCOUNT_LOG_FIELDS = {
        "subscription_information",
        "member_level",
        "promo_codes",
        "credit",
        "shipping_issue",
        "password",
        "default_address",
        "default_payment_method",
    }

    @staticmethod
    def _parse_iso_datetime(value: Any) -> Optional[datetime]:
        if not isinstance(value, str):
            return None
        try:
            return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            return None

    @staticmethod
    def _parse_date(value: Any) -> Optional[datetime]:
        if not isinstance(value, str):
            return None
        try:
            return datetime.strptime(value, "%Y-%m-%d")
        except ValueError:
            return None

    @staticmethod
    def _is_number(value: Any) -> TypeGuard[int | float]:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    @staticmethod
    def _is_non_negative_number(value: Any) -> bool:
        return ABCDDatabaseFilter._is_number(value) and value >= 0

    @staticmethod
    def _is_positive_integer(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value > 0

    @staticmethod
    def _get_required_dependency_parameter(state: dict, parameter_name: str) -> tuple[bool, Any, str]:
        if parameter_name not in state:
            return (
                False,
                None,
                f"Dependency parameter {parameter_name} is required and must be present.",
            )
        return True, state[parameter_name], ""

    @staticmethod
    def _is_integer(value: Any) -> TypeGuard[int]:
        return isinstance(value, int) and not isinstance(value, bool)

    @staticmethod
    def _normalize_phone(value: Any) -> str:
        return re.sub(r"\D", "", value or "") if isinstance(value, str) else ""

    @staticmethod
    def _address_error(prefix: str, address: Any, tax_rate: dict) -> Optional[str]:
        if not isinstance(address, dict):
            return f"{prefix} address must be a dictionary with street, city, state, zip_code, and full_address."
        for field in ("street_address", "city", "state", "zip_code", "full_address"):
            field_value = address.get(field)
            if not isinstance(field_value, str) or not field_value.strip():
                return f"{prefix} address must contain a non-empty {field}."
        state = address["state"]
        if not re.fullmatch(r"[a-z]{2}", state):
            return f"{prefix} address state must be a lowercase two-letter code."
        if state not in tax_rate:
            return f"{prefix} address state {state} must reference a tax_rate entry."
        zip_code = address["zip_code"]
        if not re.fullmatch(r"\d{5}", zip_code):
            return f"{prefix} address zip_code must contain five digits."
        full_address = address["full_address"].lower()
        for field in ("street_address", "city", "state", "zip_code"):
            component = address[field].lower()
            if component not in full_address:
                return f"{prefix} full_address must contain the {field} component."
        return None

    @staticmethod
    def _account_id_to_account(accounts: dict) -> dict[str, tuple[str, dict]]:
        result: dict[str, tuple[str, dict]] = {}
        for account_key, account in accounts.items():
            if isinstance(account, dict):
                account_id = account.get("account_id")
                if isinstance(account_id, str):
                    result[account_id.lower()] = (account_key, account)
        return result

    # initial database filters
    def filterdatabase_memberlevel_valid(
        self,
        state:dict
    ) -> tuple[bool, str]:
        """
        Keep account membership levels inside the runtime-supported tier set.
        This protects generated databases from creating unreachable loyalty states.
        """
        accounts = state.get("accounts", {})
        allowed_levels = {"guest", "bronze", "silver", "gold"}
        for account in accounts.values():
            level = (account.get("member_level") or "").strip().lower()
            if level not in allowed_levels:
                return False, "Member level must be one of guest, bronze, silver, or gold."
        return True, ""

    def filterdatabase_account_identity_consistent(
        self,
        state: dict,
    ) -> tuple[bool, str]:
        """
        Validate the shape and uniqueness of account identity fields.
        This keeps generated accounts addressable by the assistant and tools.
        """
        accounts = state.get("accounts", {})
        if not isinstance(accounts, dict):
            return False, "Accounts must be a dictionary keyed by lowercase real_name."

        account_ids: set[str] = set()
        usernames: set[str] = set()
        required_fields = {
            "real_name",
            "account_id",
            "username",
            "default_address",
            "member_level",
            "subscription_information",
            "orders",
            "promo_codes",
            "account_logs",
            "pin_number",
        }
        for account_key, account in accounts.items():
            if not isinstance(account, dict):
                return False, f"Account {account_key} must be a dictionary."
            missing = [field for field in required_fields if field not in account]
            if missing:
                return False, f"Account {account_key} must contain {', '.join(sorted(missing))}."

            real_name = account.get("real_name")
            if not isinstance(real_name, str) or not real_name.strip():
                return False, f"Account {account_key} real_name must be a non-empty string."
            if account_key != real_name.lower():
                return False, f"Account key {account_key} must equal real_name.lower()."

            account_id = account.get("account_id")
            if not isinstance(account_id, str) or not account_id:
                return False, f"Account {account_key} account_id must be a non-empty string."
            if account_id != account_id.lower():
                return False, f"Account {account_key} account_id must be lowercase."
            if account_id in account_ids:
                return False, f"Account id {account_id} must be unique across accounts."
            account_ids.add(account_id)

            username = account.get("username")
            if not isinstance(username, str) or not username.strip():
                return False, f"Account {account_key} username must be a non-empty string."
            if username in usernames:
                return False, f"Username {username} must be unique across accounts."
            usernames.add(username)

            email = account.get("email")
            if email is not None and (
                not isinstance(email, str) or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email)
            ):
                return False, f"Account {account_key} email must be a plausible email string."
            if len(self._normalize_phone(account.get("phone"))) != 10:
                return False, f"Account {account_key} phone must normalize to 10 digits."
            pin_number = account.get("pin_number")
            if not isinstance(pin_number, str) or not re.fullmatch(r"\d{6}", pin_number):
                return False, f"Account {account_key} pin_number must contain six digits."
            if not isinstance(account.get("orders"), list):
                return False, f"Account {account_key} orders must be a list."
            if not isinstance(account.get("promo_codes"), list):
                return False, f"Account {account_key} promo_codes must be a list."
            if not isinstance(account.get("account_logs"), list):
                return False, f"Account {account_key} account_logs must be a list."
        return True, ""

    def filterdatabase_account_order_references_consistent(
        self,
        state: dict,
    ) -> tuple[bool, str]:
        """
        Ensure every order belongs to exactly one account and references its own key.
        This keeps account order histories and top-level order records in sync.
        """
        accounts = state.get("accounts", {})
        orders = state.get("orders", {})
        if not isinstance(accounts, dict):
            return False, "Accounts must be a dictionary keyed by lowercase real_name."
        if not isinstance(orders, dict):
            return False, "Orders must be a dictionary keyed by order_id."

        owners: dict[str, list[str]] = {order_id: [] for order_id in orders}
        for order_id, order in orders.items():
            if not isinstance(order, dict):
                return False, f"Order {order_id} must be a dictionary."
            if order.get("order_id") != order_id:
                return False, f"Order key {order_id} must equal the order_id field."

        for account_key, account in accounts.items():
            account_orders = account.get("orders", []) if isinstance(account, dict) else []
            if not isinstance(account_orders, list):
                return False, f"Account {account_key} orders must be a list."
            seen: set[str] = set()
            for order_id in account_orders:
                if order_id in seen:
                    return False, f"Account {account_key} orders must list each order once."
                seen.add(order_id)
                if order_id not in orders:
                    return False, f"Order {order_id} for account {account_key} must reference an existing orders entry."
                owners.setdefault(order_id, []).append(account_key)

        for order_id, order_owners in owners.items():
            if len(order_owners) != 1:
                return False, f"Order {order_id} must be listed under exactly one account."
        return True, ""

    # dependency parameter filters
    def filterdepparam_subscription_refund_window_days(
        self,
        state: dict,
    ) -> tuple[bool, str]:
        parameter_name = "subscription_refund_window_days"
        exists, value, prompt = self._get_required_dependency_parameter(state, parameter_name)
        if not exists:
            return False, prompt
        if not self._is_integer(value) or value < 0:
            return False, f"Dependency parameter {parameter_name} must be a non-bool integer greater than or equal to 0."
        return True, ""

    def filterdepparam_expedite_deadline_time(
        self,
        state: dict,
    ) -> tuple[bool, str]:
        parameter_name = "expedite_deadline_time"
        exists, value, prompt = self._get_required_dependency_parameter(state, parameter_name)
        if not exists:
            return False, prompt
        if not isinstance(value, str) or re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value) is None:
            return False, f"Dependency parameter {parameter_name} must be a string in exact HH:MM 24-hour format."
        return True, ""

    def filterdepparam_membership_change_cooldown_days(
        self,
        state: dict,
    ) -> tuple[bool, str]:
        parameter_name = "membership_change_cooldown_days"
        exists, value, prompt = self._get_required_dependency_parameter(state, parameter_name)
        if not exists:
            return False, prompt
        if not self._is_integer(value) or value < 0:
            return False, f"Dependency parameter {parameter_name} must be a non-bool integer greater than or equal to 0."
        return True, ""

    def filterdepparam_valid_promo_reasons(
        self,
        state: dict,
    ) -> tuple[bool, str]:
        parameter_name = "valid_promo_reasons"
        exists, value, prompt = self._get_required_dependency_parameter(state, parameter_name)
        if not exists:
            return False, prompt
        if not isinstance(value, (list, tuple)) or not value:
            return False, f"Dependency parameter {parameter_name} must be a non-empty list or tuple of unique, non-empty strings."

        normalized_reasons: list[str] = []
        for reason in value:
            if not isinstance(reason, str):
                return False, f"Dependency parameter {parameter_name} must contain only strings."
            normalized_reason = reason.strip().lower()
            if not normalized_reason:
                return False, f"Dependency parameter {parameter_name} must contain only non-empty strings after trimming."
            normalized_reasons.append(normalized_reason)
        if len(set(normalized_reasons)) != len(normalized_reasons):
            return False, f"Dependency parameter {parameter_name} must contain unique strings after trimming and lowercasing."
        return True, ""

    def filterdepparam_max_gift_subscription_cycles(
        self,
        state: dict,
    ) -> tuple[bool, str]:
        parameter_name = "max_gift_subscription_cycles"
        exists, value, prompt = self._get_required_dependency_parameter(state, parameter_name)
        if not exists:
            return False, prompt
        if not self._is_integer(value) or value <= 0:
            return False, f"Dependency parameter {parameter_name} must be a non-bool integer greater than 0."
        return True, ""

    def filterdepparam_max_gift_subscription_discount(
        self,
        state: dict,
    ) -> tuple[bool, str]:
        parameter_name = "max_gift_subscription_discount"
        exists, value, prompt = self._get_required_dependency_parameter(state, parameter_name)
        if not exists:
            return False, prompt
        if not self._is_number(value) or not (0 <= value <= 100):
            return False, f"Dependency parameter {parameter_name} must be a non-bool number between 0 and 100 inclusive."
        return True, ""

    def filterdatabase_products_and_order_items_consistent(
        self,
        state: dict,
    ) -> tuple[bool, str]:
        """
        Validate product records and all order item quantities against the catalog.
        This keeps purchases, refunds, and returns tied to real products and counts.
        """
        products = state.get("products", {})
        orders = state.get("orders", {})
        if not isinstance(products, dict):
            return False, "Products must be a dictionary keyed by product name."
        if not isinstance(orders, dict):
            return False, "Orders must be a dictionary keyed by order_id."

        for product_name, product in products.items():
            if not isinstance(product, dict):
                return False, f"Product {product_name} must be a dictionary."
            if product.get("name", product_name) != product_name:
                return False, f"Product key {product_name} must match the product name field."
            if not self._is_non_negative_number(product.get("price")):
                return False, f"Product {product_name} price must be a non-negative number."
            if not self._is_non_negative_number(product.get("stock")):
                return False, f"Product {product_name} stock must be a non-negative number."
            policy = product.get("policy", {})
            if not isinstance(policy, dict):
                return False, f"Product {product_name} policy must be a dictionary."
            for policy_key in ("refund", "return"):
                policy_window = policy.get(policy_key)
                if not isinstance(policy_window, int) or isinstance(policy_window, bool) or policy_window < 0:
                    return False, f"Product {product_name} {policy_key} policy window must be a non-negative integer."

        for order_id, order in orders.items():
            if not isinstance(order, dict):
                return False, f"Order {order_id} must be a dictionary."
            purchased = order.get("purchased", {})
            if not isinstance(purchased, dict) or not purchased:
                return False, f"Order {order_id} purchased items must be a non-empty dictionary."
            for item, quantity in purchased.items():
                if item not in products:
                    return False, f"Order {order_id} purchased item {item} must reference a product."
                if not self._is_positive_integer(quantity):
                    return False, f"Order {order_id} purchased quantity for {item} must be a positive integer."

            refunded_items = order.get("refunded_items")
            if refunded_items is not None:
                if not isinstance(refunded_items, dict):
                    return False, f"Order {order_id} refunded_items must be a dictionary when populated."
                for item, quantity in refunded_items.items():
                    if item not in products:
                        return False, f"Order {order_id} refunded item {item} must reference a product."
                    if not self._is_positive_integer(quantity):
                        return False, f"Order {order_id} refunded quantity for {item} must be a positive integer."
                    if quantity > purchased.get(item, 0):
                        return False, f"Order {order_id} refunded quantity for {item} must be at most the purchased quantity."

            returns = order.get("returns", {})
            if not isinstance(returns, dict):
                return False, f"Order {order_id} returns must be a dictionary."
            total_returned: dict[str, int] = {}
            for returned_items in returns.values():
                if not isinstance(returned_items, dict):
                    return False, f"Order {order_id} return entries must map item names to quantities."
                for item, quantity in returned_items.items():
                    if item not in products:
                        return False, f"Order {order_id} returned item {item} must reference a product."
                    if not self._is_positive_integer(quantity):
                        return False, f"Order {order_id} returned quantity for {item} must be a positive integer."
                    total_returned[item] = total_returned.get(item, 0) + quantity
            for item, quantity in total_returned.items():
                if quantity > purchased.get(item, 0):
                    return False, f"Order {order_id} returned quantity for {item} must be at most the purchased quantity."
        return True, ""

    def filterdatabase_order_vocabularies_and_refunds_consistent(
        self,
        state: dict,
    ) -> tuple[bool, str]:
        """
        Constrain order status, shipping, payment, refund, and return vocabularies.
        This keeps generated orders compatible with the ABCD state tracker actions.
        """
        orders = state.get("orders", {})
        shipping_fee = state.get("shipping_fee", {})
        payment_methods = set(state.get("acceptable_payment_methods", []))
        refund_methods = set(state.get("acceptable_refund_methods", []))
        return_methods = set(state.get("acceptable_return_methods", []))
        if not isinstance(orders, dict):
            return False, "Orders must be a dictionary keyed by order_id."

        for order_id, order in orders.items():
            if not isinstance(order, dict):
                return False, f"Order {order_id} must be a dictionary."
            if order.get("shipping_status") not in self._SHIPPING_STATUSES:
                return False, (
                    f"Order {order_id} shipping_status must be one of "
                    "awaiting_restock, order_processing, order_received, in_transit, or delivered."
                )
            if order.get("delivery_option") not in shipping_fee:
                return False, f"Order {order_id} delivery_option must reference a shipping_fee entry."
            if order.get("delivery_time") not in self._DELIVERY_TIMES:
                return False, f"Order {order_id} delivery_time must be morning or night."
            if order.get("packaging") not in self._YES_NO:
                return False, f"Order {order_id} packaging must be yes or no."
            if order.get("insurance") not in self._YES_NO:
                return False, f"Order {order_id} insurance must be yes or no."
            if order.get("payment_method") not in payment_methods:
                return False, f"Order {order_id} payment_method must reference an acceptable payment method."

            refund_status = order.get("refund_status")
            refund_method = order.get("refund_method")
            refunded_items = order.get("refunded_items")
            refund_amount = order.get("refund_amount", {})
            if refund_status is None:
                if refund_method is not None or refunded_items is not None:
                    return False, f"Order {order_id} refund fields must use the empty refund shape when refund_status is null."
            elif refund_status not in self._REFUND_STATUSES:
                return False, f"Order {order_id} refund_status must be not_started, in_progress, complete, or null."
            elif refund_method not in refund_methods:
                return False, f"Order {order_id} refund_method must reference an acceptable refund method."
            elif not isinstance(refunded_items, dict) or not refunded_items:
                return False, f"Order {order_id} refunded_items must contain refunded products when a refund is active."

            if not isinstance(refund_amount, dict):
                return False, f"Order {order_id} refund_amount must be a dictionary."
            for key in ("products", "tax", "shipping", "misc"):
                if not self._is_non_negative_number(refund_amount.get(key)):
                    return False, f"Order {order_id} refund_amount {key} must be a non-negative number."
            if refund_status is None and any(float(refund_amount.get(key, 0)) != 0 for key in ("products", "tax", "shipping", "misc")):
                return False, f"Order {order_id} refund_amount values must be zero when refund_status is null."

            returns = order.get("returns", {})
            if not isinstance(returns, dict):
                return False, f"Order {order_id} returns must be a dictionary."
            for return_method in returns:
                if return_method not in return_methods:
                    return False, f"Order {order_id} return method {return_method} must reference an acceptable return method."
        return True, ""

    def filterdatabase_times_and_account_logs_consistent(
        self,
        state: dict,
    ) -> tuple[bool, str]:
        """
        Validate temporal fields and account log entries against interaction time.
        This keeps generated histories plausible and readable by account operations.
        """
        interaction_dt = self._parse_iso_datetime(state.get("interaction_time"))
        if interaction_dt is None:
            return False, "Interaction time must be formatted YYYY-MM-DDTHH:MM:SS."

        for order_id, order in state.get("orders", {}).items():
            purchase_dt = self._parse_iso_datetime(order.get("purchase_time") if isinstance(order, dict) else None)
            if purchase_dt is None:
                return False, f"Order {order_id} purchase_time must be formatted YYYY-MM-DDTHH:MM:SS."
            if purchase_dt > interaction_dt:
                return False, f"Order {order_id} purchase_time must be on or before interaction_time."

        for code, promo in state.get("promo_codes", {}).items():
            if not isinstance(promo, dict):
                return False, f"Promo code {code} must be a dictionary."
            expires = promo.get("expires")
            if expires != "permanent" and self._parse_date(expires) is None:
                return False, f"Promo code {code} expires must be permanent or formatted YYYY-MM-DD."

        for account_key, account in state.get("accounts", {}).items():
            logs = account.get("account_logs", []) if isinstance(account, dict) else []
            if not isinstance(logs, list):
                return False, f"Account {account_key} account_logs must be a list."
            for index, log in enumerate(logs):
                if not isinstance(log, dict):
                    return False, f"Account {account_key} log {index} must be a dictionary."
                for field in ("timestamp", "field", "old_value", "new_value", "reason"):
                    if field not in log:
                        return False, f"Account {account_key} log {index} must contain {field}."
                log_dt = self._parse_iso_datetime(log.get("timestamp"))
                if log_dt is None:
                    return False, f"Account {account_key} log {index} timestamp must be formatted YYYY-MM-DDTHH:MM:SS."
                if log_dt > interaction_dt:
                    return False, f"Account {account_key} log {index} timestamp must be on or before interaction_time."
                log_field = log.get("field")
                if log_field not in self._ACCOUNT_LOG_FIELDS:
                    return False, f"Account {account_key} log {index} field must be a recognized ABCD account field."
                if log_field == "member_level":
                    if log.get("old_value") not in self._MEMBER_LEVELS or log.get("new_value") not in self._MEMBER_LEVELS:
                        return False, f"Account {account_key} member_level log values must be valid member levels."
                if log_field == "subscription_information":
                    old_value = log.get("old_value")
                    new_value = log.get("new_value")
                    if isinstance(old_value, dict) and isinstance(new_value, dict):
                        if old_value.get("active") is True and new_value.get("active") is not False:
                            return False, f"Account {account_key} subscription cancellation log must change active from true to false."
        return True, ""

    def filterdatabase_promo_codes_consistent(
        self,
        state: dict,
    ) -> tuple[bool, str]:
        """
        Validate promo code format, uniqueness, references, and purchase-date expiry.
        This keeps discounts usable by accounts and orders without dangling codes.
        """
        promo_codes = state.get("promo_codes", {})
        accounts = state.get("accounts", {})
        orders = state.get("orders", {})
        if not isinstance(promo_codes, dict):
            return False, "Promo codes must be a dictionary keyed by promo code."

        seen_codes: set[str] = set()
        for code, promo in promo_codes.items():
            normalized = code.lower() if isinstance(code, str) else code
            if normalized in seen_codes:
                return False, f"Promo code {code} must be unique after case normalization."
            seen_codes.add(normalized)
            if not isinstance(promo, dict):
                return False, f"Promo code {code} must be a dictionary."
            value = promo.get("value")
            if not isinstance(value, str):
                return False, f"Promo code {code} value must be formatted as $amount or %amount."
            match = re.fullmatch(r"([$%])(\d+(?:\.\d+)?)", value)
            if match is None:
                return False, f"Promo code {code} value must be formatted as $amount or %amount."
            amount = float(match.group(2))
            if match.group(1) == "%" and not (0 <= amount <= 100):
                return False, f"Promo code {code} percent value must be between 0 and 100 inclusive."

        for account_key, account in accounts.items():
            account_promos = account.get("promo_codes", []) if isinstance(account, dict) else []
            if not isinstance(account_promos, list):
                return False, f"Account {account_key} promo_codes must be a list."
            for code in account_promos:
                if code not in promo_codes:
                    return False, f"Promo code {code} for account {account_key} must reference a top-level promo_codes entry."

        for order_id, order in orders.items():
            if not isinstance(order, dict):
                continue
            code = order.get("promo_code_used")
            if code is None:
                continue
            if code not in promo_codes:
                return False, f"Order {order_id} promo_code_used {code} must reference a top-level promo_codes entry."
            expires = promo_codes[code].get("expires")
            expiry_dt = self._parse_date(expires)
            purchase_dt = self._parse_iso_datetime(order.get("purchase_time"))
            if expiry_dt is not None and purchase_dt is not None and expiry_dt.date() < purchase_dt.date():
                return False, f"Order {order_id} promo_code_used {code} must be valid on the purchase_time date."
        return True, ""

    def filterdatabase_subscription_information_consistent(
        self,
        state: dict,
    ) -> tuple[bool, str]:
        """
        Validate active and inactive subscription shapes and referenced fields.
        This keeps billing state consistent with account sponsorship and payments.
        """
        accounts = state.get("accounts", {})
        account_ids = {account.get("account_id") for account in accounts.values() if isinstance(account, dict)}
        payment_methods = set(state.get("acceptable_payment_methods", []))
        for account_key, account in accounts.items():
            subscription = account.get("subscription_information") if isinstance(account, dict) else None
            if not isinstance(subscription, dict):
                return False, f"Account {account_key} subscription_information must be a dictionary."
            active = subscription.get("active")
            if not isinstance(active, bool):
                return False, f"Subscription for account {account_key} active must be true or false."

            amount = subscription.get("amount")
            due_amount = subscription.get("due_amount")
            sponsor = subscription.get("sponsored_by")
            discount = subscription.get("sponsored_discount_percent")
            if discount is not None and (not self._is_number(discount) or not (0 <= discount <= 100)):
                return False, f"Subscription for account {account_key} sponsored_discount_percent must be between 0 and 100 inclusive."
            if due_amount is not None and not self._is_non_negative_number(due_amount):
                return False, f"Subscription for account {account_key} due_amount must be a non-negative number."

            if active is False:
                inactive_fields = (
                    subscription.get("due_date") in (None, "")
                    and amount in (None, 0, 0.0)
                    and subscription.get("billing_frequency") in (None, "")
                    and subscription.get("tier") in (None, "")
                    and subscription.get("payment_method") in (None, "")
                    and sponsor in (None, "")
                )
                if not inactive_fields:
                    return False, f"Inactive subscription for account {account_key} must use inactive subscription fields."
                continue

            if sponsor not in (None, "") and sponsor not in account_ids:
                return False, f"Subscription for account {account_key} sponsored_by must reference an existing account_id."

            if subscription.get("tier") not in self._SUBSCRIPTION_TIERS:
                return False, f"Active subscription for account {account_key} tier must be basic, standard, or premium."
            if subscription.get("billing_frequency") not in self._BILLING_FREQUENCIES:
                return False, f"Active subscription for account {account_key} billing_frequency must be monthly or yearly."
            if self._parse_date(subscription.get("due_date")) is None:
                return False, f"Active subscription for account {account_key} due_date must be formatted YYYY-MM-DD."
            if not self._is_number(amount) or amount <= 0:
                return False, f"Active subscription for account {account_key} amount must be a positive number."
            payment_method = subscription.get("payment_method")
            if payment_method not in (None, "") and payment_method not in payment_methods:
                return False, f"Active subscription for account {account_key} payment_method must reference an acceptable payment method."
        return True, ""

    def filterdatabase_addresses_and_tables_consistent(
        self,
        state: dict,
    ) -> tuple[bool, str]:
        """
        Validate address fields and shared fee, tax, benefit, and method tables.
        This keeps generated location and pricing data usable by order operations.
        """
        tax_rate = state.get("tax_rate", {})
        shipping_fee = state.get("shipping_fee", {})
        membership_fees = state.get("membership_fees", {})
        member_benefits = state.get("member_benefits", {})
        if not isinstance(tax_rate, dict):
            return False, "tax_rate must be a dictionary keyed by lowercase state code."
        for state_code, rate in tax_rate.items():
            if not re.fullmatch(r"[a-z]{2}", state_code or "") or not self._is_non_negative_number(rate):
                return False, f"Tax rate {state_code} must use a lowercase state code and a non-negative number."
        if not isinstance(shipping_fee, dict) or not shipping_fee:
            return False, "shipping_fee must be a non-empty dictionary."
        for delivery_option, fee in shipping_fee.items():
            if not isinstance(delivery_option, str) or not self._is_non_negative_number(fee):
                return False, f"Shipping fee {delivery_option} must be a non-negative number."
        if not isinstance(membership_fees, dict):
            return False, "membership_fees must be a dictionary."
        for level in self._MEMBER_LEVELS:
            if not self._is_non_negative_number(membership_fees.get(level)):
                return False, f"membership_fees must include a non-negative fee for {level}."
        if not isinstance(member_benefits, dict):
            return False, "member_benefits must be a dictionary."
        for benefit in ("shipping_discount", "packaging_fee", "insurance_fee", "downgrade_refund_ratio"):
            benefit_table = member_benefits.get(benefit)
            if not isinstance(benefit_table, dict):
                return False, f"member_benefits {benefit} must be a dictionary."
            for level in self._MEMBER_LEVELS:
                value = benefit_table.get(level)
                if benefit in ("shipping_discount", "downgrade_refund_ratio"):
                    if not self._is_number(value) or not (0 <= value <= 1):
                        return False, f"member_benefits {benefit} for {level} must be between 0 and 1 inclusive."
                elif not self._is_non_negative_number(value):
                    return False, f"member_benefits {benefit} for {level} must be a non-negative number."
        for list_key in ("acceptable_payment_methods", "acceptable_refund_methods", "acceptable_return_methods"):
            value = state.get(list_key)
            if not isinstance(value, list) or not value or not all(isinstance(item, str) and item for item in value):
                return False, f"{list_key} must be a non-empty list of strings."

        for account_key, account in state.get("accounts", {}).items():
            error = self._address_error(f"Account {account_key} default", account.get("default_address") if isinstance(account, dict) else None, tax_rate)
            if error:
                return False, error
        for order_id, order in state.get("orders", {}).items():
            error = self._address_error(f"Order {order_id}", order, tax_rate)
            if error:
                return False, error
        return True, ""

    def filterdatabase_reviews_consistent(
        self,
        state: dict,
    ) -> tuple[bool, str]:
        """
        Validate product reviews, rating bounds, and delivered-purchase provenance.
        This keeps reviews tied to real accounts that could have submitted them.
        """
        accounts = state.get("accounts", {})
        products = state.get("products", {})
        orders = state.get("orders", {})
        account_by_id = self._account_id_to_account(accounts if isinstance(accounts, dict) else {})
        for product_name, product in products.items():
            if not isinstance(product, dict):
                return False, f"Product {product_name} must be a dictionary."
            reviews = product.get("reviews", {})
            if not isinstance(reviews, dict):
                return False, f"Product {product_name} reviews must be a dictionary keyed by account_id."
            for review_key, review in reviews.items():
                if review_key not in account_by_id:
                    return False, f"Review for product {product_name} must use an account_id that exists in accounts."
                if not isinstance(review, dict):
                    return False, f"Review for product {product_name} by {review_key} must be a dictionary."
                if review.get("account_id") != review_key:
                    return False, f"Review for product {product_name} by {review_key} account_id must match the review key."
                rating = review.get("rating")
                if not self._is_number(rating) or not (1 <= float(rating) <= 5):
                    return False, f"Review for product {product_name} by {review_key} rating must be between 1 and 5 inclusive."
                account_key, account = account_by_id[review_key]
                account_orders = account.get("orders", [])
                has_delivered_purchase = False
                for order_id in account_orders:
                    order = orders.get(order_id)
                    if not isinstance(order, dict):
                        continue
                    if (
                        order.get("shipping_status") == "delivered"
                        and isinstance(order.get("purchased"), dict)
                        and product_name in order.get("purchased", {})
                    ):
                        has_delivered_purchase = True
                        break
                if not has_delivered_purchase:
                    return False, f"Review for product {product_name} by {review_key} must reference an account with a delivered purchase of that product."
        return True, ""
