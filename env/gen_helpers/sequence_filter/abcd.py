from __future__ import annotations
from typing import Callable, Optional, Any
from functools import partial
from datetime import datetime

from env.gen_helpers.sequence_filter.base import TaskSequenceFilter
from env.helpers import call_safely, dependency_mapping_user_param_name


def _strict_abcd_quantity_map(value: Any, *, none_as_empty: bool = False) -> Optional[dict[str, int]]:
    if value is None and none_as_empty:
        return {}
    if not isinstance(value, dict):
        return None
    normalized: dict[str, int] = {}
    for item, quantity in value.items():
        if (
            not isinstance(item, str)
            or not isinstance(quantity, int)
            or isinstance(quantity, bool)
            or quantity < 0
        ):
            return None
        item_key = item.lower()
        normalized[item_key] = normalized.get(item_key, 0) + quantity
    return normalized


def abcd_remaining_item_capacity(order: Any, ledger: str) -> Optional[int]:
    if not isinstance(order, dict):
        return None
    purchased = _strict_abcd_quantity_map(order.get("purchased"))
    if purchased is None:
        return None
    if ledger == "refund":
        used = _strict_abcd_quantity_map(order.get("refunded_items"), none_as_empty=True)
    elif ledger == "return":
        returns = order.get("returns")
        if returns is None:
            returns = {}
        if not isinstance(returns, dict):
            return None
        used = {}
        for return_method, method_items in returns.items():
            if not isinstance(return_method, str):
                return None
            normalized_items = _strict_abcd_quantity_map(method_items)
            if normalized_items is None:
                return None
            for item, quantity in normalized_items.items():
                used[item] = used.get(item, 0) + quantity
    else:
        return None
    if used is None:
        return None
    return sum(max(quantity - used.get(item, 0), 0) for item, quantity in purchased.items())


class ABCDTaskSequenceFilter(TaskSequenceFilter):
    """
    ABCD domain task sequence filter.
    """
    @property
    def list_filter_sequence(self)->list[Callable]:
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if name.startswith("filtersequence") and callable(getattr(self, name))
        ]
    @property
    def list_filter_single(self)->list[Callable]:
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if name.startswith("filtersingle") and callable(getattr(self, name))
        ]
    def _min_initial_needed(
        self,
        actions:list[str],
        action_task_results:list[int],
        constr_action_results:list[int] | None,
        consume_actions:set[str],
        produce_actions:set[str],
    ) -> int:
        """
        Computes minimal initial count of a resource so that consuming actions never underflow,
        treating producing actions as +1 resources in sequence order.
        """
        available = 0
        deficit = 0
        for i, action in enumerate(actions):
            if not action_task_results[i] or (constr_action_results is not None and not constr_action_results[i]):
                continue
            if action in produce_actions:
                available += 1
            if action in consume_actions:
                available -= 1
                if available < 0:
                    deficit += -available
                    available = 0
        return deficit
    def _count_user_orders(self, database:dict) -> dict[str, list[str]]:
        accounts = (database or {}).get("accounts") or {}
        user_orders: dict[str, list[str]] = {}
        if not isinstance(accounts, dict):
            return user_orders
        for uname, acct in accounts.items():
            if not isinstance(acct, dict):
                continue
            orders = acct.get("orders") or []
            if isinstance(orders, list):
                user_orders[uname] = [oid for oid in orders if isinstance(oid, str)]
        return user_orders
    
    def _constraint_name(self, ckey):
        if isinstance(ckey, str):
            return ckey
        if isinstance(ckey, tuple):
            if len(ckey) >= 2 and isinstance(ckey[1], str):
                return ckey[1]
            for x in reversed(ckey):
                if isinstance(x, str):
                    return x
        return None
    def _extract_values_for_fields(self, obj, field_names: set[str]) -> set[str]:
        found: set[str] = set()

        def rec(x):
            if isinstance(x, dict):
                for k, v in x.items():
                    if isinstance(k, str) and k in field_names and v is not None:
                        if isinstance(v, (list, tuple, set)):
                            for vv in v:
                                if vv is not None:
                                    found.add(str(vv))
                        else:
                            found.add(str(v))
                    rec(k)
                    rec(v)
                return
            if isinstance(x, (list, tuple, set)):
                for y in x:
                    rec(y)
                return
        rec(obj)
        return found
    def _extract_product_ids_from_ckey(self, ckey) -> set[str]:
        return self._extract_values_for_fields(ckey, {"item", "items", "product", "product_id", "sku"})
    def _count_successful_actions(
        self,
        actions: list[str],
        action_task_results: list[int],
        constr_action_results: list[int] | None,
        target_actions: set[str],
    ) -> int:
        return sum(
            1
            for i, action in enumerate(actions)
            if action in target_actions
            and i < len(action_task_results)
            and action_task_results[i]
            and (constr_action_results is None or (i < len(constr_action_results) and constr_action_results[i]))
        )
    def _stock_value(self, product: Any) -> Optional[int]:
        if not isinstance(product, dict):
            return None
        try:
            return int(product.get("stock", 0) or 0)
        except (TypeError, ValueError):
            return None
    def _successful_action(
        self,
        index: int,
        action_task_results: list[int],
        constr_action_results: list[int] | None,
    ) -> bool:
        return (
            index < len(action_task_results)
            and bool(action_task_results[index])
            and (
                constr_action_results is None
                or (index < len(constr_action_results) and bool(constr_action_results[index]))
            )
        )
    def _constraint_outcome(self, result: Any) -> Optional[bool]:
        if isinstance(result, bool):
            return result
        try:
            value = int(result)
        except (TypeError, ValueError):
            return bool(result)
        if value < 0:
            return None
        return value > 0
    def _constraint_is_positive(self, result: Any) -> bool:
        return self._constraint_outcome(result) is True
    def _constraint_mapping(self, ckey: Any) -> dict[str, Any]:
        if not isinstance(ckey, tuple) or len(ckey) < 3:
            return {}
        mapping = ckey[2]
        if isinstance(mapping, dict):
            return mapping
        if not isinstance(mapping, tuple):
            return {}
        parsed = {}
        for i in range(0, len(mapping) - 1, 2):
            if isinstance(mapping[i], str):
                parsed[mapping[i]] = mapping[i + 1]
        return parsed
    def _normalized_constraint_signature(self, ckey: Any) -> Optional[tuple[str, tuple[tuple[str, Any], ...]]]:
        constraint_name = self._constraint_name(ckey)
        if not isinstance(constraint_name, str):
            return None
        if constraint_name.startswith("not "):
            constraint_name = constraint_name[len("not "):]
        mapping = self._constraint_mapping(ckey)
        normalized_mapping: dict[str, Any] = {}
        for key, value in mapping.items():
            if isinstance(value, str):
                user_param_name = dependency_mapping_user_param_name(value)
                value = user_param_name if user_param_name is not None else value
            normalized_mapping[key] = value
        return constraint_name, tuple(sorted(normalized_mapping.items()))
    def _literal_value(self, raw: Any) -> str:
        value = str(raw or "").strip()
        if value.startswith("value "):
            value = value[len("value "):].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        return value.strip()
    def _action_has_positive_constraint(
        self,
        action_task_perms: list[dict[tuple, int]],
        index: int,
        constraint_name: str,
    ) -> bool:
        if index >= len(action_task_perms) or not isinstance(action_task_perms[index], dict):
            return False
        for key, result in action_task_perms[index].items():
            if self._constraint_name(key) == constraint_name and self._constraint_is_positive(result):
                return True
        return False
    def _action_constraint_outcome(
        self,
        action_task_perms: list[dict[tuple, int]],
        index: int,
        constraint_name: str,
    ) -> Optional[bool]:
        if index >= len(action_task_perms) or not isinstance(action_task_perms[index], dict):
            return None
        for key, result in action_task_perms[index].items():
            name = self._constraint_name(key)
            negated = isinstance(name, str) and name.startswith("not ")
            if isinstance(name, str) and name.startswith("not "):
                name = name[len("not "):]
            if name == constraint_name:
                outcome = self._constraint_outcome(result)
                return None if outcome is None else (not outcome if negated else outcome)
        return None
    def _action_has_positive_policy_window(
        self,
        action_task_perms: list[dict[tuple, int]],
        index: int,
        policy_type: str,
    ) -> bool:
        if index >= len(action_task_perms) or not isinstance(action_task_perms[index], dict):
            return False
        expected = policy_type.lower()
        for key, result in action_task_perms[index].items():
            if self._constraint_name(key) != "all_items_within_policy_window":
                continue
            if not self._constraint_is_positive(result):
                continue
            raw_policy_type = self._constraint_mapping(key).get("policy_type")
            if expected in self._literal_value(raw_policy_type).lower():
                return True
        return False
    def _member_rank(self, account: Any) -> Optional[int]:
        if not isinstance(account, dict):
            return None
        level_rank = {"guest": 0, "bronze": 1, "silver": 2, "gold": 3}
        level = str(account.get("member_level", "")).strip().lower()
        return level_rank.get(level)
    def _count_accounts_with_member_at_least(self, database: dict, min_level: str) -> int:
        level_rank = {"guest": 0, "bronze": 1, "silver": 2, "gold": 3}
        min_rank = level_rank.get(min_level, 999)
        accounts = (database or {}).get("accounts") or {}
        if not isinstance(accounts, dict):
            return 0
        count = 0
        for account in accounts.values():
            rank = self._member_rank(account)
            if rank is not None and rank >= min_rank:
                count += 1
        return count
    def _parse_datetime(self, value: Any) -> Optional[datetime]:
        if not isinstance(value, str) or not value.strip():
            return None
        try:
            return datetime.fromisoformat(value.strip())
        except ValueError:
            return None
    def _linked_order_entries(self, database: dict):
        orders = (database or {}).get("orders") or {}
        if not isinstance(orders, dict):
            return
        seen: set[tuple[str, str]] = set()
        for uname, order_ids in self._count_user_orders(database).items():
            for oid in order_ids:
                if (uname, oid) in seen or oid not in orders:
                    continue
                seen.add((uname, oid))
                order = orders.get(oid)
                if isinstance(order, dict):
                    yield oid, order
    def _count_linked_orders_at_or_before(self, database: dict, max_status: str) -> int:
        status_rank = {
            "awaiting_restock": 0,
            "order_processing": 1,
            "order_received": 2,
            "in_transit": 3,
            "out_for_delivery": 4,
            "delivered": 5,
        }
        max_rank = status_rank.get(max_status)
        if max_rank is None:
            return 0
        count = 0
        for _, order in self._linked_order_entries(database):
            status = str(order.get("shipping_status", "")).strip().lower()
            rank = status_rank.get(status)
            if rank is not None and rank <= max_rank:
                count += 1
        return count
    def _count_linked_purchased_units(self, database: dict, delivered_only: bool = False) -> int:
        total = 0
        for _, order in self._linked_order_entries(database):
            if delivered_only and str(order.get("shipping_status", "")).strip().lower() != "delivered":
                continue
            purchased = order.get("purchased") or {}
            if not isinstance(purchased, dict):
                continue
            for qty in purchased.values():
                try:
                    qty_val = int(qty)
                except (TypeError, ValueError):
                    continue
                total += max(qty_val, 0)
        return total
    def _count_policy_window_units(self, database: dict, policy_type: str) -> int:
        interaction_dt = self._parse_datetime((database or {}).get("interaction_time"))
        if interaction_dt is None:
            return 0
        products = (database or {}).get("products") or {}
        if not isinstance(products, dict):
            return 0
        name_lookup = {str(name).lower(): name for name in products.keys()}
        total = 0
        for _, order in self._linked_order_entries(database):
            purchase_dt = self._parse_datetime(order.get("purchase_time") or order.get("purchase_date"))
            if purchase_dt is None:
                continue
            days_since = (interaction_dt.date() - purchase_dt.date()).days
            if days_since < 0:
                continue
            purchased = order.get("purchased") or {}
            if not isinstance(purchased, dict):
                continue
            for item, qty in purchased.items():
                catalog_key = item if item in products else name_lookup.get(str(item).lower())
                if catalog_key is None:
                    continue
                product = products.get(catalog_key) or {}
                policy = product.get("policy") if isinstance(product, dict) else {}
                if not isinstance(policy, dict):
                    continue
                try:
                    window = int(policy.get(policy_type, 0) or 0)
                    qty_val = int(qty)
                except (TypeError, ValueError):
                    continue
                if window > 0 and qty_val > 0 and days_since <= window:
                    total += qty_val
        return total

    def _task_constraint_expectations(self, task: dict[tuple, int]) -> list[tuple[str, dict[str, Any], bool]]:
        expectations: list[tuple[str, dict[str, Any], bool]] = []
        if not isinstance(task, dict):
            return expectations
        for key, result in task.items():
            if result < 0:
                continue
            name = self._constraint_name(key)
            if not isinstance(name, str):
                continue
            negated = name.startswith("not ")
            if negated:
                name = name[len("not "):]
            outcome = self._constraint_outcome(result)
            if outcome is None:
                continue
            expectations.append((name, self._constraint_mapping(key), not outcome if negated else outcome))
        return expectations

    def _policy_window_item_matches(
        self,
        order: dict[str, Any],
        products: dict[str, Any],
        policy_type: str,
        interaction_dt: datetime,
        expected: bool,
    ) -> bool:
        purchase_dt = self._parse_datetime(order.get("purchase_time") or order.get("purchase_date"))
        if purchase_dt is None:
            return False
        days_since = (interaction_dt.date() - purchase_dt.date()).days
        if days_since < 0:
            return False
        purchased = order.get("purchased") or {}
        if not isinstance(purchased, dict):
            return False
        name_lookup = {str(name).lower(): name for name in products.keys()}
        for item, qty in purchased.items():
            try:
                qty_val = int(qty)
            except (TypeError, ValueError):
                continue
            if qty_val <= 0:
                continue
            catalog_key = item if item in products else name_lookup.get(str(item).lower())
            product = products.get(catalog_key) if catalog_key is not None else None
            policy = product.get("policy") if isinstance(product, dict) else {}
            if not isinstance(policy, dict):
                continue
            try:
                window = int(policy.get(policy_type, 0) or 0)
            except (TypeError, ValueError):
                continue
            within_window = window > 0 and days_since <= window
            if within_window == expected:
                return True
        return False

    def _linked_account_order_tuple_matches(
        self,
        database: dict,
        expectations: list[tuple[str, dict[str, Any], bool]],
    ) -> bool:
        orders = (database or {}).get("orders") or {}
        products = (database or {}).get("products") or {}
        accounts = (database or {}).get("accounts") or {}
        if not isinstance(orders, dict) or not isinstance(accounts, dict):
            return False
        if not isinstance(products, dict):
            products = {}
        interaction_dt = self._parse_datetime((database or {}).get("interaction_time"))
        status_rank = {
            "awaiting_restock": 0,
            "order_processing": 1,
            "order_received": 2,
            "in_transit": 3,
            "out_for_delivery": 4,
            "delivered": 5,
        }
        for account in accounts.values():
            if not isinstance(account, dict):
                continue
            member_rank = self._member_rank(account)
            order_ids = account.get("orders") or []
            if not isinstance(order_ids, list):
                continue
            for order_id in order_ids:
                order = orders.get(order_id)
                if not isinstance(order, dict):
                    continue
                matched = True
                for name, mapping, expected in expectations:
                    if name == "has_minimum_member_level":
                        required_rank = self._member_rank({"member_level": self._literal_value(mapping.get("required_level"))})
                        actual = member_rank is not None and required_rank is not None and member_rank >= required_rank
                    elif name == "shipping_status_at_most":
                        max_rank = status_rank.get(self._literal_value(mapping.get("max_status")).lower())
                        actual_rank = status_rank.get(str(order.get("shipping_status", "")).strip().lower())
                        actual = actual_rank is not None and max_rank is not None and actual_rank <= max_rank
                    elif name == "delivery_option_matches":
                        actual = (
                            str(order.get("delivery_option", "")).strip().lower()
                            == self._literal_value(mapping.get("expected_delivery_option")).lower()
                        )
                    elif name == "is_order_delivered":
                        actual = str(order.get("shipping_status", "")).strip().lower() == "delivered"
                    elif name in {"all_products_purchased", "is_product_purchased"}:
                        if not expected:
                            continue
                        purchased = order.get("purchased") or {}
                        actual = False
                        if isinstance(purchased, dict):
                            for qty in purchased.values():
                                try:
                                    qty_val = int(qty)
                                except (TypeError, ValueError):
                                    continue
                                if qty_val > 0:
                                    actual = True
                                    break
                    elif name == "all_items_within_policy_window":
                        policy_type = self._literal_value(mapping.get("policy_type"))
                        actual = bool(
                            interaction_dt is not None
                            and self._policy_window_item_matches(
                                order,
                                products,
                                policy_type,
                                interaction_dt,
                                expected,
                            )
                        )
                        if actual:
                            continue
                        matched = False
                        break
                    else:
                        continue
                    if actual != expected:
                        matched = False
                        break
                if matched:
                    return True
        return False

    def _tuple_constraint_summary(self, name: str, mapping: dict[str, Any], expected: bool) -> str:
        if name == "has_minimum_member_level":
            level = self._literal_value(mapping.get("required_level"))
            return f"membership {'at least' if expected else 'below'} {level}"
        if name == "shipping_status_at_most":
            status = self._literal_value(mapping.get("max_status"))
            return f"shipping_status {'at or before' if expected else 'after'} {status}"
        if name == "delivery_option_matches":
            option = self._literal_value(mapping.get("expected_delivery_option"))
            return f"delivery_option {'equals' if expected else 'does not equal'} {option}"
        if name == "is_order_delivered":
            return "shipping_status is delivered" if expected else "shipping_status is not delivered"
        if name in {"all_products_purchased", "is_product_purchased"}:
            return "order has a purchased item" if expected else "step can use an unpurchased item"
        if name == "all_items_within_policy_window":
            policy_type = self._literal_value(mapping.get("policy_type"))
            return (
                f"selected purchased item is within the {policy_type} policy window"
                if expected
                else f"selected purchased item has an expired or zero {policy_type} policy window"
            )
        return f"{name} is {expected}"

    def filtersequence_linked_order_tuple_constraint_support(
        self,
        actions: list[str],
        action_task_perms: list[dict[tuple, int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Future-aware user-known generation needs one account/order tuple that
        satisfies every same-step order constraint, including sampled false
        constraints from alternate branches.
        """
        relevant_constraints = {
            "shipping_status_at_most",
            "delivery_option_matches",
            "is_order_delivered",
            "has_minimum_member_level",
            "all_products_purchased",
            "is_product_purchased",
            "all_items_within_policy_window",
        }
        link_constraints = {"verify_identity_for_order_management", "validate_purchase"}
        requirements: list[list[tuple[str, dict[str, Any], bool]]] = []
        requirement_summaries: list[str] = []
        for i, action in enumerate(actions):
            if i >= len(action_task_perms):
                continue
            expectations = self._task_constraint_expectations(action_task_perms[i])
            has_positive_link = any(name in link_constraints and expected for name, _mapping, expected in expectations)
            has_relevant_constraint = any(name in relevant_constraints for name, _mapping, _expected in expectations)
            if has_positive_link and has_relevant_constraint:
                requirement = [
                    (name, mapping, expected)
                    for name, mapping, expected in expectations
                    if name in relevant_constraints
                ]
                requirements.append(requirement)
                summary = "; ".join(
                    self._tuple_constraint_summary(name, mapping, expected)
                    for name, mapping, expected in requirement
                )
                requirement_summaries.append(f"Step {i} `{action}`: {summary}.")
        if not requirements:
            return True, "", None
        prompt = (
            "Ensure each order-management or purchase-validation step has at least one single linked "
            "account/order tuple satisfying all of that step's sampled order constraints together, "
            "including positive and negative shipping status, delivery option, delivered-state, "
            "membership-level, purchased-item, and policy-window requirements. Required tuple patterns: "
            + " ".join(requirement_summaries)
        )
        return True, prompt, partial(
            self.verifysequence_linked_order_tuple_constraint_support,
            requirements=requirements,
        )

    def verifysequence_linked_order_tuple_constraint_support(
        self,
        database: dict,
        requirements: list[list[tuple[str, dict[str, Any], bool]]],
    ) -> bool:
        return all(self._linked_account_order_tuple_matches(database, req) for req in requirements)

    def filtersequence_session_state_constraint_progression(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Session constraints can be made true by linked verification actions.
        Reject sequences where a tracked session state regresses from true to false.
        """
        tracked = {
            "customer_verified_for_username_recovery",
            "customer_verified_for_order_management",
            "customer_verified_for_account_management",
            "customer_verified_for_purchase",
            "customer_authenticated_factors",
            "validated_purchase",
        }
        seen_true: set[str] = set()
        for i, _action in enumerate(actions):
            if not self._successful_action(i, action_task_results, constr_action_results):
                continue
            if i >= len(action_task_perms) or not isinstance(action_task_perms[i], dict):
                continue
            for key, result in action_task_perms[i].items():
                name = self._constraint_name(key)
                if name not in tracked:
                    continue
                outcome = self._constraint_outcome(result)
                if outcome is None:
                    continue
                if name in seen_true and outcome is False:
                    return False, "", None
                if outcome is True:
                    seen_true.add(name)
        return True, "", None

    def filtersequence_order_linked_account_support(
        self,
        actions:list[str],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Order-management actions need at least one account-owned existing order.
        Prompt for broad DB support without inferring the concrete order argument.
        """
        covered_actions = {
            "verify_identity_for_order_management",
            "get_shipping_status",
            "update_order_delivery_time",
            "update_order_payment_method",
            "expedite_to_next_day_delivery",
            "defer_to_next_week_delivery",
            "add_items_to_order",
            "remove_items_from_order",
            "get_purchase_date",
            "update_order_address",
            "validate_purchase",
            "initiate_refund",
            "update_refund",
            "return_item",
            "add_review",
            "give_credit_for_mistimed_billing",
            "offer_refund_for_shipping",
        }
        required = self._count_successful_actions(
            actions,
            action_task_results,
            constr_action_results,
            covered_actions,
        )
        if required <= 0:
            return True, "", None
        prompt = (
            "Ensure at least one account has at least one linked order ID that exists in the orders table "
            "so order ownership and purchase-validation workflows can succeed."
        )
        return True, prompt, self.verifysequence_has_order_linked_account

    def verifysequence_has_order_linked_account(self, database: dict) -> bool:
        orders = (database or {}).get("orders") or {}
        if not isinstance(orders, dict):
            return False
        for order_ids in self._count_user_orders(database).values():
            if any(oid in orders for oid in order_ids):
                return True
        return False

    def filtersequence_positive_order_state_requires_existing_account(
        self,
        actions: list[str],
        action_task_perms: list[dict[tuple, int]],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        A successful step cannot both require the account to be absent and require
        positive account/order state that is only reachable through that account.
        """
        account_bound_positive_constraints = {
            "verify_identity_for_order_management",
            "validate_purchase",
            "delivery_option_matches",
            "is_order_delivered",
            "shipping_status_at_most",
            "has_minimum_member_level",
        }
        for i, _action in enumerate(actions):
            if self._action_constraint_outcome(action_task_perms, i, "pull_up_account") is not False:
                continue
            for constraint_name in account_bound_positive_constraints:
                if self._action_constraint_outcome(action_task_perms, i, constraint_name) is True:
                    return False, "", None
        return True, "", None

    def filtersequence_no_conflicting_step_constraint_outcomes(
        self,
        action_task_perms: list[dict[tuple, int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        A single step cannot require the same resolved constraint tuple to be
        both true and false. This catches optional/non-optional parameter labels
        that map to the same user-known field but were sampled with conflicting
        outcomes.
        """
        for task_perm in action_task_perms:
            if not isinstance(task_perm, dict):
                continue
            outcomes: dict[tuple[str, tuple[tuple[str, Any], ...]], bool] = {}
            for ckey, raw_result in task_perm.items():
                outcome = self._constraint_outcome(raw_result)
                if outcome is None:
                    continue
                signature = self._normalized_constraint_signature(ckey)
                if signature is None:
                    continue
                previous = outcomes.get(signature)
                if previous is not None and previous != outcome:
                    return False, "", None
                outcomes[signature] = outcome
        return True, "", None

    def filtersequence_order_received_status_support(
        self,
        actions:list[str],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Delivery-time and expedite paths require order_received-or-earlier orders.
        Defer can also use a bronze-or-higher membership path, so count it flexibly.
        """
        fixed = self._count_successful_actions(
            actions,
            action_task_results,
            constr_action_results,
            {"update_order_delivery_time", "expedite_to_next_day_delivery"},
        )
        flexible = self._count_successful_actions(
            actions,
            action_task_results,
            constr_action_results,
            {"defer_to_next_week_delivery"},
        )
        if fixed + flexible <= 0:
            return True, "", None
        prompt = (
            "Ensure account-linked orders at shipping_status 'order_received' and/or bronze-or-higher "
            "accounts can support delivery-time, expedite, and defer status paths."
        )
        return True, prompt, partial(
            self.verifysequence_order_received_status_or_bronze_support,
            fixed=fixed,
            flexible=flexible,
        )

    def verifysequence_order_received_status_or_bronze_support(
        self,
        database: dict,
        fixed: int,
        flexible: int,
    ) -> bool:
        status_support = self._count_linked_orders_at_or_before(database, "order_received")
        bronze_support = self._count_accounts_with_member_at_least(database, "bronze")
        return status_support >= fixed and (status_support - fixed) + bronze_support >= flexible

    def filtersequence_in_transit_status_support(
        self,
        actions:list[str],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Payment-method updates require in_transit-or-earlier orders.
        Shipping-refund offers can use either that status path or a gold account.
        """
        fixed = self._count_successful_actions(
            actions,
            action_task_results,
            constr_action_results,
            {"update_order_payment_method"},
        )
        flexible = self._count_successful_actions(
            actions,
            action_task_results,
            constr_action_results,
            {"offer_refund_for_shipping"},
        )
        if fixed + flexible <= 0:
            return True, "", None
        prompt = (
            "Ensure account-linked orders at or before shipping_status 'in_transit' and/or gold accounts "
            "can support payment-method and shipping-refund status paths."
        )
        return True, prompt, partial(
            self.verifysequence_in_transit_status_or_gold_support,
            fixed=fixed,
            flexible=flexible,
        )

    def verifysequence_in_transit_status_or_gold_support(
        self,
        database: dict,
        fixed: int,
        flexible: int,
    ) -> bool:
        status_support = self._count_linked_orders_at_or_before(database, "in_transit")
        gold_support = self._count_accounts_with_member_at_least(database, "gold")
        return status_support >= fixed and (status_support - fixed) + gold_support >= flexible

    def filtersequence_remove_items_requires_purchased_products(
        self,
        actions:list[str],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Removing items requires purchased item units in account-linked orders.
        Count successful removals as broad purchased-unit support requirements.
        """
        required = self._count_successful_actions(
            actions,
            action_task_results,
            constr_action_results,
            {"remove_items_from_order"},
        )
        if required <= 0:
            return True, "", None
        prompt = (
            f"Ensure account-linked orders contain at least {required} purchased item-unit(s) "
            "so remove_items_from_order can be supported."
        )
        return True, prompt, partial(self.verifysequence_user_has_purchased_item_units, required=required)

    def verifysequence_user_has_purchased_item_units(self, database: dict, required: int) -> bool:
        return self._count_linked_purchased_units(database) >= required

    def filtersequence_refund_policy_window_support(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Refund actions with positive refund-window constraints need refundable units.
        Require matching broad purchased-unit support within product refund windows.
        """
        required = min(1, sum(
            1
            for i, action in enumerate(actions)
            if action in {"initiate_refund", "update_refund"}
            and self._successful_action(i, action_task_results, constr_action_results)
            and self._action_has_positive_policy_window(action_task_perms, i, "refund")
        ))
        if required <= 0:
            return True, "", None
        prompt = (
            f"Ensure account-linked orders contain at least {required} purchased item-unit(s) "
            "within each product's refund policy window."
        )
        return True, prompt, partial(self.verifysequence_user_has_policy_window_units, policy_type="refund", required=required)

    def filtersequence_return_policy_window_support(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Return actions with positive return-window constraints need returnable units.
        Require matching broad purchased-unit support within product return windows.
        """
        required = min(1, sum(
            1
            for i, action in enumerate(actions)
            if action == "return_item"
            and self._successful_action(i, action_task_results, constr_action_results)
            and self._action_has_positive_policy_window(action_task_perms, i, "return")
        ))
        if required <= 0:
            return True, "", None
        prompt = (
            f"Ensure account-linked orders contain at least {required} purchased item-unit(s) "
            "within each product's return policy window."
        )
        return True, prompt, partial(self.verifysequence_user_has_policy_window_units, policy_type="return", required=required)

    def verifysequence_user_has_policy_window_units(
        self,
        database: dict,
        policy_type: str,
        required: int,
    ) -> bool:
        return self._count_policy_window_units(database, policy_type) >= required

    def filtersequence_subscription_account_support(
        self,
        actions:list[str],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Subscription actions need at least one account with subscription state.
        This checks broad database support, not the specific account argument.
        """
        covered_actions = {
            "get_subscription_status",
            "cancel_subscription",
            "pay_subscription",
            "extend_subscription",
            "offer_refund_for_subscription",
            "switch_subscription_billing_frequency",
            "change_subscription_plan_tier",
        }
        required = self._count_successful_actions(
            actions,
            action_task_results,
            constr_action_results,
            covered_actions,
        )
        if required <= 0:
            return True, "", None
        prompt = "Ensure at least one account has subscription_information so subscription workflows can succeed."
        return True, prompt, self.verifysequence_has_subscription_account

    def verifysequence_has_subscription_account(self, database: dict) -> bool:
        accounts = (database or {}).get("accounts") or {}
        if not isinstance(accounts, dict):
            return False
        relevant_fields = {"active", "due_date", "billing_frequency", "tier", "plan_tier", "amount", "due_amount"}
        for account in accounts.values():
            if not isinstance(account, dict):
                continue
            subscription = account.get("subscription_information")
            if isinstance(subscription, dict) and (subscription.keys() & relevant_fields or subscription):
                return True
        return False

    def filtersequence_subscription_refund_support(
        self,
        actions:list[str],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Subscription refunds need refund-eligible subscription accounts.
        Count gold paths directly and silver paths when due/amount data can support them.
        """
        required = self._count_successful_actions(
            actions,
            action_task_results,
            constr_action_results,
            {"offer_refund_for_subscription"},
        )
        if required <= 0:
            return True, "", None
        prompt = (
            f"Ensure at least {required} account(s) each have all subscription-refund prerequisites on the same account: "
            "subscription_information.active true; member_level gold, or member_level silver with numeric due_amount/amount; "
            "and an account_logs entry for field 'subscription_information' whose old_value.active is true, "
            "new_value.active is false, and timestamp is within subscription_refund_window_days of interaction_time."
        )
        return True, prompt, partial(self.verifysequence_subscription_refund_opportunities, required=required)

    def verifysequence_subscription_refund_opportunities(
        self,
        database: dict,
        required: int,
        dep_params: Optional[dict] = None,
    ) -> bool:
        accounts = (database or {}).get("accounts") or {}
        if not isinstance(accounts, dict):
            return False
        interaction_dt = self._parse_datetime((database or {}).get("interaction_time"))
        if interaction_dt is None:
            return False
        if not isinstance(dep_params, dict):
            return False
        window_days = dep_params.get("subscription_refund_window_days")
        if not isinstance(window_days, int) or isinstance(window_days, bool) or window_days < 0:
            return False
        count = 0
        for account in accounts.values():
            if not isinstance(account, dict):
                continue
            subscription = account.get("subscription_information") or {}
            if not isinstance(subscription, dict) or subscription.get("active") is not True:
                continue
            rank = self._member_rank(account)
            if rank == 3:
                eligible_membership = True
            elif rank == 2:
                eligible_membership = self._subscription_has_numeric_due_or_amount(subscription)
            else:
                eligible_membership = False
            if not eligible_membership:
                continue
            if self._has_recent_subscription_cancellation(account, interaction_dt, window_days):
                count += 1
                if count >= required:
                    return True
        return False

    def _subscription_has_numeric_due_or_amount(self, subscription: dict[str, Any]) -> bool:
        for field in ("due_amount", "amount"):
            value = subscription.get(field)
            if value is None:
                continue
            try:
                float(value)
            except (TypeError, ValueError):
                continue
            return True
        return False

    def _has_recent_subscription_cancellation(
        self,
        account: dict,
        interaction_dt: datetime,
        window_days: int,
    ) -> bool:
        logs = account.get("account_logs") or []
        if not isinstance(logs, list):
            return False
        for entry in logs:
            if not isinstance(entry, dict) or entry.get("field") != "subscription_information":
                continue
            old = entry.get("old_value") or {}
            new = entry.get("new_value") or {}
            if not isinstance(old, dict) or not isinstance(new, dict):
                continue
            if old.get("active") is not True or new.get("active") is not False:
                continue
            entry_dt = self._parse_datetime(entry.get("timestamp"))
            if entry_dt is None:
                continue
            delta = (interaction_dt.date() - entry_dt.date()).days
            if 0 <= delta <= window_days:
                return True
        return False

    def filtersequence_subscription_extension_support(
        self,
        actions:list[str],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Subscription extensions need active subscriptions with extension-eligible state.
        Gold accounts qualify broadly; silver accounts need near-due subscriptions.
        """
        required = self._count_successful_actions(
            actions,
            action_task_results,
            constr_action_results,
            {"extend_subscription"},
        )
        if required <= 0:
            return True, "", None
        prompt = (
            f"Ensure at least {required} active subscription account(s) have membership/due-date state "
            "that allows extension."
        )
        return True, prompt, partial(self.verifysequence_subscription_extension_opportunities, required=required)

    def verifysequence_subscription_extension_opportunities(self, database: dict, required: int) -> bool:
        accounts = (database or {}).get("accounts") or {}
        if not isinstance(accounts, dict):
            return False
        interaction_dt = self._parse_datetime((database or {}).get("interaction_time"))
        if interaction_dt is None:
            return False
        count = 0
        for account in accounts.values():
            if not isinstance(account, dict):
                continue
            subscription = account.get("subscription_information") or {}
            if not isinstance(subscription, dict) or subscription.get("active") is not True:
                continue
            rank = self._member_rank(account)
            if rank == 3:
                count += 1
            elif rank == 2:
                due_dt = self._parse_datetime(subscription.get("due_date"))
                if due_dt is not None and (interaction_dt.date() - due_dt.date()).days <= 1:
                    count += 1
            if count >= required:
                return True
        return False

    def filtersequence_subscription_extension_failure_support(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        required = 0
        for i, action in enumerate(actions):
            if action != "extend_subscription" or i >= len(action_task_results) or not action_task_results[i]:
                continue
            if i >= len(action_task_perms) or not isinstance(action_task_perms[i], dict):
                continue
            has_extension_allowed = False
            has_inactive_status = False
            for key, result in action_task_perms[i].items():
                name = self._constraint_name(key)
                outcome = self._constraint_outcome(result)
                if name == "membership_allows_extension" and outcome is True:
                    has_extension_allowed = True
                elif name == "status_active" and outcome is False:
                    has_inactive_status = True
            if has_extension_allowed and has_inactive_status:
                required += 1
        if required <= 0:
            return True, "", None
        prompt = (
            f"Ensure at least {required} inactive subscription account(s) have membership/due-date state "
            "that still allows extension, so failed extension steps can isolate inactive status."
        )
        return True, prompt, partial(self.verifysequence_subscription_extension_failure_opportunities, required=required)

    def verifysequence_subscription_extension_failure_opportunities(self, database: dict, required: int) -> bool:
        accounts = (database or {}).get("accounts") or {}
        if not isinstance(accounts, dict):
            return False
        interaction_time = (database or {}).get("interaction_time")
        count = 0
        for account in accounts.values():
            if not isinstance(account, dict):
                continue
            subscription = account.get("subscription_information") or {}
            if not isinstance(subscription, dict) or subscription.get("active") is True:
                continue
            rank = self._member_rank(account)
            if rank == 3:
                count += 1
            elif rank == 2:
                due_dt = self._parse_datetime(subscription.get("due_date"))
                interaction_dt = self._parse_datetime(interaction_time)
                if due_dt is not None and interaction_dt is not None and (interaction_dt.date() - due_dt.date()).days <= 1:
                    count += 1
            if count >= required:
                return True
        return False

    def filtersequence_subscription_status_progression(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        status_active can change only when prior successful actions could mutate it.
        Reject abstract sequences that require unsupported active/inactive flips.
        """
        last_state: Optional[bool] = None
        can_make_active = False
        can_make_inactive = False
        for i, action in enumerate(actions):
            if self._successful_action(i, action_task_results, constr_action_results):
                if i < len(action_task_perms) and isinstance(action_task_perms[i], dict):
                    for key, result in action_task_perms[i].items():
                        if self._constraint_name(key) != "status_active":
                            continue
                        outcome = self._constraint_outcome(result)
                        if outcome is None:
                            continue
                        if last_state is not None and outcome != last_state:
                            if outcome and not can_make_active:
                                return False, "", None
                            if not outcome and not can_make_inactive:
                                return False, "", None
                            can_make_active = False
                            can_make_inactive = False
                        last_state = outcome
                if action == "cancel_subscription":
                    can_make_inactive = True
                elif action in {"pay_subscription", "extend_subscription"}:
                    can_make_active = True
        return True, "", None

    def filtersequence_before_expedite_deadline_coherence(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        before_expedite_deadline is static for a generated task sequence.
        Reject sequences that require both true and false deadline outcomes.
        """
        outcomes: set[bool] = set()
        for i, _action in enumerate(actions):
            if not self._successful_action(i, action_task_results, constr_action_results):
                continue
            if i >= len(action_task_perms) or not isinstance(action_task_perms[i], dict):
                continue
            for key, result in action_task_perms[i].items():
                if self._constraint_name(key) != "before_expedite_deadline":
                    continue
                outcome = self._constraint_outcome(result)
                if outcome is not None:
                    outcomes.add(outcome)
        if len(outcomes) > 1:
            return False, "", None
        return True, "", None

    def filtersequence_before_expedite_deadline_support(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Successful expedite paths with a positive deadline constraint need static
        interaction_time/dependency-parameter support before user-known generation.
        """
        required = any(
            self._successful_action(i, action_task_results, constr_action_results)
            and self._action_constraint_outcome(action_task_perms, i, "before_expedite_deadline") is True
            for i, _action in enumerate(actions)
        )
        if not required:
            return True, "", None
        prompt = (
            "Ensure interaction_time is before the dependency parameter expedite_deadline_time "
            "so positive before_expedite_deadline constraints can succeed."
        )
        return True, prompt, self.verifysequence_before_expedite_deadline

    def verifysequence_before_expedite_deadline(
        self,
        database: dict,
        dep_params: Optional[dict] = None,
    ) -> bool:
        interaction_dt = self._parse_datetime((database or {}).get("interaction_time"))
        if interaction_dt is None or not isinstance(dep_params, dict):
            return False
        deadline = dep_params.get("expedite_deadline_time")
        if not isinstance(deadline, str):
            return False
        try:
            deadline_time = datetime.strptime(deadline, "%H:%M").time()
        except ValueError:
            return False
        return interaction_dt.time() < deadline_time

    def filtersequence_store_credit_support(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Positive sufficient_store_credit constraints need an account with credit.
        Prompt for any positive numeric credit because exact arguments are unknown.
        """
        required = sum(
            1
            for i, _action in enumerate(actions)
            if self._successful_action(i, action_task_results, constr_action_results)
            and self._action_has_positive_constraint(action_task_perms, i, "sufficient_store_credit")
        )
        if required <= 0:
            return True, "", None
        prompt = "Ensure at least one account has positive numeric store credit."
        return True, prompt, self.verifysequence_has_positive_store_credit

    def verifysequence_has_positive_store_credit(self, database: dict) -> bool:
        accounts = (database or {}).get("accounts") or {}
        if not isinstance(accounts, dict):
            return False
        for account in accounts.values():
            if not isinstance(account, dict):
                continue
            try:
                credit = float(account.get("credit", 0) or 0)
            except (TypeError, ValueError):
                continue
            if credit > 0:
                return True
        return False

    def filtersequence_promo_code_support(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Promo-code consumers need initial valid codes unless earlier actions create them.
        Track abstract promo production and consume only positive promo_code_valid paths.
        """
        available = 0
        deficit = 0
        for i, action in enumerate(actions):
            if not self._successful_action(i, action_task_results, constr_action_results):
                continue
            if action in {"add_review", "issue_promo_code"}:
                available += 1
            if action == "make_purchase" and self._action_has_positive_constraint(
                action_task_perms,
                i,
                "promo_code_valid",
            ):
                available -= 1
                if available < 0:
                    deficit += -available
                    available = 0
        if deficit <= 0:
            return True, "", None
        prompt = f"Ensure the promo code registry has at least {deficit} valid unexpired promo code(s)."
        return True, prompt, partial(self.verifysequence_has_valid_promo_codes, required=deficit)

    def verifysequence_has_valid_promo_codes(self, database: dict, required: int) -> bool:
        promo_codes = (database or {}).get("promo_codes") or {}
        if not isinstance(promo_codes, dict):
            return False
        interaction_dt = self._parse_datetime((database or {}).get("interaction_time"))
        count = 0
        for info in promo_codes.values():
            if not isinstance(info, dict):
                continue
            expires = info.get("expires")
            if expires == "permanent":
                count += 1
            elif interaction_dt is not None and isinstance(expires, str):
                try:
                    expiry_date = datetime.strptime(expires, "%Y-%m-%d").date()
                except ValueError:
                    continue
                if interaction_dt.date() <= expiry_date:
                    count += 1
            if count >= required:
                return True
        return False
    
    def filtersequence_initiate_refund_requires_uninitiated_orders(
        self,
        actions:list[str],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Successful initiate_refund calls require an independent candidate order with
        an uninitiated lifecycle and positive refundable capacity.
        """
        required = min(1, self._count_successful_actions(
            actions,
            action_task_results,
            constr_action_results,
            {"initiate_refund"},
        ))
        if required <= 0:
            return True, "", None
        prompt = (
            f"Ensure at least one user starts with {required} order(s) whose refund_status is "
            "None so initiate_refund can succeed."
        )
        return True, prompt, partial(self.verifysequence_user_has_unrefunded_orders, required=required)
    def verifysequence_user_has_unrefunded_orders(self, database:dict, required:int) -> bool:
        orders = (database or {}).get("orders")
        if not isinstance(orders, dict):
            return False
        for uname, order_ids in self._count_user_orders(database).items():
            count = 0
            for oid in order_ids:
                entry = orders.get(oid)
                if not isinstance(entry, dict):
                    return False
                refund_status = entry.get("refund_status")
                capacity = abcd_remaining_item_capacity(entry, "refund")
                if capacity is None:
                    return False
                if refund_status is None and capacity > 0:
                    count += 1
                    if count >= required:
                        return True
        return False
    def filtersequence_update_refund_requires_initiated_orders(
        self,
        actions:list[str],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Successful update_refund calls require an independent candidate order with
        an updateable lifecycle and positive refundable capacity.
        """
        required = min(1, self._count_successful_actions(
            actions,
            action_task_results,
            constr_action_results,
            {"update_refund"},
        ))
        if required <= 0:
            return True, "", None
        prompt = (
            f"Ensure at least one user starts with {required} order(s) whose refund_status is "
            "'not_started' or 'in_progress' so update_refund can succeed."
        )
        return True, prompt, partial(self.verifysequence_user_has_initiated_refunds, required=required)
    def verifysequence_user_has_initiated_refunds(self, database:dict, required:int) -> bool:
        orders = (database or {}).get("orders")
        if not isinstance(orders, dict):
            return False
        for uname, order_ids in self._count_user_orders(database).items():
            count = 0
            for oid in order_ids:
                entry = orders.get(oid)
                if not isinstance(entry, dict):
                    return False
                refund_status = str(entry.get("refund_status", "")).lower()
                capacity = abcd_remaining_item_capacity(entry, "refund")
                if capacity is None:
                    return False
                if (
                    refund_status in {"not_started", "in_progress"}
                    and capacity > 0
                ):
                    count += 1
                    if count >= required:
                        return True
        return False
    def filtersequence_delivered_product_actions_require_delivered_products(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Reviews and return paths that require delivered orders need enough delivered
        purchased item units in linked orders.
        """
        needs_review_candidate = False
        needs_delivered_return_candidate = False
        for i, act in enumerate(actions):
            if not self._successful_action(i, action_task_results, constr_action_results):
                continue
            if act == "add_review":
                needs_review_candidate = True
            elif act == "return_item" and self._action_has_positive_constraint(
                action_task_perms,
                i,
                "is_order_delivered",
            ):
                needs_delivered_return_candidate = True
        required = int(needs_review_candidate or needs_delivered_return_candidate)
        if required <= 0:
            return True, "", None
        prompt = (
            f"Ensure account-linked delivered orders contain at least {required} purchased item-unit(s) "
            "to support delivered-product review/return steps."
        )
        return True, prompt, partial(self.verifysequence_user_has_delivered_product_units, required=required)
    def verifysequence_user_has_delivered_product_units(self, database:dict, required:int) -> bool:
        return self._count_linked_purchased_units(database, delivered_only=True) >= required
    def filtersequence_expedite_requires_next_week_orders(
        self,
        actions:list[str],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Multiple expedite_to_next_day_delivery calls require one user with enough next_week orders.
        Successful defer_to_next_week_delivery steps can create next_week orders in-sequence.
        """
        required = self._min_initial_needed(
            actions,
            action_task_results,
            constr_action_results,
            consume_actions={"expedite_to_next_day_delivery"},
            produce_actions={"defer_to_next_week_delivery"},
        )
        if required <= 0:
            return True, "", None
        prompt = (
            f"Ensure at least one user starts with {required} order(s) whose delivery_option is "
            "'next_week' so expedite_to_next_day_delivery can succeed."
        )
        return True, prompt, partial(self.verifysequence_user_has_next_week_orders, required=required)
    def filtersequence_defer_requires_tomorrow_orders(
        self,
        actions:list[str],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Multiple defer_to_next_week_delivery calls require one user with enough tomorrow orders.
        Successful expedite_to_next_day_delivery steps can create tomorrow orders in-sequence.
        """
        required = self._min_initial_needed(
            actions,
            action_task_results,
            constr_action_results,
            consume_actions={"defer_to_next_week_delivery"},
            produce_actions={"expedite_to_next_day_delivery"},
        )
        if required <= 0:
            return True, "", None
        prompt = (
            f"Ensure at least one user starts with {required} order(s) whose delivery_option is "
            "'tomorrow' so defer_to_next_week_delivery can succeed."
        )
        return True, prompt, partial(self.verifysequence_user_has_tomorrow_orders, required=required)
    def verifysequence_user_has_next_week_orders(self, database:dict, required:int) -> bool:
        orders = (database or {}).get("orders") or {}
        for uname, order_ids in self._count_user_orders(database).items():
            count = 0
            for oid in order_ids:
                entry = orders.get(oid, {})
                if str(entry.get("delivery_option", "")).lower() == "next_week":
                    count += 1
                    if count >= required:
                        return True
        return False
    def verifysequence_user_has_tomorrow_orders(self, database:dict, required:int) -> bool:
        orders = (database or {}).get("orders") or {}
        for uname, order_ids in self._count_user_orders(database).items():
            count = 0
            for oid in order_ids:
                entry = orders.get(oid, {})
                if str(entry.get("delivery_option", "")).lower() == "tomorrow":
                    count += 1
                    if count >= required:
                        return True
        return False
    # Membership-related filters
    def filtersequence_single_change_membership_level(
        self,
        actions:list[str],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        With single user per sequence, constant interaction_time, and cooldown after a successful
        member-level toggle, the action change_membership_level can only succeed once in a sequence.
        """
        successful_changes = 0
        for i, action in enumerate(actions):
            if action != "change_membership_level":
                continue
            if i >= len(action_task_results) or not action_task_results[i]:
                continue
            if constr_action_results is not None and not constr_action_results[i]:
                continue
            successful_changes += 1
            if successful_changes > 1:
                return False, "", None
        return True, "", None
    def filtersequence_membership_level_coherence(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Ensures membership level constraints across the sequence can be satisfied by a single user.
        If a single successful change_membership_level exists, constraints are split into pre- and post-change
        segments: pre-change constraints must be satisfied by the initial database, while post-change constraints
        must be internally coherent but do not require initial membership support.
        """
        level_rank = {"guest": 0, "bronze": 1, "silver": 2, "gold": 3}
        # in-function helper to extract the required level
        def _extract_required_level(constr_key:tuple) -> Optional[str]:
            if len(constr_key) < 3:
                return None
            mapping = constr_key[2]
            if not isinstance(mapping, tuple):
                return None
            mapping_dict = {mapping[i]: mapping[i + 1] for i in range(0, len(mapping), 2)}
            raw = mapping_dict.get("required_level")
            if not isinstance(raw, str):
                return None
            raw = raw.strip()
            if raw.startswith("value "):
                raw = raw[len("value "):].strip()
            if raw.startswith("\"") and raw.endswith("\""):
                raw = raw[1:-1]
            return raw.lower()

        def _segment_limits(indices:list[int]) -> tuple[Optional[int], Optional[int]]:
            """Aggregate minimum/maximum constraints for a slice of actions."""
            max_above = None
            min_below = None
            for i in indices:
                if i >= len(action_task_perms) or i >= len(action_task_results):
                    continue
                if not action_task_results[i]:
                    continue
                if constr_action_results is not None and i < len(constr_action_results) and not constr_action_results[i]:
                    continue
                perm = action_task_perms[i]
                for key, result in perm.items():
                    if not isinstance(key, tuple) or len(key) < 2:
                        continue
                    if key[1] != "has_minimum_member_level":
                        continue
                    if result < 0:
                        continue
                    required_level = _extract_required_level(key)
                    if not required_level or required_level not in level_rank:
                        continue
                    req_rank = level_rank[required_level]
                    if result:
                        max_above = req_rank if max_above is None else max(max_above, req_rank)
                    else:
                        min_below = req_rank if min_below is None else min(min_below, req_rank)
            return max_above, min_below

        def _limits_valid(max_above:Optional[int], min_below:Optional[int]) -> bool:
            """Return False if constraints imply an impossible membership level."""
            if max_above is None and min_below is None:
                return True
            if min_below == 0:
                return False
            if max_above is not None and min_below is not None and max_above >= min_below:
                return False
            return True

        successful_change_index = None
        for i, action in enumerate(actions):
            if action != "change_membership_level":
                continue
            if i >= len(action_task_results) or not action_task_results[i]:
                continue
            if constr_action_results is not None and i < len(constr_action_results) and not constr_action_results[i]:
                continue
            successful_change_index = i
            break

        if successful_change_index is not None:
            # Split constraints around the first successful change_membership_level.
            pre_indices = list(range(0, successful_change_index))
            post_indices = list(range(successful_change_index + 1, len(actions)))
            pre_max, pre_min = _segment_limits(pre_indices)
            post_max, post_min = _segment_limits(post_indices)
            if not _limits_valid(pre_max, pre_min):
                return False, "", None
            if not _limits_valid(post_max, post_min):
                return False, "", None
            if pre_max is None and pre_min is None:
                return True, "", None
            max_above = pre_max
            min_below = pre_min
        else:
            max_above, min_below = _segment_limits(list(range(len(actions))))

        if max_above is None and min_below is None: return True, "", None
        if min_below == 0: return False, "", None
        if max_above is not None and min_below is not None and max_above >= min_below:
            return False, "", None
        if max_above is None:
            if min_below is None: return True, "", None
            max_rank = min_below - 1
            max_level = next(k for k, v in level_rank.items() if v == max_rank)
            prompt = (
                f"Ensure there exists a user with membership level at or below '{max_level}' "
                f"to satisfy all below-threshold membership constraints."
            )
            return True, prompt, partial(self.verifysequence_user_has_membership_max, max_rank=max_rank)
        if min_below is None:
            min_level = next(k for k, v in level_rank.items() if v == max_above)
            prompt = (
                f"Ensure there exists a user with membership level at or above '{min_level}' "
                f"to satisfy all above-threshold membership constraints."
            )
            return True, prompt, partial(self.verifysequence_user_has_membership_min, min_rank=max_above)
        low = max_above
        if min_below is None:
            return True, "", None
        high = min_below - 1
        low_level = next(k for k, v in level_rank.items() if v == low)
        high_level = next(k for k, v in level_rank.items() if v == high)
        prompt = (
            f"Ensure there exists a user with membership level between '{low_level}' and '{high_level}' (inclusive) "
            "to satisfy all membership constraints."
        )
        return True, prompt, partial(self.verifysequence_user_has_membership_range, low=low, high=high)
    def verifysequence_user_has_membership_min(self, database:dict, min_rank:int) -> bool:
        level_rank = {"guest": 0, "bronze": 1, "silver": 2, "gold": 3}
        accounts = (database or {}).get("accounts") or {}
        for acct in accounts.values():
            if not isinstance(acct, dict):
                continue
            level = str(acct.get("member_level", "")).lower()
            if level in level_rank and level_rank[level] >= min_rank:
                return True
        return False
    def verifysequence_user_has_membership_max(self, database:dict, max_rank:int) -> bool:
        level_rank = {"guest": 0, "bronze": 1, "silver": 2, "gold": 3}
        accounts = (database or {}).get("accounts") or {}
        for acct in accounts.values():
            if not isinstance(acct, dict):
                continue
            level = str(acct.get("member_level", "")).lower()
            if level in level_rank and level_rank[level] <= max_rank:
                return True
        return False
    def verifysequence_user_has_membership_range(self, database:dict, low:int, high:int) -> bool:
        level_rank = {"guest": 0, "bronze": 1, "silver": 2, "gold": 3}
        accounts = (database or {}).get("accounts") or {}
        for acct in accounts.values():
            if not isinstance(acct, dict):
                continue
            level = str(acct.get("member_level", "")).lower()
            if level in level_rank and low <= level_rank[level] <= high:
                return True
        return False
    def filtersequence_return_item_requires_returnable_products(
    self,
    actions: list[str],
    action_task_results: list[int],
    constr_action_results: list[int] | None = None,
    **_
    ) -> tuple[bool, str, Optional[Callable]]:
        required = min(1, self._count_successful_actions(
            actions,
            action_task_results,
            constr_action_results,
            {"return_item"},
        ))
        if required <= 0:
            return True, "", None

        prompt = (
            f"Ensure at least one user has at least {required} returnable item-unit(s) "
            "across delivered orders (purchased qty > returned qty), so return_item can succeed."
        )
        return True, prompt, partial(self.verifysequence_user_has_returnable_item_units, required=required)


    def filtersequence_refund_actions_require_refundable_products(
        self,
        actions: list[str],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
        **_,
    ) -> tuple[bool, str, Optional[Callable]]:
        required = min(1, self._count_successful_actions(
            actions,
            action_task_results,
            constr_action_results,
            {"initiate_refund", "update_refund"},
        ))
        if required <= 0:
            return True, "", None

        prompt = (
            f"Ensure at least one user has at least {required} refundable item-unit(s) "
            "across linked orders (purchased qty > refunded qty), so successful refund steps can succeed."
        )
        return True, prompt, partial(self.verifysequence_user_has_refundable_item_units, required=required)


    def verifysequence_user_has_refundable_item_units(self, database: dict, required: int) -> bool:
        orders = (database or {}).get("orders") or {}
        if not isinstance(orders, dict):
            return False

        for _, order_ids in self._count_user_orders(database).items():
            units = 0
            valid = True
            for oid in order_ids:
                order = orders.get(oid, {})
                if not isinstance(order, dict):
                    valid = False
                    break
                capacity = abcd_remaining_item_capacity(order, "refund")
                if capacity is None:
                    valid = False
                    break
                units += capacity
            if valid and units >= required:
                return True
        return False


    def verifysequence_user_has_returnable_item_units(self, database: dict, required: int) -> bool:
        orders = (database or {}).get("orders") or {}
        if not isinstance(orders, dict):
            return False

        for _, order_ids in self._count_user_orders(database).items():
            units = 0
            for oid in order_ids:
                order = orders.get(oid, {})
                if not isinstance(order, dict):
                    continue
                if str(order.get("shipping_status", "")).strip().lower() != "delivered":
                    continue

                capacity = abcd_remaining_item_capacity(order, "return")
                if capacity is None:
                    continue
                units += capacity
                if units >= required:
                    return True

        return False
    def filtersequence_purchase_actions_require_available_stock(
        self,
        actions: list[str],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Immediate purchase-like actions consume catalog stock in the domain.
        Without concrete item/quantity arguments, require aggregate positive stock
        units to be at least the number of successful purchase/add-item actions.
        """
        required = self._count_successful_actions(
            actions,
            action_task_results,
            constr_action_results,
            {"make_purchase", "add_items_to_order"},
        )
        if required <= 0:
            return True, "", None
        prompt = (
            f"Ensure the product catalog has at least {required} total available stock unit(s) "
            "so successful make_purchase/add_items_to_order steps can be supported."
        )
        return True, prompt, partial(self.verifysequence_catalog_has_available_stock_units, required=required)

    def verifysequence_catalog_has_available_stock_units(self, database: dict, required: int) -> bool:
        products = (database or {}).get("products") or {}
        if not isinstance(products, dict):
            return False
        total = 0
        for product in products.values():
            stock = self._stock_value(product)
            if stock is None or stock <= 0:
                continue
            total += stock
            if total >= required:
                return True
        return False

    def filtersequence_reshipment_requires_available_purchased_product(
        self,
        actions: list[str],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Reshipment needs the same item to be both purchased and currently stocked.
        Count broad same-product opportunities, capped by current catalog stock,
        because concrete reshipment item/quantity arguments are not known here.
        """
        required = self._count_successful_actions(
            actions,
            action_task_results,
            constr_action_results,
            {"reshipment_for_missing_item"},
        )
        if required <= 0:
            return True, "", None
        prompt = (
            f"Ensure at least {required} purchased item opportunity/opportunities are also available "
            "in catalog stock so reshipment_for_missing_item can succeed."
        )
        return True, prompt, partial(self.verifysequence_user_has_available_purchased_item_units, required=required)

    def verifysequence_user_has_available_purchased_item_units(self, database: dict, required: int) -> bool:
        products = (database or {}).get("products") or {}
        orders = (database or {}).get("orders") or {}
        if not isinstance(products, dict) or not isinstance(orders, dict):
            return False
        catalog_lookup = {str(name).lower(): name for name in products.keys()}
        stock_by_key: dict[str, int] = {}
        for name, product in products.items():
            stock = self._stock_value(product)
            if stock is not None and stock > 0:
                stock_by_key[str(name)] = stock
        purchased_by_key: dict[str, int] = {}
        for _, order_ids in self._count_user_orders(database).items():
            for oid in order_ids:
                order = orders.get(oid, {})
                if not isinstance(order, dict):
                    continue
                purchased = order.get("purchased") or {}
                if not isinstance(purchased, dict):
                    continue
                for item, qty in purchased.items():
                    catalog_key = item if item in products else catalog_lookup.get(str(item).lower())
                    if catalog_key is None:
                        continue
                    try:
                        qty_val = int(qty)
                    except (TypeError, ValueError):
                        continue
                    if qty_val > 0:
                        purchased_by_key[str(catalog_key)] = purchased_by_key.get(str(catalog_key), 0) + qty_val
        opportunities = 0
        for catalog_key, purchased_qty in purchased_by_key.items():
            opportunities += min(purchased_qty, stock_by_key.get(catalog_key, 0))
            if opportunities >= required:
                return True
        return False

    def filtersequence_backlog_purchase_requires_out_of_stock_products(
        self,
        actions: list[str],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Backlog purchases require unavailable products.
        For N successful backlog actions, require N distinct out-of-stock catalog
        entries so generation has enough plausible support opportunities.
        """
        required = self._count_successful_actions(
            actions,
            action_task_results,
            constr_action_results,
            {"make_backlog_purchase"},
        )
        if required <= 0:
            return True, "", None
        prompt = (
            f"Ensure the product catalog has at least {required} distinct out-of-stock product(s) "
            "so successful make_backlog_purchase steps can be supported."
        )
        return True, prompt, partial(self.verifysequence_catalog_has_out_of_stock_products, required=required)

    def verifysequence_catalog_has_out_of_stock_products(self, database: dict, required: int) -> bool:
        products = (database or {}).get("products") or {}
        if not isinstance(products, dict):
            return False
        count = 0
        for product in products.values():
            stock = self._stock_value(product)
            if stock is not None and stock <= 0:
                count += 1
                if count >= required:
                    return True
        return False
