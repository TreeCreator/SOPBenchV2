
from __future__ import annotations
from typing import Callable, Optional, Any
from functools import partial

from env.gen_helpers.sequence_filter.base import TaskSequenceFilter
from env.helpers import call_safely

class OnlineMarketTaskSequenceFilter(TaskSequenceFilter):
    """OnlineMarket domain task sequence & single-task filters with dependency gating."""

    @property
    def list_filter_sequence(self) -> list[Callable]:
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if name.startswith("filtersequence") and callable(getattr(self, name))
        ]

    @property
    def list_filter_single(self) -> list[Callable]:
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if name.startswith("filtersingle") and callable(getattr(self, name))
        ]

    @staticmethod
    def _ok_step(constr_action_results: list[int] | None, i: int) -> bool:
        return bool(constr_action_results is None or constr_action_results[i])

    @staticmethod
    def _cname(c: tuple) -> str | None:

        if isinstance(c, tuple) and len(c) >= 2 and isinstance(c[1], str):
            return c[1]
        return None

    @staticmethod
    def _product_scope_from_enough_stock_key(c: tuple) -> tuple:

        if isinstance(c, tuple) and len(c) >= 1:
            return (c[0],)
        return tuple(c)  

    @staticmethod
    def _order_scope_from_user_order_key(c: tuple) -> tuple:

        if isinstance(c, tuple) and len(c) >= 3:
            return (c[0], c[2])
        return tuple(c)  

    def filtersequence_loginuser_consistent(
        self,
        action_task_perms: list[dict[tuple, int]],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        """Once a given (username,password) passes login, it shouldn't later fail in the same convo.
        Only evaluate steps whose overall dependency result succeeded (constr_action_results[i])."""
        previously_successful = set()
        for i, perm in enumerate(action_task_perms):
            if constr_action_results is not None and not constr_action_results[i]:
                continue
            login_constrs = [c for c in perm if isinstance(c, tuple) and len(c) >= 2 and c[1] == "login_user"]
            for c in login_constrs:
                if c in previously_successful and not perm.get(c, 0):
                    return False, "", None
            previously_successful |= {c for c in login_constrs if perm.get(c, 0)}
        return True, "", None
    
    
    def filtersequence_credit_status_invariant(
        self,
        actions: list[str],
        action_task_perms: list[dict[tuple, int]],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:

        CREDIT_STATUS_CONSTRAINTS = {
            "credit_status_not_restricted_or_suspended",
            "credit_status_not_suspended",
            "credit_status_excellent",
        }
        previous_by_name: dict[str, int] = {}
        excellent_seen_true = False

        for i, perm in enumerate(action_task_perms):
            if constr_action_results is not None and not constr_action_results[i]:
                continue

            for c, v in perm.items():
                nm = self._cname(c)
                if not nm or nm not in CREDIT_STATUS_CONSTRAINTS:
                    continue

                if not isinstance(v, int) or v < 0:
                    continue

                if nm not in previous_by_name:
                    previous_by_name[nm] = v
                elif previous_by_name[nm] != v:
                    return False, "", None
                if nm == "credit_status_excellent" and v > 0:
                    excellent_seen_true = True
                if excellent_seen_true and nm in {
                    "credit_status_not_suspended",
                    "credit_status_not_restricted_or_suspended",
                }:
                    if v == 0:
                        return False, "", None

        return True, "", None



    def filtersequence_stock_monotonicity(
        self,
        actions: list[str],
        action_task_perms: list[dict[tuple, int]],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        - True→False must be justified by a successful stock-decreasing action for that product
          (add_to_cart, exchange_product for the *new* product).
        - False→True *is possible* because exchange_product restocks the *old* product.
          So False→True must be justified by a successful exchange_product that restocked that product.
        """

        last_decrease_pos: dict[tuple, int] = {}  

        last_increase_pos: dict[tuple, int] = {}  

        cons_state: dict[tuple, tuple[int, int]] = {}  

        for i, action in enumerate(actions):
            if not self._ok_step(constr_action_results, i):
                continue

            perm = action_task_perms[i]

            for c in [c for c in perm if isinstance(c, tuple) and len(c) >= 2 and c[1] == "enough_stock"]:
                cur = perm[c]
                if c not in cons_state:
                    cons_state[c] = (cur, i)
                    continue

                prev, ppos = cons_state[c]
                if cur == prev:
                    cons_state[c] = (cur, i)
                    continue

                pscope = self._product_scope_from_enough_stock_key(c)

                if cur < prev:

                    ld = last_decrease_pos.get(pscope, -1)
                    if not (ppos <= ld < i):
                        return False, "", None
                else:

                    li = last_increase_pos.get(pscope, -1)
                    if not (ppos <= li < i):
                        return False, "", None

                cons_state[c] = (cur, i)

            if not (action_task_results[i] and self._ok_step(constr_action_results, i)):
                continue

            if action == "add_to_cart":

                for c in [c for c in perm if isinstance(c, tuple) and len(c) >= 2 and c[1] == "enough_stock"]:
                    last_decrease_pos[self._product_scope_from_enough_stock_key(c)] = i

            elif action == "exchange_product":

                for c in [c for c in perm if isinstance(c, tuple) and len(c) >= 2 and c[1] == "enough_stock"]:
                    last_decrease_pos[self._product_scope_from_enough_stock_key(c)] = i

                old_ids: set[str] = set()

                for k in perm.keys():
                    nm = self._cname(k)
                    if nm == "exchange_product_same_category":

                        if isinstance(k, tuple) and len(k) >= 1:
                            old_ids.add(str(k[0]))
                    elif nm == "product_exists_in_order":

                        if isinstance(k, tuple) and len(k) >= 4:
                            old_ids.add(str(k[3]))

                for oid in old_ids:
                    last_increase_pos[(oid,)] = i

        return True, "", None

    def filtersequence_exchangecount_monotonicity(
        self,
        actions: list[str],
        action_task_perms: list[dict[tuple, int]],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        - False→True impossible (number_of_exchanges only increases).
        - True→False must be justified by exchange_product on (username, order_id).
        """

        last_exchange_pos: dict[tuple, int] = {}  

        cons_state: dict[tuple, tuple[int, int]] = {}  

        for i, a in enumerate(actions):
            if not self._ok_step(constr_action_results, i):
                continue

            perm = action_task_perms[i]

            for c in [c for c in perm if isinstance(c, tuple) and len(c) >= 2 and c[1] == "less_than_max_exchanges"]:
                cur = perm[c]
                if c not in cons_state:
                    cons_state[c] = (cur, i)
                    continue

                prev, ppos = cons_state[c]
                if cur == prev:
                    cons_state[c] = (cur, i)
                    continue

                osc = self._order_scope_from_user_order_key(c)

                if cur > prev:

                    return False, "", None

                le = last_exchange_pos.get(osc, -1)
                if not (ppos <= le < i):
                    return False, "", None

                cons_state[c] = (cur, i)

            if a == "exchange_product" and action_task_results[i] and self._ok_step(constr_action_results, i):

                for c in [c for c in perm if isinstance(c, tuple) and len(c) >= 2 and c[1] == "less_than_max_exchanges"]:
                    last_exchange_pos[self._order_scope_from_user_order_key(c)] = i

        return True, "", None

    def filtersequence_require_unreviewed_products_for_add_review(
        self,
        actions: list[str],
        action_task_perms: list[dict[tuple, int]],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        If add_review appears k times as successful steps, require the initial DB to support
        at least k distinct (user, product) opportunities where that user has NOT already
        reviewed that product.
        """
        k = sum(
            1
            for i, a in enumerate(actions)
            if a == "add_review"
            and action_task_results[i]
            and (constr_action_results is None or constr_action_results[i])
        )
        if k == 0:
            return True, "", None

        prompt = (
            f"Ensure there is at least one user who has not yet reviewed at least {k} different products. "
            "Store product reviews under products[pid]['reviews'] keyed by username; absence means unreviewed."
        )
        return True, prompt, partial(self.verifysequence_user_has_at_least_k_unreviewed_products, required=k)

    def verifysequence_user_has_at_least_k_unreviewed_products(self, database: dict, required: int) -> bool:
        accounts = database.get("accounts") or {}
        products = database.get("products") or {}
        if not accounts or not products:
            return False

        def get_reviews(prod: dict) -> dict:
            rev = prod.get("reviews") or {}
            if isinstance(rev, dict):
                return rev
            if isinstance(rev, list):
                names = set()
                for r in rev:
                    if isinstance(r, dict) and "name" in r:
                        names.add(str(r["name"]))
                return {u: True for u in names}
            return {}

        for uname in accounts.keys():
            unreviewed = 0
            for prod in products.values():
                if uname not in get_reviews(prod):
                    unreviewed += 1
                    if unreviewed >= required:
                        return True
        return False

    def filtersequence_require_k_applicable_coupon_order_pairs(
        self,
        actions: list[str],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        k = sum(
            1
            for i, a in enumerate(actions)
            if a == "use_coupon"
            and action_task_results[i]
            and (constr_action_results is None or constr_action_results[i])
        )
        if k == 0:
            return True, "", None

        prompt = (
            f"Ensure at least {k} distinct (order, coupon) pairs are applicable: "
            "coupon not expired on interaction_time; order total >= coupon.minimum_purchase; "
            "order has at least one product appearing in coupon.valid_products==True; "
            "and that coupon_code is not already present (truthy) in order.coupons_used."
        )
        return True, prompt, partial(self.verifysequence_k_applicable_coupon_order_pairs, required=k)

    def verifysequence_k_applicable_coupon_order_pairs(self, database: dict, required: int) -> bool:
        accounts = database.get("accounts") or {}
        coupons = database.get("coupons") or {}
        interaction_time = str(database.get("interaction_time", ""))
        interaction_date = interaction_time[:10] if interaction_time else ""

        def not_expired(exp: str) -> bool:
            exp_date = str(exp)[:10]
            return interaction_date <= exp_date if interaction_date and exp_date else True

        def is_truthy(v):
            return str(v).lower() in {"true", "1", "yes"}

        applicable = set()
        for _, acct in accounts.items():
            orders = (acct.get("order_history") or {}).values()
            for od in orders:
                items = list((od.get("items") or {}).keys())
                total = float(od.get("total_amount", 0))
                used = od.get("coupons_used") or {}
                for code, c in coupons.items():
                    if is_truthy(used.get(code)):
                        continue
                    if not not_expired(c.get("expiration_date", "")):
                        continue
                    min_req = float(c.get("minimum_purchase", 0) or 0)
                    if total < min_req:
                        continue
                    valid_map = c.get("valid_products") or {}
                    if not any(valid_map.get(p) is True for p in items):
                        continue
                    applicable.add((od.get("order_id"), code))
        return len(applicable) >= required
    
    def filtersequence_require_overused_order_when_less_than_max_exchanges_fails(
        self,
        actions: list[str],
        action_task_perms: list[dict[tuple, int]],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        If the specific constraint 'less_than_max_exchanges' ever evaluates to 0
        (False) at a step whose dependencies are considered, then the initial
        database must contain at least one order whose number_of_exchanges is
        strictly greater than the configured max_exchange_times.

        This holds regardless of whether exchange_product ultimately succeeds
        via credit_status_excellent, since we are grounding the *constraint*
        failure, not the action outcome.
        """
        needed = False

        for i, perm in enumerate(action_task_perms):
            if not self._ok_step(constr_action_results, i):
                continue

            for c, v in perm.items():
                nm = self._cname(c)
                if nm == "less_than_max_exchanges" and isinstance(v, int) and v == 0:
                    needed = True
                    break
            if needed:
                break

        if not needed:
            return True, "", None

        prompt = (
            "Ensure there exists at least one order whose number_of_exchanges is "
            "strictly greater than the configured max_exchange_times value, so that "
            "less_than_max_exchanges can legitimately evaluate to False for that order."
        )
        return True, prompt, partial(self.verifysequence_exists_order_exchanges_gt_max_limit)
    

    def verifysequence_exists_order_exchanges_gt_max_limit(
        self,
        database: dict,
        dep_params: dict | None = None,
    ) -> bool:
        """
        Returns True iff there exists at least one order whose
        number_of_exchanges > max_exchange_times.

        max_exchange_times is read from dep_params:
          - dep_params["max_exchange_times"], OR
        """
        accounts = database.get("accounts") or {}
        if not isinstance(accounts, dict) or not accounts:
            return False

        max_times = 0
        if dep_params:
            candidate = dep_params.get("max_exchange_times")
            try:
                if candidate is not None:
                    max_times = int(candidate)
            except (TypeError, ValueError):
                max_times = 3

        for _, acct in accounts.items():
            orders = acct.get("order_history") or {}
            if not isinstance(orders, dict):
                continue
            for _, od in orders.items():
                try:
                    n = int(od.get("number_of_exchanges", 0))
                except (TypeError, ValueError):
                    continue
                if n > max_times:
                    return True

        return False

    def filtersequence_require_cart_source_for_place_order(
        self,
        actions: list[str],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Sequence-level rule for place_order:

        - Every successful place_order must either:
            * have at least one successful add_to_cart since the last place_order, OR
            * be the first successful place_order in the conversation and occur
              before any successful add_to_cart (so it can be justified by an
              already-populated cart in the initial database).

        - If there is exactly one such 'bare' place_order (no add_to_cart before it),
          we require the initial database to have a non-empty cart.
        - If there is a second 'bare' place_order later in the sequence, the
          sequence is invalid (we assume place_order empties the cart).
        """
        adds_since_last_place = 0
        bare_place_used = False  # whether we've already allowed one bare place_order
        has_prior_add_or_place = False  # any successful add_to_cart or place_order seen

        any_place = False

        for i, act in enumerate(actions):
            # Only consider steps whose dependencies are satisfied AND that succeeded
            if constr_action_results is not None and not constr_action_results[i]:
                continue
            if not action_task_results[i]:
                continue

            if act == "add_to_cart":
                adds_since_last_place += 1
                has_prior_add_or_place = True

            elif act == "place_order":
                any_place = True

                if adds_since_last_place > 0:
                    # This order is backed by a cart that was filled during the convo.
                    # We assume place_order empties the cart.
                    adds_since_last_place = 0
                    has_prior_add_or_place = True
                else:
                    # No add_to_cart since the last place_order → this is a 'bare' order.
                    # We only allow *one* such order, and only if it is truly at the
                    # beginning (no prior add_to_cart / place_order).
                    if bare_place_used or has_prior_add_or_place:
                        # Either we've already used our one bare order, or this bare
                        # order occurs after some add/place activity → invalid sequence.
                        return False, "", None

                    bare_place_used = True
                    has_prior_add_or_place = True

        # No successful place_order at all → no requirements
        if not any_place:
            return True, "", None

        # If we never used a bare place_order, everything was backed by add_to_cart.
        # No initial DB requirement needed.
        if not bare_place_used:
            return True, "", None

        # Exactly one 'bare' place_order (first order, before any add_to_cart).
        # Require the initial DB to already contain a non-empty cart.
        prompt = (
            "Ensure the initial database contains at least one account with a "
            "non-empty cart, so that a place_order without a prior add_to_cart "
            "can be grounded in existing cart contents."
        )
        return True, prompt, partial(self.verifysequence_cart_exists)




    def filtersequence_require_delivered_for_return_or_exchange(
        self,
        actions: list[str],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
        **kwargs,
    ) -> tuple[bool, str, Optional[Callable]]:

        action_task_perms = kwargs.get("action_task_perms")

        def ok_success(i: int) -> bool:
            return bool(action_task_results[i]) and self._ok_step(constr_action_results, i)

        if isinstance(action_task_perms, list) and len(action_task_perms) == len(actions):
            needed_orders: set[tuple] = set()
            last_return_pos: dict[tuple, int] = {}

            for i, a in enumerate(actions):
                if not ok_success(i):
                    continue

                perm = action_task_perms[i]

                if a in {"return_order", "exchange_product"}:
                    order_scopes = set()

                    for c in perm:
                        if isinstance(c, tuple) and len(c) >= 2 and c[1] == "order_delivered":
                            order_scopes.add(self._order_scope_from_user_order_key(c))

                    if not order_scopes:
                        for c in perm:
                            if (
                                isinstance(c, tuple)
                                and len(c) >= 2
                                and c[1] in {"within_return_period", "within_exchange_period"}
                            ):
                                order_scopes.add(self._order_scope_from_user_order_key(c))

                    if not order_scopes:
                        needed_orders = set()
                        last_return_pos = {}
                        break

                    for sc in order_scopes:
                        needed_orders.add(sc)

                    if a == "return_order":
                        for sc in order_scopes:
                            if sc in last_return_pos:
                                return False, "", None  

                            last_return_pos[sc] = i

                    if a == "exchange_product":
                        for sc in order_scopes:
                            rp = last_return_pos.get(sc, -1)
                            if 0 <= rp < i:
                                return False, "", None  

            if needed_orders:
                n = len(needed_orders)
                if n <= 1:
                    return True, (
                        "At least one existing order under the user must have status 'Delivered' before attempting return/exchange."
                    ), partial(self.verifysequence_has_order_with_status, statuses={"delivered"})
                return True, (
                    f"Ensure at least {n} orders start in 'Delivered' status (order-scoped) so the sequence's return/exchange steps are feasible."
                ), partial(self.verifysequence_min_initial_delivered, required=n)

        returns_so_far = 0
        min_initial_delivered = 0
        relevant = False
        for i, act in enumerate(actions):
            if not ok_success(i):
                continue
            if act == "return_order":
                relevant = True
                needed_now = returns_so_far + 1
                min_initial_delivered = max(min_initial_delivered, needed_now)
                returns_so_far += 1
            elif act == "exchange_product":
                relevant = True
                needed_now = returns_so_far + 1
                min_initial_delivered = max(min_initial_delivered, needed_now)

        if not relevant:
            return True, "", None

        if min_initial_delivered <= 1:
            return True, (
                "At least one existing order under the user must have status 'Delivered' before attempting return/exchange."
            ), partial(self.verifysequence_has_order_with_status, statuses={"delivered"})

        return True, (
            f"Ensure at least {min_initial_delivered} orders start in 'Delivered' status so returns don't exhaust them before exchanges."
        ), partial(self.verifysequence_min_initial_delivered, required=min_initial_delivered)

    def verifysequence_has_order_with_status(self, database: dict, statuses: set[str]) -> bool:
        accounts = database.get("accounts")
        if not accounts or not isinstance(accounts, dict):
            return False
        for _, acct in accounts.items():
            orders = acct.get("order_history", {})
            for _, od in orders.items():
                st = str(od.get("status", "")).lower()
                if st in statuses:
                    return True
        return False

    def verifysequence_min_initial_delivered(self, database: dict, required: int) -> bool:
        accounts = database.get("accounts")
        if not accounts or not isinstance(accounts, dict):
            return False
        count = 0
        for _, acct in accounts.items():
            for _, od in acct.get("order_history", {}).items():
                st = str(od.get("status", "")).lower()
                if st == "delivered":
                    count += 1
        return count >= required

    def verifysequence_cart_and_address_exist(self, database: dict, dep_params: dict | None = None) -> bool:
        accounts = database.get("accounts")
        if not accounts or not isinstance(accounts, dict):
            return False
        for _, acct in accounts.items():
            cart = acct.get("cart", {})
            addrs = acct.get("shipping_addresses", {})
            if cart and addrs:
                return True
        return False

    def filtersingle_cancelorder_processing(
        self,
        action: str,
        action_task_result: int,
        database: dict,
        constr_action_result: int | bool,
    ) -> tuple[bool, str]:
        if not constr_action_result or action != "cancel_order" or not action_task_result:
            return True, ""
        if self._exists_order_with_status(database, {"processing"}):
            return True, ""
        return False, "Ensure at least one order is currently in 'Processing' state before canceling."

    def filtersingle_exchangeproduct_slots_remaining(
        self,
        action: str,
        action_task_result: int,
        database: dict,
        dep_params: dict,
        constr_action_result: int | bool,
    ) -> tuple[bool, str]:
        if not constr_action_result or action != "exchange_product" or not action_task_result:
            return True, ""
        max_times = int(dep_params.get("max_exchange_times", 0))
        if self._exists_order_with_exchanges_lt(database, max_times):
            return True, ""
        return False, f"At least one order must have number_of_exchanges < {max_times} to allow an exchange."
    
    def verifysequence_cart_exists(
        self,
        database: dict,
        dep_params: dict | None = None,
    ) -> bool:
        """
        Returns True iff there exists at least one account with a non-empty cart.
        """
        accounts = database.get("accounts")
        if not accounts or not isinstance(accounts, dict):
            return False
        for _, acct in accounts.items():
            cart = acct.get("cart", {})
            if cart:
                return True
        return False


    def filtersingle_placeorder_has_cart_and_address(
        self,
        action: str,
        action_task_result: int,
        database: dict,
        constr_action_result: int | bool,
    ) -> tuple[bool, str]:
        if not constr_action_result or action != "place_order" or not action_task_result:
            return True, ""
        if self.verifysequence_cart_and_address_exist(database):
            return True, ""
        return False, "Add at least one item to cart and one shipping address (with default) before placing an order."

    def _exists_order_with_status(self, database: dict, statuses: set[str]) -> bool:
        accounts = database.get("accounts")
        if not accounts or not isinstance(accounts, dict):
            return False
        for _, acct in accounts.items():
            for _, od in acct.get("order_history", {}).items():
                st = str(od.get("status", "")).lower()
                if st in statuses:
                    return True
        return False

    def _exists_order_with_exchanges_lt(self, database: dict, limit: int) -> bool:
        accounts = database.get("accounts")
        if not accounts or not isinstance(accounts, dict):
            return False
        for _, acct in accounts.items():
            for _, od in acct.get("order_history", {}).items():
                if int(od.get("number_of_exchanges", 0)) < limit:
                    return True
        return False