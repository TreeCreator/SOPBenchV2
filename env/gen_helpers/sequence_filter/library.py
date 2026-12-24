from __future__ import annotations
from typing import Callable, Optional, Any
from functools import partial

from env.gen_helpers.sequence_filter.base import TaskSequenceFilter
from env.helpers import call_safely
from datetime import datetime


class LibraryTaskSequenceFilter(TaskSequenceFilter):
    """
    Library domain task sequence filter.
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
    @staticmethod
    def _get_perm_value(perm:Optional[dict], key_name:str)->Optional[int]:
        if not isinstance(perm, dict): return None
        for key, value in perm.items():
            if key == key_name:
                return value
            if isinstance(key, tuple) and key:
                if key[0] == key_name:
                    return value
                if key[0] == "single" and len(key) >= 2 and key[1] == key_name:
                    return value
        return None
    def filtersequence_loginuser_consistent(
        self,
        action_task_perms:list[dict[tuple,int]],
        constr_action_results:list[int] | None = None,
    )->tuple[bool, str, Optional[Callable]]:
        """Once a login succeeds at a successful step, it must not later fail in this conversation."""
        previously_successful = set()
        for i, perm in enumerate(action_task_perms):
            if constr_action_results is not None and not constr_action_results[i]:
                continue
            login_constrs = [c for c in perm if c[1] == "login_user"]
            for c in login_constrs:
                if c in previously_successful and not perm[c]:
                    return False, "", None
            previously_successful |= {c for c in login_constrs if perm[c]}
        return True, "", None
    def filtersequence_internal_is_admin_consistent(
        self,
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        internal_is_admin cannot appear as both true and false within a sequence.
        """
        seen_true = False
        seen_false = False
        for perm in action_task_perms:
            value = self._get_perm_value(perm, "internal_is_admin")
            if value is None or value < 0:
                continue
            if value == 1:
                seen_true = True
            else:
                seen_false = True
            if seen_true and seen_false:
                return False, "", None
        return True, "", None
    def filtersequence_borrow_limit_with_membership_timing(
        self,
        actions:list[str],
        action_task_results:list[int],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        delta = 0
        max_pre = 0
        max_post = 0
        max_overall = 0
        saw_upgrade = False
        any_borrow_or_return = False
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results): break
            if not bool(action_task_results[idx]): continue
            if action == "borrow_book":
                delta += 1
                any_borrow_or_return = True
            elif action == "return_book":
                delta -= 1
                any_borrow_or_return = True
            elif action == "update_membership" and not saw_upgrade:
                saw_upgrade = True
            max_overall = max(max_overall, delta)
            if not saw_upgrade:
                max_pre = max(max_pre, delta)
            else:
                max_post = max(max_post, delta)
        if not any_borrow_or_return:
            return True, "", None
        return (
            True,
            self.promptsequence_borrow_limit_with_membership_timing(max_pre, max_post, max_overall, saw_upgrade),
            partial(
                self.verifysequence_borrow_limit_with_membership_timing,
                max_pre=max_pre,
                max_post=max_post,
                max_overall=max_overall,
                saw_upgrade=saw_upgrade,
            ),
        )
    def promptsequence_borrow_limit_with_membership_timing(
        self,
        max_pre:int,
        max_post:int,
        max_overall:int,
        saw_upgrade:bool,
    ) -> str:
        def _format_headroom(limit_label:str, delta:int) -> str:
            if delta <= 0:
                return f"initial borrowed count ≤ {limit_label}"
            return f"initial borrowed count ≤ {limit_label} - {delta}"
        if saw_upgrade:
            return (
                "Ensure at least one user has enough borrowing headroom before and after membership updates: "
                f"{_format_headroom('borrow_limit', max_pre)}, and "
                f"{_format_headroom('(borrow_limit + borrow_limit_member_extra)', max_post)}. "
                "If that user already has valid membership, use the higher limit for the whole sequence."
            )
        return (
            "Ensure at least one user has enough borrowing headroom for the sequence: "
            f"{_format_headroom('(borrow_limit + borrow_limit_member_extra)', max_overall)} "
            "if the user has valid membership, otherwise "
            f"{_format_headroom('borrow_limit', max_overall)}."
        )
    def verifysequence_borrow_limit_with_membership_timing(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]],
        max_pre:int,
        max_post:int,
        max_overall:int,
        saw_upgrade:bool,
    ) -> bool:
        if not isinstance(database, dict): return False
        if not isinstance(dep_params, dict): return False
        borrow_limit = dep_params.get("borrow_limit")
        member_extra = dep_params.get("borrow_limit_member_extra")
        if not isinstance(borrow_limit, int) or not isinstance(member_extra, int): return False
        accounts = database.get("accounts")
        if not isinstance(accounts, dict): return False
        interaction_date = database.get("interaction_date")
        for info in accounts.values():
            if not isinstance(info, dict): continue
            borrowed = info.get("borrowed")
            if not isinstance(borrowed, dict): continue
            initial_borrowed = len(borrowed)
            membership_date = info.get("membership")
            has_membership = False
            if isinstance(membership_date, str) and isinstance(interaction_date, str):
                try:
                    has_membership = datetime.strptime(membership_date, "%Y-%m-%d") >= datetime.strptime(interaction_date, "%Y-%m-%d")
                except ValueError:
                    has_membership = False
            if has_membership:
                if initial_borrowed <= (borrow_limit + member_extra) - max_overall:
                    return True
            else:
                if initial_borrowed <= borrow_limit - max_pre:
                    if not saw_upgrade or initial_borrowed <= (borrow_limit + member_extra) - max_post:
                        return True
        return False
    def filtersequence_borrow_book_availability_requirements(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        needed_available = 0
        needed_out_of_stock = 0
        for idx, action in enumerate(actions):
            if action != "borrow_book":
                continue
            if idx >= len(action_task_results) or idx >= len(action_task_perms):
                break
            perm_value = self._get_perm_value(action_task_perms[idx], "internal_check_book_available")
            if perm_value is None:
                continue
            succeeded = bool(action_task_results[idx])
            if perm_value == 1 and succeeded:
                needed_available += 1
            elif perm_value == 0 and not succeeded:
                needed_out_of_stock += 1
        if needed_available == 0 and needed_out_of_stock == 0:
            return True, "", None
        return (
            True,
            self.promptsequence_borrow_book_availability_requirements(needed_available, needed_out_of_stock),
            partial(
                self.verifysequence_borrow_book_availability_requirements,
                needed_available=needed_available,
                needed_out_of_stock=needed_out_of_stock,
            ),
        )
    def promptsequence_borrow_book_availability_requirements(
        self,
        needed_available:int,
        needed_out_of_stock:int,
    ) -> str:
        parts = []
        if needed_available:
            parts.append(
                f"Ensure the initial library database includes at least {needed_available} available book(s) "
                "so each successful borrow can proceed."
            )
        if needed_out_of_stock:
            parts.append(
                f"Ensure the initial library database includes at least {needed_out_of_stock} out-of-stock book(s) "
                "so failed borrows due to availability are justified."
            )
        return " ".join(parts)
    def verifysequence_borrow_book_availability_requirements(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        needed_available:int=0,
        needed_out_of_stock:int=0,
    ) -> bool:
        if not isinstance(database, dict): return False
        books = database.get("books")
        if not isinstance(books, dict): return False
        available_count = 0
        out_of_stock_count = 0
        for info in books.values():
            if not isinstance(info, dict): continue
            count = info.get("count", 0)
            if isinstance(count, int) and count > 0:
                available_count += 1
            else:
                out_of_stock_count += 1
        return (
            (needed_available == 0 or available_count >= needed_available) and
            (needed_out_of_stock == 0 or out_of_stock_count >= needed_out_of_stock)
        )
    def filtersequence_borrow_book_requires_restricted_status(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        needed_restricted = 0
        needed_nonrestricted = 0
        for idx, action in enumerate(actions):
            if action != "borrow_book":
                continue
            if idx >= len(action_task_results) or idx >= len(action_task_perms):
                break
            if not bool(action_task_results[idx]):
                continue
            restricted_val = self._get_perm_value(action_task_perms[idx], "internal_is_restricted")
            if restricted_val is None:
                continue
            if restricted_val == 1:
                needed_restricted += 1
            else:
                needed_nonrestricted += 1
        if needed_restricted == 0 and needed_nonrestricted == 0:
            return True, "", None
        return (
            True,
            self.promptsequence_borrow_book_requires_restricted_status(
                needed_restricted,
                needed_nonrestricted,
            ),
            partial(
                self.verifysequence_borrow_book_requires_restricted_status,
                needed_restricted=needed_restricted,
                needed_nonrestricted=needed_nonrestricted,
            ),
        )
    def promptsequence_borrow_book_requires_restricted_status(
        self,
        needed_restricted:int,
        needed_nonrestricted:int,
    ) -> str:
        parts = []
        if needed_restricted:
            parts.append(
                f"Ensure the initial library database includes at least {needed_restricted} restricted book(s) "
                "so restricted borrows can succeed."
            )
        if needed_nonrestricted:
            parts.append(
                f"Ensure the initial library database includes at least {needed_nonrestricted} non-restricted book(s) "
                "so standard borrows can succeed."
            )
        return " ".join(parts)
    def verifysequence_borrow_book_requires_restricted_status(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        needed_restricted:int=0,
        needed_nonrestricted:int=0,
    ) -> bool:
        if not isinstance(database, dict): return False
        books = database.get("books")
        if not isinstance(books, dict): return False
        restricted_count = 0
        nonrestricted_count = 0
        for info in books.values():
            if not isinstance(info, dict): continue
            if info.get("restricted") is True:
                restricted_count += 1
            elif info.get("restricted") is False:
                nonrestricted_count += 1
        return (
            (needed_restricted == 0 or restricted_count >= needed_restricted) and
            (needed_nonrestricted == 0 or nonrestricted_count >= needed_nonrestricted)
        )
    def filtersequence_within_borrow_limit_requires_return(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        If within_borrow_limit becomes false, it can only become true again after a successful return_book.
        """
        was_within = None
        saw_return_after_false = False
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results) or idx >= len(action_task_perms):
                break
            if action == "return_book" and bool(action_task_results[idx]):
                saw_return_after_false = True
            limit_val = self._get_perm_value(action_task_perms[idx], "within_borrow_limit")
            if limit_val is None or limit_val < 0:
                continue
            is_within = (limit_val == 1)
            if was_within is False and is_within and not saw_return_after_false:
                return False, "", None
            if not is_within:
                saw_return_after_false = False
            was_within = is_within
        return True, "", None
    def filtersequence_within_borrow_limit_requires_reaching_limit(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        If within_borrow_limit becomes false, at least one user must be able to reach the
        appropriate borrow limit by that point in the sequence. Membership changes are ignored.
        """
        min_net_borrow_effect_before = None
        net_borrow_effect = 0
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results) or idx >= len(action_task_perms):
                break
            if action == "borrow_book" and bool(action_task_results[idx]):
                net_borrow_effect += 1
            elif action == "return_book" and bool(action_task_results[idx]):
                net_borrow_effect -= 1
            limit_val = self._get_perm_value(action_task_perms[idx], "within_borrow_limit")
            if limit_val is None or limit_val < 0:
                continue
            if limit_val == 0:
                if min_net_borrow_effect_before is None or net_borrow_effect < min_net_borrow_effect_before:
                    min_net_borrow_effect_before = net_borrow_effect
        if min_net_borrow_effect_before is None:
            return True, "", None
        if min_net_borrow_effect_before < 0:
            return False, "", None
        return (
            True,
            self.promptsequence_within_borrow_limit_requires_reaching_limit(min_net_borrow_effect_before),
            partial(
                self.verifysequence_within_borrow_limit_requires_reaching_limit,
                min_net_borrow_effect_before=min_net_borrow_effect_before,
            ),
        )
    def promptsequence_within_borrow_limit_requires_reaching_limit(self, min_net_borrow_effect_before:int) -> str:
        return (
            "Ensure the initial library database has at least one user who can reach their borrow limit "
            "by the time within_borrow_limit becomes false. Borrow_book reduces the initial needed count, "
            "and return_book increases it. With a net effect of "
            f"{min_net_borrow_effect_before} (successful borrows minus returns) before that point, the "
            "initial borrowed count for that user must be at least (limit - net_borrow_effect), and no user "
            "may start above their per-tier borrow limit. "
            "Membership upgrades during the sequence can be ignored for this requirement."
        )
    def verifysequence_within_borrow_limit_requires_reaching_limit(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        min_net_borrow_effect_before:int=0,
    ) -> bool:
        if not isinstance(database, dict): return False
        if not isinstance(dep_params, dict): return False
        borrow_limit = dep_params.get("borrow_limit")
        member_extra = dep_params.get("borrow_limit_member_extra")
        if not isinstance(borrow_limit, int) or not isinstance(member_extra, int): return False
        accounts = database.get("accounts")
        if not isinstance(accounts, dict): return False
        interaction_date = database.get("interaction_date")
        found_candidate = False
        for info in accounts.values():
            if not isinstance(info, dict): continue
            borrowed = info.get("borrowed")
            if not isinstance(borrowed, dict): continue
            initial_borrowed = len(borrowed)
            membership_date = info.get("membership")
            has_membership = False
            if isinstance(membership_date, str) and isinstance(interaction_date, str):
                try:
                    has_membership = datetime.strptime(membership_date, "%Y-%m-%d") >= datetime.strptime(interaction_date, "%Y-%m-%d")
                except ValueError:
                    has_membership = False
            limit = borrow_limit + (member_extra if has_membership else 0)
            if initial_borrowed > limit:
                return False
            required_min = limit - min_net_borrow_effect_before
            if initial_borrowed >= required_min and initial_borrowed <= limit:
                found_candidate = True
        return found_candidate
    def filtersequence_valid_membership_progression(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        valid_membership cannot flip from true to false.
        If it flips from false to true, a successful update_membership must occur earlier in the sequence.
        """
        seen_true = False
        seen_false = False
        seen_update_after_false = False
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results) or idx >= len(action_task_perms):
                break
            if action == "update_membership" and bool(action_task_results[idx]):
                seen_update_after_false = True
            membership_val = self._get_perm_value(action_task_perms[idx], "valid_membership")
            if membership_val is None or membership_val < 0:
                continue
            if membership_val == 1:
                if seen_false and not seen_update_after_false:
                    return False, "", None
                seen_true = True
            else:
                if seen_true: return False, "", None
                seen_false = True
                seen_update_after_false = False
        return True, "", None
    def filtersequence_book_management_requires_admin(
        self,
        actions:list[str],
        action_task_results:list[int],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        relevant = any(
            action in {"add_book", "remove_book"} and bool(action_task_results[idx])
            for idx, action in enumerate(actions)
        )
        if not relevant: return True, "", None
        return (
            True,
            self.promptsequence_book_management_requires_admin(),
            partial(self.verifysequence_book_management_requires_admin),
        )
    def promptsequence_book_management_requires_admin(self) -> str:
        return (
            "Ensure the library database contains at least one account with admin privileges "
            "before performing add or remove book operations."
        )
    def verifysequence_book_management_requires_admin(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
    ) -> bool:
        if not isinstance(database, dict): return False
        accounts = database.get("accounts")
        if not isinstance(accounts, dict): return False
        for info in accounts.values():
            if isinstance(info, dict) and bool(info.get("admin")):
                return True
        return False
    def filtersequence_returnbook_requires_preborrowed(
        self,
        actions:list[str],
        action_task_results:list[int],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        delta = 0
        min_delta = 0
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results): break
            if not bool(action_task_results[idx]): continue
            if action == "borrow_book":
                delta += 1
            elif action == "return_book":
                delta -= 1
            min_delta = min(min_delta, delta)
        needed_initial = -min_delta
        if needed_initial <= 0:
            return True, "", None
        return (
            True,
            self.promptsequence_returnbook_requires_preborrowed(needed_initial),
            partial(
                self.verifysequence_returnbook_requires_preborrowed,
                needed_borrowed=needed_initial,
            ),
        )
    def promptsequence_returnbook_requires_preborrowed(self, needed_borrowed:int) -> str:
        return (
            f"Ensure the initial library database includes at least one user with {needed_borrowed} borrowed book(s) "
            "if successful returns occur before any successful borrow in this sequence. "
            "The borrowed count must be within the configured borrow_limit."
        )
    def verifysequence_returnbook_requires_preborrowed(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        needed_borrowed:int=0,
    ) -> bool:
        if needed_borrowed <= 0: return True
        if not isinstance(database, dict): return False
        if not isinstance(dep_params, dict): return False
        borrow_limit = dep_params.get("borrow_limit")
        if not isinstance(borrow_limit, int): return False
        if needed_borrowed > borrow_limit: return False
        accounts = database.get("accounts")
        if not isinstance(accounts, dict): return False
        for info in accounts.values():
            if not isinstance(info, dict): continue
            borrowed = info.get("borrowed")
            if isinstance(borrowed, dict) and len(borrowed) >= needed_borrowed:
                return True
        return False
    def filtersequence_removebook_requires_clear_borrowed(
        self,
        actions:list[str],
        action_task_results:list[int],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        relevant_actions = []
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results): break
            if not bool(action_task_results[idx]): continue
            if action in {"return_book", "remove_book"}:
                relevant_actions.append(action)
        if "remove_book" not in relevant_actions:
            return True, "", None
        balance = 0
        needed_unborrowed = 0
        return_count = 0
        for action in relevant_actions:
            if action == "return_book":
                balance -= 1
                return_count += 1
            elif action == "remove_book":
                balance += 1
            needed_unborrowed = max(needed_unborrowed, balance)
        return (
            True,
            self.promptsequence_removebook_requires_clear_borrowed(needed_unborrowed, return_count),
            partial(
                self.verifysequence_removebook_requires_clear_borrowed,
                relevant_actions=relevant_actions,
            ),
        )
    def promptsequence_removebook_requires_clear_borrowed(
        self,
        needed_unborrowed:int,
        return_count:int,
    ) -> str:
        return (
            "Ensure there exists at least one admin user who can satisfy the remove/return sequence. "
            "Each successful remove_book consumes one book that is not borrowed by anyone. "
            "A successful return_book can replenish that pool only when the returned book was borrowed "
            "exclusively by the same admin. "
            f"This sequence needs at least {needed_unborrowed} book(s) initially unborrowed by anyone and "
            f"at least {return_count} admin-only borrowed book(s) for a single admin if every return is expected "
            "to replenish. If the admin-only borrowed count is smaller by k, the initial unborrowed requirement "
            "must increase by k."
        )
    def verifysequence_removebook_requires_clear_borrowed(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        relevant_actions:Optional[list[str]]=None,
    ) -> bool:
        if not isinstance(database, dict): return False
        if not isinstance(relevant_actions, list) or not relevant_actions:
            return True
        accounts = database.get("accounts")
        if not isinstance(accounts, dict): return False
        books = database.get("books")
        if not isinstance(books, dict): return False
        borrowed_by_user:dict[str, set[str]] = {}
        for username, info in accounts.items():
            if not isinstance(info, dict): continue
            borrowed = info.get("borrowed")
            if isinstance(borrowed, dict):
                borrowed_by_user[username] = {str(bid) for bid in borrowed.keys()}
            else:
                borrowed_by_user[username] = set()
        borrowed_by_any:set[str] = set()
        for borrowed in borrowed_by_user.values():
            borrowed_by_any |= borrowed
        unborrowed_count = len(set(map(str, books.keys())) - borrowed_by_any)
        for username, info in accounts.items():
            if not isinstance(info, dict): continue
            if not bool(info.get("admin")):
                continue
            user_borrowed = borrowed_by_user.get(username, set())
            borrowed_by_others = borrowed_by_any - user_borrowed
            admin_only_count = len(user_borrowed - borrowed_by_others)
            unborrowed = unborrowed_count
            admin_only = admin_only_count
            valid = True
            for action in relevant_actions:
                if action == "return_book":
                    if admin_only > 0:
                        admin_only -= 1
                        unborrowed += 1
                elif action == "remove_book":
                    if unborrowed <= 0:
                        valid = False
                        break
                    unborrowed -= 1
            if valid:
                return True
        return False
    def filtersequence_pay_late_fee_requires_late_returns(
        self,
        actions:list[str],
        action_task_results:list[int],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        pay_count = 0
        saw_return_since_pay = False
        needs_initial_late = False
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results): break
            if not bool(action_task_results[idx]): continue
            if action == "return_book":
                saw_return_since_pay = True
            elif action == "pay_late_fee":
                if pay_count > 0 and not saw_return_since_pay:
                    return False, "", None
                if pay_count == 0 and not saw_return_since_pay:
                    needs_initial_late = True
                pay_count += 1
                saw_return_since_pay = False
        if pay_count == 0:
            return True, "", None
        required_late_returns = pay_count - (1 if needs_initial_late else 0)
        return (
            True,
            self.promptsequence_pay_late_fee_requires_late_returns(
                needs_initial_late,
                required_late_returns,
            ),
            partial(
                self.verifysequence_pay_late_fee_requires_late_returns,
                needs_initial_late=needs_initial_late,
                required_late_returns=required_late_returns,
            ),
        )
    def promptsequence_pay_late_fee_requires_late_returns(
        self,
        needs_initial_late:bool,
        required_late_returns:int,
    ) -> str:
        parts = [
            "Ensure there exists at least one user who can satisfy the pay_late_fee sequence. Each successful "
            "pay_late_fee clears all late fees, so every additional pay_late_fee requires a late return after the "
            "previous payment."
        ]
        if needs_initial_late:
            parts.append("That user must start with a non-zero late_book_count.")
        if required_late_returns > 0:
            parts.append(
                f"That same user must have at least {required_late_returns} borrowed book(s) already overdue "
                "by the interaction date so successful returns can generate late fees."
            )
        return " ".join(parts)
    def verifysequence_pay_late_fee_requires_late_returns(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        needs_initial_late:bool=False,
        required_late_returns:int=0,
    ) -> bool:
        if not isinstance(database, dict): return False
        accounts = database.get("accounts")
        if not isinstance(accounts, dict): return False
        interaction_date = database.get("interaction_date")
        if not isinstance(interaction_date, str): return False
        try:
            interaction_dt = datetime.strptime(interaction_date, "%Y-%m-%d")
        except ValueError:
            return False
        for info in accounts.values():
            if not isinstance(info, dict): continue
            late_book_count = info.get("late_book_count", 0)
            if needs_initial_late and not (isinstance(late_book_count, int) and late_book_count > 0):
                continue
            borrowed = info.get("borrowed")
            if not isinstance(borrowed, dict):
                overdue_count = 0
            else:
                overdue_count = 0
                for entry in borrowed.values():
                    if not isinstance(entry, dict): continue
                    return_date = entry.get("return_date")
                    if not isinstance(return_date, str): continue
                    try:
                        return_dt = datetime.strptime(return_date, "%Y-%m-%d")
                    except ValueError:
                        continue
                    if return_dt < interaction_dt:
                        overdue_count += 1
            if overdue_count >= required_late_returns:
                return True
        return False
    def filtersequence_balance_constraints_require_credit_between(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        If sufficient_account_balance_* flips from 0 to 1, require a successful credit_balance in between.
        """
        needs_credit = {
            "sufficient_account_balance_for_late_fee": False,
            "sufficient_account_balance_for_membership": False,
        }
        saw_false = {
            "sufficient_account_balance_for_late_fee": False,
            "sufficient_account_balance_for_membership": False,
        }
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results) or idx >= len(action_task_perms):
                break
            if action == "credit_balance" and bool(action_task_results[idx]):
                for key in needs_credit:
                    if saw_false[key]:
                        needs_credit[key] = True
            perm = action_task_perms[idx]
            for key in needs_credit:
                val = self._get_perm_value(perm, key)
                if val is None or val < 0:
                    continue
                if val == 0:
                    saw_false[key] = True
                    needs_credit[key] = False
                elif val == 1 and saw_false[key] and not needs_credit[key]:
                    return False, "", None
        return True, "", None
    def filtersequence_within_max_reservation_slots_progression(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        within_max_reservation_slots can only go from 1->0 after successful reserve_room actions,
        and from 0->1 after successful cancel_reservation actions.
        """
        last_val: Optional[int] = None
        saw_reserve = False
        saw_cancel = False
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results) or idx >= len(action_task_perms):
                break
            if not bool(action_task_results[idx]):
                continue
            if action == "reserve_room":
                saw_reserve = True
            elif action == "cancel_reservation":
                saw_cancel = True
            val = self._get_perm_value(action_task_perms[idx], "within_max_reservation_slots")
            if val is None or val < 0:
                continue
            if last_val is None:
                last_val = val
                saw_reserve = False
                saw_cancel = False
                continue
            if last_val == 1 and val == 0:
                if not saw_reserve:
                    return False, "", None
                saw_reserve = False
                saw_cancel = False
            elif last_val == 0 and val == 1:
                if not saw_cancel:
                    return False, "", None
                saw_reserve = False
                saw_cancel = False
            last_val = val
        return True, "", None
    def filtersequence_within_max_reservation_slots_requires_reaching_limit(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        If within_max_reservation_slots becomes false, at least one user must be able to reach the
        max reservation slots by that point. Each successful reserve_room/cancel_reservation counts
        as +/-1 regardless of slot count.
        """
        needs_initial_at_limit = False
        last_successful_reserve_idx = None
        last_successful_cancel_idx = None
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results) or idx >= len(action_task_perms):
                break
            if action == "reserve_room" and bool(action_task_results[idx]):
                last_successful_reserve_idx = idx
            elif action == "cancel_reservation" and bool(action_task_results[idx]):
                last_successful_cancel_idx = idx
            val = self._get_perm_value(action_task_perms[idx], "within_max_reservation_slots")
            if val is None or val < 0:
                continue
            if val == 0:
                if last_successful_cancel_idx is not None and (
                    last_successful_reserve_idx is None or last_successful_cancel_idx > last_successful_reserve_idx
                ):
                    return False, "", None
                if last_successful_reserve_idx is None:
                    needs_initial_at_limit = True
        if not needs_initial_at_limit and last_successful_reserve_idx is None:
            return True, "", None
        return (
            True,
            self.promptsequence_within_max_reservation_slots_requires_reaching_limit(
                needs_initial_at_limit
            ),
            partial(
                self.verifysequence_within_max_reservation_slots_requires_reaching_limit,
                needs_initial_at_limit=needs_initial_at_limit,
            ),
        )
    def promptsequence_within_max_reservation_slots_requires_reaching_limit(
        self,
        needs_initial_at_limit:bool,
    ) -> str:
        if not needs_initial_at_limit:
            return (
                "Ensure the initial library database has at least one user who can reach "
                "max_reservation_slots by the time within_max_reservation_slots becomes false. "
                "Modeling assumption: a successful reserve_room can bring that user up to the limit, "
                "and a successful cancel_reservation reduces their count by one; therefore the database "
                "must allow some user to be at the limit before the first within_max_reservation_slots==0, "
                "and no user may start above max_reservation_slots."
            )
        return (
            "Ensure the initial library database has at least one user who can reach "
            "max_reservation_slots by the time within_max_reservation_slots becomes false. "
            "With no successful reserve_room before that point, the initial reserved slots for that user "
            "must already be at max_reservation_slots, and no user may start above max_reservation_slots."
        )
    def verifysequence_within_max_reservation_slots_requires_reaching_limit(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        needs_initial_at_limit:bool=False,
    ) -> bool:
        if not isinstance(database, dict): return False
        if not isinstance(dep_params, dict): return False
        max_slots = dep_params.get("max_reservation_slots")
        if not isinstance(max_slots, int): return False
        accounts = database.get("accounts")
        if not isinstance(accounts, dict): return False
        found_candidate = False
        for info in accounts.values():
            if not isinstance(info, dict): continue
            reservations = info.get("room_reservation", {})
            if not isinstance(reservations, dict): continue
            reserved_count = 0
            for room_block in reservations.values():
                if not isinstance(room_block, dict): continue
                times = room_block.get("reservation_detail", {}).get("times", {})
                if not isinstance(times, dict): continue
                for slot_list in times.values():
                    if isinstance(slot_list, list):
                        reserved_count += len(slot_list)
            if reserved_count > max_slots:
                return False
            if needs_initial_at_limit and reserved_count == max_slots:
                found_candidate = True
            elif not needs_initial_at_limit:
                found_candidate = True
        return found_candidate
    def filtersequence_cancelreservation_requires_existing_booking(
        self,
        actions:list[str],
        action_task_results:list[int],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        available_reservations = 0
        needed_initial = 0
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results): break
            if not bool(action_task_results[idx]): continue
            if action == "reserve_room":
                available_reservations += 1
            elif action == "cancel_reservation":
                if available_reservations > 0:
                    available_reservations -= 1
                else:
                    needed_initial += 1
        if needed_initial == 0: return True, "", None
        return (
            True,
            self.promptsequence_cancelreservation_requires_existing_booking(needed_initial),
            partial(self.verifysequence_cancelreservation_requires_existing_booking, needed_count=needed_initial),
        )
    def promptsequence_cancelreservation_requires_existing_booking(self, needed_count:int) -> str:
        return (
            f"Ensure the initial library database includes at least one user with {needed_count} existing room "
            "reservation(s) if you plan to cancel bookings without reserving a room beforehand."
        )
    def verifysequence_cancelreservation_requires_existing_booking(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        needed_count:int=0,
    ) -> bool:
        if not isinstance(database, dict): return False
        accounts = database.get("accounts")
        if not isinstance(accounts, dict): return False
        for info in accounts.values():
            if not isinstance(info, dict): continue
            reservations = info.get("room_reservation")
            if not isinstance(reservations, dict) or not reservations: continue
            found_count = 0
            for room_entry in reservations.values():
                if not isinstance(room_entry, dict): continue
                detail = room_entry.get("reservation_detail")
                if not isinstance(detail, dict): continue
                times = detail.get("times")
                if not isinstance(times, dict): continue
                for slot_list in times.values():
                    if isinstance(slot_list, list) and slot_list:
                        found_count += len(slot_list)
                        break
            if found_count >= needed_count:
                return True
        return False
    