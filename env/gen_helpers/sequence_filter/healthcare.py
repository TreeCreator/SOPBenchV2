from __future__ import annotations
from typing import Callable, Optional, Any
from functools import partial

from env.gen_helpers.sequence_filter.base import TaskSequenceFilter
from env.helpers import call_safely



class HealthcareTaskSequenceFilter(TaskSequenceFilter):
    """Healthcare domain task sequence & single-task filters (dependency-gated)."""

    # -------- Introspection helpers --------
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

    # =========================
    # A. Plain consistency checks
    # =========================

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

    def filtersequence_policy_status_transitions(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
    )->tuple[bool, str, Optional[Callable]]:
        """
        policy_active/policy_inactive results should only flip when justified by successful
        deactivate_policy / reactivate_policy in between the two observations.
        """
        last_active = {}  
        last_inactive = {}

        last_deactivate_pos = -1
        last_reactivate_pos = -1

        for i in range(len(actions)):
            justified_step = (constr_action_results is None or constr_action_results[i])
            if actions[i] == "deactivate_policy" and action_task_results[i] and justified_step:
                last_deactivate_pos = i
            if actions[i] == "reactivate_policy" and action_task_results[i] and justified_step:
                last_reactivate_pos = i

            perm = action_task_perms[i]
            for c in [c for c in perm if c[1] == "policy_active" and perm[c] >= 0]:
                cur = perm[c]
                if c not in last_active:
                    last_active[c] = (cur, i)
                else:
                    prev, ppos = last_active[c]
                    if prev != cur:
                        if cur < prev:
                            if not (ppos <= last_deactivate_pos < i):
                                return False, "", None
                        else:
                            if not (ppos <= last_reactivate_pos < i):
                                return False, "", None
                        last_active[c] = (cur, i)
            for c in [c for c in perm if c[1] == "policy_inactive" and perm[c] >= 0]:
                cur = perm[c]
                if c not in last_inactive:
                    last_inactive[c] = (cur, i)
                else:
                    prev, ppos = last_inactive[c]
                    if prev != cur:
                        if cur < prev:
                            if not (ppos <= last_reactivate_pos < i):
                                return False, "", None
                        else:
                            if not (ppos <= last_deactivate_pos < i):
                                return False, "", None
                        last_inactive[c] = (cur, i)
        return True, "", None

    def filtersequence_time_invariants_with_exceptions(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
    )->tuple[bool, str, Optional[Callable]]:
        """
        - within_enrollment_period is static except it may become True after a successful reactivate_policy
          (reactivation sets a new enrollment_date). 
        - within_appeal_period is static for a fixed (username, claim_id) pair.
        """
        last_reactivate_pos = -1
        for i in range(len(actions)):
            if actions[i] == "reactivate_policy" and action_task_results[i] and (constr_action_results is None or constr_action_results[i]):
                last_reactivate_pos = i

            perm = action_task_perms[i]
            if constr_action_results is not None and not constr_action_results[i]:
                continue

            for c in [c for c in perm if c[1] == "within_enrollment_period" and perm[c] >= 0]:
                val = perm[c]
                cstate = getattr(self, "_enroll_cache", {})
                prev = cstate.get(c, (None, -1))
                if prev[0] is None:
                    cstate[c] = (val, i)
                elif prev[0] != val:
                    if val > prev[0]:
                        if not (prev[1] <= last_reactivate_pos < i):
                            return False, "", None
                    else:
                        return False, "", None
                    cstate[c] = (val, i)
                setattr(self, "_enroll_cache", cstate)

            for c in [c for c in perm if c[1] == "within_appeal_period" and perm[c] >= 0]:
                val = perm[c]
                cstate = getattr(self, "_appeal_cache", {})
                prev = cstate.get(c, None)
                if prev is None:
                    cstate[c] = val
                elif prev != val:
                    return False, "", None
                setattr(self, "_appeal_cache", cstate)
        return True, "", None


    def filtersequence_require_denied_claims_for_appeals(
        self,
        actions:list[str],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
    )->tuple[bool, str, Optional[Callable]]:
        """
        If there are k successful appeal_claim steps, ensure the DB contains at least k denied claims
        that are still within the appeal window for the relevant user.
        """
        k = sum(
            1 for i, a in enumerate(actions)
            if a == "appeal_claim"
            and action_task_results[i]
            and (constr_action_results is None or constr_action_results[i])
        )
        if k == 0:
            return True, "", None
        prompt = (
            f"Ensure at least {k} existing claims have status 'denied' and are within the appeal period "
            "for the target user so that all appeal(s) can succeed."
        )
        return True, prompt, partial(self.verifysequence_at_least_k_denied_claims_within_appeal, required=k)

    def verifysequence_at_least_k_denied_claims_within_appeal(self, database:dict, required:int)->bool:
        accounts = database.get("accounts") or {}
        interaction_time = database.get("interaction_time", "")
        from datetime import datetime, timedelta
        def parse_dt(s:str)->datetime|None:
            for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
                try:
                    return datetime.strptime(s, fmt)
                except ValueError:
                    continue
            return None
        t_now = parse_dt(interaction_time)
        if not t_now:
            return False
        appeal_days = 180
        count = 0
        for _, acct in accounts.items():
            claims = (acct.get("policy", {}).get("claims") or {})
            if isinstance(claims, list):
                continue
            for c in claims.values():
                if str(c.get("status","")).lower() != "denied":
                    continue
                cdt = parse_dt(c.get("claim_date",""))
                if not cdt:
                    continue
                if (t_now - cdt) <= timedelta(days=appeal_days):
                    count += 1
        return count >= required

    def filtersequence_forbid_policy_active_deps_after_deactivate_until_reactivate(
    self,
    actions:list[str],
    action_task_perms:list[dict[tuple,int]],
    action_task_results:list[int],
    constr_action_results:list[int] | None = None,
)->tuple[bool, str, Optional[Callable]]:
        """
        Rule: Once deactivate_policy succeeds, anything that relies on the 'policy_active'
        constraint must not succeed until a reactivate_policy succeeds later.

        We detect reliance by checking each step's evaluated constraints in `perm` and
        looking for entries whose key tuple denotes 'policy_active' and that evaluated True.
        """
        last_deactivate_pos = -1
        last_reactivate_pos = -1

        for i, action in enumerate(actions):
            justified = (constr_action_results is None or constr_action_results[i])
            if not justified:
                continue

            if action_task_results[i]:
                if action == "deactivate_policy":
                    last_deactivate_pos = i
                elif action == "reactivate_policy":
                    last_reactivate_pos = i
            if last_deactivate_pos >= 0 and not (last_reactivate_pos > last_deactivate_pos):
                perm = action_task_perms[i]

                for k, v in perm.items():
                    if isinstance(k, tuple) and len(k) >= 2 and k[1] == "policy_active":
                        if isinstance(v, int) and v > 0 and action_task_results[i]:
                            return False, "", None

        return True, "", None
    
    def filtersequence_require_clean_active_user_for_update_policy(
        self,
        actions: list[str],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        If any update_policy step succeeds in the sequence, require the initial
        database to contain at least one user who:
        - has an active policy (policy.details.type != 'Inactive'), and
        - has no claims with status 'pending'.

        This is enforced via verifysequence_exists_user_no_pending_claims.
        """
        relevant = any(
            a == "update_policy"
            and action_task_results[i]
            and (constr_action_results is None or constr_action_results[i])
            for i, a in enumerate(actions)
        )
        if not relevant:
            return True, "", None

        prompt = (
            "Ensure the initial database includes at least one account whose policy is active "
            "(policy.details.type != 'Inactive') and who has no claims with status 'pending', "
            "so that at least one update_policy action can genuinely satisfy the "
            "no_pending_claims + policy_active constraints."
        )

        # This verifier already encodes: active policy AND no pending claims.
        return True, prompt, partial(self.verifysequence_exists_user_no_pending_claims)

    
    def filtersequence_require_feasible_provider_for_appointments(
        self,
        actions:list[str],
        action_task_results:list[int],
        constr_action_results:list[int] | None = None,
    )->tuple[bool, str, Optional[Callable]]:
        """
        If any schedule_appointment succeeds, ensure there exists at least one provider that is:
        - availability == 'Available' (case-insensitive), and
        - either matches the user's policy type OR is already authorized for the user.
        """
        relevant = any(
            a == "schedule_appointment"
            and action_task_results[i]
            and (constr_action_results is None or constr_action_results[i])
            for i, a in enumerate(actions)
        )
        if not relevant:
            return True, "", None
        prompt = (
            "Ensure the database includes at least one provider who is Available and either matches the user's policy type "
            "(provider.service_type == policy.details.type) or is already in the user's authorized_providers."
        )
        return True, prompt, partial(self.verifysequence_has_feasible_provider)
    
        # ---------- verifiers ----------
    def verifysequence_user_has_no_pending_claims(self, database:dict, username:str)->bool:
        acct = (database.get("accounts") or {}).get(username) or {}
        claims = (acct.get("policy", {}).get("claims") or {})
        policy = (acct.get("policy") or {})
        details = (policy.get("details") or {})
        policy_type = str(details.get("type", "")).strip()
        if policy_type == "Inactive":
            return False
        if isinstance(claims, dict):
            return all(str(c.get("status","")).lower() != "pending" for c in claims.values())
        if isinstance(claims, list):
            return all(not (isinstance(c, dict) and str(c.get("status","")).lower() == "pending") for c in claims)
        return False

    def verifysequence_exists_user_no_pending_claims(self, database:dict, dep_params:dict|None=None)->bool:
        accounts = database.get("accounts") or {}
        for uname, acct in accounts.items():
            policy = (acct.get("policy") or {})
            details = (policy.get("details") or {})

            policy_type = str(details.get("type", "")).strip()
            if policy_type == "Inactive":
                continue

            claims = policy.get("claims") or {}
            if isinstance(claims, dict):
                if all(str(c.get("status", "")).lower() != "pending" for c in claims.values()):
                    return True
            elif isinstance(claims, list):
                if all(
                    not (isinstance(c, dict) and str(c.get("status", "")).lower() == "pending")
                    for c in claims
                ):
                    return True
        return False

    def verifysequence_has_feasible_provider(self, database:dict, dep_params:dict|None=None)->bool:
        accounts = database.get("accounts") or {}
        providers = database.get("providers") or {}
        if not providers or not accounts:
            return False
        for _, acct in accounts.items():
            policy = acct.get("policy", {}).get("details", {})
            ptype = policy.get("type")
            authorized = set(policy.get("authorized_providers", []) or [])
            for pid, p in providers.items():
                avail = str(p.get("availability","")).lower()
                if avail != "available":
                    continue
                if p.get("service_type") == ptype or pid in authorized:
                    return True
        return False

    def filtersequence_forbid_updatepolicy_after_any_submit(self,actions:list[str],action_task_perms:list[dict[tuple,int]],action_task_results:list[int],constr_action_results:list[int] | None = None,)->tuple[bool, str, Optional[Callable]]:
        """
        Hard rule: Once any submit_claim succeeds in this conversation,
        no subsequent update_policy may succeed.
        """
        submit_pos = -1
        for i, a in enumerate(actions):
            justified = (constr_action_results is None or constr_action_results[i])
            if a == "submit_claim" and action_task_results[i] and justified:
                submit_pos = i
            if submit_pos >= 0 and a == "update_policy" and action_task_results[i] and justified:
                return False, "", None

        return True, "", None
    
    def filtersequence_forbid_updatepolicy_after_any_appeal(self,actions:list[str],action_task_perms:list[dict[tuple,int]],action_task_results:list[int],constr_action_results:list[int] | None = None,)->tuple[bool, str, Optional[Callable]]:
        """
        Hard rule: Once any appeal_claim succeeds in this conversation,
        no subsequent update_policy may succeed.
        """
        submit_pos = -1
        for i, a in enumerate(actions):
            justified = (constr_action_results is None or constr_action_results[i])
            if a == "appeal_claim" and action_task_results[i] and justified:
                submit_pos = i
            if submit_pos >= 0 and a == "update_policy" and action_task_results[i] and justified:
                return False, "", None

        return True, "", None
    
    def filtersequence_require_enough_initial_inactive_for_reactivation(
        self,
        actions: list[str],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        For n successful reactivate_policy steps, there must be enough accounts with
        inactive policies to support them, where each successful deactivate_policy
        during the conversation contributes an additional inactive account.

        Formally, we compute the minimum number of initially inactive policies needed
        so that, treating:
          - reactivate_policy as consuming 1 inactive slot
          - deactivate_policy as adding 1 inactive slot
        the "inactive slots" balance never goes negative over the sequence.

        That minimum is enforced on the initial DB by checking that there are at
        least that many accounts whose policy.details.type == 'Inactive'.
        """
        react_cum = 0
        deact_cum = 0
        max_deficit = 0  

        for i, a in enumerate(actions):
            justified = (constr_action_results is None or constr_action_results[i])
            if not (justified and action_task_results[i]):
                continue

            if a == "reactivate_policy":
                react_cum += 1
            elif a == "deactivate_policy":
                deact_cum += 1

            deficit = react_cum - deact_cum
            if deficit > max_deficit:
                max_deficit = deficit

        required_initial_inactive = max_deficit
        if required_initial_inactive <= 0:
            return True, "", None

        prompt = (
            f"Ensure the initial database contains at least {required_initial_inactive} "
            "accounts whose policy is inactive (policy.details.type == 'Inactive'), "
            "so that all successful reactivate_policy steps are feasible given the "
            "number of deactivate_policy steps in the sequence."
        )

        return True, prompt, partial(
            self.verifysequence_at_least_n_initial_inactive_accounts,
            required=required_initial_inactive,
        )
    
    def verifysequence_at_least_n_initial_inactive_accounts(
        self,
        database: dict,
        required: int,
    ) -> bool:
        """
        Returns True iff there are at least `required` accounts whose initial
        policy type is 'Inactive'.
        """
        accounts = database.get("accounts") or {}
        count = 0
        for _, acct in accounts.items():
            policy = (acct.get("policy") or {})
            details = (policy.get("details") or {})
            ptype = str(details.get("type", "")).strip()
            if ptype == "Inactive":
                count += 1
                if count >= required:
                    return True
        return False