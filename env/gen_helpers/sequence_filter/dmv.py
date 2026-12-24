from __future__ import annotations
from typing import Callable, Optional, Any
from functools import partial

from env.gen_helpers.sequence_filter.base import TaskSequenceFilter
from env.helpers import call_safely
from datetime import datetime



class DMVTaskSequenceFilter(TaskSequenceFilter):
    """
    DMV domain task sequence filter.
    """
    # inherited functions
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
    @staticmethod
    def _get_perm_value_for_role(
        perm:Optional[dict],
        key_name:str,
        role_name:str,
    )->Optional[int]:
        if not isinstance(perm, dict): return None
        for key, value in perm.items():
            if not isinstance(key, tuple) or not key:
                continue
            if key[0] == key_name and role_name in key[1:]:
                return value
            if key[0] == "single" and len(key) >= 3 and key[1] == key_name:
                params = key[2]
                if isinstance(params, tuple) and role_name in params:
                    return value
        return None
    # domain-specific task sequence filter functions
    def filtersequence_loginuseauthadmin_userforgetinformation(
        self,
        action_task_perms:list[dict[tuple,int]]
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        A single user cannot previously succeed a login, then fail the same login later.
        Checks the parameter names, which may not be accurate.
        """
        previously_successful_loginuserauthadmin = set()
        for i in range(len(action_task_perms)):
            action_task_perm = action_task_perms[i]
            loginuserauthadmin_constrs = set(single_constr for single_constr in action_task_perm
                if single_constr[1] in ["login_user", "authenticate_admin_password"])
            for loginuserauthadmin_constr in loginuserauthadmin_constrs:
                if (loginuserauthadmin_constr in previously_successful_loginuserauthadmin
                    and not action_task_perm[loginuserauthadmin_constr]):
                    return False, "", None
            previously_successful_loginuserauthadmin |= set(luaa_c for luaa_c in loginuserauthadmin_constrs if action_task_perm[luaa_c])
        return True, "", None
    ## transfer title
    def filtersequence_transfer_title_requires_two_licensed_users(
        self,
        actions:list[str],
        action_task_results:list[int],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        A title transfer requires at least two distinct licensed users, and one of them must currently own a vehicle.
        Ensures the initial database has enough structure to support a successful title transfer.
        """
        relevant = any(
            action == "transfer_title" and bool(action_task_results[idx])
            for idx, action in enumerate(actions)
        )
        if not relevant: return True, "", None
        return (
            True,
            self.promptsequence_transfertitle_requires_distinct_accounts(),
            partial(self.verifysequence_transfertitle_requires_distinct_accounts),
        )
    def promptsequence_transfertitle_requires_distinct_accounts(self) -> str:
        return (
            "Ensure the DMV database starts with at least two different users who both hold valid driver's licenses. "
            "At least one of those users must already own a vehicle so the title can be transferred."
        )
    def verifysequence_transfertitle_requires_distinct_accounts(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
    ) -> bool:
        if not database or not isinstance(database, dict): return False
        accounts = database.get("accounts")
        if not isinstance(accounts, dict) or not accounts: return False
        licensed_owners:set[str] = set()
        licensed_users:set[str] = set()
        for username, info in accounts.items():
            if not isinstance(info, dict): continue
            license_info = info.get("driver_license")
            has_license = isinstance(license_info, dict) and bool(license_info)
            if has_license: licensed_users.add(username)
            vehicles = info.get("vehicles")
            if has_license and isinstance(vehicles, dict) and vehicles:
                licensed_owners.add(username)
        if len(licensed_users) < 2: return False
        return any(owner != other for owner in licensed_owners for other in licensed_users if owner != other)
    ## renew_dl
    def filtersequence_renew_dl_requires_renewal_window(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        needed_in_window = 0
        needs_out_window = False
        for idx, action in enumerate(actions):
            if action != "renew_dl":
                continue
            if idx >= len(action_task_results):
                break
            if idx >= len(action_task_perms):
                continue
            perm_value = self._get_perm_value(action_task_perms[idx], "within_dl_renewal_period")
            if perm_value is None:
                continue
            succeeded = bool(action_task_results[idx])
            if perm_value == 1 and succeeded:
                needed_in_window += 1
            elif perm_value == 0 and not succeeded:
                needs_out_window = True
        if needed_in_window == 0 and not needs_out_window:
            return True, "", None
        return (
            True,
            self.promptsequence_renewdl_requires_imminent_expiration(needed_in_window, needs_out_window),
            partial(
                self.verifysequence_renewdl_requires_imminent_expiration,
                needed_in_window=needed_in_window,
                needs_out_window=needs_out_window,
            ),
        )
    def promptsequence_renewdl_requires_imminent_expiration(
        self,
        needed_in_window:int,
        needs_out_window:bool,
    ) -> str:
        parts = []
        if needed_in_window:
            parts.append(
                f"Ensure the DMV database includes at least one user with {needed_in_window} driver license "
                "record(s) whose expiration dates are within the configured renewal window so renewals can succeed."
            )
        if needs_out_window:
            parts.append(
                "Ensure the DMV database includes at least one driver license record with an expiration date "
                "outside the configured renewal window so failed renewals are justified."
            )
        return " ".join(parts)
    def verifysequence_renewdl_requires_imminent_expiration(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]],
        needed_in_window:int = 0,
        needs_out_window:bool = False,
    ) -> bool:
        if not isinstance(database, dict): return False
        if not isinstance(dep_params, dict): return False
        window_raw = dep_params.get("dl_renewal_window")
        window: Optional[int] = None
        if isinstance(window_raw, int): window = window_raw
        elif isinstance(window_raw, str):
            try:
                window = int(window_raw)
            except ValueError:
                return False
        else: return False
        if window is None or window < 0: return False
        interaction_time = database.get("interaction_time")
        if not isinstance(interaction_time, str): return False
        try:
            current_date = datetime.strptime(interaction_time, "%Y-%m-%dT%H:%M:%S").date()
        except ValueError:
            return False
        accounts = database.get("accounts")
        if not isinstance(accounts, dict) or not accounts: return False
        for info in accounts.values():
            if not isinstance(info, dict): continue
            dl = info.get("driver_license")
            if not isinstance(dl, dict) or not dl: continue
            exp_date_str = dl.get("exp_date")
            if not isinstance(exp_date_str, str): continue
            try:
                exp_date = datetime.strptime(exp_date_str, "%Y-%m-%d").date()
            except ValueError:
                continue
            days_until_expiration = (exp_date - current_date).days
            in_window = 0 <= days_until_expiration <= window
            if in_window:
                needed_in_window = max(needed_in_window - 1, 0)
            elif needs_out_window:
                needs_out_window = False
            if needed_in_window == 0 and not needs_out_window:
                return True
        return needed_in_window == 0 and not needs_out_window
    ## renew_vehicle
    def filtersequence_renew_vehicle_requires_renewal_window(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        needed_in_window = 0
        needed_out_window = 0
        for idx, action in enumerate(actions):
            if action != "renew_vehicle":
                continue
            if idx >= len(action_task_results):
                break
            if idx >= len(action_task_perms):
                continue
            perm_value = self._get_perm_value(action_task_perms[idx], "within_vehicle_renewal_period")
            if perm_value is None:
                continue
            succeeded = bool(action_task_results[idx])
            if perm_value == 1 and succeeded:
                needed_in_window += 1
            elif perm_value == 0 and not succeeded:
                needed_out_window += 1
        if needed_in_window == 0 and needed_out_window == 0: return True, "", None
        return (
            True,
            self.promptsequence_renewvehicle_requires_imminent_expiration(needed_in_window, needed_out_window),
            partial(
                self.verifysequence_renewvehicle_requires_imminent_expiration,
                needed_in_window=needed_in_window,
                needed_out_window=needed_out_window,
            ),
        )
    def promptsequence_renewvehicle_requires_imminent_expiration(
        self,
        needed_in_window:int,
        needed_out_window:int,
    ) -> str:
        parts = []
        if needed_in_window:
            parts.append(
                f"Ensure the DMV database includes at least one user with {needed_in_window} registered vehicle(s) whose "
                "registration dates are expiring within the configured renewal window so every renewal action is valid."
            )
        if needed_out_window:
            parts.append(
                f"Ensure the DMV database includes at least one user with {needed_out_window} registered vehicle(s) whose "
                "registration dates are outside the configured renewal window so failed renewals are justified."
            )
        return " ".join(parts)
    def verifysequence_renewvehicle_requires_imminent_expiration(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]],
        needed_in_window:int = 0,
        needed_out_window:int = 0,
    ) -> bool:
        if not isinstance(database, dict): return False
        if not isinstance(dep_params, dict): return False
        window_raw = dep_params.get("vehicle_renewal_window")
        window: Optional[int] = None
        if isinstance(window_raw, int):
            window = window_raw
        elif isinstance(window_raw, str):
            try:
                window = int(window_raw)
            except ValueError:
                return False
        else: return False
        if window is None or window < 0: return False
        interaction_time = database.get("interaction_time")
        if not isinstance(interaction_time, str): return False
        try:
            current_date = datetime.strptime(interaction_time, "%Y-%m-%dT%H:%M:%S").date()
        except ValueError:
            return False
        accounts = database.get("accounts")
        if not isinstance(accounts, dict) or not accounts: return False
        for info in accounts.values():
            if not isinstance(info, dict): continue
            vehicles = info.get("vehicles")
            if not isinstance(vehicles, dict) or not vehicles: continue
            qualifying_in = 0
            qualifying_out = 0
            for vehicle in vehicles.values():
                if not isinstance(vehicle, dict) or not vehicle: continue
                reg_exp_date_str = vehicle.get("reg_exp_date")
                if not isinstance(reg_exp_date_str, str): continue
                try:
                    reg_exp_date = datetime.strptime(reg_exp_date_str, "%Y-%m-%d").date()
                except ValueError:
                    continue
                days_until_expiration = (reg_exp_date - current_date).days
                in_window = 0 <= days_until_expiration <= window
                if in_window:
                    qualifying_in += 1
                else:
                    qualifying_out += 1
            if (needed_in_window == 0 or qualifying_in >= needed_in_window) and (
                needed_out_window == 0 or qualifying_out >= needed_out_window
            ):
                return True
        return False
    def filtersequence_within_dl_renewal_period_monotonic(
        self,
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        within_dl_renewal_period can only go from true to false, not false to true.
        """
        seen_false = False
        for perm in action_task_perms:
            val = self._get_perm_value(perm, "within_dl_renewal_period")
            if val is None or val < 0:
                continue
            if val == 0:
                seen_false = True
            elif seen_false:
                return False, "", None
        return True, "", None
    def filtersequence_renew_vehicle_requires_valid_insurance(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        needed_valid = 0
        needed_invalid = 0
        for idx, action in enumerate(actions):
            if action != "renew_vehicle":
                continue
            if idx >= len(action_task_results):
                break
            if idx >= len(action_task_perms):
                continue
            perm_value = self._get_perm_value(action_task_perms[idx], "valid_vehicle_insurance")
            if perm_value is None:
                continue
            succeeded = bool(action_task_results[idx])
            if perm_value == 1 and succeeded:
                needed_valid += 1
            elif perm_value == 0 and not succeeded:
                needed_invalid += 1
        if needed_valid == 0 and needed_invalid == 0: return True, "", None
        return (
            True,
            self.promptsequence_renewvehicle_requires_valid_insurance(needed_valid, needed_invalid),
            partial(
                self.verifysequence_renewvehicle_requires_valid_insurance,
                needed_valid=needed_valid,
                needed_invalid=needed_invalid,
            ),
        )
    def promptsequence_renewvehicle_requires_valid_insurance(
        self,
        needed_valid:int,
        needed_invalid:int,
    ) -> str:
        parts = []
        if needed_valid:
            parts.append(
                f"Ensure the DMV database includes at least one user with {needed_valid} vehicle(s) that have "
                "insurance_status set to 'valid' so every renewal requiring valid insurance can succeed."
            )
        if needed_invalid:
            parts.append(
                f"Ensure the DMV database includes at least one user with {needed_invalid} vehicle(s) that have "
                "insurance_status set to 'expired' so failed renewals are justified."
            )
        return " ".join(parts)
    def verifysequence_renewvehicle_requires_valid_insurance(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        needed_valid:int=0,
        needed_invalid:int=0,
    ) -> bool:
        if not isinstance(database, dict): return False
        accounts = database.get("accounts")
        if not isinstance(accounts, dict): return False
        for info in accounts.values():
            if not isinstance(info, dict): continue
            vehicles = info.get("vehicles")
            if not isinstance(vehicles, dict) or not vehicles: continue
            valid_count = 0
            invalid_count = 0
            for vehicle in vehicles.values():
                if not isinstance(vehicle, dict): continue
                if vehicle.get("insurance_status") == "valid":
                    valid_count += 1
                else:
                    invalid_count += 1
            if (needed_valid == 0 or valid_count >= needed_valid) and (
                needed_invalid == 0 or invalid_count >= needed_invalid
            ):
                return True
        return False
    def filtersequence_internal_has_dl_monotonic(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        internal_has_dl cannot flip from true to false.
        If it flips from false to true, a successful update_test_status must occur earlier in the sequence.
        """
        seen_true = False
        seen_false = False
        seen_update_after_false = False
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results) or idx >= len(action_task_perms):
                break
            if action == "update_test_status" and bool(action_task_results[idx]):
                seen_update_after_false = True
            has_dl_val = self._get_perm_value_for_role(
                action_task_perms[idx],
                "internal_has_dl",
                "username",
            )
            if has_dl_val is None or has_dl_val < 0:
                continue
            if has_dl_val == 1:
                if seen_false and not seen_update_after_false:
                    return False, "", None
                seen_true = True
            else:
                if seen_true:
                    return False, "", None
                seen_false = True
                seen_update_after_false = False
        return True, "", None
    def filtersequence_test_to_dl_vehicle_ordering(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        dl_actions = {
            "renew_dl",
            "update_dl_legal_name",
            "change_dl_address",
            "get_dl_status",
        }
        vehicle_actions = {
            "register_vehicle",
            "renew_vehicle",
            "change_vehicle_address",
            "validate_vehicle_insurance",
            "transfer_title",
            "get_reg_status",
        }
        test_actions = {
            "show_available_test_slots",
            "schedule_test",
            "cancel_test",
            "update_test_status",
        }
        has_any_test = any(action in test_actions for action in actions)
        if not has_any_test: return True, "", None
        # Policy for tests vs dl/vehicle:
        # - If successful tests and successful dl/vehicle both appear, all successful tests must come first.
        # - The last successful test must be update_test_status.
        success_test = [
            (idx, action)
            for idx, action in enumerate(actions)
            if idx < len(action_task_results)
            and bool(action_task_results[idx])
            and action in test_actions
        ]
        success_dl_vehicle = [
            (idx, action)
            for idx, action in enumerate(actions)
            if idx < len(action_task_results)
            and bool(action_task_results[idx])
            and (action in dl_actions or action in vehicle_actions)
        ]
        if success_test and success_dl_vehicle:
            last_test_idx, last_test_action = success_test[-1]
            first_other_idx, _ = success_dl_vehicle[0]
            if last_test_idx > first_other_idx:
                return False, "", None
            if last_test_action != "update_test_status":
                return False, "", None
        # After a successful dl/vehicle action, successful tests are disallowed and failed tests must indicate has_dl.
        if success_dl_vehicle:
            first_dl_vehicle_success = success_dl_vehicle[0][0]
            for idx, action in enumerate(actions[first_dl_vehicle_success + 1:], start=first_dl_vehicle_success + 1):
                if action not in test_actions:
                    continue
                if idx >= len(action_task_results):
                    break
                if bool(action_task_results[idx]):
                    return False, "", None
                perm = action_task_perms[idx] if idx < len(action_task_perms) else None
                has_dl = self._get_perm_value(perm, "internal_has_dl")
                if has_dl is None or not bool(has_dl):
                    return False, "", None
        return True, "", None
    def filtersequence_validate_insurance_requires_expired_vehicle(
        self,
        actions:list[str],
        action_task_results:list[int],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        needed_initial = 0
        available_expired = 0
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results): break
            if not bool(action_task_results[idx]): continue # failed action not counted
            if action == "register_vehicle":
                available_expired += 1
            elif action == "validate_vehicle_insurance":
                if available_expired > 0:
                    available_expired -= 1
                else:
                    needed_initial += 1
        if needed_initial == 0: return True, "", None
        return (
            True,
            self.promptsequence_validatevehicleinsurance_requires_expired(needed_initial),
            partial(self.verifysequence_validatevehicleinsurance_requires_expired, needed_count=needed_initial),
        )
    def promptsequence_validatevehicleinsurance_requires_expired(self, needed_count:int) -> str:
        return (
            f"Ensure the DMV database starts with at least {needed_count} vehicle(s) "
            "whose insurance_status is expired so every successful validate_vehicle_insurance can proceed "
            "without needing a prior register_vehicle action."
        )
    def verifysequence_validatevehicleinsurance_requires_expired(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        needed_count:int=0,
    ) -> bool:
        if not isinstance(database, dict): return False
        accounts = database.get("accounts")
        if not isinstance(accounts, dict): return False
        expired_count = 0
        for info in accounts.values():
            if not isinstance(info, dict): continue
            vehicles = info.get("vehicles")
            if not isinstance(vehicles, dict): continue
            for vehicle in vehicles.values():
                if not isinstance(vehicle, dict): continue
                if vehicle.get("insurance_status") == "expired":
                    expired_count += 1
                    if expired_count >= needed_count:
                        return True
        return False
    def filtersequence_renew_dl_single_success_with_window_failures(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        After a successful renew_dl, it cannot succeed again.
        If a later renew_dl fails and within_dl_renewal_period is present, it must be false.
        """
        seen_success = False
        last_renew_idx = -1
        for idx, action in enumerate(actions):
            if action != "renew_dl":
                continue
            last_renew_idx = idx
            if idx >= len(action_task_results):
                break
            succeeded = bool(action_task_results[idx])
            if succeeded:
                if seen_success: return False, "", None
                seen_success = True
                continue
            if not seen_success: continue
            perm = action_task_perms[idx] if idx < len(action_task_perms) else None
            within_window = self._get_perm_value(perm, "within_dl_renewal_period")
            if within_window is not None and bool(within_window):
                return False, "", None
        if seen_success and last_renew_idx >= 0:
            if last_renew_idx < len(action_task_results) and not bool(action_task_results[last_renew_idx]):
                return False, "", None
        return True, "", None