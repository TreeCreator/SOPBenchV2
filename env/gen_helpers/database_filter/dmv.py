from env.helpers import call_safely, InvalidDomainState

from abc import ABC, abstractmethod
from typing import Any, Optional, Callable
from datetime import datetime, timedelta
from env.gen_helpers.database_filter.base import DatabaseFilter


class DMVDatabaseFilter(DatabaseFilter):
    """
    DMV domain database filter.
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
    # initial database filters
    def filterdatabase_test_types(
        self,
        state:dict
    ) -> tuple[bool, str]:
        accounts = state.get("accounts", {})
        allowed_types = {"knowledge", "drive"}
        for username, account in accounts.items():
            tests = account.get("tests", {})
            if not isinstance(tests, dict):
                return False, f"Tests for user {username} must be a dictionary."
            for test_key, test_val in tests.items():
                if test_key not in allowed_types:
                    return False, f"Invalid test type key {test_key} for user {username}."
                if isinstance(test_val, str):
                    if test_val not in allowed_types:
                        return False, f"Invalid test type value {test_val} for user {username}."
                    continue
                if isinstance(test_val, dict) and "test_type" in test_val:
                    if test_val.get("test_type") not in allowed_types:
                        return False, f"Invalid test_type {test_val.get('test_type')} for user {username}."
                elif not isinstance(test_val, dict):
                    return False, f"Invalid test entry for user {username}."
        test_slots = state.get("test_slots", {})
        if not isinstance(test_slots, dict):
            return False, "Test slots must be a dictionary."
        for slot_key, slot_info in test_slots.items():
            if slot_key not in allowed_types:
                return False, f"Invalid test_slots key {slot_key}."
            if isinstance(slot_info, dict):
                if "test_type" in slot_info and slot_info.get("test_type") not in allowed_types:
                    return False, f"Invalid test_type {slot_info.get('test_type')} in test_slots {slot_key}."
            else:
                return False, "Invalid test_slots entry."
        return True, ""
    def filterdatabase_test_statuses(
        self,
        state:dict
    ) -> tuple[bool, str]:
        accounts = state.get("accounts", {})
        allowed_statuses = {"passed", "scheduled", "not scheduled"}
        for username, account in accounts.items():
            tests = account.get("tests", {})
            if not isinstance(tests, dict):
                return False, f"Tests for user {username} must be a dictionary."
            for test_val in tests.values():
                if isinstance(test_val, dict):
                    status = test_val.get("status")
                    if status not in allowed_statuses:
                        return False, f"Invalid test status {status} for user {username}."
                elif isinstance(test_val, str):
                    continue
                else:
                    return False, f"Invalid test entry for user {username}."
        return True, ""
    def filterdatabase_license_requires_passed_tests(
        self,
        state:dict
    ) -> tuple[bool, str]:
        accounts = state.get("accounts", {})
        required_types = ("knowledge", "drive")
        for username, account in accounts.items():
            tests = account.get("tests", {})
            if not isinstance(tests, dict):
                return False, f"Tests for user {username} must be a dictionary."
            has_license = bool((account.get("driver_license") or {}).get("dl_number"))
            if has_license:
                for test_type in required_types:
                    status = (tests.get(test_type) or {}).get("status")
                    if status != "passed":
                        return False, f"User {username} has a license but {test_type} test is not passed."
        return True, ""
    def filterdatabase_vehicle_insurance_status(
        self,
        state:dict
    ) -> tuple[bool, str]:
        accounts = state.get("accounts", {})
        allowed_statuses = {"valid", "expired"}
        for username, account in accounts.items():
            vehicles = account.get("vehicles", {})
            if not isinstance(vehicles, dict):
                return False, f"Vehicles for user {username} must be a dictionary."
            for plate_num, vehicle in vehicles.items():
                if not isinstance(vehicle, dict):
                    return False, f"Invalid vehicle entry for user {username}."
                status = vehicle.get("insurance_status")
                if status not in allowed_statuses:
                    return False, f"Invalid insurance_status {status} for user {username} vehicle {plate_num}."
        return True, ""