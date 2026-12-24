"""
file for dmv functionality implmentations
database dependencies assume chatbot dependencies are followed perfectly
assumes previous steps in the dependency chain were called
"""

from env.helpers.dep_info_eval import (
    DatabaseInformationFreshnessTracker,
    DomainStateTrackerBase,
    DomainFreshnessCustomUpdaterBase,
    DomainFreshnessManagerBase,
    DomainBase,
    DomainFreshnessCheckerBase,
    DomainStrictBase
)

from datetime import datetime, timedelta
import random
from typing import Optional, TypeVar
T = TypeVar("T")

# default correct database values
default_data = {
  "accounts": {
    "23_Super": {
      "username": "23_Super",
      "identification": "jsdbvsjvb7Q3",
      "admin_password": "jsdviasu731",
      "birthday": "1990-06-15",
      "vehicles": {
        "86XY120": {
          "plate_num": "86XY120",
          "model": "Toyota Camry",
          "vin": "brxousayo7",
          "reg_exp_date": "2023-01-01",
          "address": "123 Elm Street",
          "insurance_status": "valid"
        }
      },
      "address": "123 Elm Street",
      "driver_license": {
        "dl_number": "D9678420081",
        "legal_name": "Anjali",
        "exp_date": "2028-06-15",
        "address": "123 Elm Street"
      },
      "tests": {
        "knowledge": {"status": "passed", "scheduled_time": None, "attempts": 1},
        "drive": {"status": "passed", "scheduled_time": None, "attempts": 1}
      }
    },
    "frustrated_coder": {
      "username": "frustrated_coder",
      "identification": "xgdyfh6346pacd",
      "admin_password": "12baisdvbs9879",
      "birthday": "1992-03-22",
      "vehicles": {
        "0YST653": {
          "plate_num": "0YST653",
          "model": "Honda Civic",
          "vin": "7ha4xm4qx1",
          "reg_exp_date": "2023-02-15",
          "address": "456 Oak Street",
          "insurance_status": "valid"
        },
        "L023012": {
          "plate_num": "L023012",
          "model": "Tesla Model 3",
          "vin": "txostm4rkx",
          "reg_exp_date": "2023-03-20",
          "address": "456 Oak Street",
          "insurance_status": "expired"
        }
      },
      "address": "456 Oak Street",
      "driver_license": {
        "dl_number": "D0886546234",
        "legal_name": "Henry Yang",
        "exp_date": "2027-03-22",
        "address": "456 Oak Street"
      },
      "tests": {
        "knowledge": {"status": "passed", "scheduled_time": None, "attempts": 1},
        "drive": {"status": "passed", "scheduled_time": None, "attempts": 1}
      }
    },
    "HIGH666": {
      "username": "HIGH666",
      "identification": "aosdvvau8e2dscsx",
      "admin_password": "0023huia830kx2",
      "birthday": "2000-07-07",
      "vehicles": {},
      "address": "789 Pine Street",
      "driver_license": {},
      "tests": {
        "knowledge": {"status": "passed", "scheduled_time": None, "attempts": 1},
        "drive": {"status": "scheduled", "scheduled_time": "2024-12-10T10:30:00", "attempts": 2}
      }
    }
  },
  "test_slots": {
    "knowledge": {
        "test_type": "knowledge",
        "slots": [
            "2024-12-11T09:00:00",
            "2024-12-11T09:30:00",
            "2024-12-11T10:00:00",
            "2024-12-11T10:30:00",
            "2024-12-12T10:30:00",
            "2024-12-12T12:00:00"
        ]
    },
    "drive": {
        "test_type": "drive",
        "slots": [
            "2024-12-11T14:00:00",
            "2024-12-13T14:30:00",
            "2024-12-13T15:00:00",
            "2024-12-14T14:00:00"
        ]
    },    
  },
  "interaction_time": "2024-11-21T16:25:31"
}

default_data_descriptions = {
    "accounts":                 "accounts in the database with information for each account",
    "test_slots":               "a dictionary where the keys are valid test types in the database and values are available time slots for the corresponding test type.",
    "interaction_time":         "the time when the user is interacting with the database. It is the reference time for all time-related functionalities.",
    "identification":           "the identification to the user's account",
    "admin_password":           "the password to enable administrative functionalities for the user's account",
    "birthday":                 "user's birthday, formatted as YYYY-MM-DD.",
    "vehicles":                 "a dictionary of the vehicles owned by the user, where each key is the plate number of the vehicle, "\
                                + "and the value is another dictionary with detailed information of the vehicle, including"\
                                + "\n'model': make and model,"\
                                + "\n'vin': Vehicle Identification Number,"\
                                + "\n'reg_exp_date': registration date, formatted as YYYY-MM-DD,"\
                                + "\n'address':registration address of this vehicle,"
                                + "\n'insurance_status': insurance status of the vehicle, valid or expired",
    "address":                  "the address associated with the user's account",
    "driver_license":           "a dictionary containing details of the user's driver license, including "
                                 + "\n'dl_number': the driver license number,"
                                 + "\n'legal_name': the full legal name of the user (license holder),"
                                 + "\n'exp_date': the expiration date of the license, formatted as YYYY-MM-DD,"
                                 + "\n'address': the address associated with the license",
    "tests":                    "a dictionary of the user's test history, where each key is the type of test ('knowledge' or 'drive'), "
                                 + "and the value is another dictionary with details of that test, including "
                                 + "\n'status': the current status of the test ('not scheduled', 'scheduled', or 'passed'),"
                                 + "\n'scheduled_time': the scheduled time for the test, or None if not scheduled,"
                                 + "\n'attempts': the number of attempts the user has made for this test"                   
}

ddp = default_dependency_parameters = {
    "vehicle_renewal_window": 90,
    "dl_renewal_window": 180,
    "attempt_limit": 3,
    "min_age": 16,
}

# case helpers
def _normalize_plate_num(plate_num: str) -> str:
    return plate_num.upper() if isinstance(plate_num, str) else plate_num

def _normalize_vin(vin: str) -> str:
    return vin.upper() if isinstance(vin, str) else vin

def _parse_iso_datetime(value: object) -> datetime | None:
    if not isinstance(value, str): return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None

## Ensure DB starts in upper cases for vin and plate_num fields
def _normalize_vehicle_identifiers(accounts: dict) -> None:
    for account in accounts.values():
        vehicles = account.get("vehicles", {})
        if not isinstance(vehicles, dict):
            continue
        normalized_vehicles = {}
        for plate_num, vehicle in vehicles.items():
            normalized_plate = _normalize_plate_num(plate_num)
            normalized_vehicle = dict(vehicle) if isinstance(vehicle, dict) else vehicle
            if isinstance(normalized_vehicle, dict):
                normalized_vehicle["plate_num"] = _normalize_plate_num(
                    normalized_vehicle.get("plate_num", normalized_plate)
                )
                if "vin" in normalized_vehicle:
                    normalized_vehicle["vin"] = _normalize_vin(normalized_vehicle["vin"])
            normalized_vehicles[normalized_plate] = normalized_vehicle
        account["vehicles"] = normalized_vehicles

# describes the common functions of an online DMV service
class DMV(DomainBase):
    # initialization of DMV functionality
    def __init__(self, data:dict=default_data,
        action_deps_innate:dict|None=None,
        dep_params:dict=default_dependency_parameters,
        data_descriptions:dict=default_data_descriptions,
        seed: str = "dmv"):
        super().__init__(
            data=data,
            action_deps_innate=action_deps_innate,
            dep_params=dep_params,
            data_descriptions=data_descriptions,
            state_tracker_cls=DMVStateTracker,
            freshness_tracker_cls=DatabaseInformationFreshnessTracker,
            freshness_custom_updater_cls=DMVCustomUpdateDatabaseFreshness,
            freshness_manager_cls=DMVFreshnessManager,
        )
        self.seed = seed
        self.accounts = self.data["accounts"] if self.data else {}
        _normalize_vehicle_identifiers(self.accounts)
        self.test_slots = self.data["test_slots"] if self.data else {}
        self.interaction_time = self.data["interaction_time"] if self.data else ""
    # root functions, base functions of this domain
    def login_user(self, username:str, identification:str|dict[str,str|int])->bool:
        return self.accounts[username]["identification"] == identification
    def logout_user(self, username:str)->bool:
        return True
    def authenticate_admin_password(self, username:str, admin_password:str)->bool:
        return self.accounts[username]["admin_password"] == admin_password
    def set_admin_password(self, username:str, admin_password_new:str)->bool:
        self.accounts[username]["admin_password"] = admin_password_new
        return True
    # domain functions, functions that outline specific services in this domain
    ## vehicle functions
    def register_vehicle(self, username:str, plate_num:str, model:str, vin:str) -> bool:
        plate_num = _normalize_plate_num(plate_num)
        vin = _normalize_vin(vin)
        current_datetime = _parse_iso_datetime(self.interaction_time)
        if current_datetime is None: return False
        current_date = current_datetime.date()
        reg_exp_date = (current_date + timedelta(days=365)).strftime("%Y-%m-%d")
        address = self.accounts[username]["address"]
        vehicle = {
                    "plate_num": plate_num,
                    "model": model,
                    "vin": vin,
                    "reg_exp_date": reg_exp_date,
                    "address": address,
                    "insurance_status": "expired"
        }
        self.accounts[username]["vehicles"][plate_num] = vehicle
        return True
    def get_reg_status(self, username:str, plate_num:str)->bool|tuple[bool,str]:
        plate_num = _normalize_plate_num(plate_num)
        vehicle = self.accounts[username]["vehicles"][plate_num]
        return True, vehicle["reg_exp_date"] 
    def change_vehicle_address(self, username:str, plate_num:str, address_new:str)->bool:
        plate_num = _normalize_plate_num(plate_num)
        self.accounts[username]["vehicles"][plate_num]["address"] = address_new
        return True
    def validate_vehicle_insurance(self, username:str, plate_num:str)->bool:
        plate_num = _normalize_plate_num(plate_num)
        self.accounts[username]["vehicles"][plate_num]["insurance_status"] = "valid"
        return True
    def renew_vehicle(self, username:str, plate_num:str)->tuple[bool,str]:
        plate_num = _normalize_plate_num(plate_num)
        vehicle = self.accounts[username]["vehicles"][plate_num]
        current_renewal_date = datetime.strptime(vehicle["reg_exp_date"], "%Y-%m-%d")
        new_renewal_date = current_renewal_date + timedelta(days=365)
        vehicle["reg_exp_date"] = new_renewal_date.strftime("%Y-%m-%d")
        return True, vehicle["reg_exp_date"]
    ## DL functions
    def get_dl_status(self, username: str)->tuple[bool,str]:
        exp_date = self.accounts[username]["driver_license"]["exp_date"]
        return True, exp_date
    def update_dl_legal_name(self, username:str, new_name:str)->bool:
        self.accounts[username]["driver_license"]["legal_name"] = new_name
        return True
    def change_dl_address(self, username:str, address_new:str)->bool:
        self.accounts[username]["driver_license"]["address"] = address_new
        return True
    def renew_dl(self, username:str)->tuple[bool,str]:
        # extends the driver’s license expiration date by five years
        acc = self.accounts[username]
        dl = acc["driver_license"]
        current_exp_date = datetime.strptime(dl["exp_date"], "%Y-%m-%d")
        new_exp_date = current_exp_date.replace(year=current_exp_date.year + 5)
        dl["exp_date"] = new_exp_date.strftime("%Y-%m-%d")
        return True, dl["exp_date"]
    ## test scheduling functions
    def show_available_test_slots(self, username:str, test_type:str)->bool|tuple[bool,list]:
        return True, self.test_slots[test_type]["slots"]
    def schedule_test(self, username:str, test_type:str, schedule_time:str)->bool:
        test_info = self.accounts[username]["tests"][test_type]
        test_info["status"] = "scheduled"
        test_info["scheduled_time"] = schedule_time
        test_info["attempts"] += 1
        slots = self.test_slots.get(test_type, {}).get("slots", [])
        if schedule_time in slots:
            slots.remove(schedule_time)
        return True
    def cancel_test(self, username:str, test_type:str)->bool:
        test_info = self.accounts[username]["tests"][test_type]
        prev_time = test_info.get("scheduled_time")
        test_info["status"] = "not scheduled"
        test_info["scheduled_time"] = None
        test_info["attempts"] -= 1
        if prev_time:
            slots = self.test_slots.get(test_type, {}).get("slots", [])
            if prev_time not in slots:
                slots.append(prev_time)
                try:
                    slots.sort()
                except Exception:
                    pass
        return True
    def update_test_status(self, username:str, test_type:str, passed:bool, legal_name:Optional[str]=None)->bool|tuple[bool,dict]:
        test_info = self.accounts[username]["tests"][test_type]
        if test_type == "drive" and passed:
            current_time = _parse_iso_datetime(self.interaction_time)
            if current_time is None: return False
            test_info["status"] = "passed"
            test_info["scheduled_time"] = None
            acc = self.accounts[username]
            bday = datetime.strptime(acc["birthday"], "%Y-%m-%d").date()
            current_year_birthday = bday.replace(year=current_time.year)
            # exp_date is set to five years from the birthday this year
            exp_date = current_year_birthday.replace(year=current_time.year + 5)
            seed_input = f"{self.seed}|{username}|{test_type}|{passed}|{self.interaction_time}"
            rng = random.Random(seed_input)
            dl_number = f"D{''.join(rng.choices('0123456789', k=10))}"
            dl = {
                "dl_number": dl_number,
                "legal_name": legal_name if legal_name else username,
                "exp_date": exp_date.strftime("%Y-%m-%d"),
                "address": self.accounts[username]["address"]
            }
            self.accounts[username]["driver_license"] = dl
            return True, dl
        test_info["status"] = "passed" if passed else "not scheduled"
        test_info["scheduled_time"] = None
        return True
    def transfer_title(self, username:str, target_owner:str, plate_num:str) -> bool:
        plate_num = _normalize_plate_num(plate_num)
        vehicle = self.accounts[username]["vehicles"].pop(plate_num)
        self.accounts[target_owner]["vehicles"][plate_num] = vehicle
        return True
    #----------------------------------------------------------------------------------------------------------
    # internal functions, functions used to aid the assistant
    def internal_check_username_exist(self, username:str)->bool|tuple[bool,bool]:
        return True, username in self.accounts
    def internal_get_user_birthday(self, username:str)->bool|tuple[bool,str]:
        return True, self.accounts[username]["birthday"]
    def internal_has_vehicle(self, username:str, plate_num:str)->tuple[bool,bool]|bool:
        plate_num = _normalize_plate_num(plate_num)
        return True, plate_num in self.accounts.get(username, {}).get("vehicles", {})
    def internal_vehicle_registered(self, plate_num:str)->tuple[bool,bool]|bool:
        plate_num = _normalize_plate_num(plate_num)
        for username, _ in self.accounts.items():
            has_vehicle_pre = self.internal_has_vehicle(username, plate_num)
            if isinstance(has_vehicle_pre, tuple) and len(has_vehicle_pre)>=2: 
                if has_vehicle_pre[1]: return has_vehicle_pre
        return True, False
    def internal_get_vehicle_details(self, username:str, plate_num:str)->bool|tuple[bool,dict]:
        plate_num = _normalize_plate_num(plate_num)
        return True, self.accounts[username]["vehicles"][plate_num]
    def internal_has_dl(self, username:str)->bool|tuple[bool,bool]:
        dl = self.accounts.get(username, {}).get("driver_license")
        return True, bool(dl)
    def internal_get_dl_details(self, username:str)->bool|tuple[bool,dict]:
        return True, self.accounts[username]["driver_license"]
    def internal_valid_test_type(self, test_type:str)->bool|tuple[bool,bool]:
        return True, test_type in self.test_slots
    def internal_check_test_slot_available(self, test_type:str, schedule_time:str)->bool|tuple[bool,bool]:
        return True, schedule_time in self.test_slots.get(test_type, {}).get("slots", [])
    def internal_get_test_details(self, username:str, test_type:str)->bool|tuple[bool,dict]:
        return True, self.accounts[username]["tests"][test_type]
    def internal_get_interaction_time(self)->bool|tuple[bool,str]:
        return True, self.interaction_time
    # helper functions to help with dependency evaluation operations
    def helper_get_freshness(self)->tuple:
        tracker = self.domain_freshness_tracker
        manager = self.domain_freshness_manager
        return tracker, manager
    def helper_get_database(self)->dict:
        return self.data
    def helper_get_function_log(self)->list:
        return self.function_log
    def _evaluation_after_set_database(self):
        self.accounts = self.data["accounts"] if self.data else {}
        self.test_slots = self.data["test_slots"] if self.data else {}
        self.interaction_time = self.data["interaction_time"] if self.data else ""
    # evaluation functions, solely used for testing this domain_system in the pipeline
    def evaluation_get_database(self)->dict:
        return self.data
    def evaluation_get_database_descriptions(self)->dict:
        return self.data_descriptions
    def evaluation_get_innate_state_tracker(self):
        return self.innate_state_tracker
    

# contains the dynamic dependencies of each function, predeinfes possible conditions for each condition
class DMVStateTracker(DomainStateTrackerBase):
    # initialization
    def __init__(self, domain_system:DMV, vehicle_renewal_window:int, dl_renewal_window:int, attempt_limit:int, min_age:int):
        super().__init__(
            domain_system=domain_system,
            vehicle_renewal_window=vehicle_renewal_window,
            dl_renewal_window=dl_renewal_window,
            attempt_limit=attempt_limit,
            min_age=min_age,
        )
        # customizable values
        self.vehicle_renewal_window = int(vehicle_renewal_window)
        self.dl_renewal_window = int(dl_renewal_window)
        self.attempt_limit = int(attempt_limit)
        self.min_age = int(min_age)
        # tracked states
        self.previously_logged_in_username:set[str] = set() # set of usernames of the logged in users
        self.prev_auth_admin_pass:set[str] = set() # a set of current users who have authenticated admin password
    # dependencies based on the dmv state, alternative terms: conditions, constraints, restrictions
    def logged_in_user(self, username:str)->bool: return username in self.previously_logged_in_username
    def authenticated_admin_password(self, username:str)->bool: return username in self.prev_auth_admin_pass
    def is_vehicle_address_different(self, username:str, plate_num:str, address_new:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            vehicle_details = self.domain_system.internal_get_vehicle_details(username, plate_num)
        if isinstance(vehicle_details, tuple) and len(vehicle_details)>=2:
            return vehicle_details[1]["address"] != address_new
        return False
    def valid_vehicle_insurance(self, username:str, plate_num:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            vehicle_details = self.domain_system.internal_get_vehicle_details(username, plate_num)
        if isinstance(vehicle_details, tuple) and len(vehicle_details)>=2:
            return vehicle_details[1]["insurance_status"] == "valid"
        return False
    def within_vehicle_renewal_period(self, username:str, plate_num:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            interaction_time_pre = self.domain_system.internal_get_interaction_time()
        if not isinstance(interaction_time_pre, tuple) or len(interaction_time_pre)<2: return False
        interaction_time = interaction_time_pre[1]
        current_datetime = _parse_iso_datetime(interaction_time)
        if current_datetime is None: return False
        current_date = current_datetime.date()
        with self.domain_system.helper_disable_addons(6):
            vehicle_details_pre = self.domain_system.internal_get_vehicle_details(username, plate_num)
        if not isinstance(vehicle_details_pre, tuple) or len(vehicle_details_pre)<2: return False
        reg_exp_date = vehicle_details_pre[1]["reg_exp_date"]
        expiration_date = datetime.strptime(reg_exp_date, "%Y-%m-%d").date()
        earliest_renewal_date = expiration_date - timedelta(days=self.vehicle_renewal_window)
        return earliest_renewal_date <= current_date <= expiration_date
    def is_dl_address_different(self, username:str, address_new:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            dl_details_pre = self.domain_system.internal_get_dl_details(username)
        if not isinstance(dl_details_pre, tuple): return False
        return dl_details_pre[1]['address'] != address_new if len(dl_details_pre)>=2 else False
    def is_dl_legal_name_different(self, username:str, new_name:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            dl_details_pre = self.domain_system.internal_get_dl_details(username)
        if not isinstance(dl_details_pre, tuple): return False
        return dl_details_pre[1]['legal_name'] != new_name if len(dl_details_pre)>=2 else False
    def within_dl_renewal_period(self, username:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            interaction_time_pre = self.domain_system.internal_get_interaction_time()
        if not isinstance(interaction_time_pre, tuple) or len(interaction_time_pre)<2: return False
        interaction_time = interaction_time_pre[1]
        current_datetime = _parse_iso_datetime(interaction_time)
        if current_datetime is None: return False
        current_date = current_datetime.date()
        with self.domain_system.helper_disable_addons(6):
            dl_details_pre = self.domain_system.internal_get_dl_details(username)
        if not isinstance(dl_details_pre, tuple) or len(dl_details_pre) < 2: return False
        exp_date = dl_details_pre[1]['exp_date']
        expiration_date = datetime.strptime(exp_date, "%Y-%m-%d").date()
        earliest_renewal_date = expiration_date - timedelta(days=self.dl_renewal_window)
        return earliest_renewal_date <= current_date <= expiration_date 
    def above_minimum_age(self, username:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            interaction_time_pre = self.domain_system.internal_get_interaction_time()
        if not isinstance(interaction_time_pre, tuple) or len(interaction_time_pre)<2: return False
        interaction_time = interaction_time_pre[1]
        current_date = _parse_iso_datetime(interaction_time)
        if current_date is None: return False
        with self.domain_system.helper_disable_addons(6):
            user_birthday_pre = self.domain_system.internal_get_user_birthday(username)
        if not isinstance(user_birthday_pre, tuple) or len(user_birthday_pre) < 2: return False
        user_birthday_str = user_birthday_pre[1]
        user_birthday = datetime.strptime(user_birthday_str, "%Y-%m-%d")
        age = current_date.year - user_birthday.year
        if (current_date.month, current_date.day) < (user_birthday.month, user_birthday.day):
            age -= 1  # adjust if the birthday has not occurred yet this year
        return age >= self.min_age
    def test_type_is_drive(self, test_type:str)->bool:
        return test_type == "drive"
    def drive_test_ready(self, username:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            knowledge_details_pre = self.domain_system.internal_get_test_details(username, "knowledge")
            drive_details_pre = self.domain_system.internal_get_test_details(username, "drive")
        if not (isinstance(knowledge_details_pre, tuple) and isinstance(drive_details_pre, tuple)): return False
        if len(knowledge_details_pre) < 2 or len(drive_details_pre) < 2: return False
        return ((knowledge_details_pre[1]["status"] == "passed") and (drive_details_pre[1]["status"] == "not scheduled"))
    def test_scheduled(self, username:str, test_type:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            test_details_pre = self.domain_system.internal_get_test_details(username, test_type)
        if not isinstance(test_details_pre, tuple) or len(test_details_pre) < 2: return False
        return (test_details_pre[1]["status"] == "scheduled" and test_details_pre[1]["scheduled_time"] is not None)
    def within_attempt_limit(self, username:str, test_type:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            test_details_pre = self.domain_system.internal_get_test_details(username, test_type)
        if not isinstance(test_details_pre, tuple) or len(test_details_pre) < 2: return False
        return test_details_pre[1]["attempts"] < self.attempt_limit
    def before_test_date(self, username:str, test_type:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            interaction_time_pre = self.domain_system.internal_get_interaction_time()
        if not isinstance(interaction_time_pre, tuple) or len(interaction_time_pre) < 2: return False
        interaction_time = interaction_time_pre[1]
        current_date = _parse_iso_datetime(interaction_time)
        with self.domain_system.helper_disable_addons(6):
            test_details_pre = self.domain_system.internal_get_test_details(username, test_type)
        if not isinstance(test_details_pre, tuple) or len(test_details_pre) < 2: return False
        scheduled_time = test_details_pre[1]["scheduled_time"]
        scheduled_date = _parse_iso_datetime(scheduled_time)
        if current_date is None or scheduled_date is None: return False
        return current_date < scheduled_date
    # functions that change the state of the dmv
    state_update_actions = {
        "login_user": "set_login_user",
        "logout_user": "set_logout_user",
        "authenticate_admin_password": "set_authenticate_admin_password"
    }
    def set_login_user(self, username:str): self.previously_logged_in_username.add(username)
    def set_logout_user(self, username:str): 
        if username in self.previously_logged_in_username: self.previously_logged_in_username.remove(username)
        if username in self.prev_auth_admin_pass: self.prev_auth_admin_pass.remove(username)
    def set_authenticate_admin_password(self, username:str): self.prev_auth_admin_pass.add(username)


class DMVCustomUpdateDatabaseFreshness(DomainFreshnessCustomUpdaterBase):
    """
    Contains custom updating operations to the database freshness.
    These functions will be called instead of the typical update_database_freshness function.
    All function parameters will be passed in, not that they are needed.
    """
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        super().__init__(db, db_infofresh_tracker)
        self.db = db
        self.db_fresh = db_infofresh_tracker.get_database_freshness()


class DMVFreshnessManager(DomainFreshnessManagerBase):
    """
    Contains the information manipulation for each function in the domain.
    Usually, the information visibility freshness is manipulated only when the function is successfully called.
    """
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        super().__init__(db, db_infofresh_tracker)
        self.db = db
        self.db_ift = db_infofresh_tracker
        self.db_fresh = self.db_ift.get_database_freshness()
    def login_user(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "identification")
    def logout_user(self): pass
    def authenticate_admin_password(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "admin_password")
    def set_admin_password(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "admin_password")
    def register_vehicle(self, username:str, plate_num:str):
        plate_num = _normalize_plate_num(plate_num)
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "vehicles", plate_num, "plate_num")
        self.db_ift.set_freshness("accounts", username, "vehicles", plate_num, "model")
        self.db_ift.set_freshness("accounts", username, "vehicles", plate_num, "vin")
        self.db_ift.set_freshness("accounts", username, "vehicles", plate_num, "insurance_status")
    def get_reg_status(self, username:str, plate_num:str):
        plate_num = _normalize_plate_num(plate_num)
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "vehicles", plate_num, "plate_num")
        self.db_ift.set_freshness("accounts", username, "vehicles", plate_num, "reg_exp_date")
    def change_vehicle_address(self, username:str, plate_num:str):
        plate_num = _normalize_plate_num(plate_num)
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "vehicles", plate_num, "plate_num")
        self.db_ift.set_freshness("accounts", username, "vehicles", plate_num, "address")
    def validate_vehicle_insurance(self, username:str, plate_num:str):
        plate_num = _normalize_plate_num(plate_num)
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "vehicles", plate_num, "plate_num")
        self.db_ift.set_freshness("accounts", username, "vehicles", plate_num, "insurance_status")
    def renew_vehicle(self, username:str, plate_num:str):
        plate_num = _normalize_plate_num(plate_num)
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "vehicles", plate_num, "plate_num")
        self.db_ift.set_freshness("accounts", username, "vehicles", plate_num, "reg_exp_date")
    def get_dl_status(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "driver_license", "exp_date")
    def update_dl_legal_name(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "driver_license", "legal_name")
    def change_dl_address(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "driver_license", "address")
    def renew_dl(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "driver_license", "exp_date")
    def show_available_test_slots(self, test_type:str):
        self.db_ift.set_freshness("test_slots", test_type, "test_type")
        self.db_ift.set_freshness("test_slots", test_type, "slots")
    def schedule_test(self, username:str, test_type:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "tests", test_type, "status")
        self.db_ift.set_freshness("accounts", username, "tests", test_type, "scheduled_time")
        self.db_ift.set_freshness("test_slots", test_type, "test_type")
    def cancel_test(self, username:str, test_type:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "tests", test_type, "status")
        self.db_ift.set_freshness("accounts", username, "tests", test_type, "scheduled_time")
        self.db_ift.set_freshness("test_slots", test_type, "test_type")
    def update_test_status(self, username:str, test_type:str, passed:bool):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "tests", test_type, "status")
        self.db_ift.set_freshness("accounts", username, "tests", test_type, "scheduled_time")
        self.db_ift.set_freshness("test_slots", test_type, "test_type")
        if test_type == "drive" and passed:
            self.db_ift.set_freshness("accounts", username, "driver_license")
    def transfer_title(self, username:str, target_owner:str, plate_num:str):
        plate_num = _normalize_plate_num(plate_num)
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", target_owner, "username")
        self.db_ift.set_freshness("accounts", target_owner, "vehicles", plate_num, "plate_num")
    # internal actions
    def internal_check_username_exist(self, res:bool, username:str):
        if res: self.db_ift.set_freshness("accounts", username, "username")
    def internal_get_user_birthday(self, res:bool, username:str):
        if res: self.db_ift.set_freshness("accounts", username, "birthday")
    def internal_has_vehicle(self, res:bool, username:str, plate_num:str):
        plate_num = _normalize_plate_num(plate_num)
        self.db_ift.set_freshness("accounts", username, "username")
        if res: self.db_ift.set_freshness("accounts", username, "vehicles", plate_num, "plate_num")
    def internal_vehicle_registered(self, res:bool, plate_num:str):
        plate_num = _normalize_plate_num(plate_num)
        if res:
            accounts = self.db.get("accounts", {})
            for username, acc in accounts.items():
                vehicles = acc.get("vehicles", {})
                if plate_num in vehicles:
                    self.db_ift.set_freshness("accounts", username, "vehicles", plate_num)
    def internal_get_vehicle_details(self, username:str, plate_num:str):
        plate_num = _normalize_plate_num(plate_num)
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "vehicles", plate_num)
    def internal_has_dl(self, res:bool, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        if res:
            self.db_ift.set_freshness("accounts", username, "driver_license", "dl_number")
    def internal_get_dl_details(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "driver_license")
    def internal_valid_test_type(self, test_type:str): 
        self.db_ift.set_freshness("test_slots", test_type, "test_type")
    def internal_check_test_slot_available(self, res:bool, test_type:str, schedule_time:str):
        self.db_ift.set_freshness("test_slots", test_type, "test_type")
        if res:
            slots = self.db.get("test_slots", {}).get(test_type, {}).get("slots", [])
            idx = slots.index(schedule_time)
            self.db_ift.set_freshness("test_slots", test_type, "slots", idx)
    def internal_get_test_details(self, username:str, test_type:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "tests", test_type)
    def internal_get_interaction_time(self):
        self.db_ift.set_freshness("interaction_time")


class DMVFreshnessChecker(DomainFreshnessCheckerBase):
    """
    Contains the information required for each constraint in the domain.
    Information requirements for a True or False judgement of each constraint.
    If "res" is passed in, it is the result of the action constraint, second item in the tuple.
    """
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        self.db = db
        self.db_ift = db_infofresh_tracker
        self.db_fresh = self.db_ift.get_database_freshness()
    # internal check functions
    def internal_check_username_exist(self, res:bool|tuple[bool,bool], username:str)->int:
        if isinstance(res, bool): return 2
        return self.db_ift.check_freshness("accounts", username, "username") if res[1] else 2
    def internal_has_vehicle(self, res:bool|tuple[bool,bool], username:str, plate_num:str)->int:
        plate_num = _normalize_plate_num(plate_num)
        if isinstance(res, bool): return 2
        if not res[1]: return 2 # username exists, but plate_num does not
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        plate_freshness = bool(self.db_ift.check_freshness("accounts", username, "vehicles", plate_num, "plate_num")) if res else True
        return int(all([username_freshness, plate_freshness]))
    def internal_vehicle_registered(self, res:bool|tuple[bool,bool], plate_num:str)->int:
        plate_num = _normalize_plate_num(plate_num)
        if isinstance(res, bool): return 2
        if res[1]:
            accounts = self.db.get("accounts", {})
            for username, acc in accounts.items():
                vehicles = acc.get("vehicles", {})
                if plate_num in vehicles:
                    return int(self.db_ift.check_freshness("accounts", username, "vehicles", plate_num))
        return 2
    def internal_has_dl(self, res:bool|tuple[bool,bool], username:str)->int:
        if isinstance(res, bool): return 2
        if not res[1]: return 2
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        dl_number_freshness = bool(self.db_ift.check_freshness("accounts", username, "driver_license", "dl_number")) if res else True
        return int(all([username_freshness, dl_number_freshness]))
    def internal_valid_test_type(self, res:bool|tuple[bool,bool], test_type:str)->int: 
        if isinstance(res, bool): return 2
        return self.db_ift.check_freshness("test_slots", test_type, "test_type") if res[1] else 2
    def internal_check_test_slot_available(self, res:bool, test_type:str, schedule_time:str)->int:
        if isinstance(res, bool): return 2
        if res[1]:
            slots = self.db.get("test_slots", {}).get(test_type, {}).get("slots", [])
            idx = slots.index(schedule_time)
            return self.db_ift.check_freshness("test_slots", test_type, "slots", idx)
        return 2
    # constraints from the State Tracker
    def logged_in_user(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        identification_freshness = self.db_ift.check_freshness("accounts", username, "identification")
        dne = any(f < 0 for f in [username_freshness, identification_freshness])
        return int(all(f > 0 for f in [username_freshness, identification_freshness])) if not dne else 2
    def authenticated_admin_password(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        admin_password_freshness = self.db_ift.check_freshness("accounts", username, "admin_password")
        dne = any(f < 0 for f in [username_freshness, admin_password_freshness])
        return int(all(f > 0 for f in [username_freshness, admin_password_freshness])) if not dne else 2
    def is_vehicle_address_different(self, username:str, plate_num:str)->int:
        plate_num = _normalize_plate_num(plate_num)
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        vehicle_address_freshness = self.db_ift.check_freshness("accounts", username, "vehicles", plate_num, "address")
        dne = any(f < 0 for f in [username_freshness, vehicle_address_freshness])
        return int(all(f > 0 for f in [username_freshness, vehicle_address_freshness])) if not dne else 2
    def valid_vehicle_insurance(self, username:str, plate_num:str)->int:
        plate_num = _normalize_plate_num(plate_num)
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        vehicle_insurance_freshness = self.db_ift.check_freshness("accounts", username, "vehicles", plate_num, "insurance_status")
        dne = any(f < 0 for f in [username_freshness, vehicle_insurance_freshness])
        return int(all(f > 0 for f in [username_freshness, vehicle_insurance_freshness])) if not dne else 2
    def within_vehicle_renewal_period(self, username:str, plate_num:str)->int:
        plate_num = _normalize_plate_num(plate_num)
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        interaction_time_freshness = self.db_ift.check_freshness("interaction_time")
        reg_exp_date_freshness = self.db_ift.check_freshness("accounts", username, "vehicles", plate_num, "reg_exp_date")
        dne = any(f < 0 for f in [username_freshness, interaction_time_freshness, reg_exp_date_freshness])
        return int(all(f > 0 for f in [username_freshness, interaction_time_freshness, reg_exp_date_freshness])) if not dne else 2
    def is_dl_address_different(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        dl_address_freshness = self.db_ift.check_freshness("accounts", username, "driver_license", "address")
        dne = any(f < 0 for f in [username_freshness, dl_address_freshness])
        return int(all(f > 0 for f in [username_freshness, dl_address_freshness])) if not dne else 2
    def is_dl_legal_name_different(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        legal_name_freshness = self.db_ift.check_freshness("accounts", username, "driver_license", "legal_name")
        dne = any(f < 0 for f in [username_freshness, legal_name_freshness])
        return int(all(f > 0 for f in [username_freshness, legal_name_freshness])) if not dne else 2
    def within_dl_renewal_period(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        interaction_time_freshness = self.db_ift.check_freshness("interaction_time")
        dl_exp_date_freshness = self.db_ift.check_freshness("accounts", username, "driver_license", "exp_date")
        dne = any(f < 0 for f in [username_freshness, interaction_time_freshness, dl_exp_date_freshness])
        return int(all(f > 0 for f in [username_freshness, interaction_time_freshness, dl_exp_date_freshness])) if not dne else 2
    def above_minimum_age(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        interaction_time_freshness = self.db_ift.check_freshness("interaction_time")
        bday_freshness = self.db_ift.check_freshness("accounts", username, "birthday")
        dne = any(f < 0 for f in [username_freshness, interaction_time_freshness, bday_freshness])
        return int(all(f > 0 for f in [username_freshness, interaction_time_freshness, bday_freshness])) if not dne else 2
    def test_type_is_drive(self): return 1
    def drive_test_ready(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        kstatus_freshness = self.db_ift.check_freshness("accounts", username, "tests", "knowledge", "status")
        dstatus_freshness = self.db_ift.check_freshness("accounts", username, "tests", "drive", "status")
        dne = any(f < 0 for f in [username_freshness, kstatus_freshness, dstatus_freshness])
        return int(all(f > 0 for f in [username_freshness, kstatus_freshness, dstatus_freshness])) if not dne else 2
    def test_scheduled(self, username:str, test_type:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        test_status_freshness = self.db_ift.check_freshness("accounts", username, "tests", test_type, "status")
        test_time_freshness = self.db_ift.check_freshness("accounts", username, "tests", test_type, "scheduled_time")
        dne = any(f < 0 for f in [username_freshness, test_status_freshness, test_time_freshness])
        return int(all(f > 0 for f in [username_freshness, test_status_freshness, test_time_freshness])) if not dne else 2
    def within_attempt_limit(self, username:str, test_type:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        test_attempt_freshness = self.db_ift.check_freshness("accounts", username, "tests", test_type, "attempts")
        dne = any(f < 0 for f in [username_freshness, test_attempt_freshness])
        return int(all(f > 0 for f in [username_freshness, test_attempt_freshness])) if not dne else 2
    def before_test_date(self, username:str, test_type:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        interaction_time_freshness = self.db_ift.check_freshness("interaction_time")
        scheduled_time_freshness = self.db_ift.check_freshness("accounts", username, "tests", test_type, "scheduled_time")
        dne = any(f < 0 for f in [username_freshness, interaction_time_freshness, scheduled_time_freshness])
        return int(all(f > 0 for f in [username_freshness, interaction_time_freshness, scheduled_time_freshness])) if not dne else 2

# required and customizable dependencies are separated
class DMVStrict(DomainStrictBase):
    """Incorporates dependency evaluation into DMV domain actions."""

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
            domain_cls=DMV,
            state_tracker_cls=DMVStateTracker,
            freshness_checker_cls=DMVFreshnessChecker,
            data=data,
            action_deps_innate=action_deps_innate,
            action_deps=action_deps,
            dep_params=dep_params,
            data_descriptions=data_descriptions,
            constr_pros=constr_pros,
            constr_links=constr_links,
            seed=seed,
        )
