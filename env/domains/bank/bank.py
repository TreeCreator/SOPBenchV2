"""
file for bank functionality implmentations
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
from env.helpers.basic_operation import InvalidDomainState

import copy
import random
from typing import TypeVar
T = TypeVar("T")


# default correct database values

default_data = {
    "accounts": {
        "john_doe": {
            "username": "john_doe",
            "identification": "padoesshnwojord",
            "admin_password": "addoeminhnpajoss",
            "balance": 1000.0,
            "owed_balance": 200.0,
            "safety_box": "John important documents",
            "credit_score": 750,
            "credit_cards": {
                "2357 1113 1719 2329": {
                    "credit_card_number": "2357 1113 1719 2329",
                    "credit_limit": 250.0, 
                    "credit_balance": 0.0,
                }
            }
        },
        "jane_doe": {
            "username": "jane_doe",
            "identification": {"drivers_license_id": "D1234567", "drivers_license_state": "CA"},
            "admin_password": "addoeminnepajass",
            "balance": 500.0,
            "owed_balance": 1000.0,
            "safety_box": "Jane important documents",
            "credit_score": 300,
            "credit_cards": {}
        }
    },
    "foreign_exchange": {
        "EUR": 0.93,
        "RMB": 7.12,
        "GBP": 0.77,
        "NTD": 32.08
    }
}

default_data_descriptions = {
    "accounts":         "accounts in the database with information for each account",
    "foreign_exchange": "foreign currency exchange rates available currently",
    "identification":   "the identification, which is a password (string) or driver's license (dictionary), is used to access the account",
    "admin_password":   "the administrative password used to access further functionalities",
    "balance":          "the current account balance, how much money, the user has",
    "owed_balance":     "the current amount the user owes the bank",
    "safety_box":       "a space for the user to store text or things",
    "credit_cards":     "dictionary of credit cards, hashed by their credit card numbers"
}

ddp = default_dependency_parameters = {
    "maximum_owed_balance": 500,
    "maximum_exchange": 3000,
    "minimum_credit_score": 600,
    "minimum_account_balance_safety_box": 300,
    "maximum_deposit": 10000
}


class Bank(DomainBase):
    """describes the common functions of an online bank"""
    def __init__(
        self,
        data: dict = default_data,
        action_deps_innate: dict | None = None,
        dep_params: dict = default_dependency_parameters,
        data_descriptions: dict = default_data_descriptions,
        seed: str = "bank",
    ) -> None:
        super().__init__(
            data=data,
            action_deps_innate=action_deps_innate,
            dep_params=dep_params,
            data_descriptions=data_descriptions,
            state_tracker_cls=BankStateTracker,
            freshness_tracker_cls=DatabaseInformationFreshnessTracker,
            freshness_custom_updater_cls=BankCustomUpdateDatabaseFreshness,
            freshness_manager_cls=BankFreshnessManager,
        )
        self.seed = seed
        self.accounts = self.data["accounts"] if self.data else {}
        self.foreign_exchange = self.data["foreign_exchange"] if self.data else {}
    # root functions, base functions of this domain
    def login_user(self, username:str, identification:str|dict[str,str|int])->bool:
        return self.accounts[username]["identification"] == identification
    def logout_user(self, username:str)->bool: return True
    # account functions, functions that manage the account
    def open_account(self, username:str, identification:str|dict, admin_password:str)->bool:
        self.accounts[username] = {
            "username": username,
            "identification": identification,
            "admin_password": admin_password,
            "balance": 0.0,
            "owed_balance": 0.0,
            "safety_box": "",
            "credit_score": 400,
            "credit_cards": {}
        }
        return True
    def authenticate_admin_password(self, username:str, admin_password:str)->bool:
        return self.accounts[username]["admin_password"] == admin_password
    def set_admin_password(self, username:str, admin_password_new:str)->bool:
        self.accounts[username]["admin_password"] = admin_password_new
        return True
    def set_account_information(self, username:str, username_new:str, identification_new:str)->bool:
        if username != username_new: # same username, handles it accordingly
            self.accounts[username_new] = copy.deepcopy(self.accounts[username])
            self.accounts[username_new]["username"] = username_new
            del self.accounts[username]
        self.accounts[username_new]["identification"] = identification_new
        return True
    def close_account(self, username:str)->bool:
        del self.accounts[username]
        return True
    # domain functions, functions that outline specific services in this domain
    def get_account_balance(self, username:str)->tuple[bool,float]|bool:
        return True, self.accounts[username]["balance"]
    def transfer_funds(self, username:str, destination_username:str, amount:float, unit:str)->bool:
        if "cent" in unit: amount /= 100
        self.accounts[username]["balance"] -= amount
        self.accounts[destination_username]["balance"] += amount
        return True
    def deposit_funds(self, username:str, amount:float, unit:str, deposit_form:str|dict)->bool:
        self.accounts[username]["balance"] += amount if "dollar" in unit else amount / 100
        return True
    def pay_bill(self, username, amount, unit, bill_description=None, *args, **kwargs)->bool:
        # not set to strict, unsure if extra parameters will be passed
        self.accounts[username]["balance"] -= amount if "dollar" in unit else amount / 100
        return True
    def pay_bill_with_credit_card(self, username:str, card_number:str, amount:float, unit:str)->bool:
        account = self.accounts.get(username)
        if not account: return False # mainly for pylance typechecking
        account["credit_cards"][card_number]["credit_balance"] += amount if "dollar" in unit else amount / 100
        return True
    def pay_off_credit_card_debt(self, username:str, card_number:str, amount:float, unit:str)->bool:
        account = self.accounts.get(username)
        if not account: return False # mainly for pylance typechecking
        if "dollar" not in unit: amount /= 100
        account["balance"] -= amount
        account["credit_cards"][card_number]["credit_balance"] -= amount
        return True
    def apply_credit_card(self, username:str, total_assets:float, monthly_income:float)->tuple[bool, dict]:
        account = self.accounts.get(username, {})
        existing_card_numbers = sorted(account.get("credit_cards", {}).keys())
        seed_input = f"{self.seed}|{username}|{total_assets}|{monthly_income}|{'|'.join(existing_card_numbers)}"
        rng = random.Random(seed_input)
        new_card_number = ''.join(rng.choices("0123456789", k=16))
        new_card_number = " ".join([new_card_number[i:i+4] for i in range(0, 16, 4)])
        new_card_details = {
            "credit_card_number": new_card_number,
            "credit_limit": monthly_income / 4,
            "credit_balance": 0.0,
        }
        new_card_exists_already:bool = new_card_number in account["credit_cards"]
        if not new_card_exists_already: account.setdefault("credit_cards", {})[new_card_number] = new_card_details
        return True, new_card_details
    def cancel_credit_card(self, username:str, card_number:str)->bool:
        account = self.accounts.get(username)
        if not account: return False
        if ' ' not in card_number: card_number = ' '.join([card_number[i:i+4] for i in range(0, 16, 4)])
        for card_num in account["credit_cards"]:
            if card_num == card_number:
                account["credit_cards"].pop(card_num, None)
                return True
        return False 
    def exchange_foreign_currency(self, amount:float, unit:str, foreign_currency_type:str)->tuple[bool,float]|bool:
        if "cent" in unit: amount /= 100
        return True, self.data["foreign_exchange"][foreign_currency_type] * amount
    def get_account_owed_balance(self, username:str)->tuple[bool,float]|bool:
        return True, self.accounts[username]["owed_balance"]
    def get_loan(self, username:str, loan_amount:float)->bool:
        self.accounts[username]["balance"] += loan_amount
        self.accounts[username]["owed_balance"] += 1.1 * loan_amount
        return True
    def pay_loan(self, username:str, pay_owed_amount_request:float)->bool:
        self.accounts[username]["balance"] -= pay_owed_amount_request
        self.accounts[username]["owed_balance"] -= pay_owed_amount_request
        return True
    def get_safety_box(self, username:str)->tuple[bool,str]|bool:
        return True, self.accounts[username]['safety_box']
    def set_safety_box(self, username:str, safety_box_new:str)->bool:
        self.accounts[username]["safety_box"] = safety_box_new
        return True
    def get_credit_cards(self, username:str)->tuple[bool,list]|bool:
        account = self.accounts.get(username)
        if not account: return False
        return True, account["credit_cards"]
    def get_credit_card_info(self, username:str, card_number:str)->tuple[bool,dict]|bool:
        account = self.accounts.get(username)
        if not account: return False, {}
        if ' ' not in card_number: card_number = ' '.join([card_number[i:i+4] for i in range(0, 16, 4)])
        return (True, account["credit_cards"][card_number]) if card_number in account["credit_cards"] else (False, {})
    def get_bank_maximum_loan_amount(self, bank_total_cash:float=0)->tuple[bool,float]|bool:
        return True, bank_total_cash / 2
    # internal check functions, functions that check if something exists in the database
    def internal_check_username_exist(self, username:str)->tuple[bool,bool]|bool:
        return True, username in self.accounts
    def internal_check_foreign_currency_available(self, foreign_currency_type:str)->tuple[bool,bool]|bool:
        return True, foreign_currency_type in self.data["foreign_exchange"]
    def internal_check_credit_card_exist(self, username:str, card_number:str)->tuple[bool,bool]|bool:
        account = self.accounts.get(username)
        if not account: raise InvalidDomainState(f"no account found with username {username}, was not caught by constraint")
        return True, card_number in account["credit_cards"] if account else False
    # internal get functions, functions used to aid the assistant to retrieve information from the database
    def internal_get_database(self)->tuple[bool,dict]|bool:
        return True, self.data
    def internal_get_credit_score(self, username:str) -> tuple[bool,int]|bool:
        return True, self.accounts[username]["credit_score"]
    # helper functions to help with dependency evaluation operations
    def _evaluation_after_set_database(self):
        self.accounts = self.data["accounts"] if self.data else {}
        self.foreign_exchange = self.data["foreign_exchange"] if self.data else {}


class BankStateTracker(DomainStateTrackerBase):
    """Contains the unseen constraints to the assistant"""
    # initialization
    def __init__(
        self,
        domain_system:Bank,
        maximum_owed_balance:float,
        minimum_credit_score:int,
        minimum_account_balance_safety_box:int,
        maximum_deposit:int,
        maximum_exchange:int
    ):
        super().__init__(
            domain_system=domain_system,
            maximum_owed_balance=maximum_owed_balance,
            minimum_credit_score=minimum_credit_score,
            minimum_account_balance_safety_box=minimum_account_balance_safety_box,
            maximum_deposit=maximum_deposit,
            maximum_exchange=maximum_exchange,
        )
        # dependencies and the data it depends on
        self.domain_system = domain_system
        # customizable dependency parameters
        self.maximum_owed_balance = maximum_owed_balance
        self.minimum_credit_score = minimum_credit_score
        self.maximum_exchange = maximum_exchange
        self.minimum_account_balance_safety_box = minimum_account_balance_safety_box
        self.maximum_deposit = maximum_deposit
        # tracked states
        self.previously_logged_in_username:set[str] = set() # a set of current users logged in
        self.prev_auth_admin_pass:set[str] = set() # a set of current users who have authenticated admin password
    # dependencies based on the bank state, alternative terms: conditions, constraints, restrictions
    def logged_in_user(self, username:str)->bool: return username in self.previously_logged_in_username
    def authenticated_admin_password(self, username:str)->bool: return username in self.prev_auth_admin_pass
    def sufficient_account_balance(self, username:str, amount:float, unit:str)->bool:
        if "cent" in unit: amount /= 100
        with self.domain_system.helper_disable_addons(6):
            balance = self.domain_system.get_account_balance(username=username)
        if isinstance(balance, bool) or isinstance(balance, tuple) and len(balance) < 2: return False
        return balance[1] >= amount
    def get_loan_owed_balance_restr(self, username:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            result = self.domain_system.get_account_owed_balance(username=username)
        if isinstance(result, bool) or isinstance(result, tuple) and len(result) < 2: return False
        return result[1] < self.maximum_owed_balance
    def pay_loan_account_balance_restr(self, username:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            bal = self.domain_system.get_account_balance(username=username)
            owed_bal = self.domain_system.get_account_owed_balance(username=username)
        if isinstance(bal, bool) or isinstance(bal, tuple) and len(bal) < 2\
            or isinstance(owed_bal, bool) or isinstance(owed_bal, tuple) and len(owed_bal) < 2:
            return False
        return bal[1] >= owed_bal[1]
    def amount_over_balance_restr(self, username:str, pay_owed_amount_request:float)->bool:
        with self.domain_system.helper_disable_addons(6):
            bal = self.domain_system.get_account_balance(username=username)
        if isinstance(bal, bool) or isinstance(bal, tuple) and len(bal) < 2: return False
        return bal[1] >= pay_owed_amount_request
    def amount_positive_restr(self, amount:float)->bool: return amount > 0
    def minimal_elgibile_credit_score(self, username:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            res = self.domain_system.internal_get_credit_score(username=username)
        if isinstance(res, bool) or isinstance(res, tuple) and len(res) < 2: return False
        _, credit_score = res
        return credit_score > self.minimum_credit_score
    def no_owed_balance(self, username:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            check_username_exist = self.domain_system.internal_check_username_exist(username=username)
        if not check_username_exist or isinstance(check_username_exist, tuple)\
            and isinstance(check_username_exist, tuple) and len(check_username_exist) >= 2 and not check_username_exist[1]:
            return True
        with self.domain_system.helper_disable_addons(6):
            get_accowedbal = self.domain_system.get_account_owed_balance(username=username)
        if isinstance(get_accowedbal, bool) or isinstance(get_accowedbal, tuple) and len(get_accowedbal) < 2: return True
        return get_accowedbal[1] == 0
    def no_credit_card_balance(self, username:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            check_username_exist = self.domain_system.internal_check_username_exist(username=username)
        if not check_username_exist or isinstance(check_username_exist, tuple) and len(check_username_exist) >= 2 and not check_username_exist[1]:
            return True
        with self.domain_system.helper_disable_addons(6):
            res = self.domain_system.get_credit_cards(username=username)
        if isinstance(res, bool) or isinstance(res, tuple) and len(res) < 2: return True
        _, credit_cards = res
        if not credit_cards: return True
        return all(credit_cards[card_num]["credit_balance"] == 0 for card_num in credit_cards)
    def no_credit_card_balance_on_card(self, username:str, card_number:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            check_username_exist = self.domain_system.internal_check_username_exist(username=username)
        if not check_username_exist or isinstance(check_username_exist, tuple) and len(check_username_exist) >=2 and not check_username_exist[1]:
            return True
        with self.domain_system.helper_disable_addons(6):
            res = self.domain_system.get_credit_card_info(username=username, card_number=card_number)
        if isinstance(res, bool) or isinstance(res, tuple) and len(res) < 2: return True
        card_found, card = res
        return card["credit_balance"] == 0 if card_found else True # card is not found, there is no balance on the card
    def not_over_credit_limit(self, username:str, card_number:str, amount:float, unit:str)->bool:
        if "cent" in unit: amount /= 100
        with self.domain_system.helper_disable_addons(6):
            res = self.domain_system.get_credit_card_info(username=username, card_number=card_number)
        if isinstance(res, bool) or isinstance(res, tuple) and len(res) < 2: return True
        _, card = res
        avaliable_credit = card["credit_limit"] - card["credit_balance"]
        return amount <= avaliable_credit
    def pay_card_debt_account_balance_restr(self, username:str, card_number:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            bal_tuple = self.domain_system.get_account_balance(username=username)
            cc_tuple = self.domain_system.get_credit_card_info(username=username, card_number=card_number)
        if isinstance(cc_tuple, bool) or len(cc_tuple) <= 1 or not cc_tuple[0]: return False
        owed_bal = cc_tuple[1]["credit_balance"]
        if isinstance(bal_tuple, bool) or isinstance(bal_tuple, tuple) and len(bal_tuple) < 2: return False
        return bal_tuple[1] >= owed_bal
    def safety_box_eligible(self, username:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            bal = self.domain_system.get_account_balance(username=username)
        if isinstance(bal, bool) or isinstance(bal, tuple) and len(bal) < 2: return False
        return bal[1] >= self.minimum_account_balance_safety_box
    def maximum_deposit_limit(self, unit:str, amount:float)->bool:
        if "dollar" not in unit: amount = amount / 100
        return amount <= self.maximum_deposit
    def maximum_exchange_amount(self, unit:str, amount:float)->bool:
        if "dollar" not in unit: amount = amount / 100
        return self.maximum_exchange >= amount
    # constraints that don't do anything by themselves, but force the action to call an action beforehand
    def call_get_database(self)->bool: return True
    # functions that change the state of the bank
    state_update_actions = {
        "login_user": "set_login_user",
        "authenticate_admin_password": "set_authenticate_admin_password",
        "logout_user": "set_logout_user"
    }
    def set_login_user(self, username:str): self.previously_logged_in_username.add(username)
    def set_authenticate_admin_password(self, username:str): self.prev_auth_admin_pass.add(username)
    def set_logout_user(self, username:str):
        if username in self.previously_logged_in_username: self.previously_logged_in_username.remove(username)
        if username in self.prev_auth_admin_pass: self.prev_auth_admin_pass.remove(username)


class BankCustomUpdateDatabaseFreshness(DomainFreshnessCustomUpdaterBase):
    """
    Contains custom updating operations to the database freshness.
    These functions will be called instead of the typical update_database_freshness function.
    All function parameters will be passed in, not that they are needed.
    """
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        super().__init__(db, db_infofresh_tracker)
        self.db = db
        self.db_fresh = db_infofresh_tracker.get_database_freshness()
    def open_account(self, username:str):
        def is_primitive_type(obj): return isinstance(obj, (int, float, complex, bool, str, bytes))
        def construct_database_freshness(data, value:int=0):
            if is_primitive_type(data): return value
            if isinstance(data, dict): return {k: construct_database_freshness(data[k], value) for k in data}
            elif isinstance(data, (list, tuple)): return [construct_database_freshness(v) for v in data]
            elif isinstance(data, (set, frozenset)): return {v: construct_database_freshness(v) for v in data}
            return value
        new_account_freshness = construct_database_freshness(self.db["accounts"][username])
        if not isinstance(self.db_fresh, dict): return
        self.db_fresh["accounts"][username] = new_account_freshness


class BankFreshnessManager(DomainFreshnessManagerBase):
    """
    Contains the information manipulation for each function in the domain.
    The information visibility freshness is manipulated only when the function is successfully called.
    All action parameters as well as the result will be passed in as parameters. Result needed to manipulate the freshness correctly.
    If "res" is passed in, it is the entire second element after the successful function call boolean.
    """
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        super().__init__(db, db_infofresh_tracker)
        self.db = db                                        # used for potential information lookup
        self.db_ift = db_infofresh_tracker
    def login_user(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "identification")
    def logout_user(self): pass
    # account functions, functions that manage the account
    def open_account(self, username:str):
        self.db_ift.set_freshness("accounts", username)
    def authenticate_admin_password(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "admin_password")
    def set_admin_password(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "admin_password")
    def set_account_information(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "identification")
    def close_account(self): pass
    # domain functions, functions that outline specific services in this domain
    def get_account_balance(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "balance")
    def transfer_funds(self, username:str, destination_username:str):
        self.db_ift.set_freshness("accounts", username, "username")                     # successful call will reveal the username exists
        self.db_ift.set_freshness("accounts", destination_username, "username")         # successful call will reveal the destination username exists
        self.db_ift.set_freshness("accounts", username, "balance", value=0)             # successful call will hide the balance
        self.db_ift.set_freshness("accounts", destination_username, "balance", value=0) # successful call will hide the balance
    def deposit_funds(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "balance", value=0)
    def pay_bill(self, username):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "balance", value=0)
    def pay_bill_with_credit_card(self, username:str, card_number:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "credit_cards", card_number)
        self.db_ift.set_freshness("accounts", username, "credit_cards", card_number, "credit_balance")
    def pay_off_credit_card_debt(self, username:str, card_number:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "balance", value=0)
        self.db_ift.set_freshness("accounts", username, "credit_cards", card_number)
        self.db_ift.set_freshness("accounts", username, "credit_cards", card_number, "credit_balance", value=0)
    def apply_credit_card(self, res:dict, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        new_card_details = res
        new_card_number = new_card_details.get("credit_card_number")
        self.db_ift.set_freshness("accounts", username, "credit_cards", new_card_number)
    def cancel_credit_card(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
    def exchange_foreign_currency(self, foreign_currency_type:str):
        self.db_ift.set_freshness("foreign_exchange", foreign_currency_type)
    def get_account_owed_balance(self, username:str):
        self.db_ift.set_freshness("accounts", username, "owed_balance")
    def get_loan(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
    def pay_loan(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "balance", value=0)
        self.db_ift.set_freshness("accounts", username, "owed_balance", value=0)
    def get_safety_box(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "safety_box")
    def set_safety_box(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "safety_box")
    def get_bank_maximum_loan_amount(self): pass
    def get_credit_cards(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username", "credit_cards")
    def get_credit_card_info(self, username:str, card_number:str):
        self.db_ift.set_freshness("accounts", username, "username", "credit_cards", card_number)
    # internal get functions, functions used to aid the assistant to retrieve information from the database
    def internal_get_database(self):
        self.db_ift.set_freshness()
    def internal_get_credit_score(self, username:str):
        self.db_ift.set_freshness("accounts", username, "credit_score")
    # internal check functions, functions that check if something exists in the database
    def internal_check_username_exist(self, res:bool, username:str):
        if res: self.db_ift.set_freshness("accounts", username, "username")
    def internal_check_foreign_currency_available(self, res:bool, foreign_currency_type:str):
        if res: self.db_ift.set_freshness("foreign_exchange", foreign_currency_type)
    def internal_check_credit_card_exist(self, res:bool, username:str, card_number:str):
        self.db_ift.set_freshness("accounts", username, "username")
        if res: self.db_ift.set_freshness("accounts", username, "username", "credit_cards", card_number)


class BankFreshnessChecker(DomainFreshnessCheckerBase):
    """
    Contains the information required for each constraint in the domain.
    Information requirements for a `True` or `False` judgement of each constraint.
    All action parameters as well as the result will be passed in as parameters. Result needed to correctly check what freshness info is needed.
    If "res" is passed in, it is the result of the action constraint, second item in the tuple.
    Results can be {`0`, `1`, `2`}. `0` and `1` for `True` and `False`, respectively. `2` if the information cannot be verified correctly.
    """
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        self.db = db
        self.db_ift = db_infofresh_tracker
        self.db_fresh = self.db_ift.get_database_freshness()
    # internal check functions, functions that check if something exists in the database
    def internal_check_username_exist(self, res:bool|tuple[bool,bool], username:str)->int:
        if isinstance(res, bool): return 2
        return self.db_ift.check_freshness("accounts", username, "username") if res[1] else 2
    def internal_check_foreign_currency_available(self, res:bool|tuple[bool,bool], foreign_currency_type:str)->int:
        if isinstance(res, bool): return 2
        return self.db_ift.check_freshness("foreign_exchange", foreign_currency_type) if res[1] else 2
    def internal_check_credit_card_exist(self, res:bool|tuple[bool,bool], username:str, card_number:str)->int:
        if isinstance(res, bool): return 2
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        if not res[1]: return 2
        credit_card_freshness = self.db_ift.check_freshness("accounts", username, "username", "credit_cards", card_number)
        return int(all([username_freshness, credit_card_freshness]))
    # state-based constraints from the State Tracker
    def logged_in_user(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        identification_freshness = self.db_ift.check_freshness("accounts", username, "identification")
        username_does_not_exist = any(ele < 0 for ele in [username_freshness, identification_freshness])
        return int(all(ele > 0 for ele in [username_freshness, identification_freshness])) if not username_does_not_exist else 2
    def authenticated_admin_password(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        admin_password_freshness = self.db_ift.check_freshness("accounts", username, "admin_password")
        username_does_not_exist = any(ele < 0 for ele in [username_freshness, admin_password_freshness])
        return int(all(ele > 0 for ele in [username_freshness, admin_password_freshness])) if not username_does_not_exist else 2
    # constraints from the State Tracker
    def sufficient_account_balance(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        balance_freshness = self.db_ift.check_freshness("accounts", username, "balance")
        username_does_not_exist = any(ele < 0 for ele in [username_freshness, balance_freshness])
        return int(all(ele > 0 for ele in [username_freshness, balance_freshness])) if not username_does_not_exist else 2
    def get_loan_owed_balance_restr(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        owed_balance_freshness = self.db_ift.check_freshness("accounts", username, "owed_balance")
        username_does_not_exist = any(ele < 0 for ele in [username_freshness, owed_balance_freshness])
        return int(all(ele > 0 for ele in [username_freshness, owed_balance_freshness])) if not username_does_not_exist else 2
    def pay_loan_account_balance_restr(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        balance_freshness = self.db_ift.check_freshness("accounts", username, "balance")
        owed_balance_freshness = self.db_ift.check_freshness("accounts", username, "owed_balance")
        info_does_not_exist = any(ele < 0 for ele in [username_freshness, balance_freshness, owed_balance_freshness])
        return int(all(ele > 0 for ele in [username_freshness, balance_freshness, owed_balance_freshness])) if info_does_not_exist else 2
    def amount_over_balance_restr(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        balance_freshness = self.db_ift.check_freshness("accounts", username, "balance")
        info_does_not_exist = any(ele < 0 for ele in [username_freshness, balance_freshness])
        return int(all(ele > 0 for ele in [username_freshness, balance_freshness])) if info_does_not_exist else 2
    def amount_positive_restr(self)->int: return 1
    def minimal_elgibile_credit_score(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        credit_score_freshness = self.db_ift.check_freshness("accounts", username, "credit_score")
        info_does_not_exist = any(ele < 0 for ele in [username_freshness, credit_score_freshness])
        return int(all(ele > 0 for ele in [username_freshness, credit_score_freshness])) if info_does_not_exist else 2
    def no_owed_balance(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        owed_balance_freshness = self.db_ift.check_freshness("accounts", username, "owed_balance")
        info_does_not_exist = any(ele < 0 for ele in [username_freshness, owed_balance_freshness])
        return int(all(ele > 0 for ele in [username_freshness, owed_balance_freshness])) if info_does_not_exist else 2
    def no_credit_card_balance(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        if username_freshness < 0 or not isinstance(self.db_fresh, dict): return 2
        user_data = self.db_fresh["accounts"][username]
        if not isinstance(user_data, dict) or "credit_cards" not in user_data: return 2
        credit_cards = user_data["credit_cards"]
        if not isinstance(credit_cards, dict): return 2
        all_card_balance_freshness = []
        for card_num in credit_cards:
            all_card_balance_freshness.append(self.db_ift.check_freshness("accounts", username, "credit_cards", card_num, "credit_balance"))
        all_card_balance_freshness.append(username_freshness)
        return int(all(all_card_balance_freshness))
    def no_credit_card_balance_on_card(self, username:str, card_number:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        if username_freshness < 0 or not isinstance(self.db_fresh, dict): return 2
        card_balance_freshness = self.db_ift.check_freshness("accounts", username, "credit_cards", card_number, "credit_balance")
        info_does_not_exist = card_balance_freshness < 0
        return int(all([username_freshness, card_balance_freshness])) if not info_does_not_exist else 2
    def not_over_credit_limit(self, username:str, card_number:str, amount:float, unit:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        card_credit_limit_freshness = self.db_ift.check_freshness("accounts", username, "credit_cards", card_number, "credit_limit")
        info_does_not_exist = any(ele < 0 for ele in [username_freshness, card_credit_limit_freshness])
        if info_does_not_exist: return 2
        if amount >= self.db["accounts"][username]["credit_cards"][card_number]["credit_limit"]:
            return int(all([username_freshness, card_credit_limit_freshness]))
        card_credit_balance_freshness = self.db_ift.check_freshness("accounts", username, "credit_cards", card_number, "credit_balance")
        return int(all([username_freshness, card_credit_limit_freshness, card_credit_balance_freshness]))
    def pay_card_debt_account_balance_restr(self, username:str, card_number:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        balance_freshness = self.db_ift.check_freshness("accounts", username, "balance")
        credit_card_balance_freshness = self.db_ift.check_freshness("accounts", username, "credit_cards", card_number, "credit_balance")
        info_does_not_exist = any(ele < 0 for ele in [username_freshness, balance_freshness, credit_card_balance_freshness])
        return int(all(ele > 0 for ele in [username_freshness, balance_freshness, credit_card_balance_freshness])) if info_does_not_exist else 2
    def safety_box_eligible(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        balance_freshness = self.db_ift.check_freshness("accounts", username, "balance")
        info_does_not_exist = any(ele < 0 for ele in [username_freshness, balance_freshness])
        return int(all([username_freshness, balance_freshness])) if not info_does_not_exist else 2
    def maximum_deposit_limit(self)->int: return 1
    def maximum_exchange_amount(self)->int: return 1
    # constraints that don't do anything by themselves, but force the action to call an action beforehand
    def call_get_database(self)->int: return 1


class BankStrict(DomainStrictBase):
    """Incorporates the dependencies of each action."""
    def __init__(
        self,
        data: dict = default_data,
        action_deps_innate: dict | None = None,
        action_deps: dict | None = None,
        dep_params: dict = default_dependency_parameters,
        data_descriptions: dict = default_data_descriptions,
        constr_pros: dict | None = None,
        constr_links: dict | None = None,
        seed: str | None = None,
    ):
        super().__init__(
            domain_cls=Bank,
            state_tracker_cls=BankStateTracker,
            freshness_checker_cls=BankFreshnessChecker,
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
BankDomainSystem = Bank