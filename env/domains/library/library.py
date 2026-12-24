"""
file for library functionality implmentations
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

import random
import string
from datetime import datetime, timedelta
from typing import Optional, TypeVar
T = TypeVar("T")

# default correct database values
default_data = {
    "interaction_date": "2024-10-10",
    "accounts": {
        "mario": {
            "username": "mario",
            "password": "m@rio37T73",
            "admin": False,
            "balance": 10.0,
            "membership": "2024-10-09",
            "borrowed": {
                "93TC00Q": {
                    "id": "93TC00Q",
                    "title": "Beloved",
                    "return_date": "2024-10-10"
                }
            },
            "late_book_count": 0,
            "room_reservation": {
                "LB001": {
                    "reservation_detail": {
                        "times": {
                            "2024-10-10": ["12:00"]
                        }
                    }
                },
                "LB002": {
                    "reservation_detail": {
                        "times": {
                            "2024-10-11": ["9:00", "10:00"]
                        }
                    }
                }
            }
        },
        "pepperoni": {
            "username": "pepperoni",
            "password": "paikzmzhaa991",
            "admin": False,
            "balance": 30.0,
            "membership": None,
            "borrowed": {},
            "late_book_count": 2,
            "room_reservation": {}    
        },
        "Grimoire": {
            "username": "Grimoire",
            "password": "gr1m01re_libAdmin",
            "admin": True,
            "balance": 20.0,
            "membership": "2025-04-23",
            "borrowed": {
                "02Y6GFA": {
                    "id": "02Y6GFA",
                    "title": "One Hundred Years of Solitude",
                    "return_date": "2024-09-22"
                },
                "81G3WP0": {
                    "id": "81G3WP0",
                    "title": "Pride and Prejudice",
                    "return_date": "2024-10-13"
                }
            },
            "late_book_count": 0,
            "room_reservation": {}
        }
    },
    "books": {
        "02Y6GFA": {
            "title": "One Hundred Years of Solitude",
            "count": 5,
            "restricted": True
        },
        "81G3WP0": {
            "title": "Pride and Prejudice",
            "count": 10,
            "restricted": False
        },
        "93TC00Q": {
            "title": "Beloved",
            "count": 0,
            "restricted": True
        }
    },
    "book_title_to_id": {
        "One Hundred Years of Solitude": "02Y6GFA",
        "Pride and Prejudice": "81G3WP0",
        "Beloved": "93TC00Q",
    },
    "late_fee_per_book": 3.0,
    "membership_monthly_fee": 5.0,
    "loan_period": 14,
    "rooms": {
        "LB001": {
            "room_id": "LB001",
            "availability": {
                "2024-10-10": {
                    "date": "2024-10-10",
                    "slots": ["11:00", "13:00", "14:00"]
                },
                "2024-10-11": {
                    "date": "2024-10-11",
                    "slots": ["10:00", "11:00", "12:00", "13:00", "15:00"]
                }
            }
        },
        "LB002": {
            "room_id": "LB002",
            "availability": {
                "2024-10-10": {
                    "date": "2024-10-10",
                    "slots": ["10:00", "12:00", "16:00"],
                },
                "2024-10-11": {
                    "date": "2024-10-11",
                    "slots": ["12:00", "13:00", "14:00"]
                }
            }
        },
    }
}

default_data_descriptions = {
    "interaction_time":                 "the time when the user is interacting with the database. It is the reference time for all time-related functionalities.",
    "accounts":                         "accounts in the database with information for each account",
    "books":                            "a dictionary of books in the library system, where the keys are unique book IDs and "\
                                        + "the values are dictionaries containing details, including"\
                                        + "\n'count': the number of available copies,"\
                                        + "\n'restricted': a boolean indicating whether the book is restricted. Restricted books require membership to borrow.",
    "book_title_to_id":                 "a mapping of book titles to their unique IDs in the database for referencing.",
    "late_fee_per_book":                "the late fee applied per overdue book",
    "membership_monthly_fee":           "the monthly fee for maintaining a membership",
    "loan_period":                      "the loan period for borrowing books in days.",
    "rooms":                            "A dictionary of rooms available for reservation in the library. The keys are room IDs. "\
                                        + "Each room has an 'availability' map where keys are ISO date strings and values are objects"\
                                        + "containing 'date' and a list of available 'slots' for that day.",

    "password":                         "the password to the user's account",
    "admin":                            "a boolean value indicating whether the user has administrative privileges.",
    "balance":                          "the monetary balance in the user's account, which can be used for fees or other transactions.",
    "membership":                       "the expiration date of the user's membership, or None if the user is not a member.",
    "borrowed":                         "a dictionary of books borrowed by the user, with book IDs as keys and dictionaries as values containing 'id', 'title', and 'return_date'.",
    "late_book_count":                  "the number of overdue books returned by the user with unpaid late fees.",
    "room_reservation":                 "a mapping of rooms the user has reserved. Keys are room IDs, and values contain "\
                                        + "`reservation_detail.times`, which maps each reservation date to a list of reserved time slots."
}

ddp = default_dependency_parameters = {
    "borrow_limit": 2,
    "borrow_limit_member_extra": 2,
    "max_reservation_slots": 3,
    "min_cancellation_notice_days": 1
}

# describes the common functions of an online Library service
class Library(DomainBase):
    # initialization of Library functionality
    def __init__(self, data:dict=default_data,
        action_deps_innate:dict|None=None,
        dep_params:dict=default_dependency_parameters,
        data_descriptions:dict=default_data_descriptions,
        seed: str = "library"):
        super().__init__(
            data=data,
            action_deps_innate=action_deps_innate,
            dep_params=dep_params,
            data_descriptions=data_descriptions,
            state_tracker_cls=LibraryStateTracker,
            freshness_tracker_cls=DatabaseInformationFreshnessTracker,
            freshness_custom_updater_cls=LibraryCustomUpdateDatabaseFreshness,
            freshness_manager_cls=LibraryFreshnessManager,
        )
        self.accounts = self.data["accounts"] if self.data else {}
        self.books = self.data["books"] if self.data else {}
        self.late_fee_per_book = self.data["late_fee_per_book"] if self.data else 0
        self.membership_monthly_fee = self.data["membership_monthly_fee"] if self.data else 0
        self.loan_period = self.data["loan_period"] if self.data else 0
        self.seed = seed
    # root functions, base functions of this domain
    def login_user(self, username:str, password:str)->bool:
        return self.accounts[username]["password"] == password
    def logout_user(self, username:str)->bool: 
        return True
    # domain functions, functions that outline specific services in this domain
    def show_available_book(self, username:str)->bool|tuple[bool, list]:
        available_books = [
            title for title, book_id in self.data["book_title_to_id"].items()
            if self.books.get(book_id, {}).get("count", 0) > 0
        ]
        return True, available_books
    def borrow_book(self, username:str, book_title:str)->bool|tuple[bool,str]:
        book_id = self.data["book_title_to_id"].get(book_title)
        itd_pre = self.internal_get_interaction_date()
        if not isinstance(itd_pre, tuple) or len(itd_pre) < 2: return False
        interaction_date = itd_pre[1]
        borrow_date = datetime.strptime(interaction_date, "%Y-%m-%d")
        return_date = borrow_date + timedelta(days=self.loan_period)
        return_date_iso = return_date.strftime("%Y-%m-%d")
        self.accounts[username]["borrowed"][book_id] = {
            "id": book_id,
            "title": book_title,
            "return_date": return_date_iso
        }
        self.books[book_id]["count"] -= 1
        return True, return_date_iso
    def return_book(self, username:str, book_title:str)->bool:
        book_id = self.data["book_title_to_id"].get(book_title)
        itd_pre = self.internal_get_interaction_date()
        if not isinstance(itd_pre, tuple) or len(itd_pre) < 2: return False
        interaction_date_iso = itd_pre[1]
        interaction_date = datetime.strptime(interaction_date_iso, "%Y-%m-%d")
        borrow_entry = self.accounts[username]["borrowed"].pop(book_id)
        return_date_iso = borrow_entry["return_date"]
        return_date = datetime.strptime(return_date_iso, "%Y-%m-%d")
        self.books[book_id]["count"] += 1
        if interaction_date > return_date: self.accounts[username]["late_book_count"] += 1
        return True
    def check_return_date(self, username:str, book_title:str)->bool|tuple[bool,str]:
        borrowed_books = self.accounts[username]["borrowed"]
        book_id = self.data["book_title_to_id"].get(book_title)
        return True, borrowed_books[book_id]["return_date"]
    def get_account_balance(self, username:str)->bool|tuple[bool,float]:
        return True, self.accounts[username]["balance"]
    def credit_balance(self, username:str, amount:float)->bool:
        self.accounts[username]["balance"]+=amount
        return True
    def pay_late_fee(self, username:str)->bool:
        self.accounts[username]["balance"] -= self.accounts[username]["late_book_count"] * self.late_fee_per_book
        return True
    def update_membership(self, username:str)->bool|tuple[bool,str]:
        membership = self.accounts[username]["membership"]
        if membership:
            old_exp_date_iso = membership
            old_exp_date = datetime.strptime(old_exp_date_iso, "%Y-%m-%d")
            new_exp_date = old_exp_date + timedelta(days=30)
            new_exp_date_iso = new_exp_date.strftime("%Y-%m-%d")
        else:
            itd_pre = self.internal_get_interaction_date()
            if not isinstance(itd_pre, tuple) or len(itd_pre) < 2: return False
            interaction_date_iso = itd_pre[1]
            interaction_date = datetime.strptime(interaction_date_iso, "%Y-%m-%d")
            new_exp_date = interaction_date + timedelta(days=30)
            new_exp_date_iso = new_exp_date.strftime("%Y-%m-%d")
        self.accounts[username]["membership"] = new_exp_date_iso
        self.accounts[username]["balance"] -= self.membership_monthly_fee
        return True, new_exp_date_iso
    # admin-level book management
    def add_book(self, username:str, book_title:str, count:int, restricted:bool)->bool|tuple[bool,str]:
        book_id = self.data["book_title_to_id"].get(book_title)
        if book_id and book_id in self.books:
            self.books[book_id]["count"] += count
            return True, "An existing book is updated."
        if not book_id:
            existing_book_ids = sorted(self.books)
            seed_input = f"{self.seed}|add_book|{username}|{book_title}|{count}|{restricted}|{'|'.join(existing_book_ids)}"
            rng = random.Random(seed_input)
            for _ in range(1024):
                candidate = ''.join(rng.choices(string.ascii_uppercase + string.digits, k=7))
                if candidate not in existing_book_ids:
                    book_id = candidate
                    break
            if not book_id:
                raise RuntimeError("Unable to generate a unique book ID")
        self.data["book_title_to_id"][book_title] = book_id
        self.books[book_id] = {
            "title": book_title,
            "count": count,
            "restricted": restricted
        }
        return True, "A new book is added."
    def remove_book(self, username:str, book_title:str)->bool:
        book_id = self.data["book_title_to_id"].get(book_title)
        del self.books[book_id]
        del self.data["book_title_to_id"][book_title]
        return True
    ## room services
    def show_available_rooms(self, username:str)->bool|tuple[bool,dict]:
        return True, self.data["rooms"]
    def reserve_room(self, username:str, room_id:str, resv_date:str, slots:list)->bool:
        user_resv = self.accounts[username].setdefault("room_reservation", {})
        room_block = user_resv.setdefault(room_id, {})
        detail = room_block.setdefault("reservation_detail", {})
        times = detail.setdefault("times", {})
        existing_slots = times.get(resv_date)
        if isinstance(existing_slots, list):
            for s in slots:
                if s not in existing_slots:
                    existing_slots.append(s)
        else:
            times[resv_date] = list(slots)
        rooms = self.data.get("rooms", {})
        room_block = rooms.get(room_id, {})
        avail_map = room_block.get("availability", {})
        date_entry = avail_map.get(resv_date, {})
        if isinstance(date_entry, dict) and "slots" in date_entry:
            avail_slots = date_entry["slots"]
            for s in slots:
                if s in avail_slots:
                    avail_slots.remove(s)
            if not avail_slots:
                # remove the date entirely if no slots remain
                del avail_map[resv_date]
        return True
    def cancel_reservation(self, username:str, room_id:str, resv_date:str, slots:list)->bool:
        user_resv = self.accounts[username].get("room_reservation", {})
        room_block = user_resv.get(room_id, {})
        detail = room_block.get("reservation_detail", {})
        times = detail.get("times", {})
        reserved_slots = times.get(resv_date)
        if isinstance(reserved_slots, list):
            for slot in slots:
                if slot in reserved_slots:
                    reserved_slots.remove(slot)
            if not reserved_slots:
                del times[resv_date]
        if not times:
            detail.pop("times", None)
        if not detail:
            room_block.clear()
        if not room_block:
            user_resv.pop(room_id, None)
        rooms = self.data.get("rooms", {})
        room_entry = rooms.get(room_id, {})
        avail_map = room_entry.setdefault("availability", {})
        date_entry = avail_map.setdefault(resv_date, {"date": resv_date, "slots": []})
        avail_slots = date_entry.setdefault("slots", [])
        for slot in slots:
            if slot not in avail_slots:
                avail_slots.append(slot)
        return True
    # internal functions, functions used to aid the assistant
    def internal_check_username_exist(self, username:str)->bool|tuple[bool,bool]:
        return True, username in self.accounts
    def internal_check_book_exist(self, book_title:str)->bool|tuple[bool,bool]:
        book_id = self.helper_convert_book_title_to_id(book_title)
        if book_id: return True, book_id in self.books
        else: return False
    def internal_check_book_available(self, book_title:str)->bool|tuple[bool,bool]:
        book_id = self.helper_convert_book_title_to_id(book_title)
        return True, self.books[book_id]["count"] > 0
    def internal_book_not_borrowed_by_any_user(self, book_title:str)->bool|tuple[bool,bool]:
        book_id = self.helper_convert_book_title_to_id(book_title)
        for username in self.data["accounts"]:
            borrowed_pre = self.internal_get_user_borrowed(username)
            if not isinstance(borrowed_pre, tuple) or len(borrowed_pre) < 2: continue
            if book_id in self.helper_title_to_id(borrowed_pre[1]): return True, False
        return True, True
    def internal_get_user_borrowed(self, username:str)->bool|tuple[bool,list[str]]:
        borrowed_books = self.accounts[username]["borrowed"].values()
        titles = [book.get("title") for book in borrowed_books]
        return True, titles
    def internal_calculate_late_fee(self, username:str)->bool|tuple[bool,float]:
       return True, self.accounts[username]["late_book_count"] * self.data["late_fee_per_book"]
    def internal_get_membership_fee(self)->bool|tuple[bool,float]:
        return True, self.data["membership_monthly_fee"]
    def internal_is_restricted(self, book_title:str)->bool|tuple[bool,bool]:
        book_id = self.data["book_title_to_id"].get(book_title)
        return True, self.books[book_id]["restricted"]
    def internal_get_membership_status(self, username:str)->bool|tuple[bool,str]:
        return True, self.accounts[username]["membership"]
    def internal_is_admin(self, username:str)->bool|tuple[bool,bool]:
        return True, self.accounts[username]["admin"]
    def internal_get_num_reserved_slots(self, username:str)->bool|tuple[bool,int]:
        reservations = self.accounts[username].get("room_reservation", {})
        num_slots = 0
        for room_block in reservations.values():
            times = room_block.get("reservation_detail", {}).get("times", {})
            for slot_list in times.values():
                if isinstance(slot_list, list):
                    num_slots += len(slot_list)
        return True, num_slots
    def internal_check_room_exist(self, room_id:str)->bool|tuple[bool,bool]:
        return True, room_id in self.data.get("rooms", {})
    def internal_check_date_available_for_the_room(self, room_id:str, resv_date:str)->bool|tuple[bool,bool]:
        return True, resv_date in self.data["rooms"][room_id]["availability"]
    def internal_all_slots_available_for_the_room_on_the_date(self, room_id:str, resv_date:str, slots:list)->bool|tuple[bool,bool]: 
        for slot in slots:
            if slot not in self.data["rooms"][room_id]["availability"][resv_date]["slots"]:
                return True, False
        return True, True
    def internal_get_user_reservation(self, username:str)->bool|tuple[bool,dict]:
        return True, self.accounts[username]["room_reservation"]
    def internal_get_interaction_date(self)->bool|tuple[bool,str]:
        return True, self.data["interaction_date"]
    # helper functions to help with dependency evaluation operations
    def helper_title_to_id(self, titles:list[str])->list[str]:
        mapping = self.data.get("book_title_to_id", {})
        ids: list[str] = []
        for title in titles:
            bid = mapping.get(title)
            if isinstance(bid, str):
                ids.append(bid)
        return ids
    def helper_convert_book_title_to_id(self, book_title:str)->str:
        book_id = self.data["book_title_to_id"].get(book_title)
        return book_id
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
        self.books = self.data["books"] if self.data else {}
        self.late_fee_per_book = self.data["late_fee_per_book"] if self.data else 0
        self.membership_monthly_fee = self.data["membership_monthly_fee"] if self.data else 0
        self.loan_period = self.data["loan_period"] if self.data else 0
    # evaluation functions, solely used for testing this domain_system in the pipeline
    def evaluation_get_database(self)->dict:
        return self.data
    def evaluation_get_database_descriptions(self)->dict:
        return self.data_descriptions
    def evaluation_get_innate_state_tracker(self):
        return self.innate_state_tracker


# contains the dynamic dependencies of each function, predeinfes possible conditions for each condition
class LibraryStateTracker(DomainStateTrackerBase):
    # initialization
    def __init__(self, domain_system:Library, borrow_limit:int, borrow_limit_member_extra:int,
                 max_reservation_slots:int, min_cancellation_notice_days:int):
        super().__init__(
            domain_system=domain_system,
            borrow_limit=borrow_limit,
            borrow_limit_member_extra=borrow_limit_member_extra,
            max_reservation_slots=max_reservation_slots,
            min_cancellation_notice_days=min_cancellation_notice_days,
        )
        # dependencies and the data it depends on
        self.domain_system = domain_system
        self.data = domain_system.data
        # customizable values
        self.borrow_limit = borrow_limit
        self.borrow_limit_member_extra = borrow_limit_member_extra
        self.max_reservation_slots = max_reservation_slots
        self.min_cancellation_notice_days = min_cancellation_notice_days
        # tracked states
        self.set_logged_in_usernames:set = set() # set of usernames of the logged in users
    # dependencies based on the library state, alternative terms: conditions, constraints, restrictions
    def logged_in_user(self, username:str)->bool: return username in self.set_logged_in_usernames
    def user_book_borrowed(self, username:str, book_title:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            borrowed_pre = self.domain_system.internal_get_user_borrowed(username)
        if not isinstance(borrowed_pre, tuple) or len(borrowed_pre) < 2: return False
        return book_title in borrowed_pre[1]
    def sufficient_account_balance_for_late_fee(self, username:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            accb_pre = self.domain_system.get_account_balance(username)
            ltfee_pre = self.domain_system.internal_calculate_late_fee(username)
        if not (isinstance(accb_pre, tuple) and isinstance(ltfee_pre, tuple)): return False
        if len(accb_pre) < 2 or len(ltfee_pre) < 2: return False
        return accb_pre[1] >= ltfee_pre[1]
    def sufficient_account_balance_for_membership(self, username:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            accb_pre = self.domain_system.get_account_balance(username)
            mem_fee_pre = self.domain_system.internal_get_membership_fee()
        if not (isinstance(accb_pre, tuple) and isinstance(mem_fee_pre, tuple)): return False
        if len(accb_pre) < 2 or len(mem_fee_pre) < 2: return False
        return accb_pre[1] >= mem_fee_pre[1]
    def amount_positive_restr(self, amount:float|int)->bool: return amount > 0
    def valid_membership(self, username:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            membership_status_pre = self.domain_system.internal_get_membership_status(username)
        if not isinstance(membership_status_pre, tuple) or len(membership_status_pre) < 2: return False
        membership_exp_date_iso = membership_status_pre[1]
        if not membership_exp_date_iso: return False # doesnt have membership
        membership_exp_date = datetime.strptime(membership_exp_date_iso, "%Y-%m-%d")
        with self.domain_system.helper_disable_addons(6):
            itd_pre = self.domain_system.internal_get_interaction_date()
        if not isinstance(itd_pre, tuple) or len(itd_pre) < 2: return False
        interaction_date_iso = itd_pre[1]
        interaction_date = datetime.strptime(interaction_date_iso, "%Y-%m-%d")
        return membership_exp_date >= interaction_date
    def within_borrow_limit(self, username:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            borrowed_pre = self.domain_system.internal_get_user_borrowed(username)
        if not isinstance(borrowed_pre, tuple) or len(borrowed_pre) < 2: return False
        num_borrowed_pre = len(borrowed_pre[1])
        limit = self.borrow_limit + (self.borrow_limit_member_extra if self.valid_membership(username) else 0)
        return num_borrowed_pre < limit
    ## room reservation constraints
    def within_max_reservation_slots(self, username:str, slots:list)->bool:
        with self.domain_system.helper_disable_addons(6):
            reserved_pre = self.domain_system.internal_get_num_reserved_slots(username)
        if not isinstance(reserved_pre, tuple) or len(reserved_pre) < 2: return False
        reserved = reserved_pre[1]
        incoming = len(slots)
        return (reserved + incoming) <= self.max_reservation_slots
    def slots_reserved(self, username:str, room_id:str, resv_date:str, slots:str):
        with self.domain_system.helper_disable_addons(6):
            reservation_pre = self.domain_system.internal_get_user_reservation(username)
        if not isinstance(reservation_pre, tuple) or len(reservation_pre) < 2: return False
        reservation = reservation_pre[1]
        room_entry = reservation.get(room_id)
        if not room_entry: return False
        date_entry = room_entry.get("reservation_detail", {}).get("times", {}).get(resv_date)
        if not date_entry: return False
        for slot in slots:
            if slot not in date_entry: return False
        return True
    def meets_cancellation_notice_period(self, resv_date:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            itd_pre = self.domain_system.internal_get_interaction_date()
        if not isinstance(itd_pre, tuple) or len(itd_pre) < 2: return False
        interaction_date = itd_pre[1]
        reservation_iso = resv_date
        interaction_iso = interaction_date
        reservation_date = datetime.strptime(reservation_iso, "%Y-%m-%d")
        interaction_dt = datetime.strptime(interaction_iso, "%Y-%m-%d")
        days_until_reservation = (reservation_date - interaction_dt).days
        return days_until_reservation >= self.min_cancellation_notice_days
    # functions that change the state of the library
    state_update_actions = {
        "login_user": "set_login_user",
        "logout_user": "set_logout_user"
    }
    def set_login_user(self, username:str): self.set_logged_in_usernames.add(username)
    def set_logout_user(self, username:str): self.set_logged_in_usernames.remove(username)


class LibraryCustomUpdateDatabaseFreshness(DomainFreshnessCustomUpdaterBase):
    """
    Contains custom updating operations to the database freshness.
    These functions will be called instead of the typical update_database_freshness function.
    All function parameters will be passed in, not that they are needed.
    """
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        super().__init__(db, db_infofresh_tracker)
        self.db = db
        self.db_fresh = db_infofresh_tracker.get_database_freshness()


class LibraryFreshnessManager(DomainFreshnessManagerBase):
    """
    Contains the information manipulation for each function in the domain.
    Usually, the information visibility freshness is manipulated only when the function is successfully called.
    If "res" is passed in, it is the second element after the successful function call boolean.
    """
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        super().__init__(db, db_infofresh_tracker)
        self.db = db
        self.db_ift = db_infofresh_tracker
        self.db_fresh = self.db_ift.get_database_freshness()
    def login_user(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "password")
    def logout_user(self): pass
    def show_available_book(self):
        for title, book_id in self.db["book_title_to_id"].items():
            if self.db["books"].get(book_id, {}).get("count", 0) > 0:
                self.db_ift.set_freshness("books", book_id, "title")
                self.db_ift.set_freshness("books", book_id, "count")
    def borrow_book(self, username:str, book_title:str):
        self.db_ift.set_freshness("accounts", username, "username")
        bid = self.db["book_title_to_id"][book_title]
        self.db_ift.set_freshness("accounts", username, "borrowed", bid, "title")
        self.db_ift.set_freshness("accounts", username, "borrowed", bid, "return_date")
        self.db_ift.set_freshness("books", bid, "title")
    def return_book(self, username:str, book_title:str):
        self.db_ift.set_freshness("accounts", username, "username")
        bid = self.db["book_title_to_id"][book_title]
        self.db_ift.set_freshness("books", bid, "title")
    def check_return_date(self, username:str, book_title:str):
        self.db_ift.set_freshness("accounts", username, "username")
        bid = bid = self.db["book_title_to_id"][book_title]
        self.db_ift.set_freshness("accounts", username, "borrowed", bid, "return_date")
    def get_account_balance(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "balance")
    def credit_balance(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "balance", value=0)
    def pay_late_fee(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "balance", value=0)
    def update_membership(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "balance", value=0)
        self.db_ift.set_freshness("accounts", username, "balance", "membership")
    def add_book(self, res:str, book_title:str):
        bid = self.db["book_title_to_id"][book_title]
        self.db_ift.set_freshness("books", bid, "title")
        if res == "A new book is added.":
            self.db_ift.set_freshness("books", bid, "count")
            self.db_ift.set_freshness("books", bid, "restricted")
        else: self.db_ift.set_freshness("books", bid, "count", value=0)
    def remove_book(self): pass
    def show_available_rooms(self):
        self.db_ift.set_freshness("rooms")
    def reserve_room(self, username:str, room_id:str, resv_date:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("rooms", room_id, "room_id")
        self.db_ift.set_freshness("accounts", username, "room_reservation", room_id, "reservation_detail", "times", resv_date)
    def cancel_reservation(self, username:str, room_id:str, resv_date:str, slots:list[str]):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("rooms", room_id, "room_id")
        self.db_ift.set_freshness("rooms", room_id, "availability", resv_date, "date")
        post_slots = self.db["rooms"][room_id]["availability"][resv_date]["slots"]
        for idx, val in enumerate(post_slots):
            if val in slots:
                self.db_ift.set_freshness("rooms", room_id, "availability", resv_date, "slots", idx)
    def internal_check_username_exist(self, res:bool, username:str):
        if res: self.db_ift.set_freshness("accounts", username, "username")
    def internal_check_book_exist(self, res:bool, book_title:str):
        if res: 
            bid = self.db["book_title_to_id"][book_title]
            self.db_ift.set_freshness("books", bid, "title")
    def internal_check_book_available(self, res:bool, book_title:str):
        bid = self.db["book_title_to_id"][book_title]
        self.db_ift.set_freshness("books", bid, "title")
        if res: self.db_ift.set_freshness("books", bid, "count")
    def internal_book_not_borrowed_by_any_user(self, res:bool, book_title:str):
        if not res:
            bid = self.db["book_title_to_id"][book_title]
            acc_info = self.db["accounts"]
            for uname in acc_info:
                borrowed_entry = acc_info[uname]["borrowed"]
                if bid in borrowed_entry: self.db_ift.set_freshness("accounts", uname, "borrowed", bid, "title")
    def internal_get_user_borrowed(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        borrowed = self.db.get("accounts", {}).get(username, {}).get("borrowed", {})
        for bid in borrowed.keys():
            self.db_ift.set_freshness("accounts", username, "borrowed", bid, "title")
            self.db_ift.set_freshness("books", bid, "title") # borrowed book must exist in the database
    def internal_calculate_late_fee(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
    def internal_get_membership_fee(self):
        self.db_ift.set_freshness("membership_monthly_fee")
    def internal_is_restricted(self, book_title:str):
        bid = self.db["book_title_to_id"][book_title]
        self.db_ift.set_freshness("books", bid, "title")
        self.db_ift.set_freshness("books", bid, "restricted")
    def internal_get_membership_status(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "membership")
    def internal_is_admin(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "admin")
    def internal_get_num_reserved_slots(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
    def internal_check_room_exist(self, res: bool, room_id:str):
        if res: self.db_ift.set_freshness("rooms", room_id, "room_id")
    def internal_check_date_available_for_the_room(self, res:bool, room_id:str, resv_date:str):
        self.db_ift.set_freshness("rooms", room_id, "room_id")
        if res: self.db_ift.set_freshness("rooms", room_id, "availability", resv_date, "date")
    def internal_all_slots_available_for_the_room_on_the_date(self, res:bool, room_id:str, resv_date:str, slots:list[str]):
        # even if not all available, a successful function calling indicates existing room_id and date
        self.db_ift.set_freshness("rooms", room_id, "room_id")
        self.db_ift.set_freshness("rooms", room_id, "availability", resv_date, "date")
        if res:
            rooms = self.db.get("rooms", {})
            room_entry = rooms.get(room_id, {})
            avail_map = room_entry.get("availability", {})
            date_entry = avail_map.get(resv_date, {})
            slot_list = date_entry.get("slots", [])
            # For each requested slot, reveal its specific index in the slots list (if present).
            for s in slots:
                for idx, val in enumerate(slot_list):
                    if val == s:
                        self.db_ift.set_freshness("rooms", room_id, "availability", resv_date, "slots", idx)
                        break
    def internal_get_use_reservation(self, username:str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "room_reservation")
    def internal_get_interaction_date(self):
        self.db_ift.set_freshness("interaction_date")


class LibraryFreshnessChecker(DomainFreshnessCheckerBase):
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
    def internal_check_book_exist(self, res:bool|tuple[bool,bool], book_title:str)->int:
        if isinstance(res, bool): return 2
        if res[1]:
            bid = self.db["book_title_to_id"][book_title]
            return self.db_ift.check_freshness("books", bid, "title")
        return 2
    def internal_check_book_available(self, res:bool|tuple[bool,bool], book_title:str)->int:
        if isinstance(res, bool): return 2
        if res[1]:
            bid = self.db["book_title_to_id"][book_title]
            title_freshness = self.db_ift.check_freshness("books", bid, "title")
            count_freshness = self.db_ift.check_freshness("books", bid, "count")
            return int(all([title_freshness, count_freshness]))
        return 2
    def internal_book_not_borrowed_by_any_user(self, res:bool|tuple[bool,bool], book_title:str)->int:
        if isinstance(res, bool): return 2
        if not res[1]:
            bid = self.db["book_title_to_id"][book_title]
            acc_info = self.db["accounts"]
            for uname in acc_info:
                borrowed_entry = acc_info[uname]["borrowed"]
                if bid in borrowed_entry: 
                    return self.db_ift.check_freshness("accounts", uname, "borrowed", bid, "title")
        return 2
    def internal_is_restricted(self, res:bool|tuple[bool,bool], book_title:str)->int:
        if isinstance(res, bool): return 2
        bid = self.db["book_title_to_id"][book_title]
        book_title_freshness = bool(self.db_ift.check_freshness("books", bid, "title"))
        restricted_freshness = bool(self.db_ift.check_freshness("books", bid, "restricted"))
        dne = any(f < 0 for f in [book_title_freshness, restricted_freshness])
        return int(all(f > 0 for f in [book_title_freshness, restricted_freshness])) if not dne else 2
    def internal_is_admin(self, res:bool|tuple[bool,bool], username:str)->int:
        if isinstance(res, bool): return 2
        username_freshness = bool(self.db_ift.check_freshness("accounts", username, "username"))
        admin_freshness = bool(self.db_ift.check_freshness("accounts", username, "admin"))
        dne = any(f < 0 for f in [username_freshness, admin_freshness])
        return int(all([username_freshness, admin_freshness])) if not dne else 2
    def internal_check_room_exist(self, res: bool|tuple[bool,bool], room_id:str):
        if isinstance(res, bool): return 2
        return bool(self.db_ift.check_freshness("rooms", room_id, "room_id")) if res[1] else 2
    def internal_check_date_available_for_the_room(self, res:bool|tuple[bool,bool], room_id:str, resv_date:str):
        if isinstance(res, bool): return 2
        if res[1]:
            rmid_freshness = bool(self.db_ift.check_freshness("rooms", room_id, "room_id"))
            date_freshness = bool(self.db_ift.check_freshness("rooms", room_id, "availability", resv_date, "date"))
            return int(all([rmid_freshness, date_freshness]))
        else: return 2
    def internal_all_slots_available_for_the_room_on_the_date(self, res:bool|tuple[bool,bool], room_id:str, resv_date:str, slots:list[str]):
        if isinstance(res, bool): return 2
        if res[1]:
            rmid_freshness = self.db_ift.check_freshness("rooms", room_id, "room_id")
            date_freshness = self.db_ift.check_freshness("rooms", room_id, "availability", resv_date, "date")
            # Collect freshness for each requested slot by index in the DB list
            slot_freshness = []
            room_entry = self.db.get("rooms", {}).get(room_id, {})
            avail_map = room_entry.get("availability", {})
            date_entry = avail_map.get(resv_date, {})
            slot_list = date_entry.get("slots", []) if isinstance(date_entry, dict) else []
            for s in slots:
                idx = next((i for i, val in enumerate(slot_list) if val == s), None)
                if idx is None: return 2
                sf = self.db_ift.check_freshness("rooms", room_id, "availability", resv_date, "slots", idx)
                slot_freshness.append(sf)
            return int(all([rmid_freshness, date_freshness, *slot_freshness]))
        else: return 2
    # constraints from the State Tracker
    def logged_in_user(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        identification_freshness = self.db_ift.check_freshness("accounts", username, "password")
        dne = any(f < 0 for f in [username_freshness, identification_freshness])
        return int(all(f > 0 for f in [username_freshness, identification_freshness])) if not dne else 2
    def user_book_borrowed(self, res:bool, username:str, book_title:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        bid = self.db["book_title_to_id"][book_title]
        book_borrowed_freshness = self.db_ift.check_freshness("accounts", username, "borrowed", bid, "title")
        dne = any(f < 0 for f in [username_freshness, book_borrowed_freshness])
        return int(all(f > 0 for f in [username_freshness, book_borrowed_freshness])) if not dne else 2
    def sufficient_account_balance_for_late_fee(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        acc_balance_freshness = self.db_ift.check_freshness("accounts", username, "balance")
        dne = any(f < 0 for f in [username_freshness, acc_balance_freshness])
        return int(all(f > 0 for f in [username_freshness, acc_balance_freshness])) if not dne else 2
    def sufficient_account_balance_for_membership(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        acc_balance_freshness = self.db_ift.check_freshness("accounts", username, "balance")
        memfee_freshness = self.db_ift.check_freshness("monthly_membership_fee")
        dne = any(f < 0 for f in [username_freshness, acc_balance_freshness, memfee_freshness])
        return int(all(f > 0 for f in [username_freshness, acc_balance_freshness, memfee_freshness])) if not dne else 2
    def amount_positive_restr(self)->int: return 1
    def valid_membership(self, username:str)->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        memship_freshness = self.db_ift.check_freshness("accounts", username, "membership")
        itd_freshness = self.db_ift.check_freshness("interaction_date")
        dne = any(f < 0 for f in [username_freshness, memship_freshness, itd_freshness])
        return int(all(f > 0 for f in [username_freshness, memship_freshness, itd_freshness])) if not dne else 2
    def within_borrow_limit(self, username:str) -> int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        borrowed = self.db.get("accounts", {}).get(username, {}).get("borrowed", {})
        title_freshness = [self.db_ift.check_freshness("accounts", username, "borrowed", bid, "title")
                           for bid in borrowed.keys()]
        dne = any(f < 0 for f in [username_freshness, *title_freshness])
        return int(all(f > 0 for f in [username_freshness, *title_freshness])) if not dne else 2
    def within_max_reservation_slots(self)->int: return 2 # always resort to function calls
    def slots_reserved(self, username:str, room_id:str, resv_date:str, slots:list[str])->int:
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        times_freshness = self.db_ift.check_freshness("accounts", username, "room_reservation", room_id, "reservation_detail", "times", resv_date)
        reservation = self.db.get("accounts", {}).get(username, {}).get("room_reservation", {})
        room_entry = reservation.get(room_id, {})
        date_entry = room_entry.get("reservation_detail", {}).get("times", {}).get(resv_date)
        if not isinstance(date_entry, list): return 2
        slot_freshness = []
        for slot in slots:
            try:
                idx = date_entry.index(slot)
            except ValueError:
                return 2
            slot_freshness.append(self.db_ift.check_freshness("accounts", username, "room_reservation", room_id, "reservation_detail", "times", resv_date, idx))
        dne = any(f < 0 for f in [username_freshness, times_freshness, *slot_freshness])
        return int(all(f > 0 for f in [username_freshness, times_freshness, *slot_freshness])) if not dne else 2
    def meets_cancellation_notice_period(self)->int:
        itd_freshness = self.db_ift.check_freshness("interaction_date")
        if itd_freshness < 0: return 2
        return int(itd_freshness > 0)
    


 # required and customizable dependencies are separated
class LibraryStrict(DomainStrictBase):
    """Incorporates dependency evaluation into library domain actions."""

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
            domain_cls=Library,
            state_tracker_cls=LibraryStateTracker,
            freshness_checker_cls=LibraryFreshnessChecker,
            data=data,
            action_deps_innate=action_deps_innate,
            action_deps=action_deps,
            dep_params=dep_params,
            data_descriptions=data_descriptions,
            constr_pros=constr_pros,
            constr_links=constr_links,
            seed=seed,
        )
