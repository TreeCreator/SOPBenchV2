from env.helpers import call_safely, InvalidDomainState

from abc import ABC, abstractmethod
from typing import Any, Optional, Callable
from datetime import datetime, timedelta
from env.gen_helpers.database_filter.base import DatabaseFilter



class LibraryDatabaseFilter(DatabaseFilter):
    """
    Library domain database filter.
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
    def filterdatabase_borrowed_books_exist(
        self,
        state:dict
    ) -> tuple[bool, str]:
        books = state.get("books", {})
        accounts = state.get("accounts", {})
        if not isinstance(books, dict):
            return False, "Books must be a dictionary."
        for username, account in accounts.items():
            borrowed = account.get("borrowed", {})
            if not isinstance(borrowed, dict):
                return False, f"Borrowed list for user {username} must be a dictionary."
            for book_id, book_entry in borrowed.items():
                entry_id = book_entry.get("id") if isinstance(book_entry, dict) else None
                if book_id != entry_id:
                    return False, f"Borrowed book entry id {entry_id} must match book id {book_id}."
                if book_id not in books:
                    return False, f"Borrowed book id {book_id} for user {username} is missing from books."
        return True, ""
    def filterdatabase_reserved_slots_not_available(
        self,
        state:dict
    ) -> tuple[bool, str]:
        rooms = state.get("rooms", {})
        accounts = state.get("accounts", {})
        if not isinstance(rooms, dict):
            return False, "Rooms must be a dictionary."
        if not isinstance(accounts, dict):
            return False, "Accounts must be a dictionary."
        for username, account in accounts.items():
            reservations = account.get("room_reservation", {})
            if not isinstance(reservations, dict):
                return False, f"Room reservations for user {username} must be a dictionary."
            for room_id, room_block in reservations.items():
                if not isinstance(room_block, dict):
                    return False, f"Invalid room reservation entry for user {username}."
                room_info = rooms.get(room_id)
                if not isinstance(room_info, dict):
                    return False, f"Reserved room {room_id} for user {username} is missing from rooms."
                availability = room_info.get("availability", {})
                if not isinstance(availability, dict):
                    return False, f"Availability for room {room_id} must be a dictionary."
                times = room_block.get("reservation_detail", {}).get("times", {})
                if not isinstance(times, dict):
                    return False, f"Reservation times for user {username} room {room_id} must be a dictionary."
                for resv_date, slot_list in times.items():
                    if not isinstance(slot_list, list):
                        return False, f"Slots for user {username} room {room_id} date {resv_date} must be a list."
                    date_info = availability.get(resv_date)
                    if not isinstance(date_info, dict):
                        return False, f"Availability date {resv_date} missing for room {room_id}."
                    avail_slots = date_info.get("slots", [])
                    if not isinstance(avail_slots, list):
                        return False, f"Availability slots for room {room_id} date {resv_date} must be a list."
                    for slot in slot_list:
                        if slot in avail_slots:
                            return False, (
                                f"Reserved slot {slot} for user {username} in room {room_id} on {resv_date} "
                                "must not appear in availability."
                            )
        return True, ""
