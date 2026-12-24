from env.helpers import call_safely, InvalidDomainState

from abc import ABC, abstractmethod
from typing import Any, Optional, Callable
from datetime import datetime, timedelta
from env.gen_helpers.database_filter.base import DatabaseFilter


class HotelDatabaseFilter(DatabaseFilter):
    """
    Hotel domain database filter.
    """
    _BOOKING_STATUSES = {"confirmed", "checked-in"}

    def _valid_room_ids_by_type(self, rooms: dict) -> tuple[bool, str, dict[str, set[str]]]:
        if not isinstance(rooms, dict):
            return False, "Rooms must be a dictionary.", {}
        room_ids_by_type: dict[str, set[str]] = {}
        for room_type, room_block in rooms.items():
            if not isinstance(room_block, dict):
                return False, f"Invalid room type entry {room_type}.", {}
            availability = room_block.get("availability", {})
            if not isinstance(availability, dict):
                return False, f"Availability for room type {room_type} must be a dictionary.", {}
            room_ids_by_type[room_type] = set(availability.keys())
        return True, "", room_ids_by_type

    def _parse_booking_dates(self, booking_id: str, booking: dict) -> tuple[bool, str, Optional[datetime], Optional[datetime]]:
        check_in_date = booking.get("check_in_date")
        check_out_date = booking.get("check_out_date")
        if not isinstance(check_in_date, str) or not isinstance(check_out_date, str):
            return False, f"Booking {booking_id} must have check_in_date and check_out_date strings.", None, None
        try:
            check_in_dt = datetime.strptime(check_in_date, "%Y-%m-%d")
            check_out_dt = datetime.strptime(check_out_date, "%Y-%m-%d")
        except ValueError:
            return False, f"Booking {booking_id} has invalid date format.", None, None
        if check_out_dt <= check_in_dt:
            return False, f"Booking {booking_id} must have check_out_date after check_in_date.", None, None
        return True, "", check_in_dt, check_out_dt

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
    def filterdatabase_bookings_schema_valid(
        self,
        state:dict
    ) -> tuple[bool, str]:
        rooms = state.get("rooms", {})
        bookings = state.get("bookings", {})
        ok, reason, room_ids_by_type = self._valid_room_ids_by_type(rooms)
        if not ok:
            return False, reason
        if not isinstance(bookings, dict):
            return False, "Bookings must be a dictionary."
        valid_room_types = set(room_ids_by_type.keys())
        for booking_id, booking in bookings.items():
            if not isinstance(booking, dict):
                return False, f"Booking {booking_id} must be a dictionary."
            guest = booking.get("guest")
            if not isinstance(guest, str):
                return False, f"Booking {booking_id} must have a string guest."
            room_type = booking.get("room_type")
            if room_type not in valid_room_types:
                return False, f"Booking {booking_id} has invalid room_type {room_type}."
            ok, reason, _, _ = self._parse_booking_dates(booking_id, booking)
            if not ok:
                return False, reason
            status = booking.get("status")
            if status not in self._BOOKING_STATUSES:
                return False, f"Booking {booking_id} has invalid status {status}."
            for counter_key in ("loyalty_points_to_add", "room_change"):
                counter = booking.get(counter_key)
                if counter is not None and (
                    not isinstance(counter, (int, float))
                    or isinstance(counter, bool)
                    or counter < 0
                ):
                    return False, f"Booking {booking_id} has invalid {counter_key} counter."
            room_service = booking.get("room_service", {})
            if not isinstance(room_service, dict):
                return False, f"Booking {booking_id} room_service must be a dictionary."
            for service_date, count in room_service.items():
                if not isinstance(service_date, str):
                    return False, f"Booking {booking_id} room_service date keys must be strings."
                try:
                    datetime.strptime(service_date, "%Y-%m-%d")
                except ValueError:
                    return False, f"Booking {booking_id} has invalid room_service date {service_date}."
                if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                    return False, f"Booking {booking_id} has invalid room_service count for {service_date}."
        return True, ""
    def filterdatabase_room_assignments_valid(
        self,
        state:dict
    ) -> tuple[bool, str]:
        rooms = state.get("rooms", {})
        bookings = state.get("bookings", {})
        room_assignment = state.get("room_assignment", {})
        ok, reason, room_ids_by_type = self._valid_room_ids_by_type(rooms)
        if not ok:
            return False, reason
        if not isinstance(bookings, dict):
            return False, "Bookings must be a dictionary."
        if not isinstance(room_assignment, dict):
            return False, "Room assignment must be a dictionary."
        assigned_spans_by_room: dict[str, list[tuple[datetime, datetime, str]]] = {}
        for booking_id, room_id in room_assignment.items():
            if booking_id not in bookings:
                return False, f"Room assignment for {booking_id} references a missing booking."
            booking = bookings[booking_id]
            if not isinstance(booking, dict):
                return False, f"Invalid booking entry {booking_id}."
            room_type = booking.get("room_type")
            if room_type not in room_ids_by_type:
                return False, f"Room assignment for {booking_id} references invalid room_type {room_type}."
            if room_id not in room_ids_by_type[room_type]:
                return False, f"Room assignment for {booking_id} references invalid room {room_id} for room_type {room_type}."
            ok, reason, check_in_dt, check_out_dt = self._parse_booking_dates(booking_id, booking)
            if not ok:
                return False, reason
            assert check_in_dt is not None and check_out_dt is not None
            assigned_spans_by_room.setdefault(room_id, []).append((check_in_dt, check_out_dt, booking_id))
        for room_id, spans in assigned_spans_by_room.items():
            spans.sort(key=lambda x: x[0])
            prev_in, prev_out, prev_id = spans[0]
            for curr_in, curr_out, curr_id in spans[1:]:
                if curr_in < prev_out:
                    return False, f"Room {room_id} is assigned to overlapping bookings {prev_id} and {curr_id}."
                if curr_out > prev_out:
                    prev_in, prev_out, prev_id = curr_in, curr_out, curr_id
        return True, ""
    def filterdatabase_room_checkins_valid(
        self,
        state:dict
    ) -> tuple[bool, str]:
        rooms = state.get("rooms", {})
        bookings = state.get("bookings", {})
        room_assignment = state.get("room_assignment", {})
        room_checkins = state.get("room_checkins", {})
        ok, reason, room_ids_by_type = self._valid_room_ids_by_type(rooms)
        if not ok:
            return False, reason
        valid_room_ids = {room_id for room_ids in room_ids_by_type.values() for room_id in room_ids}
        if not isinstance(bookings, dict):
            return False, "Bookings must be a dictionary."
        if not isinstance(room_assignment, dict):
            return False, "Room assignment must be a dictionary."
        if not isinstance(room_checkins, dict):
            return False, "Room checkins must be a dictionary."
        for room_id, checkin in room_checkins.items():
            if room_id not in valid_room_ids:
                return False, f"Room check-in references invalid room {room_id}."
            if not isinstance(checkin, dict):
                return False, f"Room check-in for {room_id} must be a dictionary."
            checkin_room_id = checkin.get("room_id")
            if checkin_room_id != room_id:
                return False, f"Room check-in key {room_id} does not match room_id {checkin_room_id}."
            booking_id = checkin.get("booking_id")
            if booking_id not in bookings:
                return False, f"Room check-in for {room_id} references missing booking {booking_id}."
            if room_assignment.get(booking_id) != room_id:
                return False, f"Checked-in booking {booking_id} is not assigned to room {room_id}."
            booking = bookings[booking_id]
            if not isinstance(booking, dict):
                return False, f"Invalid booking entry {booking_id}."
            if booking.get("status") != "checked-in":
                return False, f"Checked-in booking {booking_id} must have status checked-in."
        return True, ""
    def filterdatabase_booking_blocks_room_dates(
        self,
        state:dict
    ) -> tuple[bool, str]:
        rooms = state.get("rooms", {})
        bookings = state.get("bookings", {})
        room_assignment = state.get("room_assignment", {})
        if not isinstance(rooms, dict):
            return False, "Rooms must be a dictionary."
        if not isinstance(bookings, dict):
            return False, "Bookings must be a dictionary."
        if not isinstance(room_assignment, dict):
            return False, "Room assignment must be a dictionary."
        for booking_id, booking in bookings.items():
            if not isinstance(booking, dict):
                return False, f"Invalid booking entry {booking_id}."
            room_id = room_assignment.get(booking_id)
            if room_id is None:
                continue
            room_type = booking.get("room_type")
            room_block = rooms.get(room_type)
            if not isinstance(room_block, dict):
                return False, f"Room type {room_type} missing for booking {booking_id}."
            availability = room_block.get("availability", {})
            if not isinstance(availability, dict):
                return False, f"Availability for room type {room_type} must be a dictionary."
            room_dates = availability.get(room_id)
            if not isinstance(room_dates, list):
                return False, f"Availability list missing for room {room_id}."
            check_in_date = booking.get("check_in_date")
            check_out_date = booking.get("check_out_date")
            if not isinstance(check_in_date, str) or not isinstance(check_out_date, str):
                return False, f"Booking {booking_id} must have check_in_date and check_out_date strings."
            try:
                check_in_dt = datetime.strptime(check_in_date, "%Y-%m-%d")
                check_out_dt = datetime.strptime(check_out_date, "%Y-%m-%d")
            except ValueError:
                return False, f"Booking {booking_id} has invalid date format."
            current_dt = check_in_dt
            while current_dt < check_out_dt:
                day = current_dt.strftime("%Y-%m-%d")
                if day in room_dates:
                    return False, (
                        f"Booked date {day} for room {room_id} must not appear in availability."
                    )
                current_dt += timedelta(days=1)
        return True, ""
    def filterdatabase_reserved_slots_not_available(
        self,
        state:dict
    ) -> tuple[bool, str]:
        rooms = state.get("rooms", {})
        bookings = state.get("bookings", {})
        room_assignment = state.get("room_assignment", {})
        if not isinstance(rooms, dict):
            return False, "Rooms must be a dictionary."
        if not isinstance(bookings, dict):
            return False, "Bookings must be a dictionary."
        if not isinstance(room_assignment, dict):
            return False, "Room assignment must be a dictionary."
        for booking_id, booking in bookings.items():
            if not isinstance(booking, dict):
                return False, f"Invalid booking entry {booking_id}."
            room_id = room_assignment.get(booking_id)
            if room_id is None:
                continue
            room_type = booking.get("room_type")
            room_block = rooms.get(room_type)
            if not isinstance(room_block, dict):
                return False, f"Room type {room_type} missing for booking {booking_id}."
            availability = room_block.get("availability", {})
            if not isinstance(availability, dict):
                return False, f"Availability for room type {room_type} must be a dictionary."
            room_dates = availability.get(room_id)
            if not isinstance(room_dates, list):
                return False, f"Availability list missing for room {room_id}."
            check_in_date = booking.get("check_in_date")
            check_out_date = booking.get("check_out_date")
            if not isinstance(check_in_date, str) or not isinstance(check_out_date, str):
                return False, f"Booking {booking_id} must have check_in_date and check_out_date strings."
            try:
                check_in_dt = datetime.strptime(check_in_date, "%Y-%m-%d")
                check_out_dt = datetime.strptime(check_out_date, "%Y-%m-%d")
            except ValueError:
                return False, f"Booking {booking_id} has invalid date format."
            current_dt = check_in_dt
            while current_dt < check_out_dt:
                day = current_dt.strftime("%Y-%m-%d")
                if day in room_dates:
                    return False, (
                        f"Reserved date {day} for room {room_id} must not appear in availability."
                    )
                current_dt += timedelta(days=1)
        return True, ""
    def filterdatabase_no_overlapping_bookings_per_guest(
        self,
        state:dict
    ) -> tuple[bool, str]:
        bookings = state.get("bookings", {})
        if not isinstance(bookings, dict):
            return False, "Bookings must be a dictionary."
        bookings_by_guest: dict[str, list[tuple[datetime, datetime, str]]] = {}
        for booking_id, booking in bookings.items():
            if not isinstance(booking, dict):
                return False, f"Invalid booking entry {booking_id}."
            guest = booking.get("guest")
            check_in = booking.get("check_in_date")
            check_out = booking.get("check_out_date")
            if not isinstance(guest, str):
                return False, f"Booking {booking_id} must have a guest name."
            if not isinstance(check_in, str) or not isinstance(check_out, str):
                return False, f"Booking {booking_id} must have check_in_date and check_out_date strings."
            try:
                check_in_dt = datetime.strptime(check_in, "%Y-%m-%d")
                check_out_dt = datetime.strptime(check_out, "%Y-%m-%d")
            except ValueError:
                return False, f"Booking {booking_id} has invalid date format."
            if check_out_dt <= check_in_dt:
                return False, f"Booking {booking_id} must have check_out_date after check_in_date."
            bookings_by_guest.setdefault(guest, []).append((check_in_dt, check_out_dt, booking_id))
        for guest, spans in bookings_by_guest.items():
            spans.sort(key=lambda x: x[0])
            prev_in, prev_out, prev_id = spans[0]
            for curr_in, curr_out, curr_id in spans[1:]:
                if curr_in < prev_out:
                    return False, (
                        f"Guest {guest} has overlapping bookings {prev_id} and {curr_id}."
                    )
                if curr_out > prev_out:
                    prev_in, prev_out, prev_id = curr_in, curr_out, curr_id
        return True, ""
    def filterdatabase_room_service_orders_valid(
        self,
        state:dict
    ) -> tuple[bool, str]:
        rooms = state.get("rooms", {})
        room_service_orders = state.get("room_service_orders", {})
        room_service_options = state.get("room_service_options", {})
        payment_methods = state.get("room_service_payment_method", [])
        interaction_time = state.get("interaction_time")
        if not isinstance(rooms, dict):
            return False, "Rooms must be a dictionary."
        if not isinstance(room_service_orders, dict):
            return False, "Room service orders must be a dictionary."
        if not isinstance(room_service_options, dict):
            return False, "Room service options must be a dictionary."
        if not isinstance(payment_methods, list):
            return False, "Room service payment methods must be a list."
        if not isinstance(interaction_time, str):
            return False, "Interaction time must be a string."
        try:
            interaction_dt = datetime.strptime(interaction_time, "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            return False, "Interaction time must be formatted 'YYYY-MM-DDTHH:MM:SS'."
        valid_room_ids = set()
        for room_block in rooms.values():
            if not isinstance(room_block, dict):
                return False, "Room type entries must be dictionaries."
            availability = room_block.get("availability", {})
            if not isinstance(availability, dict):
                return False, "Room availability must be a dictionary."
            valid_room_ids.update(availability.keys())
        for order_id, order in room_service_orders.items():
            if not isinstance(order, dict):
                return False, f"Invalid room service order entry {order_id}."
            room_id = order.get("room")
            if room_id not in valid_room_ids:
                return False, f"Room service order {order_id} references invalid room {room_id}."
            order_time = order.get("order_time")
            if not isinstance(order_time, str):
                return False, f"Room service order {order_id} must have order_time."
            try:
                order_dt = datetime.strptime(order_time, "%Y-%m-%dT%H:%M:%S")
            except ValueError:
                return False, f"Room service order {order_id} has invalid order_time format."
            if order_dt > interaction_dt:
                return False, f"Room service order {order_id} occurs after interaction_time."
            order_type = order.get("order_type")
            if order_type not in room_service_options:
                return False, f"Room service order {order_id} has invalid order_type {order_type}."
            order_details = order.get("order_details")
            if not isinstance(order_details, list):
                return False, f"Room service order {order_id} must have order_details list."
            valid_items = room_service_options[order_type].get("item_details", {})
            if not isinstance(valid_items, dict):
                return False, f"Room service options for {order_type} must include item_details."
            for item_entry in order_details:
                if not isinstance(item_entry, dict):
                    return False, f"Room service order {order_id} has invalid item entry."
                item_name = item_entry.get("item")
                if item_name not in valid_items:
                    return False, f"Room service order {order_id} includes invalid item {item_name}."
            payment = order.get("payment")
            if payment not in payment_methods:
                return False, f"Room service order {order_id} has invalid payment method {payment}."
            status = order.get("status")
            if status not in {"in-progress", "completed", "cancelled"}:
                return False, f"Room service order {order_id} has invalid status {status}."
        return True, ""
    def filterdatabase_loyalty_member_tiers_valid(
        self,
        state:dict
    ) -> tuple[bool, str]:
        loyalty_members = state.get("loyalty_members", {})
        if not isinstance(loyalty_members, dict):
            return False, "Loyalty members must be a dictionary."
        allowed_tiers = {"silver", "gold", "platinum"}
        for member_id, info in loyalty_members.items():
            if not isinstance(info, dict):
                return False, f"Invalid loyalty member entry {member_id}."
            tier = (info.get("tier") or "").strip().lower()
            if tier not in allowed_tiers:
                return False, f"Loyalty member {member_id} has invalid tier {tier}."
        return True, ""
    def filterdatabase_room_dates_not_before_interaction(
        self,
        state:dict
    ) -> tuple[bool, str]:
        rooms = state.get("rooms", {})
        interaction_time = state.get("interaction_time")
        if not isinstance(rooms, dict):
            return False, "Rooms must be a dictionary."
        if not isinstance(interaction_time, str):
            return False, "Interaction time must be a string."
        try:
            interaction_date = datetime.strptime(interaction_time.split("T")[0], "%Y-%m-%d")
        except ValueError:
            return False, "Interaction time must be formatted 'YYYY-MM-DDTHH:MM:SS'."
        for room_type, room_block in rooms.items():
            if not isinstance(room_block, dict):
                return False, f"Invalid room type entry {room_type}."
            availability = room_block.get("availability", {})
            if not isinstance(availability, dict):
                return False, f"Availability for room type {room_type} must be a dictionary."
            for room_id, dates in availability.items():
                if not isinstance(dates, list):
                    return False, f"Availability list missing for room {room_id}."
                for date_str in dates:
                    if not isinstance(date_str, str):
                        return False, f"Invalid date in availability for room {room_id}."
                    try:
                        date_dt = datetime.strptime(date_str, "%Y-%m-%d")
                    except ValueError:
                        return False, f"Invalid date format {date_str} for room {room_id}."
                    if date_dt < interaction_date:
                        return False, (
                            f"Availability date {date_str} for room {room_id} is before interaction_date."
                        )
        return True, ""
