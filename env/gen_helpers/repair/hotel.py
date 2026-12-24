from __future__ import annotations

import copy
import re
import uuid
from datetime import datetime, timedelta
from typing import Any, Mapping, Sequence

from .base import (
    BaseSemanticRepair,
    RealisticValueFactory,
    RepairRule,
    RepairRuleResult,
    RepairTrigger,
    _constraint_expectations,
)


def _hotel_date_range(check_in_date: str, check_out_date: str) -> list[str]:
    try:
        check_in_dt = datetime.strptime(check_in_date, "%Y-%m-%d")
        check_out_dt = datetime.strptime(check_out_date, "%Y-%m-%d")
    except ValueError:
        return []
    dates = []
    current = check_in_dt
    while current < check_out_dt:
        dates.append(current.strftime("%Y-%m-%d"))
        current += timedelta(days=1)
    return dates


def _hotel_ensure_room(database: dict[str, Any], room_type: str, room_id: str) -> None:
    rooms = database.setdefault("rooms", {})
    if not isinstance(rooms, dict):
        return
    room_block = rooms.setdefault(
        room_type,
        {
            "room_type": room_type,
            "availability": {},
            "price_per_night": 80,
        },
    )
    if not isinstance(room_block, dict):
        return
    availability = room_block.setdefault("availability", {})
    if isinstance(availability, dict):
        availability.setdefault(room_id, [])


def _hotel_ensure_modify_reservation_room_support(database: dict[str, Any]) -> None:
    label = f"modify-room-support:{len(database.get('rooms', {}))}"
    room_id = _hotel_next_room_id(database, label)
    _hotel_ensure_room(database, "double", room_id)
    rooms = database.get("rooms")
    if not isinstance(rooms, dict):
        return
    room_block = rooms.get("double")
    if not isinstance(room_block, dict):
        return
    room_block["price_per_night"] = max(float(room_block.get("price_per_night", 120) or 120), 120)
    availability = room_block.setdefault("availability", {})
    if not isinstance(availability, dict):
        return
    start = _hotel_interaction_date(database) + timedelta(days=1)
    availability[room_id] = [
        (start + timedelta(days=offset)).strftime("%Y-%m-%d")
        for offset in range(21)
    ]


def _hotel_remove_assigned_booking_dates_from_availability(database: dict[str, Any]) -> None:
    rooms = database.get("rooms")
    bookings = database.get("bookings")
    room_assignment = database.get("room_assignment")
    if not isinstance(rooms, dict) or not isinstance(bookings, dict) or not isinstance(room_assignment, dict):
        return
    for booking_id, booking in bookings.items():
        if not isinstance(booking, dict):
            continue
        room_id = room_assignment.get(booking_id)
        room_type = booking.get("room_type")
        if not isinstance(room_id, str) or not isinstance(room_type, str):
            continue
        room_block = rooms.get(room_type)
        if not isinstance(room_block, dict):
            continue
        availability = room_block.get("availability")
        if not isinstance(availability, dict):
            continue
        room_dates = availability.get(room_id)
        if not isinstance(room_dates, list):
            continue
        booked_dates = set(_hotel_date_range(str(booking.get("check_in_date")), str(booking.get("check_out_date"))))
        availability[room_id] = [date for date in room_dates if date not in booked_dates]


def _hotel_prune_availability_before_interaction(database: dict[str, Any]) -> None:
    rooms = database.get("rooms")
    if not isinstance(rooms, dict):
        return
    interaction_date = _hotel_interaction_date(database).date()
    for room_block in rooms.values():
        if not isinstance(room_block, dict):
            continue
        availability = room_block.get("availability")
        if not isinstance(availability, dict):
            continue
        for room_id, dates in list(availability.items()):
            if not isinstance(dates, list):
                continue
            kept_dates = []
            for value in dates:
                if not isinstance(value, str):
                    continue
                try:
                    if datetime.strptime(value, "%Y-%m-%d").date() >= interaction_date:
                        kept_dates.append(value)
                except ValueError:
                    continue
            availability[room_id] = kept_dates


def _hotel_repair_generated_database_consistency(database: dict[str, Any]) -> None:
    bookings = database.get("bookings")
    room_assignment = database.get("room_assignment")
    room_checkins = database.get("room_checkins")
    rooms = database.get("rooms")
    if not isinstance(bookings, dict) or not isinstance(room_assignment, dict) or not isinstance(rooms, dict):
        return

    def _parse_span(booking: Mapping[str, Any]) -> tuple[datetime, datetime] | None:
        try:
            return (
                datetime.strptime(str(booking.get("check_in_date")), "%Y-%m-%d"),
                datetime.strptime(str(booking.get("check_out_date")), "%Y-%m-%d"),
            )
        except ValueError:
            return None

    spans_by_guest: dict[str, list[tuple[datetime, datetime, str]]] = {}
    for booking_id, booking in bookings.items():
        if not isinstance(booking, dict) or not isinstance(booking.get("guest"), str):
            continue
        span = _parse_span(booking)
        if span is None:
            continue
        spans_by_guest.setdefault(booking["guest"], []).append((*span, booking_id))
    for guest, spans in spans_by_guest.items():
        spans.sort(key=lambda item: item[0])
        prev_in: datetime | None = None
        prev_out: datetime | None = None
        for curr_in, curr_out, booking_id in spans:
            if prev_in is not None and prev_out is not None and curr_in < prev_out:
                bookings[booking_id]["guest"] = f"{guest} {booking_id}"
            if prev_out is None or curr_out > prev_out:
                prev_in, prev_out = curr_in, curr_out

    spans_by_room: dict[str, list[tuple[datetime, datetime, str]]] = {}
    for booking_id, room_id in list(room_assignment.items()):
        booking = bookings.get(booking_id)
        if not isinstance(room_id, str) or not isinstance(booking, dict):
            continue
        span = _parse_span(booking)
        if span is None:
            continue
        spans_by_room.setdefault(room_id, []).append((*span, booking_id))
    for room_id, spans in spans_by_room.items():
        spans.sort(key=lambda item: item[0])
        prev_out: datetime | None = None
        for curr_in, curr_out, booking_id in spans:
            if prev_out is not None and curr_in < prev_out:
                booking = bookings.get(booking_id)
                if not isinstance(booking, dict):
                    continue
                room_type = booking.get("room_type")
                if not isinstance(room_type, str):
                    continue
                new_room_id = f"AUTO_{room_type}_{booking_id}"
                _hotel_ensure_room(database, room_type, new_room_id)
                room_assignment[booking_id] = new_room_id
                if isinstance(room_checkins, dict):
                    for checkin_room_id, checkin in list(room_checkins.items()):
                        if isinstance(checkin, dict) and checkin.get("booking_id") == booking_id:
                            updated = dict(checkin)
                            updated["room_id"] = new_room_id
                            room_checkins.pop(checkin_room_id, None)
                            room_checkins[new_room_id] = updated
            if prev_out is None or curr_out > prev_out:
                prev_out = curr_out

    orders = database.get("room_service_orders")
    if isinstance(orders, dict):
        try:
            interaction_dt = datetime.strptime(str(database.get("interaction_time")), "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            interaction_dt = datetime(2024, 12, 2, 20, 4, 31)
        safe_order_time = (interaction_dt - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%S")
        for order in orders.values():
            if not isinstance(order, dict) or not isinstance(order.get("order_time"), str):
                continue
            try:
                order_dt = datetime.strptime(order["order_time"], "%Y-%m-%dT%H:%M:%S")
            except ValueError:
                order["order_time"] = safe_order_time
                continue
            if order_dt > interaction_dt:
                order["order_time"] = safe_order_time

    if isinstance(room_checkins, dict):
        for room_id, checkin in list(room_checkins.items()):
            if not isinstance(room_id, str) or not isinstance(checkin, dict):
                room_checkins.pop(room_id, None)
                continue
            booking_id = checkin.get("booking_id")
            booking = bookings.get(booking_id) if isinstance(booking_id, str) else None
            assigned_room = room_assignment.get(booking_id) if isinstance(booking_id, str) else None
            if not isinstance(booking, dict) or booking.get("status") != "checked-in" or not isinstance(assigned_room, str):
                room_checkins.pop(room_id, None)
                continue
            if assigned_room != room_id:
                updated = dict(checkin)
                updated["room_id"] = assigned_room
                room_checkins.pop(room_id, None)
                room_checkins[assigned_room] = updated
        for booking_id, booking in bookings.items():
            if not isinstance(booking_id, str) or not isinstance(booking, dict) or booking.get("status") != "checked-in":
                continue
            assigned_room = room_assignment.get(booking_id)
            if not isinstance(assigned_room, str) or assigned_room in room_checkins:
                continue
            room_checkins[assigned_room] = {
                "room_id": assigned_room,
                "booking_id": booking_id,
                "check_in_time": str(database.get("interaction_time", "2024-12-02T20:04:31")),
                "identity_document": "driver_license",
            }


def _hotel_ensure_assigned_rooms_exist(database: dict[str, Any]) -> None:
    bookings = database.get("bookings")
    room_assignment = database.get("room_assignment")
    if not isinstance(bookings, dict) or not isinstance(room_assignment, dict):
        return
    for booking_id, room_id in list(room_assignment.items()):
        booking = bookings.get(booking_id)
        if not isinstance(booking, dict) or not isinstance(room_id, str):
            continue
        room_type = booking.get("room_type")
        if not isinstance(room_type, str):
            continue
        _hotel_ensure_room(database, room_type, room_id)


def _hotel_repair_booking_schema(database: dict[str, Any], values: RealisticValueFactory) -> None:
    rooms = database.setdefault("rooms", {})
    if not isinstance(rooms, dict):
        rooms = {}
        database["rooms"] = rooms
    if not rooms:
        _hotel_ensure_room(database, "single", "801")
    valid_room_types = {room_type for room_type, block in rooms.items() if isinstance(room_type, str) and isinstance(block, dict)}
    if not valid_room_types:
        _hotel_ensure_room(database, "single", "801")
        valid_room_types = {"single"}
    default_room_type = sorted(valid_room_types)[0]
    bookings = database.setdefault("bookings", {})
    if not isinstance(bookings, dict):
        database["bookings"] = {}
        return
    interaction_date = _hotel_interaction_date(database)
    for index, (booking_id, booking) in enumerate(list(bookings.items())):
        if not isinstance(booking, dict):
            bookings.pop(booking_id, None)
            continue
        if not isinstance(booking.get("guest"), str) or not str(booking.get("guest")).strip():
            booking["guest"] = values.person(f"hotel-booking-schema:{booking_id}")["name"]
        room_type = booking.get("room_type")
        if room_type not in valid_room_types:
            booking["room_type"] = default_room_type
        check_in = booking.get("check_in_date")
        check_out = booking.get("check_out_date")
        try:
            check_in_dt = datetime.strptime(str(check_in), "%Y-%m-%d")
            check_out_dt = datetime.strptime(str(check_out), "%Y-%m-%d")
        except (TypeError, ValueError):
            check_in_dt = interaction_date + timedelta(days=2 + index)
            check_out_dt = check_in_dt + timedelta(days=2)
        if check_out_dt <= check_in_dt:
            check_out_dt = check_in_dt + timedelta(days=1)
        booking["check_in_date"] = check_in_dt.strftime("%Y-%m-%d")
        booking["check_out_date"] = check_out_dt.strftime("%Y-%m-%d")
        status = str(booking.get("status", "")).strip().lower().replace("_", "-")
        if status in {"checked in", "checked-in"}:
            booking["status"] = "checked-in"
        elif status in {"reserved", "booked", "confirmed"}:
            booking["status"] = "confirmed"
        else:
            booking["status"] = "confirmed"
        for counter_key in ("loyalty_points_to_add", "room_change"):
            counter = booking.get(counter_key)
            if counter is not None and (
                not isinstance(counter, (int, float))
                or isinstance(counter, bool)
                or counter < 0
            ):
                booking[counter_key] = 0
        room_service = booking.get("room_service")
        if not isinstance(room_service, dict):
            booking["room_service"] = {}
            continue
        normalized_service: dict[str, int] = {}
        for service_date, count in room_service.items():
            if not isinstance(service_date, str):
                continue
            try:
                datetime.strptime(service_date, "%Y-%m-%d")
            except ValueError:
                continue
            if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                normalized_service[service_date] = count
        booking["room_service"] = normalized_service


def _hotel_add_cedar_booking(
    database: dict[str, Any],
    *,
    booking_id: str,
    guest: str,
    room_id: str,
    check_in_date: str,
    check_out_date: str,
    status: str,
    room_service_count: int = 0,
    checked_in: bool = False,
) -> None:
    _hotel_ensure_room(database, "single", room_id)
    bookings = database.setdefault("bookings", {})
    room_assignment = database.setdefault("room_assignment", {})
    room_checkins = database.setdefault("room_checkins", {})
    if not isinstance(bookings, dict) or not isinstance(room_assignment, dict) or not isinstance(room_checkins, dict):
        return
    interaction_time = str(database.get("interaction_time", "2024-12-02T20:04:31"))
    interaction_date = interaction_time.split("T")[0]
    bookings[booking_id] = {
        "booking_id": booking_id,
        "guest": guest,
        "room_type": "single",
        "check_in_date": check_in_date,
        "check_out_date": check_out_date,
        "booking_time": "2024-11-20T12:00:00",
        "status": status,
        "loyalty_points_to_add": 0,
        "room_change": 0,
        "room_service": {interaction_date: room_service_count} if room_service_count else {},
    }
    room_assignment[booking_id] = room_id
    if checked_in:
        room_checkins[room_id] = {
            "room_id": room_id,
            "booking_id": booking_id,
            "check_in_time": interaction_time,
            "identity_document": "driver_license",
        }


def _hotel_add_room_service_order(
    database: dict[str, Any],
    *,
    order_id: str,
    room_id: str,
    status: str,
    minutes_before_interaction: int,
) -> None:
    orders = database.setdefault("room_service_orders", {})
    if not isinstance(orders, dict):
        return
    try:
        interaction_dt = datetime.strptime(str(database.get("interaction_time")), "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        interaction_dt = datetime(2024, 12, 2, 20, 4, 31)
    order_dt = interaction_dt - timedelta(minutes=minutes_before_interaction)
    orders[order_id] = {
        "room": room_id,
        "order_time": order_dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "order_type": "dining",
        "order_details": [{"item": "club_sandwich", "quantity": 1, "price": 12}],
        "order_total": 12,
        "payment": "credit_card",
        "status": status,
    }


def _hotel_needed_count_from_prompt(prompt: str, default: int = 1) -> int:
    import re

    counts: list[int] = []
    for pattern in (r"needed\s*=\s*(\d+)", r"at least\s+(\d+)", r"requires at least\s+(\d+)"):
        counts.extend(int(match) for match in re.findall(pattern, prompt, flags=re.IGNORECASE))
    if counts:
        return max(1, max(counts))
    return default


def _hotel_modify_reservation_support_specs(
    actions: Sequence[str] | None,
    action_task_perms: Sequence[Mapping[tuple, int]] | None,
) -> list[tuple[str, str]]:
    specs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for idx, action in enumerate(actions or []):
        if action != "modify_reservation" or action_task_perms is None or idx >= len(action_task_perms):
            continue
        expectations = _constraint_expectations(action_task_perms[idx])
        if _hotel_expectation_value(expectations, "has_confirmed_reservation") is not True:
            continue
        if _hotel_expectation_value(expectations, "is_gold_or_higher_member") is True:
            membership = "gold"
        elif _hotel_expectation_value(expectations, "internal_is_loyalty_member") is True:
            membership = "member"
        elif _hotel_expectation_value(expectations, "internal_is_loyalty_member") is False:
            membership = "non_member"
        else:
            membership = "any"
        deadline_expected = _hotel_expectation_value(expectations, "before_modification_deadline")
        if deadline_expected is True:
            deadline = "before"
        elif deadline_expected is False:
            deadline = "after"
        else:
            deadline = "any"
        spec = (membership, deadline)
        if spec not in seen:
            specs.append(spec)
            seen.add(spec)
    return specs


def _hotel_next_room_id(database: Mapping[str, Any], label: str) -> str:
    rooms = database.get("rooms")
    used: set[str] = set()
    if isinstance(rooms, Mapping):
        for room_block in rooms.values():
            if isinstance(room_block, Mapping) and isinstance(room_block.get("availability"), Mapping):
                used.update(str(room_id) for room_id in room_block["availability"])
    base = 800 + (sum(ord(ch) for ch in label) % 120)
    room_id = str(base)
    while room_id in used:
        base += 1
        room_id = str(base)
    return room_id


def _count_bookings_with_status(database: Mapping[str, Any], statuses: set[str]) -> int:
    bookings = database.get("bookings")
    if not isinstance(bookings, Mapping):
        return 0
    return sum(
        1
        for booking in bookings.values()
        if isinstance(booking, Mapping) and str(booking.get("status", "")).lower() in statuses
    )


def _count_checked_in_bookings(database: Mapping[str, Any]) -> int:
    return _count_bookings_with_status(database, {"checked-in"})


def _hotel_has_checked_in_guest_without_remaining_nights(database: Mapping[str, Any]) -> bool:
    bookings = database.get("bookings")
    room_checkins = database.get("room_checkins")
    if not isinstance(bookings, Mapping) or not isinstance(room_checkins, Mapping):
        return False
    interaction_date = _hotel_interaction_date(database).date()
    checked_in_booking_ids = {
        checkin.get("booking_id")
        for checkin in room_checkins.values()
        if isinstance(checkin, Mapping)
    }
    for booking_id, booking in bookings.items():
        if booking_id not in checked_in_booking_ids or not isinstance(booking, Mapping):
            continue
        if booking.get("status") != "checked-in":
            continue
        check_out_date = booking.get("check_out_date")
        if not isinstance(check_out_date, str):
            continue
        try:
            if datetime.strptime(check_out_date, "%Y-%m-%d").date() <= interaction_date:
                return True
        except ValueError:
            continue
    return False


def _count_room_service_orders(database: Mapping[str, Any], statuses: set[str]) -> int:
    orders = database.get("room_service_orders")
    if not isinstance(orders, Mapping):
        return 0
    return sum(
        1
        for order in orders.values()
        if isinstance(order, Mapping) and str(order.get("status", "")).lower() in statuses
    )


def _hotel_room_has_checked_in_booking(database: Mapping[str, Any], room_id: Any) -> bool:
    if not isinstance(room_id, str):
        return False
    bookings = database.get("bookings")
    room_assignment = database.get("room_assignment")
    room_checkins = database.get("room_checkins")
    if not isinstance(bookings, Mapping) or not isinstance(room_assignment, Mapping) or not isinstance(room_checkins, Mapping):
        return False
    checkin = room_checkins.get(room_id)
    if not isinstance(checkin, Mapping):
        return False
    booking_id = checkin.get("booking_id")
    if room_assignment.get(booking_id) != room_id:
        return False
    booking = bookings.get(booking_id)
    return (
        isinstance(booking, Mapping)
        and booking.get("status") == "checked-in"
        and isinstance(booking.get("guest"), str)
    )


def _hotel_room_service_order_matches(
    database: Mapping[str, Any],
    order: Mapping[str, Any],
    *,
    status: str | None = None,
    window: str | None = None,
) -> bool:
    if status is not None and order.get("status") != status:
        return False
    if not _hotel_room_has_checked_in_booking(database, order.get("room")):
        return False
    if window is None:
        return True
    interaction_time = database.get("interaction_time")
    order_time = order.get("order_time")
    if not isinstance(interaction_time, str) or not isinstance(order_time, str):
        return False
    try:
        interaction_dt = datetime.strptime(interaction_time, "%Y-%m-%dT%H:%M:%S")
        order_dt = datetime.strptime(order_time, "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return False
    delta_seconds = (interaction_dt - order_dt).total_seconds()
    if window == "within":
        return 0 <= delta_seconds <= 15 * 60
    if window == "outside":
        return delta_seconds > 15 * 60
    return False


def _hotel_count_matching_room_service_orders(
    database: Mapping[str, Any],
    *,
    status: str | None = None,
    window: str | None = None,
) -> int:
    orders = database.get("room_service_orders")
    if not isinstance(orders, Mapping):
        return 0
    return sum(
        1
        for order in orders.values()
        if isinstance(order, Mapping)
        and _hotel_room_service_order_matches(database, order, status=status, window=window)
    )


def _hotel_room_service_requirements_from_trigger(trigger: RepairTrigger) -> list[tuple[str, str | None]]:
    identity = trigger.filter_name or trigger.details.get("source_filter") or trigger.details.get("filter_name")
    prompt = trigger.prompt or ""
    requirements: list[tuple[str, str | None]] = []
    if identity in {
        "HotelTaskSequenceFilter.filtersequence_cancelroomservice_requires_existing_order",
        "HotelTaskSequenceFilter.filtersequence_cancelroomservice_requires_initial_orders",
    }:
        return [("in-progress", None)] * _hotel_needed_count_from_prompt(prompt)
    if identity == "HotelTaskSequenceFilter.filtersequence_cancelroomservice_requires_status_mix":
        for status in ("in-progress", "completed"):
            for match in re.findall(
                rf"at least\s+(\d+)\s+initial room service order\(s\) are status '{re.escape(status)}'",
                prompt,
                flags=re.IGNORECASE,
            ):
                requirements.extend((status, None) for _ in range(max(1, int(match))))
        return requirements or [("in-progress", None)] * _hotel_needed_count_from_prompt(prompt)
    if identity in {
        "HotelTaskSequenceFilter.filtersequence_cancelroomservice_requires_compatible_orders",
        "HotelTaskSequenceFilter.filtersequence_cancelroomservice_requires_window_mix",
    }:
        tail = prompt.split("Required order categories:", 1)[-1]
        tail = tail.split("checked-in guest rooms:", 1)[-1]
        for raw_part in tail.rstrip(".").split(";"):
            part = raw_part.strip().lower()
            if not part or "/" not in part:
                continue
            status_text, window_text = [chunk.strip() for chunk in part.split("/", 1)]
            status = "completed" if "completed" in status_text else "in-progress"
            if "more than 15 minutes" in window_text:
                window = "outside"
            elif "within 15 minutes" in window_text:
                window = "within"
            else:
                window = None
            requirements.append((status, window))
        return requirements or [("in-progress", "within")]
    return [("in-progress", None)] * _hotel_needed_count_from_prompt(prompt)


class HotelInitialDatabaseRepair(BaseSemanticRepair):
    domain = "hotel"
    phase = "initial_database"

    def repair_rules(self) -> Sequence[RepairRule]:
        database_consistency_filters = (
            "HotelDatabaseFilter.filterdatabase_bookings_schema_valid",
            "HotelDatabaseFilter.filterdatabase_booking_blocks_room_dates",
            "HotelDatabaseFilter.filterdatabase_reserved_slots_not_available",
            "HotelDatabaseFilter.filterdatabase_room_assignments_valid",
            "HotelDatabaseFilter.filterdatabase_room_checkins_valid",
            "HotelDatabaseFilter.filterdatabase_no_overlapping_bookings_per_guest",
            "HotelDatabaseFilter.filterdatabase_room_service_orders_valid",
            "HotelDatabaseFilter.filterdatabase_room_dates_not_before_interaction",
        )
        room_service_filters = (
            "HotelTaskSequenceFilter.filtersequence_cancelroomservice_requires_existing_order",
            "HotelTaskSequenceFilter.filtersequence_cancelroomservice_requires_initial_orders",
            "HotelTaskSequenceFilter.filtersequence_cancelroomservice_requires_status_mix",
            "HotelTaskSequenceFilter.filtersequence_cancelroomservice_requires_compatible_orders",
            "HotelTaskSequenceFilter.filtersequence_cancelroomservice_requires_window_mix",
        )
        rules: list[RepairRule] = [
            RepairRule(
                trigger_identity=identity,
                handler=self._repair_generated_database_consistency,
                reason="hotel database consistency repair was applied for a specific failed database filter",
            )
            for identity in database_consistency_filters
        ]
        rules.extend(
            RepairRule(
                trigger_identity=identity,
                handler=self._repair_room_service_support,
                reason="hotel initial database was given compatible checked-in room-service order support",
            )
            for identity in room_service_filters
        )
        rules.extend(
            [
                RepairRule(
                    trigger_identity="HotelDatabaseFilter.filterdatabase_loyalty_member_tiers_valid",
                    handler=self._repair_loyalty_member_tiers,
                    reason="hotel loyalty member tiers were normalized for the failed database filter",
                ),
                RepairRule(
                    trigger_identity="HotelTaskSequenceFilter.filtersequence_cancelreservation_requires_existing_booking",
                    handler=self._repair_confirmed_booking_support,
                    reason="hotel initial database was given confirmed booking support for cancellation",
                ),
                RepairRule(
                    trigger_identity="HotelTaskSequenceFilter.filtersequence_checkin_requires_existing_booking",
                    handler=self._repair_confirmed_booking_support,
                    reason="hotel initial database was given confirmed booking support for check-in",
                ),
                RepairRule(
                    trigger_identity="HotelTaskSequenceFilter.filtersequence_checkin_resource_sufficiency",
                    handler=self._repair_checked_in_booking_support,
                    reason="hotel initial database was given enough active checked-in rooms for check-in, checkout, and room-change pressure",
                ),
                RepairRule(
                    trigger_identity="HotelTaskSequenceFilter.filtersequence_roomchange_requires_no_remaining_nights_guest",
                    handler=self._repair_no_remaining_room_change_guest,
                    reason="hotel initial database was given a checked-in guest whose stay has no remaining nights",
                ),
                RepairRule(
                    trigger_identity="HotelTaskSequenceFilter.filtersequence_before_modification_deadline_requires_bookings",
                    handler=self._repair_deadline_booking_support,
                    reason="hotel initial database was given confirmed bookings on the required side of the modification deadline",
                ),
                RepairRule(
                    trigger_identity="HotelTaskSequenceFilter.filtersequence_modifyreservation_requires_second_booking",
                    handler=self._repair_two_bookings_same_guest,
                    reason="hotel initial database was given two distinct bookings for one guest",
                ),
                RepairRule(
                    trigger_identity="HotelTaskSequenceFilter.filtersequence_modifyreservation_requires_compatible_confirmed_booking",
                    handler=self._repair_modify_reservation_confirmed_booking_support,
                    reason="hotel initial database was given confirmed bookings matching modify_reservation membership and deadline requirements",
                ),
                RepairRule(
                    trigger_identity="HotelTaskSequenceFilter.filtersequence_roomservice_daily_limit_capacity",
                    handler=self._repair_checked_in_booking_support,
                    reason="hotel initial database was given enough checked-in guests for room-service demand",
                ),
                RepairRule(
                    trigger_identity="HotelTaskSequenceFilter.filtersequence_roomservice_daily_limit_requires_overlimit",
                    handler=self._repair_non_loyal_room_service_limit_support,
                    reason="hotel initial database was given a checked-in guest at the room-service daily limit",
                ),
                RepairRule(
                    trigger_identity="HotelTaskSequenceFilter.filtersequence_place_roomservice_requires_non_loyal_checkedin_guest",
                    handler=self._repair_non_loyal_checked_in_guest,
                    reason="hotel initial database was given a checked-in guest who is absent from loyalty_members",
                ),
                RepairRule(
                    trigger_identity="HotelTaskSequenceFilter.filtersequence_place_roomservice_requires_compatible_failure_guest",
                    handler=self._repair_non_loyal_room_service_limit_support,
                    reason="hotel initial database was given one non-loyal checked-in guest already at the room-service daily limit",
                ),
                RepairRule(
                    trigger_identity="HotelTaskSequenceFilter.filtersequence_place_roomservice_requires_loyal_limit_guest",
                    handler=self._repair_loyal_room_service_limit_support,
                    reason="hotel initial database was given one loyal checked-in guest already at the room-service daily limit",
                ),
                RepairRule(
                    trigger_identity="HotelTaskSequenceFilter.filtersequence_bookroom_requires_long_available_span",
                    handler=self._repair_long_available_booking_span,
                    reason="hotel initial database was given a long contiguous available room span for over-max-stay booking constraints",
                ),
                RepairRule(
                    trigger_identity="HotelTaskSequenceFilter.filtersequence_bookroom_requires_out_of_lead_available_span",
                    handler=self._repair_out_of_lead_available_booking_span,
                    reason="hotel initial database was given an available room span outside the booking lead-time window",
                ),
                RepairRule(
                    trigger_identity="HotelTaskSequenceFilter.filtersequence_place_roomservice_requires_low_point_loyalty_guest",
                    handler=self._repair_low_point_loyalty_guest,
                    reason="hotel initial database was given a checked-in loyalty member with too few points for loyalty-point room service",
                ),
                RepairRule(
                    trigger_identity="HotelTaskSequenceFilter.filtersequence_interaction_time_requirements",
                    handler=self._repair_interaction_time_support,
                    reason="hotel interaction_time was adjusted for fixed time-only constraints",
                ),
            ]
        )
        return rules

    def apply_repair(
        self,
        *,
        target: dict[str, Any],
        triggers: list[RepairTrigger],
        dep_params: Mapping[str, Any] | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        repaired, _events = self.apply_triggered_rules(
            target=target,
            triggers=triggers,
            dep_params=dep_params,
        )
        return repaired

    def _ensure_initial_shapes(self, database: dict[str, Any]) -> None:
        database.setdefault("interaction_time", "2024-12-02T20:04:31")
        database.setdefault("bookings", {})
        database.setdefault("room_assignment", {})
        database.setdefault("room_checkins", {})
        database.setdefault("room_service_orders", {})
        database.setdefault("loyalty_members", {})

    def _repair_generated_database_consistency(self, database: dict[str, Any], **_: Any) -> RepairRuleResult:
        self._ensure_initial_shapes(database)
        _hotel_repair_booking_schema(database, self.values)
        _hotel_ensure_assigned_rooms_exist(database)
        _hotel_repair_generated_database_consistency(database)
        _hotel_ensure_assigned_rooms_exist(database)
        _hotel_prune_availability_before_interaction(database)
        _hotel_remove_assigned_booking_dates_from_availability(database)
        return RepairRuleResult.changed()

    def _repair_loyalty_member_tiers(self, database: dict[str, Any], **_: Any) -> RepairRuleResult:
        self._ensure_initial_shapes(database)
        loyalty_members = database.get("loyalty_members")
        if not isinstance(loyalty_members, dict):
            return RepairRuleResult.unhandled(reason="hotel loyalty_members was not a repairable dictionary")
        changed = False
        valid_tiers = {"silver", "gold", "platinum"}
        for member in loyalty_members.values():
            if not isinstance(member, dict):
                continue
            tier = str(member.get("tier") or "").strip().lower()
            if tier not in valid_tiers:
                member["tier"] = "silver"
                changed = True
            elif member.get("tier") != tier:
                member["tier"] = tier
                changed = True
        if changed:
            return RepairRuleResult.changed()
        return RepairRuleResult.no_op()

    def _repair_confirmed_booking_support(self, database: dict[str, Any], *, trigger: RepairTrigger, **_: Any) -> RepairRuleResult:
        self._ensure_initial_shapes(database)
        self._add_confirmed_bookings(database, _hotel_needed_count_from_prompt(trigger.prompt or ""))
        return RepairRuleResult.changed()

    def _repair_deadline_booking_support(
        self,
        database: dict[str, Any],
        *,
        trigger: RepairTrigger,
        dep_params: Mapping[str, Any] | None = None,
        **_: Any,
    ) -> RepairRuleResult:
        self._ensure_initial_shapes(database)
        prompt = trigger.prompt or ""
        self._add_deadline_bookings(
            database,
            _hotel_needed_count_from_prompt(prompt),
            prompt=prompt.lower(),
            dep_params=dep_params,
        )
        return RepairRuleResult.changed()

    def _repair_two_bookings_same_guest(self, database: dict[str, Any], **_: Any) -> RepairRuleResult:
        self._ensure_initial_shapes(database)
        self._add_two_bookings_same_guest(database)
        return RepairRuleResult.changed()

    def _repair_modify_reservation_confirmed_booking_support(
        self,
        database: dict[str, Any],
        *,
        dep_params: Mapping[str, Any] | None = None,
        action_task_perms: Sequence[Mapping[tuple, int]] | None = None,
        actions: Sequence[str] | None = None,
        **_: Any,
    ) -> RepairRuleResult:
        self._ensure_initial_shapes(database)
        before = copy.deepcopy(database)
        _hotel_ensure_modify_reservation_room_support(database)
        specs = _hotel_modify_reservation_support_specs(actions, action_task_perms)
        if not specs:
            specs = [("member", "before")]
        for idx, (membership, deadline) in enumerate(specs):
            if not self._has_modify_reservation_support_booking(database, membership, deadline, dep_params):
                self._add_modify_reservation_support_booking(
                    database,
                    membership=membership,
                    deadline=deadline,
                    dep_params=dep_params,
                    index=idx,
                )
        if database == before:
            return RepairRuleResult.no_op()
        return RepairRuleResult.changed()

    def _repair_checked_in_booking_support(self, database: dict[str, Any], *, trigger: RepairTrigger, **_: Any) -> RepairRuleResult:
        self._ensure_initial_shapes(database)
        self._add_checked_in_bookings(database, _hotel_needed_count_from_prompt(trigger.prompt or ""))
        return RepairRuleResult.changed()

    def _repair_no_remaining_room_change_guest(self, database: dict[str, Any], **_: Any) -> RepairRuleResult:
        self._ensure_initial_shapes(database)
        if _hotel_has_checked_in_guest_without_remaining_nights(database):
            return RepairRuleResult.no_op()
        self._add_no_remaining_room_change_guest(database)
        return RepairRuleResult.changed()

    def _repair_room_service_support(self, database: dict[str, Any], *, trigger: RepairTrigger, **_: Any) -> RepairRuleResult:
        self._ensure_initial_shapes(database)
        self._add_room_service_support(database, _hotel_room_service_requirements_from_trigger(trigger))
        return RepairRuleResult.changed()

    def _repair_non_loyal_checked_in_guest(self, database: dict[str, Any], **_: Any) -> RepairRuleResult:
        self._ensure_initial_shapes(database)
        self._add_non_loyal_checked_in_guest(database)
        return RepairRuleResult.changed()

    def _repair_non_loyal_room_service_limit_support(
        self,
        database: dict[str, Any],
        *,
        dep_params: Mapping[str, Any] | None = None,
        **_: Any,
    ) -> RepairRuleResult:
        self._ensure_initial_shapes(database)
        max_daily = 3
        if isinstance(dep_params, Mapping) and isinstance(dep_params.get("max_room_service_orders_per_day"), int):
            max_daily = max(1, int(dep_params["max_room_service_orders_per_day"]))
        self._add_non_loyal_checked_in_guest(database, room_service_count=max_daily)
        return RepairRuleResult.changed()

    def _repair_loyal_room_service_limit_support(
        self,
        database: dict[str, Any],
        *,
        dep_params: Mapping[str, Any] | None = None,
        **_: Any,
    ) -> RepairRuleResult:
        self._ensure_initial_shapes(database)
        max_daily = 3
        if isinstance(dep_params, Mapping) and isinstance(dep_params.get("max_room_service_orders_per_day"), int):
            max_daily = max(1, int(dep_params["max_room_service_orders_per_day"]))
        self._add_loyal_checked_in_guest(database, room_service_count=max_daily)
        return RepairRuleResult.changed()

    def _repair_long_available_booking_span(
        self,
        database: dict[str, Any],
        *,
        dep_params: Mapping[str, Any] | None = None,
        **_: Any,
    ) -> RepairRuleResult:
        self._ensure_initial_shapes(database)
        max_stays = 10
        if isinstance(dep_params, Mapping) and isinstance(dep_params.get("max_stays"), int):
            max_stays = max(1, int(dep_params["max_stays"]))
        self._add_long_available_booking_span(database, max_stays + 1)
        return RepairRuleResult.changed()

    def _repair_out_of_lead_available_booking_span(
        self,
        database: dict[str, Any],
        *,
        dep_params: Mapping[str, Any] | None = None,
        action_task_perms: Sequence[Mapping[tuple, int]] | None = None,
        **_: Any,
    ) -> RepairRuleResult:
        self._ensure_initial_shapes(database)
        min_nights = 2
        max_stays = 10
        if isinstance(dep_params, Mapping) and isinstance(dep_params.get("max_stays"), int):
            max_stays = max(1, int(dep_params["max_stays"]))
        for perm in action_task_perms or []:
            expectations = _constraint_expectations(perm)
            if (
                _hotel_expectation_value(expectations, "room_type_available_for_dates") is True
                and _hotel_expectation_value(expectations, "is_booking_date_within_lead_time_range") is False
                and _hotel_expectation_value(expectations, "has_exceeded_maximum_stays") is True
            ):
                min_nights = max(min_nights, max_stays + 1)
        self._add_out_of_lead_available_booking_span(database, min_nights, dep_params)
        return RepairRuleResult.changed()

    def _repair_low_point_loyalty_guest(self, database: dict[str, Any], **_: Any) -> RepairRuleResult:
        self._ensure_initial_shapes(database)
        self._add_low_point_loyalty_guest(database)
        return RepairRuleResult.changed()

    def _repair_interaction_time_support(
        self,
        database: dict[str, Any],
        *,
        dep_params: Mapping[str, Any] | None = None,
        action_task_perms: Sequence[Mapping[tuple, int]] | None = None,
        **_: Any,
    ) -> RepairRuleResult:
        self._ensure_initial_shapes(database)
        interaction_date = _hotel_interaction_date(database).strftime("%Y-%m-%d")
        needs_after_checkin = any(
            _hotel_expectation_value(_constraint_expectations(perm), "after_check_in_time") is True
            for perm in action_task_perms or []
        )
        needs_before_checkout = any(
            _hotel_expectation_value(_constraint_expectations(perm), "before_check_out_time") is True
            for perm in action_task_perms or []
        )
        room_service_hours_expected = None
        for perm in action_task_perms or []:
            expectation = _hotel_expectation_value(_constraint_expectations(perm), "within_room_service_hours")
            if expectation is False:
                room_service_hours_expected = False
                break
            if expectation is True:
                room_service_hours_expected = True

        if needs_after_checkin:
            check_in_time = "15:00"
            if isinstance(dep_params, Mapping) and isinstance(dep_params.get("check_in_time"), str):
                check_in_time = dep_params["check_in_time"]
            try:
                database["interaction_time"] = (
                    datetime.strptime(f"{interaction_date}T{check_in_time}:00", "%Y-%m-%dT%H:%M:%S")
                    + timedelta(minutes=30)
                ).strftime("%Y-%m-%dT%H:%M:%S")
            except ValueError:
                database["interaction_time"] = f"{interaction_date}T15:30:00"
        elif needs_before_checkout:
            check_out_time = "11:00"
            if isinstance(dep_params, Mapping) and isinstance(dep_params.get("check_out_time"), str):
                check_out_time = dep_params["check_out_time"]
            try:
                database["interaction_time"] = (
                    datetime.strptime(f"{interaction_date}T{check_out_time}:00", "%Y-%m-%dT%H:%M:%S")
                    - timedelta(minutes=30)
                ).strftime("%Y-%m-%dT%H:%M:%S")
            except ValueError:
                database["interaction_time"] = f"{interaction_date}T10:00:00"

        if room_service_hours_expected is not None:
            room_service_start = "8:00"
            room_service_end = "22:00"
            if isinstance(dep_params, Mapping):
                if isinstance(dep_params.get("room_service_start"), str):
                    room_service_start = dep_params["room_service_start"]
                if isinstance(dep_params.get("room_service_end"), str):
                    room_service_end = dep_params["room_service_end"]
            try:
                start_dt = datetime.strptime(f"{interaction_date}T{room_service_start}:00", "%Y-%m-%dT%H:%M:%S")
                end_dt = datetime.strptime(f"{interaction_date}T{room_service_end}:00", "%Y-%m-%dT%H:%M:%S")
                if room_service_hours_expected:
                    current_dt = datetime.strptime(str(database.get("interaction_time")), "%Y-%m-%dT%H:%M:%S")
                    if not (start_dt <= current_dt <= end_dt):
                        database["interaction_time"] = (start_dt + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%S")
                elif needs_before_checkout and not needs_after_checkin:
                    database["interaction_time"] = (start_dt - timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%S")
                else:
                    database["interaction_time"] = (end_dt + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%S")
            except ValueError:
                database["interaction_time"] = (
                    f"{interaction_date}T08:30:00"
                    if room_service_hours_expected
                    else f"{interaction_date}T22:30:00"
                )
        return RepairRuleResult.changed()

    def _guest_name(self, label: str) -> str:
        return self.values.person(label)["name"]

    def _add_confirmed_bookings(self, database: dict[str, Any], needed: int) -> None:
        existing = _count_bookings_with_status(database, {"confirmed"})
        for idx in range(max(0, needed - existing)):
            label = f"confirmed:{idx}:{len(database.get('bookings', {}))}"
            booking_id = self.values.hotel_booking_id(label)
            room_id = _hotel_next_room_id(database, label)
            start = _hotel_interaction_date(database) + timedelta(days=5 + idx)
            _hotel_add_cedar_booking(
                database,
                booking_id=booking_id,
                guest=self._guest_name(label),
                room_id=room_id,
                check_in_date=start.strftime("%Y-%m-%d"),
                check_out_date=(start + timedelta(days=2)).strftime("%Y-%m-%d"),
                status="confirmed",
            )

    def _add_deadline_bookings(
        self,
        database: dict[str, Any],
        needed: int,
        *,
        prompt: str,
        dep_params: Mapping[str, Any] | None,
    ) -> None:
        try:
            interaction_dt = datetime.strptime(str(database.get("interaction_time")), "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            interaction_dt = datetime(2024, 12, 2, 20, 4, 31)
        check_in_time = "15:00"
        deadline_hours = 48
        if isinstance(dep_params, Mapping):
            if isinstance(dep_params.get("check_in_time"), str):
                check_in_time = dep_params["check_in_time"]
            if isinstance(dep_params.get("modification_deadline_hours"), int):
                deadline_hours = dep_params["modification_deadline_hours"]
        want_before = "before the modification deadline" in prompt

        def matches_deadline(booking: Mapping[str, Any]) -> bool:
            if booking.get("status") != "confirmed":
                return False
            try:
                check_in_dt = datetime.strptime(
                    f"{booking.get('check_in_date')}T{check_in_time}:00",
                    "%Y-%m-%dT%H:%M:%S",
                )
            except (TypeError, ValueError):
                return False
            is_before = interaction_dt <= check_in_dt - timedelta(hours=deadline_hours)
            return is_before == want_before

        bookings = database.get("bookings")
        existing = (
            sum(1 for booking in bookings.values() if isinstance(booking, Mapping) and matches_deadline(booking))
            if isinstance(bookings, Mapping)
            else 0
        )
        for idx in range(max(0, needed - existing)):
            label = f"deadline:{'before' if want_before else 'after'}:{idx}:{len(database.get('bookings', {}))}"
            booking_id = self.values.hotel_booking_id(label)
            room_id = _hotel_next_room_id(database, label)
            if want_before:
                start = interaction_dt + timedelta(hours=deadline_hours + 24 + 24 * idx)
            else:
                start = interaction_dt + timedelta(days=1 + idx)
            _hotel_add_cedar_booking(
                database,
                booking_id=booking_id,
                guest=self._guest_name(label),
                room_id=room_id,
                check_in_date=start.strftime("%Y-%m-%d"),
                check_out_date=(start + timedelta(days=2)).strftime("%Y-%m-%d"),
                status="confirmed",
            )

    def _add_two_bookings_same_guest(self, database: dict[str, Any]) -> None:
        bookings = database.get("bookings")
        if isinstance(bookings, Mapping):
            counts: dict[str, int] = {}
            for booking in bookings.values():
                if not isinstance(booking, Mapping):
                    continue
                guest = booking.get("guest")
                if isinstance(guest, str):
                    counts[guest] = counts.get(guest, 0) + 1
            if any(count >= 2 for count in counts.values()):
                return
        label = f"paired:{len(database.get('bookings', {}))}"
        guest = self._guest_name(label)
        start = _hotel_interaction_date(database) + timedelta(days=6)
        for idx in range(2):
            booking_label = f"{label}:{idx}"
            _hotel_add_cedar_booking(
                database,
                booking_id=self.values.hotel_booking_id(booking_label),
                guest=guest,
                room_id=_hotel_next_room_id(database, booking_label),
                check_in_date=(start + timedelta(days=idx * 3)).strftime("%Y-%m-%d"),
                check_out_date=(start + timedelta(days=idx * 3 + 2)).strftime("%Y-%m-%d"),
                status="confirmed",
            )

    def _ensure_modify_reservation_room_support(self, database: dict[str, Any]) -> None:
        _hotel_ensure_modify_reservation_room_support(database)

    def _has_modify_reservation_support_booking(
        self,
        database: dict[str, Any],
        membership: str,
        deadline: str,
        dep_params: Mapping[str, Any] | None,
    ) -> bool:
        bookings = database.get("bookings")
        if not isinstance(bookings, Mapping):
            return False
        tiers_by_guest = _hotel_loyalty_tiers_by_guest(database)
        for booking in bookings.values():
            if not isinstance(booking, Mapping) or booking.get("status") != "confirmed":
                continue
            guest = booking.get("guest")
            if not isinstance(guest, str):
                continue
            tier = tiers_by_guest.get(guest)
            if membership == "gold" and tier not in {"gold", "platinum"}:
                continue
            if membership == "member" and tier is None:
                continue
            if membership == "non_member" and tier is not None:
                continue
            if deadline == "any":
                return True
            if _hotel_booking_matches_deadline(
                booking,
                database,
                dep_params,
                [("before_modification_deadline", {}, deadline == "before")],
            ):
                return True
        return False

    def _add_modify_reservation_support_booking(
        self,
        database: dict[str, Any],
        *,
        membership: str,
        deadline: str,
        dep_params: Mapping[str, Any] | None,
        index: int,
    ) -> None:
        interaction_dt = _hotel_interaction_date(database)
        deadline_hours = 48
        if isinstance(dep_params, Mapping) and isinstance(dep_params.get("modification_deadline_hours"), int):
            deadline_hours = dep_params["modification_deadline_hours"]
        if deadline == "after":
            start = interaction_dt + timedelta(days=1 + index)
        else:
            start = interaction_dt + timedelta(hours=deadline_hours + 24 + 24 * index)
        label = f"modify-support:{membership}:{deadline}:{index}:{len(database.get('bookings', {}))}"
        if membership == "gold":
            guest = f"Jonah Patel Modify {index}"
            tier = "gold"
        elif membership == "member":
            guest = f"Sofia Lin Modify {index}"
            tier = "silver"
        else:
            guest = f"Maya Porter Modify {index}"
            tier = None
        loyalty_members = database.setdefault("loyalty_members", {})
        if isinstance(loyalty_members, dict) and tier is not None:
            loyalty_members[f"HTB_MODIFY_{membership.upper()}_{index}"] = {
                "name": guest,
                "loyalty_points": 1500 if tier == "gold" else 500,
                "tier": tier,
            }
        _hotel_add_cedar_booking(
            database,
            booking_id=self.values.hotel_booking_id(label),
            guest=guest,
            room_id=_hotel_next_room_id(database, label),
            check_in_date=start.strftime("%Y-%m-%d"),
            check_out_date=(start + timedelta(days=2)).strftime("%Y-%m-%d"),
            status="confirmed",
        )

    def _add_checked_in_bookings(self, database: dict[str, Any], needed: int) -> None:
        existing = _count_checked_in_bookings(database)
        for idx in range(max(0, needed - existing)):
            label = f"checked-in:{idx}:{len(database.get('bookings', {}))}"
            booking_id = self.values.hotel_booking_id(label)
            room_id = _hotel_next_room_id(database, label)
            start = _hotel_interaction_date(database)
            _hotel_add_cedar_booking(
                database,
                booking_id=booking_id,
                guest=self._guest_name(label),
                room_id=room_id,
                check_in_date=start.strftime("%Y-%m-%d"),
                check_out_date=(start + timedelta(days=2)).strftime("%Y-%m-%d"),
                status="checked-in",
                checked_in=True,
            )

    def _add_no_remaining_room_change_guest(self, database: dict[str, Any]) -> None:
        label = f"room-change-no-remaining:{len(database.get('bookings', {}))}"
        interaction_dt = _hotel_interaction_date(database)
        _hotel_add_cedar_booking(
            database,
            booking_id=self.values.hotel_booking_id(label),
            guest=self._guest_name(label),
            room_id=_hotel_next_room_id(database, label),
            check_in_date=(interaction_dt - timedelta(days=1)).strftime("%Y-%m-%d"),
            check_out_date=interaction_dt.strftime("%Y-%m-%d"),
            status="checked-in",
            checked_in=True,
        )

    def _add_room_service_support(self, database: dict[str, Any], requirements: Sequence[tuple[str, str | None]]) -> None:
        needed_rooms = max(1, len(requirements))
        self._add_checked_in_bookings(database, needed_rooms)
        room_checkins = database.get("room_checkins")
        rooms = list(room_checkins.keys()) if isinstance(room_checkins, Mapping) else []
        orders = database.setdefault("room_service_orders", {})
        targets: dict[tuple[str, str | None], int] = {}
        for requirement in requirements:
            targets[requirement] = targets.get(requirement, 0) + 1
        added = 0
        for (status, window), needed in targets.items():
            existing = _hotel_count_matching_room_service_orders(database, status=status, window=window)
            for idx in range(max(0, needed - existing)):
                room_idx = added + idx
                room_id = str(rooms[room_idx % len(rooms)]) if rooms else _hotel_next_room_id(database, f"room-service:{room_idx}")
                minutes_before_interaction = 30 if window == "outside" else 5
                _hotel_add_room_service_order(
                    database,
                    order_id=self.values.room_service_order_id(
                        f"room-service:{room_idx}:{len(orders)}:{status}:{window}"
                    ),
                    room_id=room_id,
                    status=status,
                    minutes_before_interaction=minutes_before_interaction,
                )
            added += max(0, needed - existing)

    def _add_non_loyal_checked_in_guest(self, database: dict[str, Any], room_service_count: int = 0) -> None:
        loyalty_members = database.get("loyalty_members")
        loyalty_names = {
            entry.get("name")
            for entry in loyalty_members.values()
            if isinstance(entry, Mapping) and isinstance(entry.get("name"), str)
        } if isinstance(loyalty_members, Mapping) else set()
        bookings = database.get("bookings")
        room_assignment = database.get("room_assignment")
        room_checkins = database.get("room_checkins")
        if isinstance(bookings, Mapping) and isinstance(room_assignment, Mapping) and isinstance(room_checkins, Mapping):
            interaction_date = _hotel_interaction_date(database).strftime("%Y-%m-%d")
            for room_id, checkin in room_checkins.items():
                if not isinstance(checkin, Mapping):
                    continue
                booking_id = checkin.get("booking_id")
                if room_assignment.get(booking_id) != room_id:
                    continue
                booking = bookings.get(booking_id)
                if not isinstance(booking, Mapping) or booking.get("status") != "checked-in":
                    continue
                guest = booking.get("guest")
                if not isinstance(guest, str) or guest in loyalty_names:
                    continue
                if room_service_count:
                    service_record = booking.get("room_service")
                    current_count = service_record.get(interaction_date, 0) if isinstance(service_record, Mapping) else 0
                    if not isinstance(current_count, int) or current_count < room_service_count:
                        continue
                return
        label = f"non-loyal-checked-in:{len(database.get('bookings', {}))}"
        guest = self._guest_name(label)
        while guest in loyalty_names:
            guest = f"{guest} Nonmember"
        booking_id = self.values.hotel_booking_id(label)
        room_id = _hotel_next_room_id(database, label)
        start = _hotel_interaction_date(database)
        _hotel_add_cedar_booking(
            database,
            booking_id=booking_id,
            guest=guest,
            room_id=room_id,
            check_in_date=start.strftime("%Y-%m-%d"),
            check_out_date=(start + timedelta(days=2)).strftime("%Y-%m-%d"),
            status="checked-in",
            room_service_count=room_service_count,
            checked_in=True,
        )

    def _add_loyal_checked_in_guest(self, database: dict[str, Any], room_service_count: int = 0) -> None:
        label = f"loyal-checked-in:{len(database.get('bookings', {}))}"
        guest = f"Clara Bennett Loyalty Member {len(database.get('bookings', {}))}"
        loyalty_members = database.setdefault("loyalty_members", {})
        if isinstance(loyalty_members, dict):
            loyalty_members[f"HTB_LOYAL_LIMIT_{len(loyalty_members)}"] = {
                "name": guest,
                "loyalty_points": 500,
                "tier": "silver",
            }
        booking_id = self.values.hotel_booking_id(label)
        room_id = _hotel_next_room_id(database, label)
        start = _hotel_interaction_date(database)
        _hotel_add_cedar_booking(
            database,
            booking_id=booking_id,
            guest=guest,
            room_id=room_id,
            check_in_date=start.strftime("%Y-%m-%d"),
            check_out_date=(start + timedelta(days=2)).strftime("%Y-%m-%d"),
            status="checked-in",
            room_service_count=room_service_count,
            checked_in=True,
        )

    def _add_long_available_booking_span(self, database: dict[str, Any], min_nights: int) -> None:
        if _hotel_available_room_type_span(database, min_nights=min_nights)[0] is not None:
            return
        label = f"long-span:{min_nights}:{len(database.get('rooms', {}))}"
        room_type = "double"
        room_id = _hotel_next_room_id(database, label)
        _hotel_ensure_room(database, room_type, room_id)
        rooms = database.get("rooms")
        if not isinstance(rooms, dict):
            return
        room_block = rooms.get(room_type)
        if not isinstance(room_block, dict):
            return
        room_block["price_per_night"] = max(float(room_block.get("price_per_night", 110) or 110), 110)
        availability = room_block.setdefault("availability", {})
        if not isinstance(availability, dict):
            return
        start = _hotel_interaction_date(database) + timedelta(days=5)
        availability[room_id] = [
            (start + timedelta(days=offset)).strftime("%Y-%m-%d")
            for offset in range(min_nights + 1)
        ]

    def _add_out_of_lead_available_booking_span(
        self,
        database: dict[str, Any],
        min_nights: int,
        dep_params: Mapping[str, Any] | None,
    ) -> None:
        earliest, latest = _hotel_out_of_lead_bounds(database, dep_params)
        if _hotel_available_room_type_span(
            database,
            min_nights=min_nights,
            earliest_check_in=earliest,
            latest_check_in=latest,
        )[0] is not None:
            return
        label = f"out-of-lead-span:{min_nights}:{len(database.get('rooms', {}))}"
        room_type = "double"
        room_id = _hotel_next_room_id(database, label)
        _hotel_ensure_room(database, room_type, room_id)
        rooms = database.get("rooms")
        if not isinstance(rooms, dict):
            return
        room_block = rooms.get(room_type)
        if not isinstance(room_block, dict):
            return
        room_block["price_per_night"] = max(float(room_block.get("price_per_night", 120) or 120), 120)
        availability = room_block.setdefault("availability", {})
        if not isinstance(availability, dict):
            return
        availability[room_id] = [
            (earliest + timedelta(days=offset)).strftime("%Y-%m-%d")
            for offset in range(min_nights + 1)
        ]

    def _add_low_point_loyalty_guest(self, database: dict[str, Any]) -> None:
        guest = "Iris Kim Arrived"
        loyalty_members = database.setdefault("loyalty_members", {})
        if isinstance(loyalty_members, dict):
            loyalty_members["HTB_LOW_POINTS"] = {"name": guest, "loyalty_points": 5, "tier": "silver"}
        bookings = database.get("bookings")
        room_assignment = database.get("room_assignment")
        room_checkins = database.get("room_checkins")
        if isinstance(bookings, Mapping) and isinstance(room_assignment, Mapping) and isinstance(room_checkins, Mapping):
            for booking_id, booking in bookings.items():
                if not isinstance(booking, Mapping) or booking.get("guest") != guest or booking.get("status") != "checked-in":
                    continue
                room_id = room_assignment.get(booking_id)
                if isinstance(room_id, str) and isinstance(room_checkins.get(room_id), Mapping):
                    return
        label = f"low-points:{len(database.get('bookings', {}))}"
        booking_id = self.values.hotel_booking_id(label)
        room_id = _hotel_next_room_id(database, label)
        start = _hotel_interaction_date(database)
        _hotel_add_cedar_booking(
            database,
            booking_id=booking_id,
            guest=guest,
            room_id=room_id,
            check_in_date=start.strftime("%Y-%m-%d"),
            check_out_date=(start + timedelta(days=2)).strftime("%Y-%m-%d"),
            status="checked-in",
            checked_in=True,
        )



def _hotel_loyalty_tiers_by_guest(database: Mapping[str, Any]) -> dict[str, str]:
    loyalty_members = database.get("loyalty_members")
    if not isinstance(loyalty_members, Mapping):
        return {}
    tiers = {}
    for entry in loyalty_members.values():
        if not isinstance(entry, Mapping):
            continue
        name = entry.get("name")
        tier = entry.get("tier")
        if isinstance(name, str) and isinstance(tier, str):
            tiers[name] = tier.lower()
    return tiers


def _hotel_guest_satisfies_membership_expectations(
    guest: str,
    tiers_by_guest: Mapping[str, str],
    expectations: list[tuple[str, dict[str, Any], bool]],
) -> bool:
    tier = tiers_by_guest.get(guest)
    is_member = tier is not None
    is_gold_or_higher = tier in {"gold", "platinum"}
    for name, _mapping, expected in expectations:
        if name == "internal_is_loyalty_member" and is_member != expected:
            return False
        if name == "is_gold_or_higher_member" and is_gold_or_higher != expected:
            return False
    return True


def _hotel_booking_matches_deadline(
    booking: Mapping[str, Any],
    database: Mapping[str, Any],
    dep_params: Mapping[str, Any] | None,
    expectations: list[tuple[str, dict[str, Any], bool]],
) -> bool:
    deadline_expectations = [
        expected for name, _mapping, expected in expectations if name == "before_modification_deadline"
    ]
    if not deadline_expectations:
        return True
    if not isinstance(dep_params, Mapping):
        return False
    interaction_time = database.get("interaction_time")
    check_in_time = dep_params.get("check_in_time", "15:00")
    deadline_hours = dep_params.get("modification_deadline_hours", 48)
    check_in_date = booking.get("check_in_date")
    if not isinstance(interaction_time, str) or not isinstance(check_in_time, str) or not isinstance(check_in_date, str):
        return False
    try:
        interaction_dt = datetime.strptime(interaction_time, "%Y-%m-%dT%H:%M:%S")
        check_in_dt = datetime.strptime(f"{check_in_date}T{check_in_time}:00", "%Y-%m-%dT%H:%M:%S")
        deadline_dt = check_in_dt - timedelta(hours=int(deadline_hours))
    except (TypeError, ValueError):
        return False
    before_deadline = interaction_dt <= deadline_dt
    return all(before_deadline == expected for expected in deadline_expectations)


def _hotel_available_room_type_span(
    database: Mapping[str, Any],
    *,
    min_nights: int = 2,
    earliest_check_in: datetime | None = None,
    latest_check_in: datetime | None = None,
    room_types: set[str] | None = None,
) -> tuple[str | None, str | None, str | None]:
    rooms = database.get("rooms")
    if not isinstance(rooms, Mapping):
        return None, None, None
    for room_type, room_block in rooms.items():
        if not isinstance(room_type, str) or not isinstance(room_block, Mapping):
            continue
        if room_types is not None and room_type not in room_types:
            continue
        availability = room_block.get("availability")
        if not isinstance(availability, Mapping):
            continue
        for dates in availability.values():
            if not isinstance(dates, list):
                continue
            parsed_dates = []
            for value in dates:
                if not isinstance(value, str):
                    continue
                try:
                    parsed_dates.append(datetime.strptime(value, "%Y-%m-%d"))
                except ValueError:
                    continue
            parsed_dates = sorted(set(parsed_dates))
            date_set = set(parsed_dates)
            for start_dt in parsed_dates:
                if earliest_check_in is not None and start_dt < earliest_check_in:
                    continue
                if latest_check_in is not None and start_dt > latest_check_in:
                    continue
                required_dates = [start_dt + timedelta(days=offset) for offset in range(min_nights)]
                if all(required_dt in date_set for required_dt in required_dates):
                    return (
                        room_type,
                        start_dt.strftime("%Y-%m-%d"),
                        (start_dt + timedelta(days=min_nights)).strftime("%Y-%m-%d"),
                    )
    return None, None, None


def _hotel_expectation_value(
    expectations: list[tuple[str, dict[str, Any], bool]],
    relation_name: str,
) -> bool | None:
    for name, _mapping, expected in expectations:
        if name == relation_name:
            return expected
    return None


def _hotel_interaction_date(database: Mapping[str, Any]) -> datetime:
    interaction_time = database.get("interaction_time")
    if isinstance(interaction_time, str):
        try:
            return datetime.strptime(interaction_time.split("T")[0], "%Y-%m-%d")
        except ValueError:
            pass
    return datetime(2024, 12, 2)


def _hotel_booking_lead_bounds(
    database: Mapping[str, Any],
    dep_params: Mapping[str, Any] | None,
) -> tuple[datetime, datetime]:
    interaction_dt = _hotel_interaction_date(database)
    min_lead = 1
    max_lead = 30
    if isinstance(dep_params, Mapping):
        if isinstance(dep_params.get("min_booking_lead_time_days"), int):
            min_lead = max(0, int(dep_params["min_booking_lead_time_days"]))
        if isinstance(dep_params.get("max_booking_lead_time_days"), int):
            max_lead = max(min_lead, int(dep_params["max_booking_lead_time_days"]))
    return interaction_dt + timedelta(days=min_lead), interaction_dt + timedelta(days=max_lead)


def _hotel_out_of_lead_bounds(
    database: Mapping[str, Any],
    dep_params: Mapping[str, Any] | None,
) -> tuple[datetime, datetime]:
    _earliest, latest_in_lead = _hotel_booking_lead_bounds(database, dep_params)
    earliest = latest_in_lead + timedelta(days=1)
    return earliest, earliest + timedelta(days=14)


def _hotel_first_room_type(database: Mapping[str, Any]) -> str | None:
    rooms = database.get("rooms")
    if not isinstance(rooms, Mapping):
        return None
    for room_type in rooms:
        if isinstance(room_type, str):
            return room_type
    return None


def _hotel_room_type_price(database: Mapping[str, Any], room_type: str) -> float | None:
    rooms = database.get("rooms")
    if not isinstance(rooms, Mapping):
        return None
    room_block = rooms.get(room_type)
    if not isinstance(room_block, Mapping):
        return None
    price = room_block.get("price_per_night")
    if isinstance(price, (int, float)):
        return float(price)
    return None


def _hotel_cost_increasing_room_types(
    database: Mapping[str, Any],
    original_booking: Mapping[str, Any],
    *,
    min_nights: int,
    amount: float = 1,
) -> set[str]:
    original_room_type = original_booking.get("room_type")
    if not isinstance(original_room_type, str):
        return set()
    original_price = _hotel_room_type_price(database, original_room_type)
    if original_price is None:
        return set()
    try:
        old_in = datetime.strptime(str(original_booking.get("check_in_date")), "%Y-%m-%d")
        old_out = datetime.strptime(str(original_booking.get("check_out_date")), "%Y-%m-%d")
    except ValueError:
        return set()
    old_nights = max(1, (old_out - old_in).days)
    original_fee = old_nights * original_price
    rooms = database.get("rooms")
    if not isinstance(rooms, Mapping):
        return set()
    room_types = set()
    for room_type in rooms:
        if not isinstance(room_type, str):
            continue
        new_price = _hotel_room_type_price(database, room_type)
        if new_price is not None and (new_price * min_nights) - original_fee > amount:
            room_types.add(room_type)
    return room_types


def _hotel_room_type_is_available(
    database: Mapping[str, Any],
    room_type: str,
    check_in_date: str,
    check_out_date: str,
) -> bool:
    rooms = database.get("rooms")
    if not isinstance(rooms, Mapping):
        return False
    room_block = rooms.get(room_type)
    if not isinstance(room_block, Mapping):
        return False
    availability = room_block.get("availability")
    if not isinstance(availability, Mapping):
        return False
    try:
        check_in_dt = datetime.strptime(check_in_date, "%Y-%m-%d")
        check_out_dt = datetime.strptime(check_out_date, "%Y-%m-%d")
    except ValueError:
        return False
    if check_out_dt <= check_in_dt:
        return False
    required_dates = {
        (check_in_dt + timedelta(days=offset)).strftime("%Y-%m-%d")
        for offset in range((check_out_dt - check_in_dt).days)
    }
    for dates in availability.values():
        if isinstance(dates, list) and required_dates.issubset(set(dates)):
            return True
    return False


def _hotel_unavailable_room_type_span(
    database: Mapping[str, Any],
    *,
    min_nights: int = 2,
    earliest_check_in: datetime | None = None,
    latest_check_in: datetime | None = None,
) -> tuple[str | None, str | None, str | None]:
    room_type = _hotel_first_room_type(database)
    if room_type is None:
        return None, None, None
    start_dt = earliest_check_in or _hotel_interaction_date(database)
    end_dt = latest_check_in or (start_dt + timedelta(days=30))
    cursor = start_dt
    while cursor <= end_dt:
        check_in = cursor.strftime("%Y-%m-%d")
        check_out = (cursor + timedelta(days=min_nights)).strftime("%Y-%m-%d")
        if not _hotel_room_type_is_available(database, room_type, check_in, check_out):
            return room_type, check_in, check_out
        cursor += timedelta(days=1)
    return room_type, end_dt.strftime("%Y-%m-%d"), (end_dt + timedelta(days=min_nights)).strftime("%Y-%m-%d")


def _hotel_any_booking(database: Mapping[str, Any]) -> Mapping[str, Any] | None:
    bookings = database.get("bookings")
    if not isinstance(bookings, Mapping):
        return None
    for booking in bookings.values():
        if isinstance(booking, Mapping):
            return booking
    return None


def _hotel_guest_booking_spans(database: Mapping[str, Any], guest: str) -> list[tuple[datetime, datetime]]:
    bookings = database.get("bookings")
    if not isinstance(bookings, Mapping):
        return []
    spans = []
    for booking in bookings.values():
        if not isinstance(booking, Mapping) or booking.get("guest") != guest:
            continue
        try:
            spans.append((
                datetime.strptime(str(booking.get("check_in_date")), "%Y-%m-%d"),
                datetime.strptime(str(booking.get("check_out_date")), "%Y-%m-%d"),
            ))
        except ValueError:
            continue
    return spans


def _hotel_guest_has_overlap(
    database: Mapping[str, Any],
    guest: str,
    check_in_date: str | None,
    check_out_date: str | None,
) -> bool:
    if check_in_date is None or check_out_date is None:
        return bool(_hotel_guest_booking_spans(database, guest))
    try:
        check_in_dt = datetime.strptime(check_in_date, "%Y-%m-%d")
        check_out_dt = datetime.strptime(check_out_date, "%Y-%m-%d")
    except ValueError:
        return True
    return any(check_in_dt < old_out and check_out_dt > old_in for old_in, old_out in _hotel_guest_booking_spans(database, guest))


def _hotel_unused_nonmember_guest(
    database: Mapping[str, Any],
    *,
    check_in_date: str | None = None,
    check_out_date: str | None = None,
) -> str:
    tiers_by_guest = _hotel_loyalty_tiers_by_guest(database)
    for idx in range(100):
        guest = "Maya Porter" if idx == 0 else f"Maya Porter {idx}"
        if guest in tiers_by_guest:
            continue
        if not _hotel_guest_has_overlap(database, guest, check_in_date, check_out_date):
            return guest
    return f"Maya Porter {uuid.uuid4().hex[:8]}"


def _hotel_unused_member_guest(
    database: Mapping[str, Any],
    *,
    gold_required: bool = False,
    check_in_date: str | None = None,
    check_out_date: str | None = None,
) -> str | None:
    tiers_by_guest = _hotel_loyalty_tiers_by_guest(database)
    preferred_prefix = "Jonah Patel " if gold_required else "Sofia Lin "
    preferred_guests = [
        guest
        for guest, tier in tiers_by_guest.items()
        if guest.startswith(preferred_prefix) and (not gold_required or tier in {"gold", "platinum"})
    ]
    fallback_guests = [
        guest
        for guest, tier in tiers_by_guest.items()
        if (tier in {"gold", "platinum"} if gold_required else True)
    ]
    for guest in [*preferred_guests, *fallback_guests]:
        if not _hotel_guest_has_overlap(database, guest, check_in_date, check_out_date):
            return guest
    return None


def _hotel_guest_for_membership_expectation(
    database: Mapping[str, Any],
    *,
    member_expected: bool | None,
    gold_expected: bool | None,
    check_in_date: str | None = None,
    check_out_date: str | None = None,
) -> str:
    if gold_expected is True:
        guest = _hotel_unused_member_guest(
            database,
            gold_required=True,
            check_in_date=check_in_date,
            check_out_date=check_out_date,
        )
        return guest or "Jonah Patel "
    if member_expected is True:
        guest = _hotel_unused_member_guest(
            database,
            check_in_date=check_in_date,
            check_out_date=check_out_date,
        )
        return guest or "Sofia Lin "
    return _hotel_unused_nonmember_guest(
        database,
        check_in_date=check_in_date,
        check_out_date=check_out_date,
    )


def _hotel_other_booking_for_guest(
    database: Mapping[str, Any],
    selected_booking: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    bookings = database.get("bookings")
    if not isinstance(bookings, Mapping):
        return None
    guest = selected_booking.get("guest")
    old_check_in = selected_booking.get("check_in_date")
    old_check_out = selected_booking.get("check_out_date")
    for booking in bookings.values():
        if not isinstance(booking, Mapping):
            continue
        if booking.get("guest") != guest:
            continue
        if booking.get("check_in_date") == old_check_in and booking.get("check_out_date") == old_check_out:
            continue
        return booking
    return None


def _hotel_available_span_overlapping_booking(
    database: Mapping[str, Any],
    booking: Mapping[str, Any],
    *,
    min_nights: int = 2,
    earliest_check_in: datetime | None = None,
    latest_check_in: datetime | None = None,
) -> tuple[str | None, str | None, str | None]:
    check_in_date = booking.get("check_in_date")
    check_out_date = booking.get("check_out_date")
    if not isinstance(check_in_date, str) or not isinstance(check_out_date, str):
        return None, None, None
    try:
        other_in = datetime.strptime(check_in_date, "%Y-%m-%d")
        other_out = datetime.strptime(check_out_date, "%Y-%m-%d")
    except ValueError:
        return None, None, None
    earliest_start = other_in - timedelta(days=max(0, min_nights - 1))
    latest_start = other_out - timedelta(days=1)
    cursor = max(earliest_start, earliest_check_in) if earliest_check_in is not None else earliest_start
    while cursor <= latest_start:
        if latest_check_in is not None and cursor > latest_check_in:
            break
        checkout_dt = cursor + timedelta(days=min_nights)
        if cursor < other_out and checkout_dt > other_in:
            room_type, found_in, found_out = _hotel_available_room_type_span(
                database,
                min_nights=min_nights,
                earliest_check_in=cursor,
                latest_check_in=cursor,
            )
            if room_type is not None:
                return room_type, found_in, found_out
        cursor += timedelta(days=1)
    return None, None, None


def _hotel_checked_in_guest_room(
    database: Mapping[str, Any],
    *,
    loyalty_expected: bool | None = None,
    daily_limit_expected: bool | None = None,
    dep_params: Mapping[str, Any] | None = None,
) -> tuple[str | None, str | None]:
    bookings = database.get("bookings")
    room_assignment = database.get("room_assignment")
    room_checkins = database.get("room_checkins")
    if not isinstance(bookings, Mapping) or not isinstance(room_assignment, Mapping) or not isinstance(room_checkins, Mapping):
        return None, None
    tiers_by_guest = _hotel_loyalty_tiers_by_guest(database)
    interaction_date = _hotel_interaction_date(database).strftime("%Y-%m-%d")
    max_daily = 3
    if isinstance(dep_params, Mapping) and isinstance(dep_params.get("max_room_service_orders_per_day"), int):
        max_daily = max(1, int(dep_params["max_room_service_orders_per_day"]))
    for booking_id, booking in bookings.items():
        if not isinstance(booking, Mapping) or booking.get("status") != "checked-in":
            continue
        guest = booking.get("guest")
        room_id = room_assignment.get(booking_id)
        if not isinstance(guest, str) or not isinstance(room_id, str):
            continue
        checkin = room_checkins.get(room_id)
        if not isinstance(checkin, Mapping) or checkin.get("booking_id") != booking_id:
            continue
        is_member = guest in tiers_by_guest
        if loyalty_expected is not None and is_member != loyalty_expected:
            continue
        room_service = booking.get("room_service")
        count = 0
        if isinstance(room_service, Mapping):
            raw_count = room_service.get(interaction_date, 0)
            if isinstance(raw_count, int):
                count = raw_count
        within_limit = count < max_daily
        if daily_limit_expected is not None and within_limit != daily_limit_expected:
            continue
        return guest, room_id
    return None, None

def _hotel_low_point_loyalty_guest_room(database: Mapping[str, Any]) -> tuple[str | None, str | None]:
    loyalty_members = database.get("loyalty_members")
    if not isinstance(loyalty_members, Mapping):
        return None, None
    low_point_names: set[str] = set()
    for member in loyalty_members.values():
        if not isinstance(member, Mapping):
            continue
        name = member.get("name")
        points = member.get("loyalty_points")
        if isinstance(name, str) and isinstance(points, (int, float)) and not isinstance(points, bool) and float(points) < 20:
            low_point_names.add(name)
    if not low_point_names:
        return None, None
    bookings = database.get("bookings")
    room_assignment = database.get("room_assignment")
    room_checkins = database.get("room_checkins")
    if not isinstance(bookings, Mapping) or not isinstance(room_assignment, Mapping) or not isinstance(room_checkins, Mapping):
        return None, None
    for booking_id, booking in bookings.items():
        if not isinstance(booking, Mapping) or booking.get("status") != "checked-in":
            continue
        guest = booking.get("guest")
        room_id = room_assignment.get(booking_id)
        if not isinstance(guest, str) or guest not in low_point_names or not isinstance(room_id, str):
            continue
        checkin = room_checkins.get(room_id)
        if isinstance(checkin, Mapping) and checkin.get("booking_id") == booking_id:
            return guest, room_id
    return None, None
