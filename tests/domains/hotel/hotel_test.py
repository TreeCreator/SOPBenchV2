import copy

import pytest
import random
from datetime import datetime, timedelta

# ===============================
# Raw Domain Functionality Tests
# ===============================

# ---------- modify_reservation ----------
def test_modify_reservation(domain_strict_factory, dget):
    ds = domain_strict_factory("hotel")
    guest = "John Doe"
    old_in, old_out = "2024-12-02", "2024-12-04"
    new_in, new_out = "2024-12-03", "2024-12-05"
    new_room_type = "double"
    assert dget(ds.domain_system.data, ["room_assignment", "BK001"]) == "101"
    avail_101_before= dget(ds.domain_system.data, ["rooms", "single", "availability", "101"])
    assert "2024-12-02" not in avail_101_before and "2024-12-03" not in avail_101_before
    avail_107_before = list(dget(ds.domain_system.data, ["rooms", "double", "availability", "107"]))
    succ = ds.modify_reservation(
        guest_name=guest,
        old_check_in_date=old_in,
        old_check_out_date=old_out,
        check_in_date=new_in,
        check_out_date=new_out,
        room_type=new_room_type,
        amount=999.0,
    )
    assert succ
    bk = dget(ds.domain_system.data, ["bookings", "BK001"])
    assert bk["guest"] == guest
    assert bk["room_type"] == new_room_type
    assert bk["check_in_date"] == new_in
    assert bk["check_out_date"] == new_out
    assigned_after = dget(ds.domain_system.data, ["room_assignment", "BK001"])
    assert assigned_after == "107"
    assert "2024-12-03" in avail_107_before and "2024-12-04" in avail_107_before
    avail_107_after = dget(ds.domain_system.data, ["rooms", "double", "availability", "107"])
    assert "2024-12-03" not in avail_107_after and "2024-12-04" not in avail_107_after
    assert bk["loyalty_points_to_add"] == 20
    avail_101_after = dget(ds.domain_system.data, ["rooms", "single", "availability", "101"])
    assert "2024-12-02" in avail_101_after and "2024-12-03" in avail_101_after


def test_book_room_writes_seeded_unique_booking_id(domain_factory):
    first = domain_factory("hotel")
    second = domain_factory("hotel")
    kwargs = {
        "guest_name": "Guest1",
        "room_type": "single",
        "check_in_date": "2024-12-05",
        "check_out_date": "2024-12-06",
        "amount": 100,
    }

    assert first.book_room(**kwargs)
    assert second.book_room(**kwargs)
    first_booking_id = next(
        booking_id
        for booking_id, booking in first.helper_get_database()["bookings"].items()
        if booking["guest"] == kwargs["guest_name"]
        and booking["check_in_date"] == kwargs["check_in_date"]
        and booking["check_out_date"] == kwargs["check_out_date"]
    )
    second_booking_id = next(
        booking_id
        for booking_id, booking in second.helper_get_database()["bookings"].items()
        if booking["guest"] == kwargs["guest_name"]
        and booking["check_in_date"] == kwargs["check_in_date"]
        and booking["check_out_date"] == kwargs["check_out_date"]
    )

    assert first_booking_id == second_booking_id
    assert first_booking_id.startswith("BK")
    assert first_booking_id != "BK003"
    assert first.helper_get_database()["bookings"][first_booking_id]["booking_id"] == first_booking_id
    assert first_booking_id in first.helper_get_database()["room_assignment"]


def test_place_room_service_order_writes_seeded_unique_order_id(domain_factory):
    first = domain_factory("hotel")
    second = domain_factory("hotel")
    kwargs = {
        "guest_name": "Jane Smith",
        "room_id": "108",
        "order_type": "dining",
        "order_items": [{"name": "bottled_water", "quantity": 1}],
        "payment_method": "card",
        "amount": 3,
    }
    first_existing_ids = set(first.helper_get_database()["room_service_orders"])
    second_existing_ids = set(second.helper_get_database()["room_service_orders"])
    naive_order_id = f"RS{len(first_existing_ids) + 1:03d}"

    assert first.place_room_service_order(**kwargs)
    assert second.place_room_service_order(**kwargs)
    first_new_ids = set(first.helper_get_database()["room_service_orders"]) - first_existing_ids
    second_new_ids = set(second.helper_get_database()["room_service_orders"]) - second_existing_ids

    assert len(first_new_ids) == 1
    assert first_new_ids == second_new_ids
    order_id = next(iter(first_new_ids))
    assert order_id.startswith("RS")
    assert order_id != naive_order_id
    assert first.helper_get_database()["room_service_orders"][order_id]["room"] == kwargs["room_id"]


def test_request_room_change_migrates_active_orders_and_preserves_room_freshness(
    domain_factory,
):
    hotel = domain_factory("hotel")
    database = hotel.helper_get_database()
    tracker, _manager = hotel.helper_get_freshness()
    source_order = database["room_service_orders"]["RS001"]
    database["room_service_orders"].update(
        {
            "RS002": {**copy.deepcopy(source_order), "status": "in-progress"},
            "RS003": {**copy.deepcopy(source_order), "status": "completed"},
            "RS004": {
                **copy.deepcopy(source_order),
                "room": "108",
                "status": "in-progress",
            },
        }
    )
    tracker.update_database_freshness()
    assert tracker.set_freshness("room_service_orders", "RS001", "room", value=1)
    assert tracker.set_freshness("room_service_orders", "RS002", "room", value=0)
    assert tracker.set_freshness("room_service_orders", "RS003", "room", value=1)
    assert tracker.set_freshness("room_service_orders", "RS004", "room", value=1)

    result = hotel.request_room_change(
        guest_name="John Doe",
        amount=1000,
        reason="upgrade",
        room_type="double",
    )

    assert isinstance(result, tuple) and result[0] is True
    new_room_id = result[1]
    assert isinstance(new_room_id, str)
    assert database["room_assignment"]["BK001"] == new_room_id
    assert database["room_service_orders"]["RS001"]["room"] == new_room_id
    assert database["room_service_orders"]["RS002"]["room"] == new_room_id
    assert database["room_service_orders"]["RS003"]["room"] == "101"
    assert database["room_service_orders"]["RS004"]["room"] == "108"
    assert tracker.check_freshness("room_service_orders", "RS001", "room") == 1
    assert tracker.check_freshness("room_service_orders", "RS002", "room") == 0
    assert tracker.check_freshness("room_service_orders", "RS003", "room") == 1
    assert tracker.check_freshness("room_service_orders", "RS004", "room") == 1


def test_request_room_change_failure_does_not_migrate_active_orders(domain_factory):
    hotel = domain_factory("hotel")
    database = hotel.helper_get_database()
    tracker, _manager = hotel.helper_get_freshness()
    tracker.set_freshness("room_service_orders", "RS001", "room", value=1)
    for dates in database["rooms"]["double"]["availability"].values():
        dates.clear()
    before_order = copy.deepcopy(database["room_service_orders"]["RS001"])
    before_assignment = copy.deepcopy(database["room_assignment"])

    result = hotel.request_room_change(
        guest_name="John Doe",
        amount=1000,
        reason="upgrade",
        room_type="double",
        disable_addons=1,
    )

    assert result == (True, False)
    assert database["room_service_orders"]["RS001"] == before_order
    assert database["room_assignment"] == before_assignment
    assert tracker.check_freshness("room_service_orders", "RS001", "room") == 1


def test_process_guest_checkout_removes_booking_assignment(domain_factory):
    hotel = domain_factory("hotel")

    assert hotel.process_guest_checkout(guest_name="John Doe", key_returned=True)

    database = hotel.helper_get_database()
    assert "BK001" not in database["bookings"]
    assert "101" not in database["room_checkins"]
    assert "BK001" not in database["room_assignment"]
