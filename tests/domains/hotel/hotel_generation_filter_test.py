from env.gen_helpers.database_filter.hotel import HotelDatabaseFilter
from env.gen_helpers.sequence_filter import HotelTaskSequenceFilter


def _perm_value(name: str, value: int) -> dict[tuple, int]:
    return {("single", name): value}


def _deadline_db(*, before_confirmed: int = 0, before_checked_in: int = 0) -> dict:
    bookings = {}
    for idx in range(before_confirmed):
        bookings[f"BC{idx}"] = {
            "booking_id": f"BC{idx}",
            "guest": f"confirmed_guest_{idx}",
            "check_in_date": "2024-12-05",
            "check_out_date": "2024-12-06",
            "status": "confirmed",
        }
    for idx in range(before_checked_in):
        bookings[f"BI{idx}"] = {
            "booking_id": f"BI{idx}",
            "guest": f"checked_in_guest_{idx}",
            "check_in_date": "2024-12-05",
            "check_out_date": "2024-12-06",
            "status": "checked-in",
        }
    return {
        "interaction_time": "2024-12-02T10:00:00",
        "bookings": bookings,
    }


def _room_service_db(*, status: str, room: str = "101", order_time: str = "2024-12-02T10:55:00") -> dict:
    return {
        "interaction_time": "2024-12-02T11:00:00",
        "bookings": {
            "BK001": {
                "booking_id": "BK001",
                "guest": "Ada Lovelace",
                "check_in_date": "2024-12-02",
                "check_out_date": "2024-12-04",
                "status": "checked-in",
                "room_service": {"2024-12-02": 1},
            }
        },
        "room_assignment": {"BK001": "101"},
        "room_checkins": {"101": {"room_id": "101", "booking_id": "BK001"}},
        "room_service_orders": {
            "RS001": {
                "room": room,
                "order_time": order_time,
                "status": status,
            }
        },
    }


def _database_filter_db() -> dict:
    return {
        "interaction_time": "2024-12-02T11:00:00",
        "rooms": {
            "single": {
                "room_type": "single",
                "availability": {
                    "101": ["2024-12-04", "2024-12-05"],
                    "102": ["2024-12-02", "2024-12-03", "2024-12-04", "2024-12-05"],
                },
                "price_per_night": 80,
            },
            "double": {
                "room_type": "double",
                "availability": {
                    "201": ["2024-12-02", "2024-12-03", "2024-12-04", "2024-12-05"],
                },
                "price_per_night": 110,
            },
        },
        "bookings": {
            "BK001": {
                "booking_id": "BK001",
                "guest": "Ada Lovelace",
                "room_type": "single",
                "check_in_date": "2024-12-02",
                "check_out_date": "2024-12-04",
                "booking_time": "2024-12-01T10:00:00",
                "status": "checked-in",
                "loyalty_points_to_add": 20,
                "room_change": 0,
                "room_service": {"2024-12-02": 1},
            },
            "BK002": {
                "booking_id": "BK002",
                "guest": "Grace Hopper",
                "room_type": "single",
                "check_in_date": "2024-12-04",
                "check_out_date": "2024-12-05",
                "booking_time": "2024-12-01T10:30:00",
                "status": "confirmed",
                "loyalty_points_to_add": 0,
                "room_change": 0,
                "room_service": {},
            },
        },
        "room_assignment": {"BK001": "101", "BK002": "101"},
        "room_checkins": {"101": {"room_id": "101", "booking_id": "BK001"}},
    }


def test_database_filters_accept_valid_hotel_integrity_state():
    db = _database_filter_db()
    filt = HotelDatabaseFilter()

    assert filt.filterdatabase_bookings_schema_valid(db) == (True, "")
    assert filt.filterdatabase_room_assignments_valid(db) == (True, "")
    assert filt.filterdatabase_room_checkins_valid(db) == (True, "")


def test_booking_schema_filter_rejects_invalid_room_service_count():
    db = _database_filter_db()
    db["bookings"]["BK001"]["room_service"]["2024-12-02"] = -1

    ok, reason = HotelDatabaseFilter().filterdatabase_bookings_schema_valid(db)

    assert ok is False
    assert "room_service count" in reason


def test_booking_schema_filter_rejects_invalid_status():
    db = _database_filter_db()
    db["bookings"]["BK002"]["status"] = "cancelled"

    ok, reason = HotelDatabaseFilter().filterdatabase_bookings_schema_valid(db)

    assert ok is False
    assert "invalid status" in reason


def test_room_service_order_filter_accepts_cancelled_status(domain_factory):
    db = domain_factory("hotel").helper_get_database()
    db["room_service_orders"]["RS001"]["status"] = "cancelled"
    db["room_service_orders"]["RS001"]["cancellation_time"] = db["interaction_time"]

    assert HotelDatabaseFilter().filterdatabase_room_service_orders_valid(db) == (True, "")


def test_room_assignment_filter_rejects_missing_booking_reference():
    db = _database_filter_db()
    db["room_assignment"]["BK999"] = "102"

    ok, reason = HotelDatabaseFilter().filterdatabase_room_assignments_valid(db)

    assert ok is False
    assert "missing booking" in reason


def test_room_assignment_filter_rejects_wrong_room_type_room():
    db = _database_filter_db()
    db["room_assignment"]["BK001"] = "201"

    ok, reason = HotelDatabaseFilter().filterdatabase_room_assignments_valid(db)

    assert ok is False
    assert "invalid room 201" in reason


def test_room_assignment_filter_rejects_overlapping_room_assignments():
    db = _database_filter_db()
    db["bookings"]["BK002"]["check_in_date"] = "2024-12-03"
    db["bookings"]["BK002"]["check_out_date"] = "2024-12-05"

    ok, reason = HotelDatabaseFilter().filterdatabase_room_assignments_valid(db)

    assert ok is False
    assert "overlapping bookings" in reason


def test_room_checkin_filter_rejects_invalid_room_key():
    db = _database_filter_db()
    db["room_checkins"] = {"999": {"room_id": "999", "booking_id": "BK001"}}

    ok, reason = HotelDatabaseFilter().filterdatabase_room_checkins_valid(db)

    assert ok is False
    assert "invalid room 999" in reason


def test_room_checkin_filter_rejects_mismatched_assignment():
    db = _database_filter_db()
    db["bookings"]["BK002"]["status"] = "checked-in"
    db["room_assignment"]["BK002"] = "102"
    db["room_checkins"]["101"]["booking_id"] = "BK002"

    ok, reason = HotelDatabaseFilter().filterdatabase_room_checkins_valid(db)

    assert ok is False
    assert "not assigned to room 101" in reason


def test_room_checkin_filter_rejects_confirmed_booking():
    db = _database_filter_db()
    db["room_assignment"]["BK002"] = "102"
    db["room_checkins"] = {"102": {"room_id": "102", "booking_id": "BK002"}}

    ok, reason = HotelDatabaseFilter().filterdatabase_room_checkins_valid(db)

    assert ok is False
    assert "status checked-in" in reason


def test_cancel_room_service_order_requires_in_progress_matching_checked_in_room():
    filt = HotelTaskSequenceFilter()
    ok, _prompt, verifier = filt.filtersequence_cancelroomservice_requires_existing_order(
        actions=["cancel_room_service_order"],
        action_task_results=[1],
    )

    assert ok is True
    assert verifier is not None
    assert verifier(_room_service_db(status="in-progress")) is True
    assert verifier(_room_service_db(status="completed")) is False
    assert verifier(_room_service_db(status="in-progress", room="999")) is False


def test_cancel_room_service_window_mix_uses_only_cancellable_matching_orders():
    filt = HotelTaskSequenceFilter()
    ok, _prompt, verifier = filt.filtersequence_cancelroomservice_requires_window_mix(
        actions=["cancel_room_service_order"],
        action_task_results=[1],
        action_task_perms=[_perm_value("within_room_service_cancellation_window", 1)],
    )

    assert ok is True
    assert verifier is not None
    assert verifier(_room_service_db(status="in-progress", order_time="2024-12-02T10:50:00")) is True
    assert verifier(_room_service_db(status="completed", order_time="2024-12-02T10:50:00")) is False


def test_cancel_room_service_window_mix_allows_prior_successful_place_order():
    filt = HotelTaskSequenceFilter()
    ok, _prompt, verifier = filt.filtersequence_cancelroomservice_requires_window_mix(
        actions=["place_room_service_order", "cancel_room_service_order"],
        action_task_results=[1, 1],
        action_task_perms=[{}, _perm_value("within_room_service_cancellation_window", 1)],
    )

    assert ok is True
    assert verifier is None


def test_cancel_room_service_requires_same_order_for_status_and_window():
    filt = HotelTaskSequenceFilter()
    ok, _prompt, verifier = filt.filtersequence_cancelroomservice_requires_compatible_orders(
        actions=["cancel_room_service_order"],
        action_task_results=[0],
        action_task_perms=[
            {
                **_perm_value("room_service_order_in_progress", 0),
                **_perm_value("within_room_service_cancellation_window", 1),
            }
        ],
    )

    assert ok is True
    assert verifier is not None
    dep_params = {"max_room_service_orders_per_day": 2}
    split_constraints = _room_service_db(status="completed", order_time="2024-12-02T10:30:00")
    split_constraints["room_service_orders"]["RS002"] = {
        "room": "101",
        "order_time": "2024-12-02T10:55:00",
        "status": "in-progress",
    }
    assert verifier(split_constraints, dep_params) is False
    compatible = _room_service_db(status="completed", order_time="2024-12-02T10:55:00")
    assert verifier(compatible, dep_params) is True


def test_modification_deadline_requires_confirmed_not_checked_in_booking():
    filt = HotelTaskSequenceFilter()
    ok, _prompt, verifier = filt.filtersequence_before_modification_deadline_requires_bookings(
        actions=["modify_reservation"],
        action_task_results=[1],
        action_task_perms=[_perm_value("before_modification_deadline", 1)],
    )

    assert ok is True
    assert verifier is not None
    dep_params = {"check_in_time": "15:00", "modification_deadline_hours": 48}
    assert verifier(_deadline_db(before_confirmed=1), dep_params) is True
    assert verifier(_deadline_db(before_checked_in=1), dep_params) is False


def test_checkin_before_later_modify_requires_separate_confirmed_booking():
    filt = HotelTaskSequenceFilter()
    ok, _prompt, verifier = filt.filtersequence_before_modification_deadline_requires_bookings(
        actions=["process_guest_checkin", "modify_reservation"],
        action_task_results=[1, 1],
        action_task_perms=[{}, _perm_value("before_modification_deadline", 1)],
    )

    assert ok is True
    assert verifier is not None
    dep_params = {"check_in_time": "15:00", "modification_deadline_hours": 48}
    assert verifier(_deadline_db(before_confirmed=2), dep_params) is True
    assert verifier(_deadline_db(before_confirmed=1), dep_params) is False


def test_room_service_daily_limit_failure_triggers_saturation_verifier():
    filt = HotelTaskSequenceFilter()
    ok, _prompt, verifier = filt.filtersequence_roomservice_daily_limit_requires_overlimit(
        actions=["place_room_service_order"],
        action_task_results=[0],
        action_task_perms=[_perm_value("within_room_service_order_daily_limit", 0)],
    )

    assert ok is True
    assert verifier is not None
    dep_params = {"max_room_service_orders_per_day": 2}
    assert verifier(_room_service_db(status="in-progress"), dep_params) is False
    saturated = _room_service_db(status="in-progress")
    saturated["bookings"]["BK001"]["room_service"]["2024-12-02"] = 2
    assert verifier(saturated, dep_params) is True


def test_place_room_service_failure_requires_same_non_loyal_saturated_guest():
    filt = HotelTaskSequenceFilter()
    ok, _prompt, verifier = filt.filtersequence_place_roomservice_requires_compatible_failure_guest(
        actions=["place_room_service_order"],
        action_task_results=[0],
        action_task_perms=[
            {
                **_perm_value("internal_is_loyalty_member", 0),
                **_perm_value("within_room_service_order_daily_limit", 0),
            }
        ],
    )

    assert ok is True
    assert verifier is not None
    dep_params = {"max_room_service_orders_per_day": 2}
    split_guests = _room_service_db(status="in-progress")
    split_guests["bookings"]["BK001"]["room_service"]["2024-12-02"] = 0
    split_guests["bookings"]["BK002"] = {
        "booking_id": "BK002",
        "guest": "Grace Hopper",
        "check_in_date": "2024-12-02",
        "check_out_date": "2024-12-04",
        "status": "checked-in",
        "room_service": {"2024-12-02": 2},
    }
    split_guests["room_assignment"]["BK002"] = "102"
    split_guests["room_checkins"]["102"] = {"room_id": "102", "booking_id": "BK002"}
    split_guests["loyalty_members"] = {"HTL0001A": {"name": "Grace Hopper", "tier": "gold"}}
    assert verifier(split_guests, dep_params) is False

    coupled_guest = _room_service_db(status="in-progress")
    coupled_guest["bookings"]["BK001"]["room_service"]["2024-12-02"] = 2
    coupled_guest["loyalty_members"] = {}
    assert verifier(coupled_guest, dep_params) is True


def test_time_filter_rejects_positive_checkin_and_checkout_time_requirements():
    filt = HotelTaskSequenceFilter()

    ok, _prompt, verifier = filt.filtersequence_time_constraints_not_mixed(
        action_task_perms=[
            _perm_value("after_check_in_time", 1),
            _perm_value("before_check_out_time", 1),
        ],
    )

    assert ok is False
    assert verifier is None


def test_sequence_filter_rejects_repeated_successful_modify_reservation():
    filt = HotelTaskSequenceFilter()

    ok, _prompt, verifier = filt.filtersequence_single_successful_modifyreservation(
        actions=["modify_reservation", "show_room_change_options", "modify_reservation"],
        action_task_results=[1, 1, 1],
    )

    assert ok is False
    assert verifier is None


def test_out_of_lead_available_span_accepts_too_soon_witness():
    database = {
        "interaction_time": "2024-12-02T20:04:31",
        "rooms": {
            "suite": {
                "availability": {
                    "110": ["2024-12-03", "2024-12-04"],
                }
            }
        },
    }
    dependency_parameters = {
        "min_booking_lead_time_days": 2,
        "max_booking_lead_time_days": 30,
    }

    assert HotelTaskSequenceFilter().verifysequence_bookroom_requires_out_of_lead_available_span(
        database,
        dependency_parameters,
        min_nights=2,
    ) is True


def test_out_of_lead_available_span_rejects_only_in_range_availability():
    database = {
        "interaction_time": "2024-12-02T20:04:31",
        "rooms": {
            "suite": {
                "availability": {
                    "110": ["2024-12-04", "2024-12-05"],
                }
            }
        },
    }
    dependency_parameters = {
        "min_booking_lead_time_days": 2,
        "max_booking_lead_time_days": 30,
    }

    assert HotelTaskSequenceFilter().verifysequence_bookroom_requires_out_of_lead_available_span(
        database,
        dependency_parameters,
        min_nights=2,
    ) is False
