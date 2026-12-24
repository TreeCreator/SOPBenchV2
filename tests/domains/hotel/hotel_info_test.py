import pytest

# ===============================
# Freshness Manager Tests
# ===============================

# ---------- book_room ----------
@pytest.mark.parametrize("guest_name,room_type,check_in_date,check_out_date,amount", [
    ("Guest1", "single", "2024-12-05", "2024-12-06", 100),
])
def test_book_room(domain_factory, guest_name, room_type, check_in_date, check_out_date, amount):
    ht = domain_factory("hotel")
    tracker, _ = ht.helper_get_freshness()
    db = ht.helper_get_database()
    succ = ht.book_room(guest_name=guest_name, room_type=room_type, check_in_date=check_in_date, check_out_date=check_out_date, amount=amount)
    assert succ
    f = []
    for bid, entry in db["bookings"].items():
        if (entry["guest"] == guest_name and
            entry["check_in_date"] == check_in_date and
            entry["check_out_date"] == check_out_date):
            f.append(tracker.check_freshness("bookings", bid, "guest"))
            f.append(tracker.check_freshness("bookings", bid, "room_type"))
            f.append(tracker.check_freshness("bookings", bid, "check_in_date"))
            f.append(tracker.check_freshness("bookings", bid, "check_out_date"))
            f.append(tracker.check_freshness("bookings", bid, "status"))
            f.append(tracker.check_freshness("bookings", bid, "room_change"))
            f.append(tracker.check_freshness("bookings", bid, "room_service"))
    assert f and all(f)

# ---------- process_guest_checkin ----------
@pytest.mark.parametrize("guest_name,check_in_date,check_out_date,identification", [
    ("Jane Smith", "2024-12-03", "2024-12-06", {"type": "driver_license", "birthday": "2001-10-02"}),
])
def test_process_guest_checkin(domain_factory, guest_name, check_in_date, check_out_date, identification):
    ht = domain_factory("hotel")
    tracker, _ = ht.helper_get_freshness()
    db = ht.helper_get_database()
    succ, rmid = ht.process_guest_checkin(guest_name=guest_name, check_in_date=check_in_date, check_out_date=check_out_date, identification=identification)
    assert succ
    f = []
    for bid, entry in db["bookings"].items():
        if (entry["guest"] == guest_name and
            entry["check_in_date"] == check_in_date and
            entry["check_out_date"] == check_out_date):
            f.append(tracker.check_freshness("bookings", bid, "guest"))
            f.append(tracker.check_freshness("bookings", bid, "check_in_date"))
            f.append(tracker.check_freshness("bookings", bid, "check_out_date"))
            f.append(tracker.check_freshness("bookings", bid, "status"))
    f.append(tracker.check_freshness("room_checkins", rmid, "room_id"))
    f.append(tracker.check_freshness("room_checkins", rmid, "identity_document"))
    assert f and all(f)


def test_show_room_change_options_freshness(domain_factory):
    ht = domain_factory("hotel")
    tracker, _ = ht.helper_get_freshness()

    succ, reasons = ht.show_room_change_options()

    assert succ
    assert "upgrade" in reasons
    assert tracker.check_freshness("valid_room_change_reasons")


# ===============================
# Freshness Checker Tests
# ===============================

# ---------- internal_valid_room_change_reason ----------
def test_fc_internal_valid_room_change_reason(info_check_runner):
    info_check_runner("hotel", "internal_valid_room_change_reason", {"reason": "upgrade"})


# ---------- internal_valid_room_service_item ----------
def test_fc_internal_valid_room_service_item(info_check_runner):
    params = {
        "order_type": "tech_support",
        "order_items": [
            {
                "name": "hdmi_cable",
                "quantity": 1
            }, 
            {
                "name": "universal_adapter",
                "quantity": 1
            }
        ]
    }
    info_check_runner("hotel", "internal_valid_room_service_item", params)
    ov = ["internal_valid_room_service_order_type"]
    info_check_runner("hotel", "internal_valid_room_service_item", params, overrides=ov, expected=0)
    params0 = {
        "order_type": "DNE",
        "order_items": [
            {
                "name": "hdmi_cable",
                "quantity": 1
            }, 
            {
                "name": "universal_adapter",
                "quantity": 1
            }
        ]
    }
    info_check_runner("hotel", "internal_valid_room_service_item", params0, expected=2)
    params1 = {
        "order_type": "tech_support",
        "order_items": [
            {
                "name": "DNE",
                "quantity": 1
            }, 
            {
                "name": "universal_adapter",
                "quantity": 1
            }
        ]
    }
    info_check_runner("hotel", "internal_valid_room_service_item", params1, expected=2)
    
