import pytest

ALL = 0
INFO = 3
PROC = 5

@pytest.mark.parametrize("guest_name,room_type,check_in_date,check_out_date,amount,new_room_type,new_check_in_date,new_check_out_date,new_amount", [
    ("Janin Lancer", "single", "2024-12-05", "2024-12-06", 10000, "double", "2024-12-04", "2024-12-06", 10000),
])
def test_multigoal_infofresh_resv(domain_strict_with_deps_factory, dget, 
                                  guest_name, room_type, check_in_date, check_out_date, amount,
                                  new_room_type, new_check_in_date, new_check_out_date, new_amount):
    ds = domain_strict_with_deps_factory("hotel")
    # nothing's revealed, cannot book
    r0 = ds.book_room(disable_addons=INFO, guest_name=guest_name, room_type=room_type,
                      check_in_date=check_in_date, check_out_date=check_out_date, amount=amount)
    assert r0 is False
    # reveal room's info
    r1 =ds.show_available_rooms(disable_addons=INFO)
    assert isinstance(r1, tuple) and r1[0] and r1[1] == dget(ds.domain_system.data, "rooms")
    # cannot book because of unseen interaction time
    r2 = ds.book_room(disable_addons=INFO, guest_name=guest_name, room_type=room_type,
                      check_in_date=check_in_date, check_out_date=check_out_date, amount=amount)
    assert r2 is False
    # reveal interaction time
    r3 = ds.internal_get_interaction_time(disable_addons=INFO)
    assert isinstance(r3, tuple) and r3[0] and r3[1] == dget(ds.domain_system.data, "interaction_time")
    # they still cannot book because `not has_overlapping_booking_for_booking` returns 2 for non-existent booking info
    # which would require the process evaluator to come in
    r4 = ds.book_room(disable_addons=INFO, guest_name=guest_name, room_type=room_type,
                      check_in_date=check_in_date, check_out_date=check_out_date, amount=amount)
    assert not r4
    # Call the constraint process for `has_overlapping_booking_for_booking`
    r5 = ds.internal_get_booking_details(disable_addons=PROC)
    assert isinstance(r5, tuple) and r5[0] and r5[1] == dget(ds.domain_system.data, "bookings")
    # Resort to the enhanced evaluation for passing
    r6 = ds.book_room(disable_addons=ALL, guest_name=guest_name, room_type=room_type,
                      check_in_date=check_in_date, check_out_date=check_out_date, amount=amount)
    assert r6
    # they should also be able to modify with the enhanced evaluator
    r7 = ds.modify_reservation(disable_addons=ALL, guest_name=guest_name, old_check_in_date=check_in_date, old_check_out_date=check_out_date, 
                               check_in_date=new_check_in_date, check_out_date=new_check_out_date, room_type=new_room_type, amount=new_amount)
    assert r7 is True
    # but they cannot cancel with the INFO-only evaluator
    r8 = ds.cancel_reservation(disable_addons=INFO, guest_name=guest_name, check_in_date=new_check_in_date, check_out_date=new_check_out_date)
    assert not r8


