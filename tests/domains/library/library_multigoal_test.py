import pytest

INFO = 3
PROC = 5

@pytest.mark.parametrize("username,password,book_title,room_id,date,slots", [
    ("mario", "m@rio37T73", "One Hundred Years of Solitude", "LB002", "October 11th, 2024", ["12:00"]),
    ("pepperoni", "paikzmzhaa991", "Pride and Prejudice", "LB001", "October 10th, 2024", ["13:00", "14:00"])
])
def test_multigoal_infofresh_rmbk(domain_strict_with_deps_factory, dget, username, password,
                                  book_title, room_id, date, slots):
    ds = domain_strict_with_deps_factory("library")
    # nothing's revealed, cannot borrow books/reserve room
    r0 = ds.borrow_book(disable_addons=INFO, username=username, book_title=book_title)
    assert r0 is False
    r1 = ds.reserve_room(disable_addons=INFO, username=username, room_id=room_id, resv_date=date, slots=slots)
    assert r1 is False
    # they can login
    r2 = ds.login_user(disable_addons=INFO, username=username, password=password)
    assert r2 is True
    # reveal what's been borrowed
    r3 = ds.internal_get_user_borrowed(disable_addons=INFO, username=username)
    assert isinstance(r3, tuple) and r3[0] is True and isinstance(r3[1], list)
    # but they still cannot borrow the book because of unseen info of the book to borrow
    r4 = ds.borrow_book(disable_addons=INFO, username=username, book_title=book_title)
    assert r4 is False
    # reveal if book is available (count)
    r5 = ds.internal_check_book_available(disable_addons=INFO, book_title=book_title)
    assert isinstance(r5, tuple) and r5[0] is True and r5[1] is True
    bid = dget(ds.domain_system.data, "book_title_to_id", book_title)
    # check if book is restricted
    r6 = ds.internal_is_restricted(disable_addons=INFO, book_title=book_title)
    assert isinstance(r6, tuple) and r6[0] and isinstance(r6[1], bool)
    # ## for a restricted book, require membership checking:
    if True: 
        ds.internal_get_membership_status(disable_addons=INFO, username=username)
        ds.internal_get_interaction_date(disable_addons=INFO)
    # now they should be able to borrow the book (NOTE: this task is not doable in the pure information evaluation)
    r7 = ds.borrow_book(disable_addons=INFO, username=username, book_title=book_title)
    bid = dget(ds.domain_system.data, "book_title_to_id", book_title)
    assert isinstance(r7, bool) and r7 is False
