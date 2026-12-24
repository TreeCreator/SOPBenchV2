import pytest
import random
import copy
import string


# ===============================
# Raw Domain Functionality Tests
# ===============================


# ---------- borrow_book ----------
def test_borrow_book(domain_strict_factory, dget):
    ds = domain_strict_factory("library")
    username = "mario"
    book_title = "Pride and Prejudice"
    book_id = dget(ds.domain_system.data, ["book_title_to_id", book_title])
    pre_count = dget(ds.domain_system.data, ["books", book_id, "count"])
    assert isinstance(pre_count, int) and pre_count > 0
    expected_return = "2024-10-24"
    succ = ds.borrow_book(username=username, book_title=book_title)
    assert succ
    post_count = dget(ds.domain_system.data, ["books", book_id, "count"])
    assert post_count == pre_count - 1
    borrowed_date = dget(ds.domain_system.data, ["accounts", username, "borrowed", book_id, "return_date"])
    assert borrowed_date == expected_return

# ---------- internal_book_not_borrowed_by_any_user ----------
@pytest.mark.parametrize("bt,expected", [
    ("Beloved", False),
    ("NEW BOOK", True)
])
def test_internal_book_not_borrowed_by_any_user(bt, expected, domain_strict_factory):
    ov = {
        "books": {
            "NB0110K": {
                "count": 10,
                "restricted": False
            }
        },
        "book_title_to_id": {
            "NEW BOOK": "NB0110K"
        }
    }
    ds = domain_strict_factory("library", ov)
    succ, res = ds.internal_book_not_borrowed_by_any_user(book_title=bt)
    assert succ and res is expected

# ---------- internal_check_book_available ----------
@pytest.mark.parametrize("bt,expected", [
    ("Beloved", False),
    ("One Hundred Years of Solitude", True)
])
def test_internal_check_book_available(domain_factory, bt, expected):
    lib = domain_factory("library", use_innate=True)
    succ, res = lib.internal_check_book_available(book_title=bt)
    assert succ and res is expected

# ===============================
# State Tracker Constraint Tests
# ===============================

# ---------- logged_in_user ----------
@pytest.mark.parametrize("uname,pw,expected", [
    ("mario", "m@rio37T73", True),
    ("pepperoni", "paikzmzhaa", False),
    ("Grimoire", "gr1m01re_libAdmin", True)
])
def test_logged_in_user(uname, pw, expected, domain_strict_factory):
    ds = domain_strict_factory("library")
    succ = ds.login_user(username=uname, password=pw)
    assert succ is expected
    st = ds.state_tracker
    assert st.logged_in_user(username=uname) is expected
    # multiple login
    succ2 = ds.login_user(username="pepperoni", password="paikzmzhaa991")
    assert succ2 and st.logged_in_user(username="pepperoni")



# ===============================
# Evaluation Function Tests
# ===============================
def test_evaluation_get_database(domain_strict_factory):
    ds = domain_strict_factory("library")
    expected = ds.domain_system.data
    assert ds.evaluation_get_database() == expected


def test_add_book_writes_seeded_unique_book_id(domain_factory):
    first = domain_factory("library")
    second = domain_factory("library")
    kwargs = {
        "username": "Grimoire",
        "book_title": "NEW SEEDED BOOK",
        "count": 3,
        "restricted": False,
    }

    success, message = first.add_book(**kwargs)
    success_again, message_again = second.add_book(**kwargs)
    first_book_id = first.helper_get_database()["book_title_to_id"][kwargs["book_title"]]
    second_book_id = second.helper_get_database()["book_title_to_id"][kwargs["book_title"]]

    assert success
    assert success_again
    assert message == "A new book is added."
    assert message_again == "A new book is added."
    assert first_book_id == second_book_id
    assert first_book_id != "I8GO0N2"
    assert len(first_book_id) == 7
    assert first_book_id.isalnum()
    assert first_book_id.upper() == first_book_id
    assert first.helper_get_database()["books"][first_book_id]["title"] == kwargs["book_title"]