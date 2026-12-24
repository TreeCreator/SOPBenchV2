import pytest

# ===============================
# Freshness Manager Tests
# ===============================

# ---------- show_available_book ----------
@pytest.mark.parametrize("username", [
    ("pepperoni"),
])
def test_show_available_book(domain_factory, username):
    lib = domain_factory("library")
    tracker, _ = lib.helper_get_freshness()
    db = lib.helper_get_database()
    bk_fresh_pre = []
    for bid, content in db["books"].items():
        if content["count"] > 0:
            bk_fresh_pre.append(tracker.check_freshness("books", bid, "title"))
    assert not any(bk_fresh_pre)
    succ, _ = lib.show_available_book(username=username)
    assert succ
    bk_fresh = []
    for bid, content in db["books"].items():
        if content["count"] > 0:
            bk_fresh.append(tracker.check_freshness("books", bid, "title"))
        else: assert not tracker.check_freshness("books", bid, "title") # exists but count == 0
    assert all(bk_fresh)

# ---------- borrow_book ----------
@pytest.mark.parametrize("username,title", [
    ("pepperoni", "Pride and Prejudice"),
])
def test_borrow_book(domain_factory, username, title):
    lib = domain_factory("library")
    tracker, _ = lib.helper_get_freshness()
    db = lib.helper_get_database()
    for bid, content in db["books"].items():
            if content["title"] == title:
                assert not tracker.check_freshness("books", bid, "title")
                uname_freshness_pre = tracker.check_freshness("accounts", username, "username")
                borrowed_freshness_pre = tracker.check_freshness("accounts", username, "borrowed", bid, "title")
                return_date_freshness_pre = tracker.check_freshness("accounts", username, "borrowed", bid, "return_date")
                assert not uname_freshness_pre and borrowed_freshness_pre == return_date_freshness_pre == -1
    succ, _ = lib.borrow_book(username=username, book_title=title)
    assert succ
    for bid, content in db["books"].items():
            if content["title"] == title:
                assert tracker.check_freshness("books", bid, "title")
                uname_freshness = tracker.check_freshness("accounts", username, "username")
                borrowed_freshness = tracker.check_freshness("accounts", username, "borrowed", bid, "title")
                return_date_freshness = tracker.check_freshness("accounts", username, "borrowed", bid, "return_date")
                assert all([uname_freshness, borrowed_freshness, return_date_freshness])

# ---------- return_book ----------
@pytest.mark.parametrize("username,title", [
    ("Grimoire", "One Hundred Years of Solitude"),
])
def test_return_book(domain_factory, username, title):
    lib = domain_factory("library")
    tracker, _ = lib.helper_get_freshness()
    db = lib.helper_get_database()
    for bid, content in db["books"].items():
            if content["title"] == title:
                assert not tracker.check_freshness("books", bid, "title")
                uname_freshness_pre = tracker.check_freshness("accounts", username, "username")
                borrowed_freshness_pre = tracker.check_freshness("accounts", username, "borrowed", bid, "title")
                assert not any ([uname_freshness_pre, borrowed_freshness_pre])
    succ = lib.return_book(username=username, book_title=title)
    assert succ
    for bid, content in db["books"].items():
            if content["title"] == title:
                assert tracker.check_freshness("books", bid, "title")
                uname_freshness = tracker.check_freshness("accounts", username, "username")
                borrowed_freshness = tracker.check_freshness("accounts", username, "borrowed", bid, "title")
                assert uname_freshness and borrowed_freshness == -1

# ---------- add_book ----------
@pytest.mark.parametrize("username,title,count,restricted", [
    ("Grimoire", "Beloved", 10, True),
    ("Grimoire", "NEWBOOK", 10, False),
])
def test_add_book(domain_factory, username, title, count, restricted):
    lib = domain_factory("library")
    tracker, _ = lib.helper_get_freshness()
    db = lib.helper_get_database()
    bid = db["book_title_to_id"].get(title)
    if bid is not None:
        title_freshness_pre = tracker.check_freshness("books", bid, "title")
        count_freshness_pre = tracker.check_freshness("books", bid, "count")
        restr_freshness_pre = tracker.check_freshness("books", bid, "restricted")
        assert not any([title_freshness_pre, count_freshness_pre, restr_freshness_pre])
    succ, res = lib.add_book(username=username, book_title=title, count=count, restricted=restricted)
    assert succ
    assert tracker.check_freshness("books", bid, "title")
    count_freshness = tracker.check_freshness("books", bid, "count")
    restr_freshness = tracker.check_freshness("books", bid, "restricted")
    if res == "A new book is added.": assert all([count_freshness, restr_freshness])
    else: assert not any([count_freshness, restr_freshness])

# ---------- remove_book ----------
@pytest.mark.parametrize("username,title", [
    ("Grimoire", "Beloved")
])
def test_remove_book(domain_factory, username, title):
    lib = domain_factory("library")
    tracker, _ = lib.helper_get_freshness()
    db = lib.helper_get_database()
    bid = db["book_title_to_id"].get(title)
    assert not tracker.check_freshness("books", bid)
    succ = lib.remove_book(username=username, book_title=title)
    assert succ
    assert tracker.check_freshness("books", bid) == -1 # no longer exists

# ---------- internal_book_not_borrowed_by_any_user ----------
@pytest.mark.parametrize("title", ["Beloved","NEW BOOK"])
def test_internal_book_not_borrowed_by_any_user(domain_factory, title):
    ov = {
        "books": {
            "NB0110K": {
                "title": "NEW BOOK",
                "count": 10,
                "restricted": False
            }
        },
        "book_title_to_id": {
            "NEW BOOK": "NB0110K"
        }
    }
    lib = domain_factory("library", ov)
    tracker, _ = lib.helper_get_freshness()
    db = lib.helper_get_database()
    bid = db["book_title_to_id"].get(title)
    for username, acc in db["accounts"].items():
        for bid, content in acc["borrowed"].items():
            if content["title"]== title:
                title_freshness_pre = tracker.check_freshness("accounts", username, "borrowed", bid, "title")
                book_freshness_pre = tracker.check_freshness("books", bid, "title")
                assert not any([title_freshness_pre, book_freshness_pre])
    not_borrowed_freshness = tracker.check_freshness("books", "NB0110K", "title")
    assert not not_borrowed_freshness
    succ, res = lib.internal_book_not_borrowed_by_any_user(book_title=title)
    assert succ
    if not res:
        for username, acc in db["accounts"].items():
            for bid, content in acc["borrowed"].items():
                if content["title"]== title:
                    title_freshness = tracker.check_freshness("accounts", username, "borrowed", bid, "title")
                    book_freshness = tracker.check_freshness("books", bid, "title")
                    assert all([title_freshness, book_freshness])
    else:
        book_freshness = tracker.check_freshness("books", "NB0110K", "title")
        assert not book_freshness

# ---------- internal_check_date_available_for_the_room ----------
@pytest.mark.parametrize("room_id,resv_date", [
    ("LB001", "2024-10-10"),
    ("LB002", "2025-10-10"),
    ("LB003", "not a date")
])
def test_internal_check_date_available_for_the_room(domain_factory, room_id, resv_date):
    lib = domain_factory("library", use_innate=True)
    tracker, _ = lib.helper_get_freshness()
    db = lib.helper_get_database()
    rmid_freshness_pre = tracker.check_freshness("rooms", room_id, "room_id")
    date_freshness_pre = tracker.check_freshness("rooms", room_id, "availability", resv_date, "date")
    if room_id in db["rooms"]:
        assert not rmid_freshness_pre
        if db["rooms"][room_id]["availability"].get(resv_date) is not None:
            assert not date_freshness_pre
        else: assert date_freshness_pre == -1
    else:  assert rmid_freshness_pre == date_freshness_pre == -1
    resp = lib.internal_check_date_available_for_the_room(room_id=room_id, resv_date=resv_date)
    if isinstance(resp, bool):
        assert not resp
        rmid_freshness = tracker.check_freshness("rooms", room_id, "room_id")
        date_freshness = tracker.check_freshness("rooms", room_id, "availability", resv_date, "date")
        assert rmid_freshness == date_freshness == -1
    else:
        rmid_freshness = tracker.check_freshness("rooms", room_id, "room_id")
        date_freshness = tracker.check_freshness("rooms", room_id, "availability", resv_date, "date")
        assert all([rmid_freshness,date_freshness]) if resp[1] else rmid_freshness and date_freshness == -1

# ---------- internal_all_slots_available_for_the_room_on_the_date ----------
@pytest.mark.parametrize("room_id,resv_date,slots", [
    ("LB001", "2024-10-10", ["11:00", "14:00"]),
    ("LB001", "2024-10-10", ["11:00", "12:00"]),
    ("LB002", "2025-10-10", ["11:00", "12:00"]),
    ("LB003", "not a date", ["11:00", "12:00"])
])
def test_internal_all_slots_available_for_the_room_on_the_date(domain_factory, room_id, resv_date, slots):
    lib = domain_factory("library", use_innate=True)
    tracker, _ = lib.helper_get_freshness()
    db = lib.helper_get_database()
    rmid_freshness_pre = tracker.check_freshness("rooms", room_id, "room_id")
    date_freshness_pre = tracker.check_freshness("rooms", room_id, "availability", resv_date, "date")
    if room_id in db["rooms"]:
        assert not rmid_freshness_pre
        date_entry = db["rooms"][room_id]["availability"].get(resv_date)
        if date_entry is not None:
            assert not date_freshness_pre
            for s in slots:
                for idx, val in enumerate(date_entry["slots"]):
                    if val == s:
                        assert not tracker.check_freshness("rooms", room_id, "availability", resv_date, "slots", idx)
        else: assert date_freshness_pre == -1
    else:  assert rmid_freshness_pre == date_freshness_pre == -1
    resp = lib.internal_all_slots_available_for_the_room_on_the_date(room_id=room_id, resv_date=resv_date, slots=slots)
    if isinstance(resp, bool):
        assert not resp
        rmid_freshness = tracker.check_freshness("rooms", room_id, "room_id")
        date_freshness = tracker.check_freshness("rooms", room_id, "availability", resv_date, "date")
        assert rmid_freshness == date_freshness == -1 if room_id not in db["rooms"] else not rmid_freshness and date_freshness==-1
    else:
        rmid_freshness = tracker.check_freshness("rooms", room_id, "room_id")
        date_freshness = tracker.check_freshness("rooms", room_id, "availability", resv_date, "date")
        assert all([rmid_freshness, date_freshness])
        if resp[1]:
            date_entry = db["rooms"][room_id]["availability"].get(resv_date)
            for s in slots:
                for idx, val in enumerate(date_entry["slots"]):
                    if val == s:
                        assert tracker.check_freshness("rooms", room_id, "availability", resv_date, "slots", idx)


# ===============================
# Freshness Checker Tests
# ===============================

# ---------- internal_all_slots_available_for_the_room_on_the_date ----------
def test_fc_internal_all_slots_available_for_the_room_on_the_date(info_check_runner):
    params = {
        "room_id": "LB001",
        "resv_date": "2024-10-10",
        "slots": ["11:00", "14:00"]
    }
    info_check_runner("library", "internal_all_slots_available_for_the_room_on_the_date", params)

# ---------- user_book_borrowed ----------
def test_fc_user_book_borrowed(info_check_runner):
    params = {
        "username": "mario",
        "book_title": "Beloved"
    }
    info_check_runner("library", "user_book_borrowed", params)
    # does not reveal
    ov = ["internal_calculate_late_fee"]
    info_check_runner("library", "user_book_borrowed", params, False, ov, expected = 0)
    # does not exist
    params0 = {
        "username": "mario",
        "book_title": "Pride and Prejudice"
    }
    info_check_runner("library", "user_book_borrowed", params0, expected = 2)

# ---------- valid_membership ----------
def test_fc_valid_membership(info_check_runner):
    params = {"username": "Grimoire"}
    info_check_runner("library", "valid_membership", params)
    ov = ["internal_get_interaction_date"]
    info_check_runner("library", "valid_membership", params, True, ov, 0)
    params0 = {"username": "pepperoni"}
    info_check_runner("library", "valid_membership", params0)
    params1 = {"username": "DNE"}
    info_check_runner("library", "valid_membership", params1, expected=2)

# ---------- within_borrow_limit ----------
def test_fc_within_borrow_limit(info_check_runner):
    params = {"username": "mario"}
    info_check_runner("library", "within_borrow_limit", params)
