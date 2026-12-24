import pytest
import random
from datetime import datetime, timedelta


# ===============================
# Raw Domain Functionality Tests
# ===============================

# ---------- schedule_test ----------
def test_schedule_test(domain_strict_factory, dget):
    ds = domain_strict_factory("dmv")
    # knowledge
    username1 = "23_Super"
    test_type1 = "knowledge"
    slot1 = dget(ds.domain_system.data, ["test_slots", test_type1, "slots"])[0]
    before1 = dget(ds.domain_system.data, ["accounts", username1, "tests", test_type1]).copy()
    succ = ds.schedule_test(username=username1, test_type=test_type1, schedule_time=slot1)
    assert succ
    after1 = dget(ds.domain_system.data, ["accounts", username1, "tests", test_type1])
    assert after1["status"] == "scheduled"
    assert after1["scheduled_time"] == slot1
    assert after1["attempts"] == before1["attempts"] + 1
    # drive
    username2 = "frustrated_coder"
    test_type2 = "drive"
    slot2 = dget(ds.domain_system.data, ["test_slots", test_type2, "slots"])[0]
    before2 = dget(ds.domain_system.data, ["accounts", username2, "tests", test_type2]).copy()
    succ = ds.schedule_test(username=username2, test_type=test_type2, schedule_time=slot2)
    assert succ
    after2 = dget(ds.domain_system.data, ["accounts", username2, "tests", test_type2])
    assert after2["status"] == "scheduled"
    assert after2["scheduled_time"] == slot2
    assert after2["attempts"] == before2["attempts"] + 1



# ===============================
# State Tracker Constraint Tests
# ===============================

# ---------- logged_in_user ----------
@pytest.mark.parametrize("uname,pw,expected", [
    ("23_Super", "jsdbvsjvb7Q3", True),
    ("frustrated_coder", "xgdyfh6346p", False),
    ("HIGH666", "aosdvvau8e2dscsx", True)
])
def test_logged_in_user(uname, pw, expected, domain_strict_factory):
    ds = domain_strict_factory("dmv")
    succ = ds.login_user(username=uname, identification=pw)
    assert succ is expected
    st = ds.state_tracker
    assert st.logged_in_user(username=uname) is expected
    # multiple login
    succ2 = ds.login_user(username="frustrated_coder", identification="xgdyfh6346pacd")
    assert succ2 and st.logged_in_user(username="frustrated_coder")


def test_vehicle_plate_lookups_are_case_insensitive(domain_strict_factory):
    ds = domain_strict_factory("dmv")

    succ, reg_exp_date = ds.get_reg_status(username="23_Super", plate_num="86xy120")

    assert succ
    assert reg_exp_date == "2023-01-01"
    assert ds.internal_has_vehicle(username="23_Super", plate_num="86xy120") == (True, True)


def test_register_vehicle_normalizes_plate_and_vin_to_uppercase(domain_strict_factory):
    ds = domain_strict_factory("dmv")

    succ = ds.register_vehicle(
        username="HIGH666",
        plate_num="ab12cd3",
        model="Toyota Prius",
        vin="ab12cd34ef",
    )

    assert succ
    vehicles = ds.domain_system.data["accounts"]["HIGH666"]["vehicles"]
    assert "AB12CD3" in vehicles
    assert vehicles["AB12CD3"]["plate_num"] == "AB12CD3"
    assert vehicles["AB12CD3"]["vin"] == "AB12CD34EF"
    

    
