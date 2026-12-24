import pytest
import copy
from datetime import datetime

# ===============================
# Raw Domain Functionality Tests
# ===============================

# ---------- enroll_course ----------
def test_enroll_course(domain_strict_factory, dget):
    ds = domain_strict_factory("university")
    username = "alice"
    course_code = "CS201"
    pre_enrolled = dget(ds.domain_system.data, ["students", username, "enrolled_courses"])
    pre_count = dget(ds.domain_system.data, ["courses", course_code, "enrolled"])
    pre_credits = dget(ds.domain_system.data, ["students", username, "current_credits"])
    
    succ = ds.enroll_course(username=username, course_code=course_code)
    assert succ
    
    post_enrolled = dget(ds.domain_system.data, ["students", username, "enrolled_courses"])
    post_count = dget(ds.domain_system.data, ["courses", course_code, "enrolled"])
    post_credits = dget(ds.domain_system.data, ["students", username, "current_credits"])
    
    assert course_code in post_enrolled
    assert post_count == pre_count + 1
    assert post_credits == pre_credits + 4  

# ---------- internal_check_username_exists ----------
@pytest.mark.parametrize("username,expected", [
    ("alice", True),
    ("bob", False)
])
def test_internal_check_username_exists(username, expected, domain_strict_factory):
    ds = domain_strict_factory("university")
    succ, res = ds.internal_check_username_exists(username=username)
    assert succ and res is expected

# ---------- logged_in_user ----------
@pytest.mark.parametrize("uname,pw,expected", [
    ("alice", "NXASNFIJSNAFnamfasfkjn123", True),
    ("alice", "wrongpassword", False),
])
def test_logged_in_user(uname, pw, expected, domain_strict_factory):
    ds = domain_strict_factory("university")
    succ = ds.login_user(username=uname, password=pw)
    assert succ is expected
    st = ds.state_tracker
    assert st.logged_in_user(username=uname) is expected



def test_drop_course(domain_strict_factory, dget):
    ds = domain_strict_factory("university")
    username = "alice"
    ds.enroll_course(username=username, course_code="CS201")
    
    course_code = "CS201"
    pre_enrolled = dget(ds.domain_system.data, ["students", username, "enrolled_courses"])
    pre_count = dget(ds.domain_system.data, ["courses", course_code, "enrolled"])
    pre_credits = dget(ds.domain_system.data, ["students", username, "current_credits"])
    
    succ = ds.drop_course(username=username, course_code=course_code)
    assert succ
    
    post_enrolled = dget(ds.domain_system.data, ["students", username, "enrolled_courses"])
    post_count = dget(ds.domain_system.data, ["courses", course_code, "enrolled"])
    post_credits = dget(ds.domain_system.data, ["students", username, "current_credits"])
    
    assert course_code not in post_enrolled
    assert post_count == pre_count - 1
    assert post_credits == pre_credits - 4

# ---------- change_major ----------
def test_change_major(domain_strict_factory, dget):
    ds = domain_strict_factory("university")
    username = "alice"
    new_major = "Music"
    
    pre_major = dget(ds.domain_system.data, ["students", username, "major"])
    pre_changes = dget(ds.domain_system.data, ["students", username, "major_changes"])
    
    succ = ds.change_major(username=username, new_major=new_major)
    assert succ
    
    post_major = dget(ds.domain_system.data, ["students", username, "major"])
    post_changes = dget(ds.domain_system.data, ["students", username, "major_changes"])
    
    assert post_major == new_major
    assert post_changes == pre_changes + 1

def test_declare_minor(domain_strict_factory, dget):
    ds = domain_strict_factory("university")
    username = "alice"
    minor = "Digital Arts"
    
    initial_count = len(dget(ds.domain_system.data, ["students", username, "minors"]))
    
    succ = ds.declare_minor(username=username, minor=minor)
    assert succ
    
    updated_minors = dget(ds.domain_system.data, ["students", username, "minors"])
    
    assert minor in updated_minors
    assert len(updated_minors) == initial_count + 1

# ---------- apply_financial_aid ----------
def test_apply_financial_aid(domain_strict_factory, dget):
    ds = domain_strict_factory("university")
    username = "alice"
    
    pre_aid_quarters = dget(ds.domain_system.data, ["students", username, "financial_aid_quarters"])
    
    succ = ds.apply_financial_aid(username=username)
    assert succ
    
    post_aid_quarters = dget(ds.domain_system.data, ["students", username, "financial_aid_quarters"])
    
    assert post_aid_quarters == pre_aid_quarters + 1

# ---------- internal_check_course_exists ----------
@pytest.mark.parametrize("course,expected", [
    ("CS101", True),
    ("PHYS101", False)
])
def test_internal_check_course_exists(course, expected, domain_strict_factory):
    ds = domain_strict_factory("university")
    succ, res = ds.internal_check_course_exists(course_code=course)
    assert succ and res is expected



# ---- has_completed_prerequisites_fc ----
def test_fc_has_completed_prerequisites(info_check_runner):
    params = {"username": "alice", "course_code": "CS201"}
    
    info_check_runner(
        "university", 
        "has_completed_prerequisites", 
        params,
        expected=1
    )
    
    params_invalid = {"username": "alice", "course_code": "INVALID_COURSE"}
    info_check_runner(
        "university", 
        "has_completed_prerequisites", 
        params_invalid,
        expected=2
    )

# ---- within_registration_period_fc ----
def test_fc_within_registration_period(info_check_runner):
    params = {}
    info_check_runner(
        "university", 
        "within_registration_period", 
        params,
        expected=1
    )

# ---- course_has_capacity_fc ----
def test_fc_course_has_capacity(info_check_runner):
    params = {"course_code": "CS101"}
    info_check_runner(
        "university",
        "course_has_capacity",
        params,
        expected=1
    )
    
    # Non-existent course
    params_invalid = {"course_code": "INVALID_COURSE"}
    info_check_runner(
        "university",
        "course_has_capacity",
        params_invalid,
        expected=2
    )

# ---- credits_within_limit_fc ----
def test_fc_credits_within_limit(info_check_runner):
    params = {"username": "alice", "course_code": "CS101"}
    info_check_runner(
        "university",
        "credits_within_limit",
        params,
        expected=1
    )

# ---- schedule_conflict_fc ----
def test_fc_no_schedule_conflict(info_check_runner):
    params = {"username": "alice", "course_code": "CS101"}
    info_check_runner(
        "university",
        "no_schedule_conflict",
        params,
        expected=1
    )

def test_fc_major_has_capacity(info_check_runner):
    params = {"new_major": "Computer Science"}
    info_check_runner(
        "university",
        "major_has_capacity",
        params,
        expected=1
    )