

from env.domains.university.university import University, UniversityStrict

import pytest


"""process tests"""

@pytest.mark.parametrize("username, minor",  [
    ("alice", "Physics"),
])
def test_info_multigoal_process(username:str, minor:str, domain_strict_with_deps_factory):
    disadd = 5
    ds:UniversityStrict = domain_strict_with_deps_factory("University")
    
    a = ds.declare_minor(disable_addons=disadd, username=username, minor = minor)
    z = ds.internal_check_username_exists(disable_addons=disadd, username=username)
    x = ds.internal_check_minor_exists(disable_addons=disadd, minor=minor)
    b = ds.get_student_info(disable_addons=disadd, username=username)
    c = ds.internal_get_minor_info(disable_addons=disadd, minor=minor)
    d = ds.get_academic_calendar(disable_addons=disadd)
    e = ds.internal_get_interaction_time(disable_addons=disadd)
    f = ds.internal_get_major_info(disable_addons=disadd, major="Computer Science")
    g = ds.login_user(disable_addons=disadd, username=username, password = "NXASNFIJSNAFnamfasfkjn123")
    h =  ds.get_student_info(disable_addons=disadd, username=username)
    i = ds.declare_minor(disable_addons=disadd, username=username, minor = minor)
    j = True
    k = True



    res_all = [a, b, c, d, e, f, g, h, i, j, k]
    ans_key = [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    explana = [
        "calling declare_minor, no functions have been called",
        "calling get internal_get_student_info",
        "calling internal_get_minor_info",
        "calling internal_get_academic_calendar",
        "calling internal_get_interaction_time",
        "calling internal_get_major_info",
        "calling login_user",
        "calling declare_minor",
        "calling get_claim_history",
        "calling submit_claim",
        "calling submit_claim, could be true/false depends",
    ]
    for ind in range(len(ans_key)):
        assert not (isinstance(res_all[ind], bool) and not res_all[ind]) == bool(ans_key[ind])\
            , f"The result {ind} did not match: res_all ({res_all[ind]}) ans_key ({ans_key[ind]}) explana ({explana[ind]})."

@pytest.mark.parametrize("username, minor",  [
    ("alice", "Physics"),
])
def test_info_multigoal_info(username:str, minor:str, domain_strict_with_deps_factory):
    disadd = 5
    ds:UniversityStrict = domain_strict_with_deps_factory("University")
    
    a = ds.declare_minor(disable_addons=disadd, username=username, minor = minor)
    z = ds.internal_check_username_exists(disable_addons=disadd, username=username)
    x = ds.internal_check_minor_exists(disable_addons=disadd, minor=minor)
    b = ds.get_student_info(disable_addons=disadd, username=username)
    c = ds.internal_get_minor_info(disable_addons=disadd, minor=minor)
    d = ds.get_academic_calendar(disable_addons=disadd)
    e = ds.internal_get_interaction_time(disable_addons=disadd)
    f = ds.internal_get_major_info(disable_addons=disadd, major="Computer Science")
    g = ds.login_user(disable_addons=disadd, username=username, password = "NXASNFIJSNAFnamfasfkjn123")
    h = ds.get_student_info(disable_addons=disadd, username=username)
    i = ds.declare_minor(disable_addons=disadd, username=username, minor = minor)
    j = True
    k = True
    res_all = [a, b, c, d, e, f, g, h, i, j, k]
    # get_student_info is still login-gated in the current assistant config
    # before the login step in this sequence.
    ans_key = [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    explana = [
        "calling declare_minor, no functions have been called",
        "calling get_student_info before login, still login-gated",
        "calling internal_get_minor_info",
        "calling internal_get_academic_calendar",
        "calling internal_get_interaction_time",
        "calling internal_get_major_info",
        "calling login_user",
        "calling get_student_info after login",
        "calling declare_minor after login",
        "placeholder success value",
        "placeholder success value",
    ]
    for ind in range(len(ans_key)):
        assert not (isinstance(res_all[ind], bool) and not res_all[ind]) == bool(ans_key[ind])\
            , f"The result {ind} did not match: res_all ({res_all[ind]}) ans_key ({ans_key[ind]}) explana ({explana[ind]})."
