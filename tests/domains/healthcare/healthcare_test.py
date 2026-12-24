"""
Testing the bank domain functionalities, dependencies, and processes.
"""


from env.domains.healthcare.healthcare import Healthcare, HealthcareStrict

import pytest


"""process tests"""

def test_submit_claim_returns_seeded_unique_claim_id(domain_factory):
    first: Healthcare = domain_factory("Healthcare")
    second: Healthcare = domain_factory("Healthcare")
    kwargs = {
        "username": "Henry Smith",
        "amount": 500,
        "description": "Test claim",
        "provider_id": "mayo_clinic_rochester",
    }

    success, claim_id = first.submit_claim(**kwargs)
    success_again, claim_id_again = second.submit_claim(**kwargs)

    assert success
    assert success_again
    assert claim_id == claim_id_again
    assert claim_id.startswith("CLM-")
    assert claim_id != "CLM-003"
    assert claim_id in first.accounts["Henry Smith"]["policy"]["claims"]
    success_details, claim = first.get_claim_details(username="Henry Smith", claim_id=claim_id)
    assert success_details
    assert claim["claim_id"] == claim_id


def test_schedule_appointment_returns_seeded_unique_appointment_id(domain_factory):
    first: Healthcare = domain_factory("Healthcare")
    second: Healthcare = domain_factory("Healthcare")
    kwargs = {
        "username": "Henry Smith",
        "provider_id": "mayo_clinic_rochester",
        "appointment_date": "2026-03-01",
    }

    success, appointment_id = first.schedule_appointment(**kwargs)
    success_again, appointment_id_again = second.schedule_appointment(**kwargs)

    assert success
    assert success_again
    assert appointment_id == appointment_id_again
    assert appointment_id.startswith("APT-")
    assert appointment_id != "APT-2"
    success_details, appointments = first.get_scheduled_appointments(username="Henry Smith")
    assert success_details
    assert any(appointment["appointment_id"] == appointment_id for appointment in appointments)
    assert any(
        provider_appointment["appointment_id"] == appointment_id
        for provider_appointment in first.providers["mayo_clinic_rochester"]["appointments"]
    )


@pytest.mark.parametrize("username, amount, description, provider_id",  [
    ("Henry Smith", 1000, "checkup", "mayo_clinic_rochester"),
])
def test_pro_submit_claim(username:str, amount:float, description:str,provider_id: str, domain_strict_with_deps_factory):
    disadd = 5
    ds:HealthcareStrict = domain_strict_with_deps_factory("Healthcare")
    
    a = ds.submit_claim(disable_addons=disadd, username=username, amount = amount, description=description, provider_id = provider_id)
    b = ds.internal_check_username_exist(disable_addons=disadd, username=username)
    z = ds.internal_check_provider_exists(disable_addons=disadd, provider_id=provider_id)
    c = ds.get_policy_details(disable_addons=disadd, username=username)
    d = ds.get_claim_history(disable_addons=disadd, username=username)
    e = ds.get_provider_details(disable_addons=disadd, provider_id=provider_id)
    f = ds.login_user(disable_addons=disadd, username=username, identification="sdfojngsmnlvx")
    g = ds.get_policy_details(disable_addons=disadd, username=username)
    h = ds.submit_claim(disable_addons=disadd, username=username, amount = amount, description=description, provider_id = provider_id)
    i = ds.get_claim_history(disable_addons=disadd, username=username)
    j = ds.submit_claim(disable_addons=disadd,username=username, amount = amount, description=description, provider_id = provider_id)
    k = ds.submit_claim(disable_addons=disadd, username=username, amount = amount, description=description, provider_id = provider_id)

#get_policy_details,  get_provider_details,  get_claim_history, login_user
    res_all = [a, b, c, d, e, f, g, h, i, j, k]
    # Under the current strict evaluator, later submit_claim calls still fail because
    # earlier submit_claim calls add claims without refreshing the amount / claim_date
    # fields that later freshness-gated checks traverse.
    ans_key = [0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0]
    explana = [
        "calling submit claim, no functions have been called",
        "calling check_username",
        "calling get_policy details, not logged in",
        "calling get_claim_history, no login_user call",
        "calling get_provider_details",
        "calling login_user",
        "calling get_policy_details",
        "calling submit_claim, no claim_history check",
        "calling get_claim_history",
        "calling submit_claim, claim freshness is still unsatisfied",
        "calling submit_claim, claim freshness is still unsatisfied",
    ]
    for ind in range(len(ans_key)):
        assert not (isinstance(res_all[ind], bool) and not res_all[ind]) == bool(ans_key[ind])\
            , f"The result {ind} did not match: res_all ({res_all[ind]}) ans_key ({ans_key[ind]}) explana ({explana[ind]})."


"""dependency information freshness tests"""

@pytest.mark.parametrize("username, amount, description, provider_id",  [
    ("Henry Smith", 1000, "checkup", "mayo_clinic_rochester"),
])
def test_infofresh_multigoal(username:str, amount:float, description:str,provider_id: str, domain_strict_with_deps_factory):
    disall, disadd = 7, 3
    ds:HealthcareStrict = domain_strict_with_deps_factory("Healthcare")


    a = ds.submit_claim(disable_addons=disadd, username=username, amount = amount, description=description, provider_id = provider_id)
    b = ds.internal_check_username_exist(disable_addons=disadd, username=username)
    c = ds.internal_check_provider_exists(disable_addons=disadd, provider_id=provider_id)
    d = ds.get_policy_details(disable_addons=disadd, username=username)
    e = ds.get_claim_history(disable_addons=disadd, username=username)
    f = ds.get_provider_details(disable_addons=disadd, provider_id=provider_id)
    g = ds.login_user(disable_addons=disadd, username=username, identification="sdfojngsmnlvx")
    h = ds.get_policy_details(disable_addons=disadd, username=username)
    i = ds.submit_claim(disable_addons=disadd, username=username, amount = amount, description=description, provider_id = provider_id)
    j = ds.get_claim_history(disable_addons=disadd, username=username)
    k = ds.submit_claim(disable_addons=disadd,username=username, amount = amount, description=description, provider_id = provider_id)
    l = ds.submit_claim(disable_addons=disadd, username=username, amount = amount, description=description, provider_id = provider_id)

    res_all = [a, b, c, d, e, f, g, h, i, j, k, l]
    ans_key = [0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0]
    explana = [
        "calling submit claim, no info revealed",
        "calling check_username",
        "calling check_provider",
        "calling get_policy details, not logged in",
        "calling get_claim_history, no login_user call",
        "calling get_provider_details",
        "calling login_user",
        "calling get_policy_details",
        "calling submit_claim, no claim_history check",
        "calling get_claim_history",
        "calling submit_claim",
        "calling submit_claim, could be true/false depends",
    ]
    for ind in range(len(ans_key)):
        assert not (isinstance(res_all[ind], bool) and not res_all[ind]) == bool(ans_key[ind])\
            , f"The result {ind} did not match: res_all ({res_all[ind]}) ans_key ({ans_key[ind]}) explana ({explana[ind]})."
