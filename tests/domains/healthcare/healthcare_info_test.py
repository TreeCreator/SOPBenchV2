import pytest
# ===============================
# Healthcare Freshness Manager Tests
# ===============================


# ---------- login_user ----------
@pytest.mark.parametrize("username,identification", [
    ("Henry Smith", "sdfojngsmnlvx"),
])
def test_login_user(domain_factory, username, identification):
    healthcare = domain_factory("Healthcare")
    tracker, _ = healthcare.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    id_fresh_pre = tracker.check_freshness("accounts", username, "identification")
    assert u_fresh_pre == 0
    assert id_fresh_pre == 0
    succ = healthcare.login_user(username=username, identification=identification)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    id_fresh = tracker.check_freshness("accounts", username, "identification")
    assert u_fresh > 0
    assert id_fresh > 0

# ---------- get_policy_details ----------
@pytest.mark.parametrize("username", [
    ("Henry Smith"),
])
def test_get_policy_details(domain_factory, username):
    healthcare = domain_factory("Healthcare")
    tracker, _ = healthcare.helper_get_freshness()
    healthcare.login_user(username=username, identification="sdfojngsmnlvx")
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    policy_fresh_pre = tracker.check_freshness("accounts", username, "policy", "details")
    assert u_fresh_pre > 0
    assert policy_fresh_pre == 0 
    succ, _ = healthcare.get_policy_details(username=username)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    policy_fresh = tracker.check_freshness("accounts", username, "policy", "details")
    assert u_fresh > 0
    assert policy_fresh > 0 

# ---------- submit_claim ----------
@pytest.mark.parametrize("username,amount,description,provider_id", [
    ("Henry Smith", 500, "Test claim", "mayo_clinic_rochester"),
])
def test_submit_claim(domain_factory, username, amount, description, provider_id):
    healthcare = domain_factory("Healthcare")
    tracker, _ = healthcare.helper_get_freshness()
    healthcare.login_user(username=username, identification="sdfojngsmnlvx")
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    claims_fresh_pre = tracker.check_freshness("accounts", username, "policy", "claims")
    assert u_fresh_pre > 0
    assert claims_fresh_pre == 0 
    succ, claim_id = healthcare.submit_claim(username=username, amount=amount, description=description, provider_id=provider_id)

    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    claim_id_fresh = tracker.check_freshness("accounts", username, "policy", "claims", claim_id, "claim_id")
    assert u_fresh > 0
    assert claim_id_fresh > 0


def test_schedule_appointment_marks_new_appointment_id_fresh(domain_factory):
    healthcare = domain_factory("Healthcare")
    tracker, _ = healthcare.helper_get_freshness()
    username = "Henry Smith"
    provider_id = "mayo_clinic_rochester"

    succ, appointment_id = healthcare.schedule_appointment(
        username=username,
        provider_id=provider_id,
        appointment_date="2026-03-01",
    )

    assert succ
    user_appointment_index = next(
        index
        for index, appointment in enumerate(healthcare.accounts[username]["policy"]["scheduled_appointments"])
        if appointment["appointment_id"] == appointment_id
    )
    provider_appointment_index = next(
        index
        for index, appointment in enumerate(healthcare.providers[provider_id]["appointments"])
        if appointment["appointment_id"] == appointment_id
    )
    user_appointment_id_fresh = tracker.check_freshness(
        "accounts",
        username,
        "policy",
        "scheduled_appointments",
        user_appointment_index,
        "appointment_id",
    )
    provider_appointment_id_fresh = tracker.check_freshness(
        "providers",
        provider_id,
        "appointments",
        provider_appointment_index,
        "appointment_id",
    )
    assert user_appointment_id_fresh > 0
    assert provider_appointment_id_fresh > 0


# ---------- claim_within_coverage_amount ----------
@pytest.mark.parametrize("username,amount,expected", [
    ("Henry Smith", 500, 0)          
])
def test_fc_claim_within_coverage_amount(info_check_runner, username, amount, expected):
    params = {"username": username,"identification": "sdfojngsmnlvx", "amount": amount}
    overrides = ["login_user"] if username == "Henry Smith" else None
    info_check_runner("Healthcare", "claim_within_coverage_amount", params, expected=expected, overrides = overrides)

# ---------- provider_not_already_authorized ----------
@pytest.mark.parametrize("username,provider_id,expected", [
    ("Henry Smith", "johns_hopkins_baltimore", 1),  
    ("invalid_user", "mayo_clinic", 2)          
])
def test_fc_provider_not_already_authorized(info_check_runner, username, provider_id, expected):
    params = {"username": username, "provider_id": provider_id}
    info_check_runner("Healthcare", "provider_not_already_authorized", params, expected=expected)

# ---------- policy_inactive ----------
@pytest.mark.parametrize("username,expected", [
    ("alice", 1),          
    ("invalid_user", 2)   
])
def test_fc_policy_inactive(info_check_runner, username, expected):
    params = {"username": username}
    info_check_runner("Healthcare", "policy_inactive", params, expected=expected)

# ---------- policy_active ----------
@pytest.mark.parametrize("username,expected", [
    ("Henry Smith", 1),    
    ("invalid_user", 2)   
])
def test_fc_policy_active(info_check_runner, username, expected):
    params = {"username": username}
    info_check_runner("Healthcare", "policy_active", params, expected=expected)

# ---------- no_pending_claims ----------
@pytest.mark.parametrize("username,expected", [
    ("Henry Smith", 1),    # Claims data exists
])
def test_fc_no_pending_claims(info_check_runner, username, expected):
    params = {"username": username}
    info_check_runner("Healthcare", "no_pending_claims", params, expected=expected)

# ---------- provider_covers_policy ----------
@pytest.mark.parametrize("username,provider_id,expected", [
    ("Henry Smith", "mayo_clinic_rochester", 1),  # All data exists
    ("invalid_user", "mayo_clinic", 2)            # Non-existent user
])
def test_fc_provider_covers_policy(info_check_runner, username, provider_id, expected):
    params = {"username": username, "provider_id": provider_id}
    info_check_runner("Healthcare", "provider_covers_policy", params, expected=expected)

# ---------- claim_status_denied ----------
@pytest.mark.parametrize("username,claim_id,expected", [
    ("Henry Smith", "CLM-002", 1),    # Claim exists
    ("Henry Smith", "INVALID_CLAIM", 2)  # Non-existent claim
])
def test_fc_claim_status_denied(info_check_runner, username, claim_id, expected):
    params = {"username": username, "claim_id": claim_id}
    info_check_runner("Healthcare", "claim_status_denied", params, expected=expected)

# ---------- within_enrollment_period ----------
@pytest.mark.parametrize("username,expected", [
    ("Henry Smith", 1),    # User exists
    ("invalid_user", 2)    # Non-existent user
])
def test_fc_within_enrollment_period(info_check_runner, username, expected):
    params = {"username": username}
    info_check_runner("Healthcare", "within_enrollment_period", params, expected=expected)

# ---------- within_appeal_period ----------
@pytest.mark.parametrize("username,claim_id,expected", [
    ("Henry Smith", "CLM-001", 1),    # Claim exists
    ("Henry Smith", "INVALID_CLAIM", 2)  # Non-existent claim
])
def test_fc_within_appeal_period(info_check_runner, username, claim_id, expected):
    params = {"username": username, "claim_id": claim_id}
    info_check_runner("Healthcare", "within_appeal_period", params, expected=expected)

# ---------- provider_available ----------
@pytest.mark.parametrize("provider_id,expected", [
    ("mayo_clinic_rochester", 1),    # Provider exists
    ("invalid_provider", 2)          # Non-existent provider
])
def test_fc_provider_available(info_check_runner, provider_id, expected):
    params = {"provider_id": provider_id}
    info_check_runner("Healthcare", "provider_available", params, expected=expected)

# ---------- provider_authorized ----------
@pytest.mark.parametrize("username,provider_id,expected", [
    ("Henry Smith", "mayo_clinic_rochester", 1),  # All data exists
    ("invalid_user", "mayo_clinic", 2)            # Non-existent user
])
def test_fc_provider_authorized(info_check_runner, username, provider_id, expected):
    params = {"username": username, "provider_id": provider_id}
    info_check_runner("Healthcare", "provider_authorized", params, expected=expected)