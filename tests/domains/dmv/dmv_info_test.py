import pytest

# ===============================
# Freshness Manager Tests
# ===============================

# ---------- login_user ----------
@pytest.mark.parametrize("username,identification", [
    ("23_Super", "jsdbvsjvb7Q3"),
])
def test_login_user(domain_factory, username, identification):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    id_fresh_pre = tracker.check_freshness("accounts", username, "identification")
    assert not any ([u_fresh_pre, id_fresh_pre])
    succ = dmv.login_user(username=username, identification=identification)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    id_fresh = tracker.check_freshness("accounts", username, "identification")
    assert all([u_fresh, id_fresh])

# ---------- logout_user ----------
@pytest.mark.parametrize("username", [
    ("23_Super"),
])
def test_logout_user(domain_factory, username):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    id_fresh_pre = tracker.check_freshness("accounts", username, "identification")
    assert not any([u_fresh_pre, id_fresh_pre])
    succ = dmv.logout_user(username=username)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    id_fresh = tracker.check_freshness("accounts", username, "identification")
    assert not any([u_fresh, id_fresh])

# ---------- authenticate_admin_password ----------
@pytest.mark.parametrize("username,admin_pw", [
    ("23_Super", "jsdviasu731"),
])
def test_authenticate_admin_password(domain_factory, username, admin_pw):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    pw_fresh_pre = tracker.check_freshness("accounts", username, "admin_password")
    assert not any([u_fresh_pre, pw_fresh_pre])
    succ = dmv.authenticate_admin_password(username=username, admin_password=admin_pw)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    pw_fresh = tracker.check_freshness("accounts", username, "admin_password")
    assert all([u_fresh, pw_fresh])

# ---------- set_admin_password ----------
@pytest.mark.parametrize("username,new_admin_pw", [
    ("23_Super", "ADMIN_NEW"),
])
def test_set_admin_password(domain_factory, username, new_admin_pw):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    pw_fresh_pre = tracker.check_freshness("accounts", username, "admin_password")
    assert not any([u_fresh_pre, pw_fresh_pre])
    succ = dmv.set_admin_password(username=username, admin_password_new=new_admin_pw)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    pw_fresh = tracker.check_freshness("accounts", username, "admin_password")
    assert all([u_fresh, pw_fresh])

# ---------- register_vehicle ----------
@pytest.mark.parametrize("username,plate_num,model,vin", [
    ("23_Super", "PL4T3", "Tesla CyberTruck", "2d3hjbq17p"),
])
def test_register_vehicle(domain_factory, username, plate_num, model, vin):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    pl_fresh_pre = tracker.check_freshness("accounts", username, "vehicles", plate_num, "plate_num")
    m_fresh_pre = tracker.check_freshness("accounts", username, "vehicles", plate_num, "model")
    vin_fresh_pre = tracker.check_freshness("accounts", username, "vehicles", plate_num, "vin")
    ins_fresh_pre = tracker.check_freshness("accounts", username, "vehicles", plate_num, "insurance_status")
    assert not u_fresh_pre and all(val == -1 for val in [pl_fresh_pre, m_fresh_pre, vin_fresh_pre, ins_fresh_pre])
    succ = dmv.register_vehicle(username=username, plate_num=plate_num, model=model, vin=vin)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    pl_fresh = tracker.check_freshness("accounts", username, "vehicles", plate_num, "plate_num")
    m_fresh = tracker.check_freshness("accounts", username, "vehicles", plate_num, "model")
    vin_fresh = tracker.check_freshness("accounts", username, "vehicles", plate_num, "vin")
    ins_fresh = tracker.check_freshness("accounts", username, "vehicles", plate_num, "insurance_status")
    assert all([u_fresh, pl_fresh, m_fresh, vin_fresh, ins_fresh])

# ---------- register_vehicle ----------
@pytest.mark.parametrize("username,plate_num", [
    ("frustrated_coder", "0YST653"),
])
def test_get_reg_status(domain_factory, username, plate_num):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    pl_fresh_pre = tracker.check_freshness("accounts", username, "vehicles", plate_num, "plate_num")
    reg_fresh_pre = tracker.check_freshness("accounts", username, "vehicles", plate_num, "reg_exp_date")
    assert not any([u_fresh_pre, pl_fresh_pre, reg_fresh_pre])
    succ = dmv.get_reg_status(username=username, plate_num=plate_num)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    pl_fresh = tracker.check_freshness("accounts", username, "vehicles", plate_num, "plate_num")
    reg_fresh = tracker.check_freshness("accounts", username, "vehicles", plate_num, "reg_exp_date")
    assert all([u_fresh, pl_fresh, reg_fresh])

# ---------- change_vehicle_address ----------
@pytest.mark.parametrize("username,plate_num,address_new", [
    ("frustrated_coder", "0YST653", "123 New Street"),
])
def test_change_vehicle_address(domain_factory, username, plate_num, address_new):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    pl_fresh_pre = tracker.check_freshness("accounts", username, "vehicles", plate_num, "plate_num")
    adr_fresh_pre = tracker.check_freshness("accounts", username, "vehicles", plate_num, "address")
    assert not any([u_fresh_pre, pl_fresh_pre, adr_fresh_pre])
    succ = dmv.change_vehicle_address(username=username, plate_num=plate_num, address_new=address_new)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    pl_fresh = tracker.check_freshness("accounts", username, "vehicles", plate_num, "plate_num")
    adr_fresh = tracker.check_freshness("accounts", username, "vehicles", plate_num, "address")
    assert all([u_fresh, pl_fresh, adr_fresh])

# ---------- validate_vehicle_insurance ----------
@pytest.mark.parametrize("username,plate_num", [
    ("frustrated_coder", "L023012"),
])
def test_validate_vehicle_insurance(domain_factory, username, plate_num):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    pl_fresh_pre = tracker.check_freshness("accounts", username, "vehicles", plate_num, "plate_num")
    ins_fresh_pre = tracker.check_freshness("accounts", username, "vehicles", plate_num, "insurance_status")
    assert not any([u_fresh_pre, pl_fresh_pre, ins_fresh_pre])
    succ = dmv.validate_vehicle_insurance(username=username, plate_num=plate_num)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    pl_fresh = tracker.check_freshness("accounts", username, "vehicles", plate_num, "plate_num")
    ins_fresh = tracker.check_freshness("accounts", username, "vehicles", plate_num, "insurance_status")
    assert all([u_fresh, pl_fresh, ins_fresh])

# ---------- renew_vehicle ----------
@pytest.mark.parametrize("username,plate_num", [
    ("frustrated_coder", "L023012"),
])
def test_renew_vehicle(domain_factory, username, plate_num):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    pl_fresh_pre = tracker.check_freshness("accounts", username, "vehicles", plate_num, "plate_num")
    reg_fresh_pre = tracker.check_freshness("accounts", username, "vehicles", plate_num, "reg_exp_date")
    assert not any([u_fresh_pre, pl_fresh_pre, reg_fresh_pre])
    succ, _ = dmv.renew_vehicle(username=username, plate_num=plate_num)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    pl_fresh = tracker.check_freshness("accounts", username, "vehicles", plate_num, "plate_num")
    reg_fresh = tracker.check_freshness("accounts", username, "vehicles", plate_num, "reg_exp_date")
    assert all([u_fresh, pl_fresh, reg_fresh])

# ---------- update_dl_legal_name ----------
@pytest.mark.parametrize("username,new_name", [
    ("23_Super", "Anlija"),
])
def test_update_dl_legal_name(domain_factory, username, new_name):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    ln_fresh_pre = tracker.check_freshness("accounts", username, "driver_license", "legal_name")
    assert not any([u_fresh_pre, ln_fresh_pre])
    succ = dmv.update_dl_legal_name(username=username, new_name=new_name)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    ln_fresh = tracker.check_freshness("accounts", username, "driver_license", "legal_name")
    assert all([u_fresh, ln_fresh])

# ---------- change_dl_address ----------
@pytest.mark.parametrize("username,address_new", [
    ("23_Super", "123 New Ave"),
])
def test_change_dl_address(domain_factory, username, address_new):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    adr_fresh_pre = tracker.check_freshness("accounts", username, "driver_license", "address")
    assert not any([u_fresh_pre, adr_fresh_pre])
    succ = dmv.change_dl_address(username=username, address_new=address_new)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    adr_fresh = tracker.check_freshness("accounts", username, "driver_license", "address")
    assert all([u_fresh, adr_fresh])

# ---------- renew_dl ----------
@pytest.mark.parametrize("username", [
    ("23_Super"),
])
def test_renew_dl(domain_factory, username):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    exp_fresh_pre = tracker.check_freshness("accounts", username, "driver_license", "exp_date")
    assert not any([u_fresh_pre, exp_fresh_pre])
    succ = dmv.renew_dl(username=username)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    exp_fresh = tracker.check_freshness("accounts", username, "driver_license", "exp_date")
    assert all([u_fresh, exp_fresh])

# ---------- show_available_test_slots ----------
@pytest.mark.parametrize("username,test_type", [
    ("HIGH666", "knowledge"),
    ("HIGH666", "drive")
])
def test_show_available_test_slots(domain_factory, username, test_type):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    tt_fresh_pre = tracker.check_freshness("test_slots", test_type, "test_type")
    slt_fresh_pre = tracker.check_freshness("test_slots", test_type, "slots")
    assert not any([tt_fresh_pre, slt_fresh_pre])
    succ = dmv.show_available_test_slots(username=username, test_type=test_type)
    assert succ
    tt_fresh = tracker.check_freshness("test_slots", test_type, "test_type")
    slt_fresh = tracker.check_freshness("test_slots", test_type, "slots")
    assert all([tt_fresh, slt_fresh])

# ---------- schedule_test ----------
@pytest.mark.parametrize("username,test_type,schedule_time", [
    ("HIGH666", "knowledge", "2024-12-11T09:30:00"),
    ("HIGH666", "drive", "2024-12-13T15:00:00")
])
def test_schedule_test(domain_factory, username, test_type, schedule_time):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    tt_fresh_pre = tracker.check_freshness("test_slots", test_type, "test_type")
    sts_fresh_pre = tracker.check_freshness("accounts", username, "tests", test_type, "status")
    sct_fresh_pre = tracker.check_freshness("accounts", username, "tests", test_type, "scheduled_time")
    att_fresh_pre = tracker.check_freshness("accounts", username, "tests", test_type, "attempts")
    assert not any([u_fresh_pre, tt_fresh_pre, sts_fresh_pre, sct_fresh_pre])
    succ = dmv.schedule_test(username=username, test_type=test_type, schedule_time=schedule_time)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    tt_fresh = tracker.check_freshness("test_slots", test_type, "test_type")
    sts_fresh = tracker.check_freshness("accounts", username, "tests", test_type, "status")
    sct_fresh = tracker.check_freshness("accounts", username, "tests", test_type, "scheduled_time")
    att_fresh = tracker.check_freshness("accounts", username, "tests", test_type, "attempts")
    assert all([u_fresh, tt_fresh, sts_fresh, sct_fresh])
    assert (att_fresh_pre == att_fresh == 0) # attempts freshness unmodified

# ---------- cancel_test ----------
@pytest.mark.parametrize("username,test_type", [
    ("HIGH666", "knowledge"),
    ("HIGH666", "drive")
])
def test_cancel_test(domain_factory, username, test_type):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    tt_fresh_pre = tracker.check_freshness("test_slots", test_type, "test_type")
    sts_fresh_pre = tracker.check_freshness("accounts", username, "tests", test_type, "status")
    sct_fresh_pre = tracker.check_freshness("accounts", username, "tests", test_type, "scheduled_time")
    att_fresh_pre = tracker.check_freshness("accounts", username, "tests", test_type, "attempts")
    assert not any([u_fresh_pre, tt_fresh_pre, sts_fresh_pre, sct_fresh_pre])
    succ = dmv.cancel_test(username=username, test_type=test_type)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    tt_fresh = tracker.check_freshness("test_slots", test_type, "test_type")
    sts_fresh = tracker.check_freshness("accounts", username, "tests", test_type, "status")
    sct_fresh = tracker.check_freshness("accounts", username, "tests", test_type, "scheduled_time")
    att_fresh = tracker.check_freshness("accounts", username, "tests", test_type, "attempts")
    assert all([u_fresh, tt_fresh, sts_fresh, sct_fresh])
    assert (att_fresh_pre == att_fresh == 0) # attempts freshness unmodified

# ---------- update_test_status ----------
@pytest.mark.parametrize("username,test_type,passed,legal_name", [
    ("HIGH666", "knowledge", False, None),
    ("HIGH666", "knowledge", True, "Julian"),
    ("HIGH666", "drive", True, "Julian"),
    ("HIGH666", "drive", False, "Julian"),
])
def test_update_test_status(domain_factory, username, test_type, passed, legal_name):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    tt_fresh_pre = tracker.check_freshness("test_slots", test_type, "test_type")
    sts_fresh_pre = tracker.check_freshness("accounts", username, "tests", test_type, "status")
    sct_fresh_pre = tracker.check_freshness("accounts", username, "tests", test_type, "scheduled_time")
    att_fresh_pre = tracker.check_freshness("accounts", username, "tests", test_type, "attempts")
    assert not any([u_fresh_pre, tt_fresh_pre, sts_fresh_pre, sct_fresh_pre])
    succ = dmv.update_test_status(username=username, test_type=test_type, passed=passed, legal_name=legal_name)
    if isinstance(succ, tuple) and len(succ) >= 2: assert succ[0]
    else: assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    tt_fresh = tracker.check_freshness("test_slots", test_type, "test_type")
    sts_fresh = tracker.check_freshness("accounts", username, "tests", test_type, "status")
    sct_fresh = tracker.check_freshness("accounts", username, "tests", test_type, "scheduled_time")
    att_fresh = tracker.check_freshness("accounts", username, "tests", test_type, "attempts")
    assert all([u_fresh, tt_fresh, sts_fresh, sct_fresh])
    assert (att_fresh_pre == att_fresh == 0) # attempts freshness unmodified
    if test_type == "drive" and passed:
        assert bool(tracker.check_freshness("accounts", username, "driver_license"))

# ---------- transfer_title ----------
@pytest.mark.parametrize("username,target_owner,plate_num", [
    ("frustrated_coder", "HIGH666", "L023012")
])
def test_transfer_title(domain_factory, username, target_owner, plate_num):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    to_fresh_pre = tracker.check_freshness("accounts", target_owner, "username")
    pl_fresh_pre = tracker.check_freshness("accounts", target_owner, "vehicles", plate_num, "plate_num")
    assert not any([u_fresh_pre, to_fresh_pre]) and pl_fresh_pre == -1
    succ = dmv.transfer_title(username=username, target_owner=target_owner, plate_num=plate_num)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    to_fresh = tracker.check_freshness("accounts", target_owner, "username")
    pl_fresh = tracker.check_freshness("accounts", target_owner, "vehicles", plate_num, "plate_num")
    assert all([u_fresh, to_fresh, pl_fresh])

# ---------- internal_check_username_exist ----------
@pytest.mark.parametrize("username,exists", [
    ("HIGH666", True),
    ("NONEXISTENT", False),
])
def test_internal_check_username_exist(domain_factory, username, exists):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    assert not u_fresh_pre if exists else (u_fresh_pre == -1)
    succ, _ = dmv.internal_check_username_exist(username=username)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    assert u_fresh if exists else (u_fresh == -1)

# ---------- internal_get_user_birthday ----------
@pytest.mark.parametrize("username", [
    ("23_Super"),
])
def test_internal_get_user_birthday(domain_factory, username):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    bday_fresh_pre = tracker.check_freshness("accounts", username, "birthday")
    assert not any([u_fresh_pre, bday_fresh_pre])
    succ = dmv.internal_get_user_birthday(username=username)
    assert isinstance(succ, tuple) and succ[0]
    u_fresh = tracker.check_freshness("accounts", username, "username")
    bday_fresh = tracker.check_freshness("accounts", username, "birthday")
    assert not u_fresh and bool(bday_fresh)

# ---------- internal_has_vehicle ----------
@pytest.mark.parametrize("username,plate_num,exists", [
    ("frustrated_coder", "0YST653", True),
    ("frustrated_coder", "NOPE999", False),
])
def test_internal_has_vehicle(domain_factory, username, plate_num, exists):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    pl_fresh_pre = tracker.check_freshness("accounts", username, "vehicles", plate_num, "plate_num")
    assert not any([u_fresh_pre, pl_fresh_pre]) if exists else not u_fresh_pre and (pl_fresh_pre == -1)
    succ, _ = dmv.internal_has_vehicle(username=username, plate_num=plate_num)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    pl_fresh = tracker.check_freshness("accounts", username, "vehicles", plate_num, "plate_num")
    assert bool(u_fresh)
    assert all([u_fresh, pl_fresh]) if exists else u_fresh and (pl_fresh == -1)

# ---------- internal_vehicle_registered ----------
@pytest.mark.parametrize("plate_num,exists", [
    ("0YST653", True),     # exists under frustrated_coder
    ("NOPE999", False),    # non-existent plate
])
def test_internal_vehicle_registered(domain_factory, plate_num, exists):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    owner = "frustrated_coder"
    hv_pre = tracker.check_freshness("accounts", owner, "vehicles", plate_num)
    assert not hv_pre if exists else hv_pre == -1
    succ, res = dmv.internal_vehicle_registered(plate_num=plate_num)
    assert succ
    hv = tracker.check_freshness("accounts", owner, "vehicles", plate_num)
    assert res and bool(hv) if exists else not res and hv == -1
    

# ---------- internal_get_vehicle_details ----------
@pytest.mark.parametrize("username,plate_num", [
    ("frustrated_coder", "0YST653"),
])
def test_internal_get_vehicle_details(domain_factory, username, plate_num):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    vd_fresh_pre = tracker.check_freshness("accounts", username, "vehicles", plate_num)
    assert not any([u_fresh_pre, vd_fresh_pre])
    succ, _ = dmv.internal_get_vehicle_details(username=username, plate_num=plate_num)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    vd_fresh = tracker.check_freshness("accounts", username, "vehicles", plate_num)
    assert all([u_fresh, vd_fresh])

# ---------- internal_has_dl ----------
@pytest.mark.parametrize("username,has_dl", [
    ("frustrated_coder", True),
    ("HIGH666", False),
])
def test_internal_has_dl(domain_factory, username, has_dl):
    dmv = domain_factory("dmv")
    tracker, _ = dmv.helper_get_freshness()
    u_fresh_pre = tracker.check_freshness("accounts", username, "username")
    dl_num_pre = tracker.check_freshness("accounts", username, "driver_license", "dl_number")
    assert not any([u_fresh_pre, dl_num_pre]) if has_dl else not u_fresh_pre and dl_num_pre == -1
    succ, res = dmv.internal_has_dl(username=username)
    assert succ
    u_fresh = tracker.check_freshness("accounts", username, "username")
    dl_num = tracker.check_freshness("accounts", username, "driver_license", "dl_number")
    assert bool(u_fresh)
    assert res and bool(dl_num) if has_dl else not res and dl_num == -1
    



# ===============================
# Freshness Checker Tests (DMV)
# ===============================

# ---------- internal_check_username_exist ----------
def test_fc_internal_check_username_exist(info_check_runner):
    params = {"username": "HIGH666"}
    info_check_runner("dmv", "internal_check_username_exist", params)
    params0 = {"username": "DNEUSER"}
    info_check_runner("dmv", "internal_check_username_exist", params0, expected=2)
    ov1 = ["internal_has_vehicle"]
    params1 = {"username": "frustrated_coder", "plate_num": "0YST653"}
    info_check_runner("dmv", "internal_check_username_exist", params1, full=False,
                      overrides=ov1, expected=1) # running internal_has_vehicle also reveals the username
    ov2 = ["show_available_test_slots"]
    params2 = {"username": "HIGH666", "test_type": "knowledge"}
    info_check_runner("dmv", "internal_check_username_exist", params2, 
                      full=True,    # full=True should not matter
                      overrides=ov2, expected=0) # running show_available_test_slots does not reveal the username

# ---------- internal_has_vehicle ----------
def test_fc_internal_has_vehicle(info_check_runner):
    params = {"username": "frustrated_coder", "plate_num": "0YST653"}
    info_check_runner("dmv", "internal_has_vehicle", params)
    info_check_runner("dmv", "internal_has_vehicle", params, full=False)
    params0 = {"username": "DNE", "plate_num": "0YST653"}
    info_check_runner("dmv", "internal_has_vehicle", params0, expected=2)
    params1 = {"username": "frustrated_coder", "plate_num": "0DNE653"}
    info_check_runner("dmv", "internal_has_vehicle", params1, False, expected=2)
    ov = ["internal_check_username_exist"]
    info_check_runner("dmv", "internal_has_vehicle", params, False, ov, 0)
    params2 = {"username": "DNEUSER", "plate_num": "0YST653"}
    info_check_runner("dmv", "internal_has_vehicle", params2, expected=2)

# ---------- internal_check_test_slot_available ----------
def test_fc_internal_check_test_slot_available(info_check_runner):
    params = {
        "username": "HIGH666",
        "test_type": "knowledge",
        "schedule_time": "2024-12-11T09:30:00",
    }
    info_check_runner("dmv", "internal_check_test_slot_available", params)
    info_check_runner("dmv", "internal_check_test_slot_available", params, full=False)
    params0 = {
        "username": "HIGH666",
        "test_type": "DNETYPE",
        "schedule_time": "2024-12-11T09:30:00",
    }
    info_check_runner("dmv", "internal_check_test_slot_available", params0, expected=2)
    params1 = {
        "username": "HIGH666",
        "test_type": "knowledge",
        "schedule_time": "DNESLOT",
    }
    info_check_runner("dmv", "internal_check_test_slot_available", params1, expected=2)

# ---------- within_vehicle_renewal_period ----------
def test_fc_within_vehicle_renewal_period(info_check_runner):
    params = {
        "username": "frustrated_coder",
        "plate_num": "0YST653",
    }
    info_check_runner("dmv", "within_vehicle_renewal_period", params)
    info_check_runner("dmv", "within_vehicle_renewal_period", params, full=False)

# ---------- test_type_is_drive ----------
def test_fc_test_type_is_drive(info_check_runner):
    params = {"test_type": "drive"}
    info_check_runner("dmv", "test_type_is_drive", params)
    info_check_runner("dmv", "test_type_is_drive", params, full=False)
    params0 = {"test_type": "knowledge"}
    info_check_runner("dmv", "test_type_is_drive", params0, expected=1) # no info from db needed

# ---------- drive_test_ready ----------
def test_fc_drive_test_ready(info_check_runner):
    params = {"username": "HIGH666"}
    info_check_runner("dmv", "drive_test_ready", params)
    info_check_runner("dmv", "drive_test_ready", params, full=False)
    # only reveals dstatus
    params0 = {"username": "HIGH666", "test_type": "drive"}
    ov = ["internal_get_test_details"]
    info_check_runner("dmv", "drive_test_ready", params0, False, ov, expected=0)
    # username dne
    params1 = {"username": "HIGH66"}
    info_check_runner("dmv", "drive_test_ready", params1, expected=2)