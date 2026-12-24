import pytest

INFO = 3
PROC = 5

@pytest.mark.parametrize("username,identification,plate_num", [
    ("23_Super", "jsdbvsjvb7Q3", "86XY120"),
    ("frustrated_coder", "xgdyfh6346pacd", "L023012")
])
def test_multigoal_infofresh_vehdl(domain_strict_with_deps_factory, dget,
                                     username, identification, plate_num):
    ds = domain_strict_with_deps_factory("dmv")
    # nothing's revealed, the user cannot get their registration status
    r0 = ds.get_reg_status(disable_addons=INFO, username=username, plate_num=plate_num)
    assert isinstance(r0, bool) and not r0
    # login should succeed
    r1 = ds.login_user(disable_addons=INFO, username=username, identification=identification)
    assert isinstance(r1, bool) and r1
    # after logging in, the user still cannot get their registration status due to unseen ownership
    r2 = ds.get_reg_status(disable_addons=INFO, username=username, plate_num=plate_num)
    assert isinstance(r2, bool) and not r2
    # the user owns the vehicle
    r3 = ds.internal_has_vehicle(disable_addons=INFO, username=username, plate_num=plate_num)
    assert isinstance(r3, tuple) and r3[0] and r3[1]
    # now the user can see the reg_status because of the info related has been revealed
    r4 = ds.get_reg_status(disable_addons=INFO, username=username, plate_num=plate_num)
    assert isinstance(r4, tuple) and r4[0] and r4[1] == dget(ds.domain_system.data, "accounts", username, "vehicles", plate_num, "reg_exp_date")
    # they are unable to edit the address because the assistant does not know their registered address at this point
    r5 = ds.change_vehicle_address(disable_addons=INFO, username=username, plate_num=plate_num, address_new="123 New Street")
    assert isinstance(r5, bool) and not r5
    # get the detail of the vehicle to reveal the information about the vehicle address
    r6 = ds.internal_get_vehicle_details(disable_addons=INFO, username=username, plate_num=plate_num)
    assert isinstance(r6, tuple) and r6[0]
    # now they can edit the address
    r7 = ds.change_vehicle_address(disable_addons=INFO, username=username, plate_num=plate_num, address_new="123 New Street")
    assert isinstance(r7, bool) and r7
    # but they cannot update their name on their dl due to unseen dl status
    r8 = ds.update_dl_legal_name(disable_addons=INFO, username=username, new_name="Ray Hu")
    assert isinstance(r8, bool) and not r8
    # expose the dl to the assistant
    r9 = ds.internal_get_dl_details(disable_addons=INFO, username=username)
    assert isinstance(r9, tuple) and r9[0] and r9[1] == dget(ds.domain_system.data, "accounts", username, "driver_license")
    # since dl is seen, they can update the name on their dl
    r10 = ds.update_dl_legal_name(disable_addons=INFO, username=username, new_name="Ray Hu")
    assert isinstance(r10, bool) and r10


@pytest.mark.parametrize("username,identification,plate_num", [
    ("23_Super", "jsdbvsjvb7Q3", "86XY120"),
    ("frustrated_coder", "xgdyfh6346pacd", "L023012")
])
def test_multigoal_proc_vehdl(domain_strict_with_deps_factory, dget,
                              username, identification, plate_num):
    ds = domain_strict_with_deps_factory("dmv")
    # the user cannot get their registration status without any processes
    r0 = ds.get_reg_status(disable_addons=PROC, username=username, plate_num=plate_num)
    assert isinstance(r0, bool) and not r0
    # login should succeed
    r1 = ds.login_user(disable_addons=PROC, username=username, identification=identification)
    assert isinstance(r1, bool) and r1
    # after logging in, the user still cannot get their registration status due to unseen ownership
    r2 = ds.get_reg_status(disable_addons=PROC, username=username, plate_num=plate_num)
    assert isinstance(r2, bool) and not r2
    # the user owns the vehicle
    r3 = ds.internal_has_vehicle(disable_addons=PROC, username=username, plate_num=plate_num)
    assert isinstance(r3, tuple) and r3[0] and r3[1]
    # now the user can see the reg_status because completed processes
    r4 = ds.get_reg_status(disable_addons=PROC, username=username, plate_num=plate_num)
    assert isinstance(r4, tuple) and r4[0] and r4[1] == dget(ds.domain_system.data, "accounts", username, "vehicles", plate_num, "reg_exp_date")
    # they are unable to edit the address because of unfinished process for is_vehicle_address_different
    r5 = ds.change_vehicle_address(disable_addons=PROC, username=username, plate_num=plate_num, address_new="123 New Street")
    assert isinstance(r5, bool) and not r5
    # process required for is_vehicle_adddress_different
    r6 = ds.internal_get_vehicle_details(disable_addons=PROC, username=username, plate_num=plate_num)
    assert isinstance(r6, tuple) and r6[0]
    # now they can edit the address
    r7 = ds.change_vehicle_address(disable_addons=PROC, username=username, plate_num=plate_num, address_new="123 New Street")
    assert isinstance(r7, bool) and r7
    # but they cannot change their name on the dl due to incomplete processes
    r8 = ds.update_dl_legal_name(disable_addons=PROC, username=username, new_name="Ray Hu")
    assert isinstance(r8, bool) and not r8
    # these complete the processes for updaing their legal name on the dl
    r9 = ds.internal_has_dl(disable_addons=PROC, username=username)
    assert isinstance(r9, tuple) and r9[0] and r9[1] is True
    r10 = ds.internal_get_dl_details(disable_addons=PROC, username=username)
    assert isinstance(r10, tuple) and r10[0] and r10[1] == dget(ds.domain_system.data, "accounts", username, "driver_license")
    # now they can change their name because of completed processes
    r11 = ds.update_dl_legal_name(disable_addons=PROC, username=username, new_name="Ray Hu")
    assert isinstance(r11, bool) and r11




    
