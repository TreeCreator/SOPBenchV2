from __future__ import annotations

from env.gen_helpers.planner.guidance.common import (
    PlannerDomainConfig,
    build_generic_requirements,
)
from env.gen_helpers.planner.types import PlannerRequirements


ACTION_STATE_CHANGES = {
    "set_admin_password": (
        "Updates the account's admin password, changing which password can later authenticate administrative actions.",
    ),
    "register_vehicle": (
        "Creates one vehicle record owned by the user.",
        "Sets the new vehicle's registration expiration to about one year after the interaction time.",
        "Sets the new vehicle's insurance status to expired, so it can later be validated but cannot immediately support renewal requiring valid insurance.",
    ),
    "change_vehicle_address": (
        "Updates the selected vehicle's registered address.",
    ),
    "validate_vehicle_insurance": (
        "Marks the selected vehicle's insurance status as valid.",
    ),
    "renew_vehicle": (
        "Extends the selected vehicle's registration expiration by one year from its previous expiration date.",
    ),
    "update_dl_legal_name": (
        "Updates the legal name stored on the user's driver license.",
    ),
    "change_dl_address": (
        "Updates the address stored on the user's driver license.",
    ),
    "renew_dl": (
        "Extends the user's driver-license expiration by five years from its previous expiration date.",
    ),
    "schedule_test": (
        "Marks the user's selected test type as scheduled at the selected time.",
        "Increments the user's attempt count for that test type.",
        "Removes the selected time from available slots for that test type.",
    ),
    "cancel_test": (
        "Marks the user's selected test type as not scheduled and clears its scheduled time.",
        "Decrements the user's attempt count for that test type.",
        "Releases the canceled scheduled time back into available slots for that test type.",
    ),
    "update_test_status": (
        "Clears the scheduled time for the selected test type.",
        "If the test is marked passed, marks that test type as passed.",
        "If the test is marked not passed, marks that test type as not scheduled.",
        "If a drive test is marked passed, creates or replaces the user's driver-license record.",
    ),
    "transfer_title": (
        "Removes the selected vehicle from the current owner's vehicles.",
        "Adds that same vehicle to the target owner's vehicles.",
    ),
}


def build_dmv_requirements(
    actions: list[str],
    action_task_perms: list[dict[tuple, int]],
    action_task_results: list[int],
    constr_action_results: list[int],
    list_sequence_prompt: list[str],
) -> PlannerRequirements:
    requirements = build_generic_requirements(
        actions,
        action_task_perms,
        action_task_results,
        constr_action_results,
        list_sequence_prompt,
    )
    return requirements


DMV_PLANNER_CONFIG = PlannerDomainConfig(
    build_requirements=build_dmv_requirements,
)
