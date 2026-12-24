from __future__ import annotations

from env.gen_helpers.planner.guidance.common import (
    PlannerDomainConfig,
    build_generic_requirements,
)
from env.gen_helpers.planner.types import PlannerRequirements


ACTION_STATE_CHANGES = {
    "book_room": [
        "Creates one confirmed reservation for the guest and assigns a room to that booking.",
        "Consumes the assigned room's availability for each night in the booked date range.",
        "Records checkout loyalty points to add for the stay when the guest is already a loyalty member.",
    ],
    "cancel_reservation": [
        "Removes the guest's confirmed reservation and its room assignment.",
        "Releases the assigned room's availability for each night in the canceled date range.",
    ],
    "modify_reservation": [
        "Updates the existing reservation to the new room type and date range, with status confirmed.",
        "Releases the old assigned room's availability for the old date range.",
        "Consumes the newly assigned room's availability for the new date range.",
        "Recomputes stored checkout loyalty points for the modified stay.",
    ],
    "process_guest_checkin": [
        "Creates an active room check-in record tied to the guest's booking and assigned room.",
        "Changes the booking status from confirmed to checked-in.",
    ],
    "process_guest_checkout": [
        "Removes the guest's booking and active room check-in record.",
        "Adds the booking's stored loyalty points to the guest's loyalty account when one exists.",
    ],
    "request_room_change": [
        "Updates the checked-in guest's booking to the new room type and increments its room-change count.",
        "Moves the room assignment and active check-in record from the old room to the new room.",
        "Releases remaining future nights for the old room and consumes the new room through checkout.",
    ],
    "place_room_service_order": [
        "Creates one in-progress room service order for the guest's room.",
        "Increments the booking's room service count for the order date.",
    ],
    "cancel_room_service_order": [
        "Changes the room service order status from in-progress to cancelled.",
        "Decrements the associated booking's room service count for the order date.",
    ],
    "register_loyalty_member": [
        "Creates one silver-tier loyalty member record for the guest with zero loyalty points.",
    ],
}


ACTION_FAILURE_STATE_CHANGES = {
    "request_room_change": [
        "If no replacement room is available after future nights for the old room are released, the old room's remaining future-night availability can still stay released.",
    ],
}


def build_hotel_requirements(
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


HOTEL_PLANNER_CONFIG = PlannerDomainConfig(
    build_requirements=build_hotel_requirements,
)
