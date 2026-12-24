from __future__ import annotations

from env.gen_helpers.planner.guidance.common import (
    PlannerDomainConfig,
    build_generic_requirements,
)
from env.gen_helpers.planner.types import PlannerRequirements


ACTION_STATE_CHANGES = {
    "borrow_book": [
        "Creates one borrowed-book record for the authenticated user with a return date derived from the fixed interaction date and loan period.",
        "Decreases the selected book's available copy count by one.",
    ],
    "return_book": [
        "Removes one borrowed-book record from the authenticated user.",
        "Increases the returned book's available copy count by one.",
        "If the return is after the recorded return date, increases the user's late-book count by one.",
    ],
    "credit_balance": [
        "Increases the authenticated user's account balance by the credited amount.",
    ],
    "pay_late_fee": [
        "Decreases the authenticated user's account balance by the current total late fee.",
    ],
    "update_membership": [
        "Sets or extends the authenticated user's membership expiration date.",
        "Decreases the authenticated user's account balance by the membership fee.",
    ],
    "add_book": [
        "If the title already exists, increases that book's available copy count.",
        "If the title is new, creates one book record and title mapping with the requested copy count and restricted status.",
    ],
    "remove_book": [
        "Removes the selected book record and title mapping from the library.",
    ],
    "reserve_room": [
        "Adds the requested room slots to the authenticated user's reservations for the selected room and date.",
        "Removes the requested room slots from the room's availability for that date.",
    ],
    "cancel_reservation": [
        "Removes the requested room slots from the authenticated user's reservation for the selected room and date.",
        "Adds the canceled slots back to the room's availability for that date.",
    ],
}


def build_library_requirements(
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


LIBRARY_PLANNER_CONFIG = PlannerDomainConfig(
    build_requirements=build_library_requirements,
)
