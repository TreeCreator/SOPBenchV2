from __future__ import annotations

from env.gen_helpers.planner.guidance.common import (
    PlannerDomainConfig,
    build_generic_requirements,
)
from env.gen_helpers.planner.types import PlannerRequirements


ACTION_STATE_CHANGES: dict[str, tuple[str, ...]] = {
    "update_policy": (
        "Updates the authenticated user's active policy type, coverage amount, and annual income.",
        "The updated policy type can change whether later provider-policy matching constraints hold.",
        "The updated coverage amount can change whether later claims fit within policy coverage.",
    ),
    "submit_claim": (
        "Creates one new pending claim under the authenticated user's policy.",
        "Adds the new claim amount to the user's pending or approved claimed total.",
        "The new pending claim can make later no-pending-claims constraints fail.",
        "The new claim date can count toward later claim-frequency limits.",
    ),
    "add_authorized_provider": (
        "Adds the provider to the authenticated user's authorized provider list.",
        "The provider can satisfy later provider-authorization checks for claims or appointments.",
    ),
    "deactivate_policy": (
        "Marks the authenticated user's policy as inactive with zero coverage and zero annual income.",
        "Clears the policy enrollment date and authorized provider list.",
        "Removes the user's existing policy claims.",
    ),
    "reactivate_policy": (
        "Replaces the user's inactive policy with an active policy using the requested type, coverage amount, and annual income.",
        "Sets the policy enrollment date to the interaction date.",
        "Starts the reactivated policy with no authorized providers.",
    ),
    "schedule_appointment": (
        "Creates one scheduled appointment for the authenticated user on the requested date with the requested provider.",
        "Creates the matching provider-side appointment record for the same appointment.",
        "The new user appointment can create a later appointment-date conflict.",
    ),
    "appeal_claim": (
        "Changes the appealed claim's status to pending.",
        "The appealed claim can make later no-pending-claims constraints fail.",
        "The appealed claim amount can count toward later pending or approved claim totals.",
    ),
    "cancel_appointment": (
        "Removes the scheduled appointment from the authenticated user's appointment list.",
        "Removes the matching provider-side appointment record.",
        "The removed user appointment can clear a later appointment-date conflict.",
    ),
}


def build_healthcare_requirements(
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


HEALTHCARE_PLANNER_CONFIG = PlannerDomainConfig(
    build_requirements=build_healthcare_requirements,
)
