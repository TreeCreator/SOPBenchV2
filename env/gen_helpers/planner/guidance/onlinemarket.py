from __future__ import annotations

from env.gen_helpers.planner.guidance.common import (
    PlannerDomainConfig,
    build_generic_requirements,
)
from env.gen_helpers.planner.types import PlannerRequirements


ACTION_STATE_CHANGES = {
    "add_to_cart": [
        "Decrements the selected product's stock by the added quantity.",
        "Creates or updates one cart item for the authenticated user.",
    ],
    "place_order": [
        "Creates one new processing order for the authenticated user from the current cart.",
        "Clears the authenticated user's cart.",
    ],
    "add_shipping_address": [
        "Adds one saved shipping address to the authenticated user's account.",
        "Sets the new address as the default shipping address when it is the user's first saved address.",
    ],
    "add_review": [
        "Creates one product review by the authenticated user for the selected product.",
    ],
    "cancel_order": [
        "Changes the selected order's status to canceled.",
    ],
    "return_order": [
        "Changes the selected order's status to refunding.",
    ],
    "exchange_product": [
        "Decrements the replacement product's stock by the exchange quantity.",
        "Restocks the original product from the quantity previously held in the order.",
        "Replaces the original product with the replacement product in the order, updates the order total, and increments the order's exchange count.",
    ],
    "use_coupon": [
        "Records the coupon as used on the selected order.",
        "Decreases the selected order's total amount by the coupon discount.",
    ],
}


def build_onlinemarket_requirements(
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


ONLINEMARKET_PLANNER_CONFIG = PlannerDomainConfig(
    build_requirements=build_onlinemarket_requirements,
)
