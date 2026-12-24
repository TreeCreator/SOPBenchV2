from __future__ import annotations

from env.gen_helpers.planner.guidance.common import (
    PlannerDomainConfig,
    build_generic_requirements,
)
from env.gen_helpers.planner.types import PlannerRequirements


ACTION_STATE_CHANGES = {
    "verify_identity_for_username_recovery": (
        "Records session verification for username recovery.",
    ),
    "verify_identity_for_order_management": (
        "Records session verification for the same account/order.",
    ),
    "verify_identity_for_account_management": (
        "Records session verification for account management.",
    ),
    "verify_identity_for_purchase": (
        "Records session verification for purchase.",
    ),
    "authenticate_factors": (
        "Records credential-factor authentication for the account.",
    ),
    "validate_purchase": (
        "Records purchase validation for the order.",
    ),
    "make_password": (
        "Replaces the account password with a newly generated password.",
    ),
    "cancel_subscription": (
        "Marks the account subscription inactive.",
        "Clears the subscription due date and resets the subscription amount.",
        "Adds an account log entry recording the subscription cancellation.",
    ),
    "update_account_default_address": (
        "Replaces the account default address.",
    ),
    "update_account_name": (
        "Renames the account holder and rekeys the account under the new real name.",
    ),
    "update_account_phone": (
        "Replaces the account phone number.",
    ),
    "update_account_payment_method": (
        "Replaces the account default payment method.",
    ),
    "update_order_payment_method": (
        "Replaces the order payment method.",
        "When requested, also replaces the account default payment method.",
    ),
    "expedite_to_next_day_delivery": (
        "Changes the order to next-day delivery.",
        "Advances the order shipping status to in transit.",
        "Increases the order shipping fee by the member-adjusted next-day charge.",
    ),
    "defer_to_next_week_delivery": (
        "Decreases the order shipping fee by the applicable delivery-downgrade refund.",
        "If the order has only been received, changes the order delivery option to next week.",
    ),
    "make_purchase": (
        "Creates one new order for the account with the purchased items and requested fulfillment options.",
        "Links the new order to the account's order list.",
        "Also decreases catalog stock for purchased products.",
        "Decreases the account store-credit balance when store credit is applied.",
    ),
    "add_items_to_order": (
        "For an order that has only been received, increases the order purchased quantities for the added items.",
        "For an existing order, recalculates product and tax fees after the item addition.",
        "Also decreases catalog stock for added products.",
        "For a later-stage order owned by a silver or gold member, creates and links a new order for the added items instead.",
    ),
    "remove_items_from_order": (
        "Decreases or removes the selected purchased item quantities on the order.",
        "Recalculates the order product and tax fees after the item removal.",
        "If all items are removed from a received order, clears the order's remaining fulfillment fees and discounts.",
    ),
    "initiate_refund": (
        "Sets the order refund method and records the refunded items.",
        "Sets the refund status to not started or in progress based on refund method.",
        "Decreases the order product and tax fees for the refunded items.",
    ),
    "update_refund": (
        "Adds more refunded items to an existing order refund.",
        "Keeps the refund status not started or in progress based on refund method.",
        "Further decreases the order product and tax fees for the newly refunded items.",
    ),
    "add_review": (
        "Creates one expiring promo code for the account.",
        "Links the new promo code to the account.",
    ),
    "issue_promo_code": (
        "Creates one permanent promo code for the account.",
        "Links the new promo code to the account.",
    ),
    "update_order_address": (
        "Replaces the order shipping address.",
    ),
    "update_order_delivery_time": (
        "Toggles the order delivery_time between morning and night.",
    ),
    "return_item": (
        "Records returned item quantities under the selected return method.",
        "It does not issue an immediate refund.",
    ),
    "give_credit_for_mistimed_billing": (
        "Increases the account store-credit balance.",
    ),
    "offer_refund_for_shipping": (
        "Moves the order shipping charge into the order shipping refund amount.",
        "Clears the order shipping fee.",
        "Increases the account store-credit balance by the refunded shipping amount.",
    ),
    "reshipment_for_missing_item": (
        "Creates one zero-charge reshipment order for the missing item.",
        "Links the reshipment order to the account.",
    ),
    "make_backlog_purchase": (
        "Creates one new awaiting-restock order for the account with the requested out-of-stock items.",
        "Links the backlog order to the account's order list.",
    ),
    "pay_subscription": (
        "Marks the account subscription active.",
        "Sets the subscription due date, amount, billing frequency, tier, and payment method.",
        "Decreases the account store-credit balance when store credit is applied.",
    ),
    "extend_subscription": (
        "Marks the target account subscription active.",
        "Updates the target subscription tier, billing frequency, due date, amount, payment method, sponsorship, and discount information.",
        "Decreases the payer account store-credit balance when store credit is applied.",
    ),
    "switch_subscription_billing_frequency": (
        "Replaces the account subscription billing frequency.",
        "Updates the subscription due date for the new billing frequency.",
    ),
    "change_subscription_plan_tier": (
        "Replaces the account subscription plan tier.",
    ),
    "offer_refund_for_subscription": (
        "Increases the account store-credit balance by the difference between the charged amount and subscription due amount.",
    ),
    "change_membership_level": (
        "Replaces the account membership level.",
        "Decreases the account store-credit balance when store credit is applied.",
        "Adds an account log entry recording the membership-level change.",
    ),
}


def build_abcd_requirements(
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


ABCD_PLANNER_CONFIG = PlannerDomainConfig(
    build_requirements=build_abcd_requirements,
)
