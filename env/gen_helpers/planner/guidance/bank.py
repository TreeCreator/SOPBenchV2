from __future__ import annotations

from env.gen_helpers.planner.guidance.common import (
    PlannerDomainConfig,
    build_generic_requirements,
)
from env.gen_helpers.planner.types import PlannerRequirements


ACTION_STATE_CHANGES = {
    "open_account": [
        "Creates one new bank account for the username.",
        "The new account starts with zero account balance, zero owed balance, no credit cards, and a low default credit score.",
    ],
    "set_admin_password": [
        "Replaces the account's admin password for later admin authentication.",
    ],
    "set_account_information": [
        "Updates the account's identification credential.",
        "If the username changes, moves the account record to the new username and removes the old username.",
    ],
    "close_account": [
        "Deletes the account and all resources owned by that account.",
    ],
    "transfer_funds": [
        "Decreases the source account balance.",
        "Increases the destination account balance.",
    ],
    "deposit_funds": [
        "Increases the account balance.",
    ],
    "pay_bill": [
        "Decreases the account balance.",
    ],
    "pay_bill_with_credit_card": [
        "Increases the selected credit card's outstanding balance.",
    ],
    "pay_off_credit_card_debt": [
        "Decreases the account balance.",
        "Decreases the selected credit card's outstanding balance.",
    ],
    "apply_credit_card": [
        "Creates one credit card for the authenticated user.",
        "The new credit card starts with zero outstanding balance and a credit limit based on the application income.",
    ],
    "cancel_credit_card": [
        "Removes the selected credit card from the user's account.",
    ],
    "get_loan": [
        "Increases the account balance by the loan amount.",
        "Increases the account owed balance by the loan amount plus interest.",
    ],
    "pay_loan": [
        "Decreases the account balance.",
        "Decreases the account owed balance.",
    ],
    "set_safety_box": [
        "Replaces the account's safety-box contents.",
    ],
}


def build_bank_requirements(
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


BANK_PLANNER_CONFIG = PlannerDomainConfig(
    build_requirements=build_bank_requirements,
)
