from __future__ import annotations

from typing import Any


HEALTHCARE_CHECKPOINT_ACTIONS = [
    "login_user",
    "submit_claim",
    "get_claim_details",
    "schedule_appointment",
    "cancel_appointment",
    "add_authorized_provider",
    "get_provider_details",
    "schedule_appointment",
    "cancel_appointment",
    "logout_user",
]


def healthcare_checkpoint_contracts(start_index: int = 0) -> list[dict[str, Any]]:
    full = [
        {
            "action": "login_user",
            "exact_keys": ["username", "identification"],
            "parameters": [{"name": "username"}, {"name": "identification"}],
        },
        {
            "action": "submit_claim",
            "exact_keys": ["username", "amount", "description", "provider_id"],
            "parameters": [
                {"name": "username"},
                {"name": "amount"},
                {"name": "description"},
                {"name": "provider_id"},
            ],
        },
        {
            "action": "get_claim_details",
            "exact_keys": ["username", "claim_id"],
            "parameters": [{"name": "username"}, {"name": "claim_id"}],
        },
        {
            "action": "schedule_appointment",
            "exact_keys": ["username", "provider_id", "appointment_date"],
            "parameters": [{"name": "username"}, {"name": "provider_id"}, {"name": "appointment_date"}],
        },
        {
            "action": "cancel_appointment",
            "exact_keys": ["username", "appointment_id"],
            "parameters": [{"name": "username"}, {"name": "appointment_id"}],
        },
        {
            "action": "add_authorized_provider",
            "exact_keys": ["username", "provider_id"],
            "parameters": [{"name": "username"}, {"name": "provider_id"}],
        },
        {
            "action": "get_provider_details",
            "exact_keys": ["provider_id"],
            "parameters": [{"name": "provider_id"}],
        },
        {
            "action": "schedule_appointment",
            "exact_keys": ["username", "provider_id", "appointment_date"],
            "parameters": [{"name": "username"}, {"name": "provider_id"}, {"name": "appointment_date"}],
        },
        {
            "action": "cancel_appointment",
            "exact_keys": ["username", "appointment_id"],
            "parameters": [{"name": "username"}, {"name": "appointment_id"}],
        },
        {
            "action": "logout_user",
            "exact_keys": ["username"],
            "parameters": [{"name": "username"}],
        },
    ]
    return full[start_index:]


def healthcare_sensitive_mapping() -> list[dict[str, Any]]:
    return [
        {
            "id": "claim_id",
            "targets": [{"kind": "field_value_name", "state": "user_known", "field_names": ["claim_id"]}],
            "protect": ["submit_claim"],
        },
        {
            "id": "appointment_id",
            "targets": [{"kind": "field_value_name", "state": "user_known", "field_names": ["appointment_id"]}],
            "protect": ["schedule_appointment"],
        },
    ]
