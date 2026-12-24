"""Schema parsing helpers for interactive generation payloads."""

from __future__ import annotations

from typing import Any, Optional

import json
import re

def _extract_json_object(text: str) -> Optional[dict[str, Any]]:
    if not text:
        return None
    stripped = text.strip()
    candidates = [stripped]
    match = re.search(r"\{.*\}", stripped, flags=re.S)
    if match:
        candidates.append(match.group(0))
    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue
    return None

def _expected_payload_keys(first_task_in_sequence: bool) -> list[str]:
    if first_task_in_sequence:
        return ["initial_reasoning", "initial_database_str", "dependency_parameters_str", "user_known_str"]
    return [
        "initial_reasoning",
        "user_known_str",
        "valid_user_known_existence_explanation_str",
        "valid_user_known_existence_decision_bool",
    ]


def _required_payload_keys(first_task_in_sequence: bool) -> list[str]:
    if first_task_in_sequence:
        return ["initial_database_str", "dependency_parameters_str", "user_known_str"]
    return [
        "user_known_str",
        "valid_user_known_existence_explanation_str",
        "valid_user_known_existence_decision_bool",
    ]


def _normalize_payload_for_task_schema(payload: dict[str, Any], first_task_in_sequence: bool) -> dict[str, Any]:
    data = dict(payload)
    data.setdefault("initial_reasoning", "N/A")
    return data


def _classify_task_schema_error(
    data: dict[str, Any],
    first_task_in_sequence: bool,
    error: Optional[Exception] = None,
) -> Optional[str]:
    for key in _required_payload_keys(first_task_in_sequence):
        if key not in data:
            return f"missing {key}"

    json_fields = ["user_known_str"]
    if first_task_in_sequence:
        json_fields = ["initial_database_str", "dependency_parameters_str", "user_known_str"]
    for key in json_fields:
        value = data.get(key)
        if not isinstance(value, str):
            return f"invalid JSON in {key}"
        try:
            json.loads(value)
        except Exception:
            return f"invalid JSON in {key}"

    if error is not None:
        return f"schema validation failed: {error}"
    return None


def _schema_retry_message(parse_error: str, payload: Optional[dict[str, Any]] = None) -> str:
    base = "JSON could not be parsed into the expected schema."
    if parse_error.startswith("missing "):
        field = parse_error.removeprefix("missing ")
        message = f'{base} Missing required field "{field}".'
        if field == "user_known_str":
            message += ' Put the generated user-known dictionary in the top-level "user_known_str" field as a JSON string.'
        return message + " Revise and retry."
    if parse_error.startswith("invalid JSON in "):
        field = parse_error.removeprefix("invalid JSON in ")
        return f'{base} Field "{field}" must be a valid JSON string. Revise and retry.'
    return f"{base} {parse_error}. Revise and retry."

__all__ = [
    "_extract_json_object",
    "_expected_payload_keys",
    "_required_payload_keys",
    "_normalize_payload_for_task_schema",
    "_classify_task_schema_error",
    "_schema_retry_message",
]
