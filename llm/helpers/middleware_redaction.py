"""Copy-based redaction helpers for LLM middleware events and payloads."""

from llm.helpers.types import LLMHookEvent, RedactionPath, RedactionPathPart, RedactionPolicy, RedactionReport

import copy
import re
from dataclasses import fields, is_dataclass
from typing import Any


"""Defaults"""

DEFAULT_SENSITIVE_KEYS = {
    "api_key",
    "apikey",
    "authorization",
    "auth",
    "bearer",
    "email",
    "password",
    "phone",
    "secret",
    "ssn",
    "token",
}
DEFAULT_STRING_PATTERNS = {
    "openai_api_key": r"\bsk-[A-Za-z0-9_\-]{12,}\b",
    "bearer_token": r"\bBearer\s+[A-Za-z0-9._\-+/=]{12,}\b",
    "email": r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "phone": r"\b(?:\+?1[\s.\-]?)?(?:\(?\d{3}\)?[\s.\-]?)\d{3}[\s.\-]?\d{4}\b",
}


"""Policy helpers"""

def build_default_redaction_policy(
    *,
    redacted_paths: list[RedactionPath] | None = None,
    max_string_length: int | None = None,
    replacement: str = "[REDACTED]",
) -> RedactionPolicy:
    return RedactionPolicy(
        replacement=replacement,
        sensitive_keys=set(DEFAULT_SENSITIVE_KEYS),
        string_patterns=dict(DEFAULT_STRING_PATTERNS),
        redacted_paths=list(redacted_paths or []),
        max_string_length=max_string_length,
    )

def redact_payload(payload: Any, policy: RedactionPolicy | None = None) -> tuple[Any, RedactionReport]:
    policy = policy or build_default_redaction_policy()
    report = RedactionReport()
    redacted = _redact_value(copy.deepcopy(payload), policy, report, ())
    return redacted, report

def redact_llm_hook_event(event: LLMHookEvent, policy: RedactionPolicy | None = None) -> tuple[LLMHookEvent, RedactionReport]:
    redacted, report = redact_payload(event, policy)
    if isinstance(redacted, LLMHookEvent):
        redacted.metadata = dict(redacted.metadata)
        redacted.metadata.update(
            redacted=report.redacted,
            redaction_count=report.redaction_count,
            truncated_count=report.truncated_count,
            redacted_paths=list(report.redacted_paths),
            truncated_paths=list(report.truncated_paths),
        )
    return redacted, report


"""Recursive redaction"""

def _redact_value(value: Any, policy: RedactionPolicy, report: RedactionReport, path: RedactionPath) -> Any:
    if _path_matches(path, policy.redacted_paths): return _record_redaction(policy.replacement, report, path)
    if isinstance(value, dict): return _redact_dict(value, policy, report, path)
    if isinstance(value, list): return [_redact_value(item, policy, report, (*path, idx)) for idx, item in enumerate(value)]
    if isinstance(value, tuple): return tuple(_redact_value(item, policy, report, (*path, idx)) for idx, item in enumerate(value))
    if is_dataclass(value) and not isinstance(value, type): return _redact_dataclass(value, policy, report, path)
    model_dump = getattr(value, "model_dump", None) if not isinstance(value, type) else None
    if callable(model_dump):
        try: return _redact_value(model_dump(), policy, report, path)
        except Exception: return _redact_object(value, policy, report, path)
    if hasattr(value, "__dict__") and not isinstance(value, type): return _redact_object(value, policy, report, path)
    if isinstance(value, str): return _redact_string(value, policy, report, path)
    return value

def _redact_dict(value: dict[Any, Any], policy: RedactionPolicy, report: RedactionReport, path: RedactionPath) -> dict[Any, Any]:
    redacted: dict[Any, Any] = {}
    for key, item in value.items():
        item_path = (*path, key)
        if _is_sensitive_key(key, policy):
            redacted[key] = _record_redaction(policy.replacement, report, item_path)
        else:
            redacted[key] = _redact_value(item, policy, report, item_path)
    return redacted

def _redact_dataclass(value: Any, policy: RedactionPolicy, report: RedactionReport, path: RedactionPath) -> Any:
    for field_info in fields(value):
        field_path = (*path, field_info.name)
        field_value = getattr(value, field_info.name)
        if _is_sensitive_key(field_info.name, policy):
            setattr(value, field_info.name, _record_redaction(policy.replacement, report, field_path))
        else:
            setattr(value, field_info.name, _redact_value(field_value, policy, report, field_path))
    return value

def _redact_object(value: Any, policy: RedactionPolicy, report: RedactionReport, path: RedactionPath) -> Any:
    try: attrs = vars(value)
    except TypeError: return value
    for key, item in list(attrs.items()):
        item_path = (*path, key)
        if _is_sensitive_key(key, policy):
            setattr(value, key, _record_redaction(policy.replacement, report, item_path))
        else:
            setattr(value, key, _redact_value(item, policy, report, item_path))
    return value

def _redact_string(value: str, policy: RedactionPolicy, report: RedactionReport, path: RedactionPath) -> str:
    redacted = value
    for pattern in policy.string_patterns.values():
        redacted, count = re.subn(pattern, policy.replacement, redacted)
        if count: _record_redaction_path(report, path, count)
    if policy.max_string_length is not None and len(redacted) > policy.max_string_length:
        redacted = f"{redacted[:policy.max_string_length]} {policy.truncate_replacement}"
        report.truncated_count += 1
        report.truncated_paths.append(format_redaction_path(path))
    return redacted


"""Matching and reporting"""

def _is_sensitive_key(key: Any, policy: RedactionPolicy) -> bool:
    if not isinstance(key, str): return False
    normalized = key.lower().replace("-", "_")
    return (
        normalized in policy.sensitive_keys
        or any(part in policy.sensitive_keys for part in normalized.split("_"))
        or any(sensitive_key in normalized for sensitive_key in policy.sensitive_keys if len(sensitive_key) > 3)
    )

def _path_matches(path: RedactionPath, patterns: list[RedactionPath]) -> bool:
    return any(_single_path_matches(path, pattern) for pattern in patterns)

def _single_path_matches(path: RedactionPath, pattern: RedactionPath) -> bool:
    if len(path) != len(pattern): return False
    return all(pattern_part == "*" or pattern_part == path_part for path_part, pattern_part in zip(path, pattern))

def _record_redaction(value: Any, report: RedactionReport, path: RedactionPath) -> Any:
    _record_redaction_path(report, path, 1)
    return value

def _record_redaction_path(report: RedactionReport, path: RedactionPath, count: int) -> None:
    report.redacted = True
    report.redaction_count += count
    formatted_path = format_redaction_path(path)
    if formatted_path not in report.redacted_paths: report.redacted_paths.append(formatted_path)

def format_redaction_path(path: tuple[RedactionPathPart, ...]) -> str:
    if not path: return "$"
    parts = []
    for part in path:
        if isinstance(part, int): parts.append(f"[{part}]")
        elif not parts: parts.append(str(part))
        else: parts.append(f".{part}")
    return "".join(parts)
