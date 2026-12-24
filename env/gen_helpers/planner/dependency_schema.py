from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def dependency_parameter_keys(dep_params: Mapping[str, Any] | None) -> list[str]:
    if dep_params is None:
        return []
    return sorted(dep_params.keys())


def _sorted_allowed_keys(allowed_keys: Sequence[str] | None) -> list[str]:
    if allowed_keys is None:
        return []
    return sorted(allowed_keys)


def dependency_parameter_key_errors(
    candidate_dep_params: Mapping[str, Any] | None,
    allowed_keys: Sequence[str] | None,
) -> list[str]:
    candidate_keys = set(dependency_parameter_keys(candidate_dep_params))
    allowed_key_set = set(_sorted_allowed_keys(allowed_keys))
    errors: list[str] = []

    missing_keys = sorted(allowed_key_set - candidate_keys)
    if missing_keys:
        errors.append(f"Missing dependency parameter keys: {', '.join(missing_keys)}.")

    extra_keys = sorted(candidate_keys - allowed_key_set)
    if extra_keys:
        errors.append(f"Unexpected dependency parameter keys: {', '.join(extra_keys)}.")

    return errors


def render_allowed_dependency_parameter_keys(allowed_keys: Sequence[str] | None) -> str:
    sorted_keys = _sorted_allowed_keys(allowed_keys)
    if not sorted_keys:
        return "- None."
    return "\n".join(f"- `{key}`" for key in sorted_keys)


def render_dependency_parameter_key_retry_guidance(
    errors: Sequence[str],
    allowed_keys: Sequence[str] | None,
) -> str:
    sorted_keys = _sorted_allowed_keys(allowed_keys)
    allowed_key_text = ", ".join(sorted_keys) if sorted_keys else "none"
    error_lines = "\n".join(f"- {error}" for error in errors) if errors else "- None."

    return "\n".join(
        [
            "Dependency parameter key validation failed:",
            error_lines,
            "",
            f"Preserve exactly these dependency parameter keys: {allowed_key_text}.",
            "Remove keys that are not in the allowed list.",
            "Add missing keys from the allowed list.",
            "Do not introduce user-known or action parameter keys as dependency parameter keys.",
        ]
    )
