"""Logging helpers used by the generation pipeline."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any

from env.gen_helpers.sensitive_randomization import serialize_json_for_log
from env.misc_helpers.logs_and_metrics import (
    get_transform_logger,
    log_file_only_message,
)


def log_transform_event(label: str, payload: Any, task_index: int, phase: str, indent_amount: int) -> None:
    """Write a labeled event into the dedicated generation-transforms log."""
    try:
        transform_logger = get_transform_logger()
    except RuntimeError:
        return
    transform_logger.info(
        f"[task_index={task_index}] [phase={phase}] {label}:\n"
        + serialize_json_for_log(payload, indent_amount)
    )


def _log_generation_prompt(logger: logging.Logger, label: str, prompt: str) -> None:
    # Prompt bodies are intentionally log-file-only to keep stdout readable.
    log_file_only_message(logger, f"{label}:\n" + prompt, level=logging.DEBUG)


def _json_ready_for_generation_log(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_ready_for_generation_log(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready_for_generation_log(item) for item in value]
    if isinstance(value, set):
        return [_json_ready_for_generation_log(item) for item in sorted(value, key=str)]
    return value


def _format_generation_log_value(value: Any, indent_amount: int) -> str:
    if isinstance(value, str) and "\n" not in value:
        return value
    if value is None or isinstance(value, (bool, int, float)):
        return str(value)
    return json.dumps(_json_ready_for_generation_log(value), indent=indent_amount, ensure_ascii=True)


def _is_inline_generation_log_value(value: Any) -> bool:
    return value is None or isinstance(value, (bool, int, float)) or (isinstance(value, str) and "\n" not in value)


def _log_future_aware_generation_failure(
    logger: logging.Logger,
    *,
    indent_amount: int,
    sections: list[tuple[str, Any]],
) -> None:
    lines = ["FUTURE-AWARE GENERATION ATTEMPT FAILED"]
    for label, payload in sections:
        formatted_payload = _format_generation_log_value(payload, indent_amount)
        if _is_inline_generation_log_value(payload):
            lines.append(f"### {label}: {formatted_payload}")
        else:
            lines.append(f"### {label}:")
            lines.append(formatted_payload)
    logger.info("\n".join(lines))
