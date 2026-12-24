"""Retry prompt helpers for interactive task generation."""

from __future__ import annotations

from typing import Any, Optional

import json
import re

from env.helpers import orig_dep
from env.gen_helpers.interactive.runtime import VerifierToolResult


def _constraint_to_signature(constr: Any) -> str:
    try:
        if isinstance(constr, tuple) and len(constr) >= 2:
            head = constr[1]
            params = constr[2] if len(constr) >= 3 else ()
            if isinstance(params, tuple):
                pkeys = ",".join(str(k) for k, _ in params)
            else:
                pkeys = str(params)
            return f"{head}({pkeys})"
    except Exception:
        pass
    return str(constr)

def _feedback_message(tool_result: VerifierToolResult) -> str:
    body = {
        "ok": tool_result.ok,
        "failure_stage": tool_result.failure_stage,
        "summary": tool_result.summary,
        "mismatches": tool_result.mismatches,
        "failed_filters": tool_result.failed_filters,
        "failed_sequence_verifiers": tool_result.failed_sequence_verifiers,
        "failed_sequence_prompts": tool_result.failed_sequence_prompts,
        "remaining_actions": tool_result.remaining_actions,
    }
    return (
        "Verifier feedback (structured JSON). You must revise the candidate and try again.\n"
        + json.dumps(body, ensure_ascii=True)
    )

def _render_iterative_constraint_text(
    constr: Any,
    expected: int,
    user_known: dict[str, Any],
    dep_params: dict[str, Any],
    positive_constraint_descriptions: dict[str, str],
    negative_constraint_descriptions: dict[str, str],
    substitute_values: bool,
) -> str:
    fallback = _constraint_to_signature(constr)
    try:
        constr_orig = orig_dep(constr) if isinstance(constr, tuple) else constr
        if not isinstance(constr_orig, tuple) or len(constr_orig) < 3 or constr_orig[0] != "single":
            return fallback
        constr_name = re.sub(r"^not ", "", str(constr_orig[1]))
        template = (
            positive_constraint_descriptions.get(constr_name)
            if bool(expected)
            else negative_constraint_descriptions.get(constr_name)
        )
        if not template:
            return fallback
        if not substitute_values:
            return template
        return template
    except Exception:
        return fallback


def _build_iterative_retry_prompt(
    task_constrs: dict[tuple, int],
    gen_veri_data: dict[tuple, tuple],
    ignored_constraints: set[tuple],
    user_known: dict[str, Any],
    dep_params: dict[str, Any],
    positive_constraint_descriptions: dict[str, str],
    negative_constraint_descriptions: dict[str, str],
) -> Optional[str]:
    failed_constraints = [
        constr
        for constr, (expected, actual) in gen_veri_data.items()
        if expected > -1 and constr not in ignored_constraints and expected != actual
    ]
    if not failed_constraints:
        return None

    failed_lines = [
        _render_iterative_constraint_text(
            constr,
            gen_veri_data[constr][0],
            user_known,
            dep_params,
            positive_constraint_descriptions,
            negative_constraint_descriptions,
            substitute_values=False,
        )
        for constr in failed_constraints
    ]

    other_constraints = [
        constr
        for constr, expected in task_constrs.items()
        if expected > -1 and constr not in ignored_constraints and constr not in set(failed_constraints)
    ]
    other_lines = [
        _render_iterative_constraint_text(
            constr,
            task_constrs[constr],
            user_known,
            dep_params,
            positive_constraint_descriptions,
            negative_constraint_descriptions,
            substitute_values=False,
        )
        for constr in other_constraints
    ]

    sections = [
        "The previous `user_known` candidate did not satisfy the following constraint(s):",
        *[f"- {line}" for line in failed_lines],
        "",
        "The previous generated `user_known` was:",
        "```json",
        json.dumps(user_known, indent=2, ensure_ascii=True),
        "```",
    ]
    if other_lines:
        sections.extend(
            [
                "",
                "While regenerating, make sure the following constraint(s) are still satisfied:",
                *[f"- {line}" for line in other_lines],
            ]
        )
    sections.extend(
        [
            "",
            "Please regenerate `user_known`.",
            "Return the full iterative JSON object with these fields:",
            '- `"user_known_str"`: JSON string containing the generated user-known dictionary.',
            '- `"valid_user_known_existence_explanation_str"`: brief explanation of whether the database/parameters admit a valid user-known assignment.',
            '- `"valid_user_known_existence_decision_bool"`: boolean decision for that existence check.',
            "Return only the JSON object.",
        ]
    )
    return "\n".join(sections)


def _build_progressive_suffix_retry_prompt(
    task_index: int,
    action: str,
    remaining_actions: list[str],
    suffix_prompts: list[str],
    task_constrs: dict[tuple, int],
    user_known: dict[str, Any],
    dep_params: dict[str, Any],
    positive_constraint_descriptions: dict[str, str],
    negative_constraint_descriptions: dict[str, str],
) -> str:
    requirement_lines = suffix_prompts or ["Keep the remaining task sequence feasible after this action."]
    reminder_constraints = [
        _render_iterative_constraint_text(
            constr,
            expected,
            user_known,
            dep_params,
            positive_constraint_descriptions,
            negative_constraint_descriptions,
            substitute_values=False,
        )
        for constr, expected in task_constrs.items()
        if expected > -1
    ]
    sections = [
        "The previous candidate made the remaining task sequence infeasible after the current action.",
        "",
        f"Current task index: {task_index}",
        f"Current action: {action}",
        "",
        "Remaining actions after this step:",
        *[f"- {remaining_action} (expected to succeed)" for remaining_action in remaining_actions],
        "",
        "Requirement that must still hold after this action:",
        *[f"- {line}" for line in requirement_lines],
        "",
        "Please revise only the current task so the post-action database still satisfies the remaining sequence requirements.",
    ]
    if reminder_constraints:
        sections.extend(
            [
                "",
                "As a reminder, the regenerated user-known still needs to satisfy:",
                *[f"- {line}" for line in reminder_constraints],
            ]
        )
    sections.extend(
        [
            "",
            "Return the same JSON object format as requested above.",
        ]
    )
    return "\n".join(sections)


__all__ = [
    "_constraint_to_signature",
    "_feedback_message",
    "_render_iterative_constraint_text",
    "_build_iterative_retry_prompt",
    "_build_progressive_suffix_retry_prompt",
]
