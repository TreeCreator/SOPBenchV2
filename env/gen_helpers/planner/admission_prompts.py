from __future__ import annotations

import json
from typing import Any

from env.gen_helpers.planner.dependency_schema import render_allowed_dependency_parameter_keys
from env.gen_helpers.planner.markdown_rendering import (
    render_planner_evidence_markdown,
    render_sequence_planning_result_markdown,
)
from env.gen_helpers.planner.types import PlannerEvidencePacket, PlannerRequirements, SequencePlanningResult


PLANNER_SYSTEM_PROMPT = (
    "Reason carefully about sequence feasibility and return only the structured planning result."
)
CRITIC_SYSTEM_PROMPT = (
    "Review only planner-proposed initial database and dependency-parameter conditions."
)


def build_planner_prompt(
    domain_str: str,
    requirements: PlannerRequirements,
    evidence: PlannerEvidencePacket,
) -> str:
    output_shape = """```json
{
  "decision": "pass | conditional_pass | reject",
  "rationale": "Concrete feasibility rationale.",
  "database_conditions": [
    {
      "condition": "Initial database condition needed by generation.",
      "rationale": "Why this condition is needed.",
      "related_steps": [0],
      "related_constraints": ["constraint_name"]
    }
  ],
  "dependency_parameter_conditions": [],
  "user_known_conditions": [],
  "rejection_witness": {
    "inherent_contradiction": "Required only for reject: the unavoidable contradiction.",
    "repairable_by_generated_values": false
  }
}
```"""
    hard_rules = [
        "- Existing deterministic filters and verifiers remain authoritative.",
        "- Do not audit whether deterministic checks are correct. Assume the displayed constraint truth values and deterministic guidance are true. Your job is to reason forward through the sequence and decide whether generated DB, dependency parameters, or user-known values need additional conditions for the sequence to be feasible.",
        "- Use deterministic state-change summaries to reason forward through the sequence; after each successful state-changing action, update your mental model of later feasibility.",
        "- Do not re-emit deterministic verifier-owned checks as generation conditions.",
        "- Keep user-known conditions separate from DB and dependency-parameter conditions.",
        "- Dependency-parameter conditions may reference only keys from `Allowed Dependency Parameter Keys`.",
        "- Put action/user-known value consistency, such as one action setting a value reused by a later action, in `user_known_conditions`.",
        "- Failed actions with false preconditions are normally the intended reason for failure. Do not reject merely because a failed step has a false hard precondition; reject only when a step expected to succeed has an unavoidable false hard precondition or when deterministic state changes create an unavoidable contradiction.",
        "- The scenario reference time/date is fixed for the whole sequence; do not assume time advances between actions.",
    ]
    if domain_str != "hotel":
        hard_rules.append(
            "- For login-based domains, keep authenticated identity coherent only across causally linked actions. Reused schema placeholder names such as `account_id` or `real_name` are not by themselves same-value ties, and failed identity/account-existence steps may intentionally require different or mismatched user-known values."
        )
    else:
        hard_rules.append(
            "- For hotel actions, repeated schema placeholder names such as `guest_name`, `check_in_date`, `check_out_date`, `old_check_in_date`, `old_check_out_date`, `room_id`, and `order_id` are not same-value ties unless deterministic state-change summaries or explicit planner conditions tie them. Distinct hotel attempts may intentionally use different guests, reservations, rooms, orders, or date ranges even when the schema placeholder names repeat."
        )
    hard_rules.append(
        "- Unless an action-specific exception says otherwise, failed actions do not persistently change database state."
    )
    sections = [
        "## Goal",
        "Decide whether the fixed action/result sequence is feasible, conditionally feasible, or impossible.",
        "",
        "## Decision Contract",
        "\n".join(
            [
                "- `pass`: the sequence is feasible with little or no significant change to the example initial state.",
                "- `conditional_pass`: the sequence is feasible only if generated DB, dependency parameters, or user-knowns satisfy listed conditions.",
                "- `reject`: the sequence is inherently impossible regardless of generated DB, dependency parameters, or user-knowns.",
                "- For `reject`, all condition lists must be empty and `rejection_witness` must identify the inherent contradiction with `repairable_by_generated_values` set to false.",
                "- For `pass` and `conditional_pass`, omit `rejection_witness` or set it to null.",
                "- For `conditional_pass`, at least one condition list must be non-empty.",
                "- Do not generate deterministic state-change summaries; use the provided summaries as forward-reasoning evidence only.",
                "",
                output_shape,
            ]
        ),
        "",
        "## Hard Rules",
        "\n".join(hard_rules),
        "",
        "## Operation Requirements",
        "\n".join(f"- {item}" for item in requirements.prompt_requirements),
        "",
        "## Allowed Dependency Parameter Keys",
        "Use these keys only for dependency-parameter conditions. Do not infer additional dependency parameter names.",
        "",
        render_allowed_dependency_parameter_keys(evidence.dependency_parameter_keys),
        "",
        "## Planner Evidence",
        render_planner_evidence_markdown(evidence),
        "",
        "## Domain",
        f"`{domain_str}`",
    ]
    return "\n".join(sections)


def build_initial_state_critic_prompt(
    *,
    domain_str: str,
    planning_result: SequencePlanningResult,
    initial_database: dict[str, Any],
    dependency_parameters: dict[str, Any],
    allowed_dependency_parameter_keys: list[str] | None = None,
    deterministic_verifier_guidance: list[str] | None = None,
) -> str:
    verifier_guidance = deterministic_verifier_guidance or []
    allowed_keys = allowed_dependency_parameter_keys
    if allowed_keys is None:
        allowed_keys = list(dependency_parameters.keys())
    sections = [
        "## Goal",
        "Decide whether the generated initial database and dependency parameters satisfy the planner conditions listed below.",
        "",
        "## Review Scope",
        "\n".join(
            [
                "- Check only planner-proposed database and dependency-parameter conditions.",
                "- Do not reject the action sequence.",
                "- Do not evaluate user-known conditions.",
                "- Do not duplicate deterministic checks already handled before this critic step.",
                "- If a planner condition is unsatisfied, return `retry` with concrete repair guidance.",
                "- Retry guidance may change dependency-parameter values for allowed keys, but must not add, remove, or rename dependency-parameter keys.",
                "- If the issue is action/user-known value consistency, say it belongs in user-known generation.",
            ]
        ),
        "",
        "## Planner Result",
        render_sequence_planning_result_markdown(planning_result),
        "",
        "## Deterministic Checks Already Applied",
        "\n".join(f"- {item}" for item in verifier_guidance) if verifier_guidance else "- None.",
        "",
        "## Generated Initial Database",
        "```json",
        json.dumps(initial_database, indent=2, ensure_ascii=True),
        "```",
        "",
        "## Allowed Dependency Parameter Keys",
        render_allowed_dependency_parameter_keys(allowed_keys),
        "",
        "## Generated Dependency Parameters",
        "```json",
        json.dumps(dependency_parameters, indent=2, ensure_ascii=True),
        "```",
        "",
        "## Domain",
        f"`{domain_str}`",
    ]
    return "\n".join(sections)


def build_planner_repair_prompt(issues: list[str]) -> str:
    issue_lines = "\n".join(f"- {issue}" for issue in issues)
    return "\n".join(
        [
            "Structural validation failed for your previous planning result.",
            "",
            "Fix only the structural issues listed below and return a full corrected JSON object.",
            "",
            "Validation issues:",
            issue_lines,
        ]
    )
