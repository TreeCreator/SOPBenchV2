from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Callable

from env.gen_helpers.planner.types import PlannerEvidencePacket, PlannerRequirements


@dataclass(frozen=True)
class PlannerDomainConfig:
    build_requirements: Callable[
        [list[str], list[dict[tuple, int]], list[int], list[int], list[str]],
        PlannerRequirements,
    ]
    action_state_changes: Mapping[str, tuple[str, ...] | list[str]] | None = None
    action_failure_state_changes: Mapping[str, tuple[str, ...] | list[str]] | None = None


def build_generic_requirements(
    actions: list[str],
    action_task_perms: list[dict[tuple, int]],
    action_task_results: list[int],
    constr_action_results: list[int],
    list_sequence_prompt: list[str],
) -> PlannerRequirements:
    return PlannerRequirements(prompt_requirements=list(list_sequence_prompt))


GENERIC_PLANNER_CONFIG = PlannerDomainConfig(
    build_requirements=build_generic_requirements,
)


def build_state_change_summary_section(
    *,
    actions: list[str],
    action_task_results: list[int],
    constr_action_results: list[int],
    action_state_changes: Mapping[str, tuple[str, ...] | list[str]] | None,
    action_failure_state_changes: Mapping[str, tuple[str, ...] | list[str]] | None = None,
) -> list[str]:
    summaries: list[str] = []
    action_state_changes = action_state_changes or {}
    action_failure_state_changes = action_failure_state_changes or {}
    for step_index, action in enumerate(actions):
        expected_success = bool(
            action_task_results[step_index]
            if constr_action_results[step_index] < 0
            else constr_action_results[step_index]
        )
        effects = (
            action_state_changes.get(action)
            if expected_success
            else action_failure_state_changes.get(action)
        )
        if not effects:
            continue
        outcome = "SUCCESS" if expected_success else "FAILURE"
        summaries.append(f"Step {step_index}: `{action}` expected `{outcome}`.")
        summaries.extend(f"  - {effect}" for effect in effects)
    return summaries
