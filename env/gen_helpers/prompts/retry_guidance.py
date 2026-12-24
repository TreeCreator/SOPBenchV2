"""Retry guidance prompt builders for future-aware generation."""

from __future__ import annotations

import copy
import json
from typing import Any, Mapping

from env.helpers import dependency_mapping_user_param_name
from env.gen_helpers import gather_verb_constrs
from env.gen_helpers.planning.evidence import (
    _constraint_description_available,
    _constraint_key_parts,
    _strip_constraint_list_prefix,
)
from env.gen_helpers.verification import (
    _future_aware_constraint_signature,
    build_progressive_suffix_retry_prompts,
)


def _json_retry_value(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=True, sort_keys=True)
    except TypeError:
        return json.dumps(str(value), ensure_ascii=True)


def _constraint_key_for_mismatch(
    mismatch: Mapping[str, Any],
    action_task_perm: Mapping[tuple, int],
) -> tuple | None:
    mismatch_signature = mismatch.get("constraint")
    for key in action_task_perm:
        if _future_aware_constraint_signature(key) == mismatch_signature:
            return key
    return None


def _constraint_candidate_value_lines(
    *,
    constraint_key: tuple,
    candidate_user_known: Mapping[str, Any],
) -> list[str]:
    assignments = _constraint_candidate_value_assignments(
        constraint_key=constraint_key,
        candidate_user_known=candidate_user_known,
    )
    return [f"- {assignment}" for assignment in assignments]


def _constraint_candidate_value_assignments(
    *,
    constraint_key: tuple,
    candidate_user_known: Mapping[str, Any],
) -> list[str]:
    key_parts = _constraint_key_parts(constraint_key)
    if key_parts is None:
        return []
    _constraint_name, parameters = key_parts
    lines: list[str] = []
    seen_keys: set[str] = set()
    for mapped_value in parameters.values():
        if not isinstance(mapped_value, str):
            continue
        user_known_key = dependency_mapping_user_param_name(mapped_value)
        if user_known_key is None or user_known_key in seen_keys or user_known_key not in candidate_user_known:
            continue
        seen_keys.add(user_known_key)
        lines.append(f"`{user_known_key}` = {_json_retry_value(candidate_user_known[user_known_key])}")
    return lines


def _candidate_user_known_value_assignments(candidate_user_known: Mapping[str, Any]) -> list[str]:
    return [
        f"`{key}` = {_json_retry_value(value)}"
        for key, value in candidate_user_known.items()
    ]


def _expected_constraint_description_lines(
    *,
    constraint_key: tuple,
    expected_value: int,
    positive_constraint_descriptions: dict[str, str],
    negative_constraint_descriptions: dict[str, str],
    example_dep_params: dict[str, Any],
    set_state_tracker_constr_str: set,
) -> list[str]:
    if not _constraint_description_available(
        constraint_key,
        expected_value,
        positive_constraint_descriptions,
        negative_constraint_descriptions,
    ):
        return []
    rendered = gather_verb_constrs(
        {constraint_key: expected_value},
        positive_constraint_descriptions,
        negative_constraint_descriptions,
        example_dep_params,
        set_state_tracker_constr_str,
    )
    if not rendered or rendered == "No constraints to consider.":
        return []
    return _strip_constraint_list_prefix(rendered.splitlines())


# Deduplicates rejected candidate values across retries so guidance does not repeat the same counterexample.
class _RetryGuidanceHistory:
    def __init__(self) -> None:
        self._groups: list[dict[str, Any]] = []
        self._group_indexes: dict[tuple[Any, ...], int] = {}

    def clear(self) -> None:
        self._groups.clear()
        self._group_indexes.clear()

    def _append_row(self, *, key: tuple[Any, ...], group: dict[str, Any], row: str) -> None:
        group_index = self._group_indexes.get(key)
        if group_index is None:
            group = copy.deepcopy(group)
            group["rows"] = []
            group["row_set"] = set()
            self._group_indexes[key] = len(self._groups)
            self._groups.append(group)
        else:
            group = self._groups[group_index]
        if row not in group["row_set"]:
            group["rows"].append(row)
            group["row_set"].add(row)

    def append_step_constraint_failures(
        self,
        *,
        action_index: int,
        action: str,
        candidate_user_known: Mapping[str, Any],
        action_task_perm: Mapping[tuple, int],
        mismatches: list[dict[str, Any]],
        positive_constraint_descriptions: dict[str, str],
        negative_constraint_descriptions: dict[str, str],
        example_dep_params: dict[str, Any],
        set_state_tracker_constr_str: set,
    ) -> None:
        for mismatch in mismatches:
            constraint_key = _constraint_key_for_mismatch(mismatch, action_task_perm)
            if constraint_key is None:
                continue
            key_parts = _constraint_key_parts(constraint_key)
            if key_parts is None:
                continue
            constraint_name, _parameters = key_parts
            description_lines = _expected_constraint_description_lines(
                constraint_key=constraint_key,
                expected_value=int(mismatch["expected"]),
                positive_constraint_descriptions=positive_constraint_descriptions,
                negative_constraint_descriptions=negative_constraint_descriptions,
                example_dep_params=example_dep_params,
                set_state_tracker_constr_str=set_state_tracker_constr_str,
            ) or [f"Expected verifier value: {_json_retry_value(mismatch['expected'])}."]
            assignments = _constraint_candidate_value_assignments(
                constraint_key=constraint_key,
                candidate_user_known=candidate_user_known,
            )
            row = ", ".join(assignments) if assignments else "No directly user-known values were mapped to this constraint."
            group_key = (
                "step_constraint",
                action_index,
                action,
                _future_aware_constraint_signature(constraint_key),
                int(mismatch["expected"]),
                tuple(description_lines),
            )
            self._append_row(
                key=group_key,
                group={
                    "intro": (
                        f"For Step {action_index} `{action}`, the previous candidate made "
                        f"`{constraint_name}` produce the unwanted result."
                    ),
                    "rejected_label": "Rejected candidate values for this constraint:",
                    "instruction": (
                        f"Use alternative user-known values for Step {action_index} so "
                        f"`{constraint_name}` follows this existing constraint description:"
                    ),
                    "requirements": description_lines,
                },
                row=row,
            )

    def append_progressive_suffix_failure(
        self,
        *,
        action_index: int,
        action: str,
        candidate_user_known: Mapping[str, Any],
        failed_prompts: list[str],
        fallback_prompts: list[str],
    ) -> None:
        sequence_requirements = (
            build_progressive_suffix_retry_prompts(failed_prompts, fallback_prompts)
            or ["Generate the remaining suffix so the post-action database satisfies the suffix requirements."]
        )
        assignments = _candidate_user_known_value_assignments(candidate_user_known)
        row = ", ".join(assignments) if assignments else "No user-known values were generated for this step."
        group_key = (
            "progressive_suffix",
            action_index,
            action,
            tuple(sequence_requirements),
        )
        self._append_row(
            key=group_key,
            group={
                "intro": (
                    f"After Step {action_index} `{action}`, the previous candidate succeeded locally "
                    "but made the remaining suffix fail a sequence-level verifier."
                ),
                "rejected_label": f"Rejected candidate values for Step {action_index}:",
                "instruction": (
                    f"Use alternative user-known values for Step {action_index} and the remaining suffix "
                    "so the remaining suffix satisfies this existing sequence-level requirement:"
                ),
                "requirements": sequence_requirements,
            },
            row=row,
        )

    def render(self, *, retry_start_index: int) -> list[str]:
        if not self._groups:
            return []
        lines: list[str] = []
        for index, group in enumerate(self._groups, start=1):
            if lines:
                lines.append("")
            lines.append(f"{index}. {group['intro']}")
            lines.append("")
            lines.append(group["rejected_label"])
            lines.extend(f"- {row}" for row in group["rows"])
            lines.append("")
            lines.append(group["instruction"])
            lines.extend(group["requirements"])
        lines.append("")
        lines.append(
            "Preserve any existing-value relationships that are already consistent with other required constraints; "
            "when correcting one failed relationship, change only the smallest field set needed for that failed constraint."
        )
        if retry_start_index > 0:
            lines.append(f"Preserve all accepted prefix values before Step {retry_start_index} exactly.")
            lines.append(f"Generate only Step {retry_start_index} and the remaining suffix outputs.")
        else:
            lines.append("Preserve all accepted prefix values exactly.")
            lines.append("Generate only the remaining suffix outputs.")
        return ["\n".join(lines)]
