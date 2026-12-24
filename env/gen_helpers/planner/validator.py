from __future__ import annotations

from env.gen_helpers.planner.types import PlannerValidationIssue, SequencePlanningResult


def _format_issue(issue: PlannerValidationIssue) -> str:
    detail = issue.message
    if issue.expected is not None or issue.actual is not None:
        detail += f" Expected: {issue.expected!r}. Actual: {issue.actual!r}."
    return f"{issue.path}: {detail}"


def _condition_lists_empty(result: SequencePlanningResult) -> bool:
    return not (
        result.database_conditions
        or result.dependency_parameter_conditions
        or result.user_known_conditions
    )


def validate_sequence_planning_result_detailed(
    result: SequencePlanningResult,
) -> list[PlannerValidationIssue]:
    issues: list[PlannerValidationIssue] = []
    if not result.rationale.strip():
        issues.append(
            PlannerValidationIssue(
                code="missing_rationale",
                path="rationale",
                message="Planning result rationale must be non-empty.",
            )
        )

    if result.decision == "reject" and not _condition_lists_empty(result):
        issues.append(
            PlannerValidationIssue(
                code="reject_with_conditions",
                path="decision",
                message="Rejected sequences must not include generation conditions.",
            )
        )

    if result.decision == "reject":
        witness = result.rejection_witness
        if witness is None:
            issues.append(
                PlannerValidationIssue(
                    code="reject_without_witness",
                    path="rejection_witness",
                    message=(
                        "Rejected sequences must include a structured inherent-"
                        "impossibility witness."
                    ),
                )
            )
        else:
            if not witness.inherent_contradiction.strip():
                issues.append(
                    PlannerValidationIssue(
                        code="empty_rejection_witness",
                        path="rejection_witness.inherent_contradiction",
                        message=(
                            "A rejection witness must identify the inherent "
                            "contradiction."
                        ),
                    )
                )
            if witness.repairable_by_generated_values:
                issues.append(
                    PlannerValidationIssue(
                        code="repairable_rejection",
                        path="rejection_witness.repairable_by_generated_values",
                        message=(
                            "A sequence repairable through generated values is "
                            "not inherently impossible."
                        ),
                    )
                )
        normalized_rationale = " ".join(result.rationale.lower().split())
        observed_repairable_markers = (
            "can be made feasible by appropriate generated values",
            "can be made feasible through generated values",
            "correct planning status is conditional rather than impossible",
        )
        if any(
            marker in normalized_rationale
            for marker in observed_repairable_markers
        ):
            issues.append(
                PlannerValidationIssue(
                    code="self_contradictory_rejection",
                    path="rationale",
                    message=(
                        "Rejection rationale says generated values can repair "
                        "the sequence."
                    ),
                )
            )
    elif result.rejection_witness is not None:
        issues.append(
            PlannerValidationIssue(
                code="nonreject_with_witness",
                path="rejection_witness",
                message="Only rejected sequences may include a rejection witness.",
            )
        )

    if result.decision == "conditional_pass" and _condition_lists_empty(result):
        issues.append(
            PlannerValidationIssue(
                code="conditional_pass_without_conditions",
                path="decision",
                message="Conditional passes must include at least one DB, dependency-parameter, or user-known condition.",
            )
        )

    for list_name in (
        "database_conditions",
        "dependency_parameter_conditions",
        "user_known_conditions",
    ):
        for idx, condition in enumerate(getattr(result, list_name)):
            if not condition.condition.strip():
                issues.append(
                    PlannerValidationIssue(
                        code="empty_condition",
                        path=f"{list_name}[{idx}].condition",
                        message="Planner conditions must include non-empty condition text.",
                    )
                )
            if not condition.rationale.strip():
                issues.append(
                    PlannerValidationIssue(
                        code="empty_condition_rationale",
                        path=f"{list_name}[{idx}].rationale",
                        message="Planner conditions must include non-empty rationale text.",
                    )
                )
    return issues


def validate_sequence_planning_result(result: SequencePlanningResult) -> list[str]:
    return [_format_issue(issue) for issue in validate_sequence_planning_result_detailed(result)]
