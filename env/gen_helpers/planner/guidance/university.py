from __future__ import annotations

from env.gen_helpers.planner.guidance.common import (
    PlannerDomainConfig,
    build_generic_requirements,
)
from env.gen_helpers.planner.types import PlannerRequirements


ACTION_STATE_CHANGES = {
    "enroll_course": [
        "Adds the course to the student's current enrollments.",
        "Increases the student's current enrolled credits by the course credits.",
        "Increases the course's enrolled seat count by one.",
    ],
    "drop_course": [
        "Removes the course from the student's current enrollments.",
        "Decreases the student's current enrolled credits by the course credits.",
        "Decreases the course's enrolled seat count by one.",
    ],
    "request_graduation": [
        "Sets the student's graduation request status to requested.",
    ],
    "request_course_override": [
        "Adds one override request for the selected course to the student's override-request list.",
    ],
    "change_major": [
        "Updates the student's declared major to the new major.",
        "Increments the student's major-change count.",
    ],
    "declare_minor": [
        "Adds the selected minor to the student's declared minors.",
    ],
    "apply_financial_aid": [
        "Increments the student's used financial-aid quarter count by one.",
    ],
}


def build_university_requirements(
    actions: list[str],
    action_task_perms: list[dict[tuple, int]],
    action_task_results: list[int],
    constr_action_results: list[int],
    list_sequence_prompt: list[str],
) -> PlannerRequirements:
    requirements = build_generic_requirements(
        actions,
        action_task_perms,
        action_task_results,
        constr_action_results,
        list_sequence_prompt,
    )
    return requirements


UNIVERSITY_PLANNER_CONFIG = PlannerDomainConfig(
    build_requirements=build_university_requirements,
)
