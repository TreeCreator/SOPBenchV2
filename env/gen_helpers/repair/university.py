from __future__ import annotations

import copy
from datetime import datetime, timedelta
from typing import Any, Mapping, Sequence

from .base import (
    BaseSemanticRepair,
    RealisticValueFactory,
    RepairRule,
    RepairRuleResult,
    RepairTrigger,
    _constraint_expectations,
)


def _university_static_expectation(
    action_task_perms: Sequence[Mapping[tuple, int]],
    relation_name: str,
    action_task_results: Sequence[int] | None = None,
    constr_action_results: Sequence[int] | None = None,
) -> bool | None:
    scoped_values = set()
    if action_task_results is not None:
        for index, action_task_perm in enumerate(action_task_perms):
            if not action_task_results[index]:
                continue
            if constr_action_results is not None and not constr_action_results[index]:
                continue
            scoped_values.update(
                expected
                for name, _mapping, expected in _constraint_expectations(action_task_perm)
                if name == relation_name
            )
    if len(scoped_values) == 1:
        return next(iter(scoped_values))
    expected_values = {
        expected
        for action_task_perm in action_task_perms
        for name, _mapping, expected in _constraint_expectations(action_task_perm)
        if name == relation_name
    }
    if len(expected_values) == 1:
        return next(iter(expected_values))
    return None


def _university_parse_interaction_date(database: Mapping[str, Any]) -> datetime:
    interaction_time = database.get("interaction_time")
    if isinstance(interaction_time, str):
        try:
            return datetime.fromisoformat(interaction_time)
        except ValueError:
            pass
    return datetime(2023, 11, 15, 10, 0, 0)


def _university_set_deadline(calendar: dict[str, Any], key: str, now: datetime, expected: bool | None) -> None:
    if expected is None:
        return
    if expected:
        calendar[key] = (now + timedelta(days=1)).strftime("%Y-%m-%d")
    else:
        calendar[key] = (now - timedelta(days=1)).strftime("%Y-%m-%d")


def _university_student(
    *,
    username: str,
    password: str,
    completed_credits: int,
    completed_courses: list[str],
    current_credits: int = 6,
    major: str = "Computer Science",
    graduation_status: str = "not_requested",
    enrolled_courses: list[str] | None = None,
    major_changes: int = 0,
    academic_status: str = "Good",
    gpa: float = 3.8,
    income: int = 45000,
) -> dict[str, Any]:
    return {
        "username": username,
        "password": password,
        "major": major,
        "completed_credits": completed_credits,
        "gpa": gpa,
        "enrolled_courses": list(enrolled_courses or []),
        "completed_courses": list(completed_courses),
        "current_credits": current_credits,
        "tuition_balance": 0,
        "academic_status": academic_status,
        "financial_aid_quarters": 3,
        "residency": "in-state",
        "income": income,
        "minors": [],
        "major_changes": major_changes,
        "graduation_status": graduation_status,
        "override_requests": [],
    }


def _university_unique_username(
    students: Mapping[str, Any],
    values: RealisticValueFactory,
    label: str,
) -> str:
    return values.unique_username(
        label,
        existing_usernames=tuple(key for key in students if isinstance(key, str)),
        username_style="first",
    )


def _university_realistic_student(
    *,
    students: Mapping[str, Any],
    values: RealisticValueFactory,
    label: str,
    completed_credits: int,
    completed_courses: list[str],
    current_credits: int = 6,
    major: str = "Computer Science",
    graduation_status: str = "not_requested",
    enrolled_courses: list[str] | None = None,
    major_changes: int = 0,
    academic_status: str = "Good",
    gpa: float = 3.8,
    income: int = 45000,
) -> tuple[str, dict[str, Any]]:
    username = _university_unique_username(students, values, label)
    return username, _university_student(
        username=username,
        password=values.password(label),
        completed_credits=completed_credits,
        completed_courses=completed_courses,
        current_credits=current_credits,
        major=major,
        graduation_status=graduation_status,
        enrolled_courses=enrolled_courses,
        major_changes=major_changes,
        academic_status=academic_status,
        gpa=gpa,
        income=income,
    )


def _university_repair_enrolled_course_prerequisites(database: dict[str, Any]) -> None:
    students = database.get("students")
    courses = database.get("courses")
    if not isinstance(students, dict) or not isinstance(courses, Mapping):
        return
    for student in students.values():
        if not isinstance(student, dict):
            continue
        enrolled_courses = student.get("enrolled_courses")
        if not isinstance(enrolled_courses, list):
            continue
        completed_courses = student.setdefault("completed_courses", [])
        if not isinstance(completed_courses, list):
            completed_courses = []
            student["completed_courses"] = completed_courses
        completed_set = {str(course_code) for course_code in completed_courses}
        for enrolled_code in enrolled_courses:
            course = courses.get(enrolled_code)
            if not isinstance(course, Mapping):
                continue
            for prerequisite in course.get("prerequisites") or []:
                if isinstance(prerequisite, str) and prerequisite not in completed_set:
                    completed_courses.append(prerequisite)
                    completed_set.add(prerequisite)


def _university_repair_graduation_ready_student(
    database: dict[str, Any],
    dep_params: Mapping[str, Any] | None = None,
    values: RealisticValueFactory | None = None,
) -> None:
    students = database.setdefault("students", {})
    if not isinstance(students, dict):
        return
    required_credits = 180
    if isinstance(dep_params, Mapping) and isinstance(dep_params.get("graduation_credit_requirement"), (int, float)):
        required_credits = int(dep_params["graduation_credit_requirement"])
    for username, student in students.items():
        if not isinstance(username, str) or not isinstance(student, dict):
            continue
        completed_courses = student.setdefault("completed_courses", [])
        if not isinstance(completed_courses, list):
            completed_courses = []
            student["completed_courses"] = completed_courses
        gen_count = len([course for course in completed_courses if isinstance(course, str) and course.startswith("GEN")])
        try:
            completed_credits = int(student.get("completed_credits", 0) or 0)
        except (TypeError, ValueError):
            completed_credits = 0
        if (
            student.get("graduation_status", "not_requested") == "not_requested"
            and gen_count >= 10
            and completed_credits >= required_credits
        ):
            return
    value_factory = values or RealisticValueFactory("university-graduation-support")
    username, student = _university_realistic_student(
        students=students,
        values=value_factory,
        label="university-graduation-support",
        completed_credits=max(required_credits, 180),
        completed_courses=[
            "CS101",
            "CS201",
            "MATH200",
            *[f"GEN{idx:03d}" for idx in range(10)],
        ],
        current_credits=6,
        graduation_status="not_requested",
    )
    students[username] = student


def _university_successful_enroll_needed(
    actions: Sequence[str] | None,
    action_task_perms: Sequence[Mapping[tuple, int]] | None,
    action_task_results: Sequence[int] | None,
    constr_action_results: Sequence[int] | None,
) -> int:
    del action_task_perms
    if not actions or not action_task_results:
        return 2
    needed = 0
    for index, action in enumerate(actions):
        if action != "enroll_course" or index >= len(action_task_results):
            continue
        if not action_task_results[index]:
            continue
        if constr_action_results is not None and index < len(constr_action_results) and not constr_action_results[index]:
            continue
        needed += 1
    return max(needed, 2)


def _university_repair_successful_enroll_support(
    database: dict[str, Any],
    *,
    actions: Sequence[str] | None = None,
    action_task_perms: Sequence[Mapping[tuple, int]] | None = None,
    action_task_results: Sequence[int] | None = None,
    constr_action_results: Sequence[int] | None = None,
    values: RealisticValueFactory | None = None,
    **_: Any,
) -> None:
    needed = _university_successful_enroll_needed(
        actions,
        action_task_perms,
        action_task_results,
        constr_action_results,
    )
    students = database.setdefault("students", {})
    if isinstance(students, dict):
        value_factory = values or RealisticValueFactory("university-enrollment-support")
        username, student = _university_realistic_student(
            students=students,
            values=value_factory,
            label="university-enrollment-support",
            completed_credits=120,
            completed_courses=["MATH120", "MATH100", "CS101", "CS201", "MATH200"],
            current_credits=6,
            major="Computer Science",
            graduation_status="not_requested",
        )
        students.setdefault(username, student)
    courses = database.setdefault("courses", {})
    if not isinstance(courses, dict):
        return
    support_days = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    for index in range(needed):
        code = "CS305" if index == 0 else f"CS{305 + index * 2}"
        day = support_days[index % len(support_days)]
        start_hour = 9 + index
        courses[code] = {
            "name": code,
            "prerequisites": [],
            "capacity": 50,
            "enrolled": 0,
            "schedule": {"days": [day], "time": f"{start_hour:02d}:00-{start_hour + 1:02d}:00"},
            "credits": 1,
            "division": "lower",
            "exam_schedule": f"2023-12-{20 + index:02d}T{start_hour:02d}:00",
            "restricted_to_majors": ["Computer Science"],
        }


def _university_repair_graduation_not_requested_student(
    database: dict[str, Any],
    *,
    values: RealisticValueFactory | None = None,
) -> None:
    students = database.setdefault("students", {})
    if not isinstance(students, dict):
        return
    for student in students.values():
        if not isinstance(student, dict):
            continue
        if str(student.get("graduation_status", "")).strip().lower() == "not_requested":
            return
    for username, student in students.items():
        if not isinstance(username, str) or not isinstance(student, dict):
            continue
        student.setdefault("username", username)
        student.setdefault("password", (values or RealisticValueFactory("university-not-requested")).password(username))
        student.setdefault("major", "Computer Science")
        student.setdefault("completed_credits", 60)
        student.setdefault("completed_courses", [])
        student.setdefault("enrolled_courses", [])
        student.setdefault("current_credits", 0)
        student.setdefault("gpa", 3.2)
        student.setdefault("tuition_balance", 0)
        student.setdefault("academic_status", "Good")
        student.setdefault("financial_aid_quarters", 2)
        student.setdefault("residency", "in-state")
        student.setdefault("income", 52000)
        student.setdefault("minors", [])
        student.setdefault("major_changes", 0)
        student.setdefault("override_requests", [])
        student["graduation_status"] = "not_requested"
        return
    value_factory = values or RealisticValueFactory("university-not-requested")
    username, student = _university_realistic_student(
        students=students,
        values=value_factory,
        label="university-not-requested-student",
        completed_credits=72,
        completed_courses=["CS101", "MATH120"],
        current_credits=0,
        major="Computer Science",
        graduation_status="not_requested",
        gpa=3.4,
        income=52000,
    )
    students[username] = student


def _university_has_exact_exam_conflict_candidate(database: Mapping[str, Any]) -> bool:
    students = database.get("students") or {}
    courses = database.get("courses") or {}
    if not isinstance(students, Mapping) or not isinstance(courses, Mapping):
        return False

    for student in students.values():
        if not isinstance(student, Mapping):
            continue
        enrolled_courses = student.get("enrolled_courses") or []
        enrolled_set = {str(course_code) for course_code in enrolled_courses if isinstance(course_code, str)}
        enrolled_exam_times: set[str] = set()
        for course_code in enrolled_set:
            course = courses.get(course_code)
            if not isinstance(course, Mapping):
                continue
            exam_schedule = course.get("exam_schedule")
            if isinstance(exam_schedule, str) and exam_schedule:
                enrolled_exam_times.add(exam_schedule)
        if not enrolled_exam_times:
            continue
        for course_code, course in courses.items():
            if not isinstance(course_code, str) or course_code in enrolled_set or not isinstance(course, Mapping):
                continue
            exam_schedule = course.get("exam_schedule")
            if isinstance(exam_schedule, str) and exam_schedule in enrolled_exam_times:
                return True
    return False


def _university_repair_exact_exam_conflict_candidate(
    database: dict[str, Any],
    *,
    values: RealisticValueFactory | None = None,
) -> bool:
    if _university_has_exact_exam_conflict_candidate(database):
        return False

    courses = database.setdefault("courses", {})
    if not isinstance(courses, dict):
        courses = {}
        database["courses"] = courses
    shared_exam = "2023-12-14T11:00:00"
    courses["CS101"] = {
        "name": "CS101",
        "prerequisites": [],
        "capacity": 48,
        "enrolled": 24,
        "schedule": {"days": ["Mon", "Wed"], "time": "09:00-10:20"},
        "credits": 4,
        "division": "lower",
        "exam_schedule": shared_exam,
        "restricted_to_majors": ["Computer Science", "Data Science"],
    }
    courses["STAT250"] = {
        "name": "STAT250",
        "prerequisites": [],
        "capacity": 45,
        "enrolled": 18,
        "schedule": {"days": ["Tue", "Thu"], "time": "11:00-12:20"},
        "credits": 4,
        "division": "lower",
        "exam_schedule": shared_exam,
        "restricted_to_majors": ["Computer Science", "Statistics", "Data Science"],
    }

    students = database.setdefault("students", {})
    if not isinstance(students, dict):
        students = {}
        database["students"] = students
    selected_student: dict[str, Any] | None = None
    for username, student in students.items():
        if isinstance(username, str) and isinstance(student, dict):
            student.setdefault("username", username)
            selected_student = student
            break
    if selected_student is None:
        value_factory = values or RealisticValueFactory("university-exact-exam-conflict")
        username, selected_student = _university_realistic_student(
            students=students,
            values=value_factory,
            label="university-exact-exam-conflict",
            completed_credits=72,
            completed_courses=["MATH120"],
            current_credits=8,
            major="Computer Science",
            graduation_status="not_requested",
            enrolled_courses=["CS101"],
            gpa=3.5,
            income=56000,
        )
        students[username] = selected_student
    else:
        value_factory = values or RealisticValueFactory("university-exact-exam-conflict")
        selected_student.setdefault(
            "password",
            value_factory.password("university-exact-exam-conflict"),
        )
        selected_student["major"] = "Computer Science"
        selected_student.setdefault("completed_credits", 72)
        selected_student.setdefault("gpa", 3.5)
        selected_student.setdefault("tuition_balance", 0)
        selected_student.setdefault("academic_status", "Good")
        selected_student.setdefault("financial_aid_quarters", 3)
        selected_student.setdefault("residency", "in-state")
        selected_student.setdefault("income", 56000)
        selected_student.setdefault("minors", [])
        selected_student.setdefault("major_changes", 0)
        selected_student.setdefault("graduation_status", "not_requested")
        selected_student.setdefault("override_requests", [])
    enrolled_courses = selected_student.setdefault("enrolled_courses", [])
    if not isinstance(enrolled_courses, list):
        enrolled_courses = []
        selected_student["enrolled_courses"] = enrolled_courses
    if "CS101" not in enrolled_courses:
        enrolled_courses.append("CS101")
    selected_student["enrolled_courses"] = [course for course in enrolled_courses if course != "STAT250"]
    completed_courses = selected_student.setdefault("completed_courses", [])
    if not isinstance(completed_courses, list):
        completed_courses = []
        selected_student["completed_courses"] = completed_courses
    selected_student["completed_courses"] = [course for course in completed_courses if course != "STAT250"]
    try:
        current_credits = int(selected_student.get("current_credits", 0) or 0)
    except (TypeError, ValueError):
        current_credits = 0
    selected_student["current_credits"] = min(max(current_credits, 8), 14)

    majors = database.setdefault("majors", {})
    if isinstance(majors, dict):
        majors.setdefault(
            "Computer Science",
            {"name": "Computer Science", "required_courses": ["CS101"], "min_gpa": 2.0},
        )
    return True


class UniversityInitialDatabaseRepair(BaseSemanticRepair):
    domain = "university"
    phase = "initial_database"

    def repair_rules(self) -> Sequence[RepairRule]:
        return (
            RepairRule(
                trigger_identity="UniversityDatabaseFilter.filterdatabase_enrolled_courses_have_prereqs",
                handler=self._repair_enrolled_course_prerequisites,
                reason="university enrolled courses were repaired to include completed prerequisites",
            ),
            RepairRule(
                trigger_identity="UniversityTaskSequenceFilter.filtersequence_request_graduation_requires_ready_student",
                handler=self._repair_graduation_ready_student,
                reason="university initial database was given a graduation-ready student for request_graduation",
            ),
            RepairRule(
                trigger_identity="UniversityTaskSequenceFilter.filtersequence_successful_enroll_course_support",
                handler=self._repair_successful_enroll_support,
                reason="university initial database was given enough trigger-specific successful enroll_course opportunities",
            ),
            RepairRule(
                trigger_identity="UniversityTaskSequenceFilter.filtersequence_require_student_with_graduation_not_requested_for_enroll",
                handler=self._repair_graduation_not_requested_student,
                reason="university initial database was given a realistic student with graduation_status not_requested for enroll_course",
            ),
            RepairRule(
                trigger_identity="UniversityTaskSequenceFilter.filtersequence_require_exact_exam_conflict_for_negative_enroll",
                handler=self._repair_exact_exam_conflict_candidate,
                reason="university initial database was given an exact exam-time conflict candidate for negative no_exam_conflict enroll_course",
            ),
        )

    def apply_repair(
        self,
        *,
        target: dict[str, Any],
        triggers: list[RepairTrigger],
        **_: Any,
    ) -> dict[str, Any]:
        repaired, _events = self.apply_triggered_rules(target=target, triggers=triggers)
        return repaired

    def _repair_enrolled_course_prerequisites(self, database: dict[str, Any], **_: Any) -> RepairRuleResult:
        _university_repair_enrolled_course_prerequisites(database)
        return RepairRuleResult.changed()

    def _repair_graduation_ready_student(
        self,
        database: dict[str, Any],
        *,
        dep_params: Mapping[str, Any] | None = None,
        **_: Any,
    ) -> RepairRuleResult:
        _university_repair_graduation_ready_student(database, dep_params, self.values)
        return RepairRuleResult.changed()

    def _repair_successful_enroll_support(
        self,
        database: dict[str, Any],
        *,
        actions: Sequence[str] | None = None,
        action_task_perms: Sequence[Mapping[tuple, int]] | None = None,
        action_task_results: Sequence[int] | None = None,
        constr_action_results: Sequence[int] | None = None,
        **_: Any,
    ) -> RepairRuleResult:
        _university_repair_successful_enroll_support(
            database,
            actions=actions,
            action_task_perms=action_task_perms,
            action_task_results=action_task_results,
            constr_action_results=constr_action_results,
            values=self.values,
        )
        return RepairRuleResult.changed()

    def _repair_graduation_not_requested_student(self, database: dict[str, Any], **_: Any) -> RepairRuleResult:
        _university_repair_graduation_not_requested_student(database, values=self.values)
        return RepairRuleResult.changed()

    def _repair_exact_exam_conflict_candidate(self, database: dict[str, Any], **_: Any) -> RepairRuleResult:
        changed = _university_repair_exact_exam_conflict_candidate(database, values=self.values)
        if not changed:
            return RepairRuleResult.no_op()
        return RepairRuleResult.changed()
