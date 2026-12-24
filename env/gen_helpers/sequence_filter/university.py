from __future__ import annotations
from typing import Callable, Optional, Any
from functools import partial
from datetime import datetime

from env.gen_helpers.sequence_filter.base import TaskSequenceFilter
from env.helpers import call_safely




class UniversityTaskSequenceFilter(TaskSequenceFilter):
    """University domain task sequence & single-task filters (dependency-gated).
    Assumption: exactly ONE user/student per sequence/conversation.
    """
    @staticmethod
    def _get_perm_value(perm: Optional[dict], key_name: str) -> Optional[int]:
        if not isinstance(perm, dict):
            return None
        for key, value in perm.items():
            if key == key_name:
                return value
            if isinstance(key, tuple) and key:
                if key[0] == key_name:
                    return value
                if key[0] == "single" and len(key) >= 2 and key[1] == key_name:
                    return value
        return None

    @staticmethod
    def _get_selected_constraint_expectation(perm: Optional[dict], key_name: str) -> Optional[bool]:
        if not isinstance(perm, dict):
            return None
        for constraint, expected in perm.items():
            if (
                not isinstance(constraint, tuple)
                or len(constraint) < 2
                or constraint[0] != "single"
                or not isinstance(constraint[1], str)
                or expected not in (0, 1)
            ):
                continue
            name = constraint[1]
            if name.removeprefix("not ") != key_name:
                continue
            return not bool(expected) if name.startswith("not ") else bool(expected)
        return None

    @property
    def list_filter_sequence(self) -> list[Callable]:
        inactive_filters = {
            "filtersequence_credits_within_limit_monotonicity",
            "filtersequence_successful_enroll_requires_not_currently_enrolled",
            "filtersequence_require_exact_exam_conflict_for_negative_enroll",
        }
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if (
                name.startswith("filtersequence")
                and name not in inactive_filters
                and callable(getattr(self, name))
            )
        ]

    @property
    def list_filter_single(self) -> list[Callable]:
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if name.startswith("filtersingle") and callable(getattr(self, name))
        ]

    def _ok_step(self, i: int, constr_action_results: list[int] | None) -> bool:
        return bool(constr_action_results is None or constr_action_results[i])

    def _entity_scope(self, c: tuple) -> tuple:
        """
        With 1-user-per-sequence, we can drop the user dimension entirely.

        Typical constraint keys look like:
            (username, constraint_name, scope1, scope2, ...)
        So the stable "entity scope" is:
            (scope1, scope2, ...)  == c[2:]

        If the tuple doesn't have extra scope fields, scope is ().
        """
        if not (isinstance(c, tuple) and len(c) >= 2):
            return ()
        return tuple(c[2:]) if len(c) > 2 else ()

    def filtersequence_login_consistent(
        self,
        action_task_perms: list[dict[tuple, int]],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        """Once a login succeeds at a successful step, it must not fail later."""
        seen_ok = set()
        for i, perm in enumerate(action_task_perms):
            if constr_action_results is not None and not constr_action_results[i]:
                continue
            for c in [c for c in perm if isinstance(c, tuple) and len(c) >= 2 and c[1] == "login_user"]:
                if c in seen_ok and not perm[c]:
                    return False, "", None
                if perm[c]:
                    seen_ok.add(c)
        return True, "", None

    def filtersequence_calendar_constraints_static(
        self,
        action_task_perms: list[dict[tuple, int]],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Calendar/time-derived booleans should not contradict across successful steps
        (interaction_time & calendar are fixed in a run).

        With 1 user per sequence, these are effectively global constants in the run.
        """
        static: dict[str, Optional[int]] = {k: None for k in (
            "within_registration_period",
            "within_withdrawal_period",
            "before_graduation_deadline",
            "within_major_change_period",
            "within_minor_declaration_period",
        )}
        for i, perm in enumerate(action_task_perms):
            if constr_action_results is not None and not constr_action_results[i]:
                continue
            for c in perm:
                if not (isinstance(c, tuple) and len(c) >= 2):
                    continue
                name = c[1]
                if name in static and perm[c] >= 0:
                    prev = static[name]
                    if prev is None:
                        static[name] = perm[c]
                    elif prev != perm[c]:
                        return False, "", None
        return True, "", None

    def filtersequence_successful_enroll_requires_not_currently_enrolled(
        self,
        actions: list[str],
        action_task_perms: list[dict[tuple, int]],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        """A successful enroll_course cannot require the same course to be already enrolled."""
        for i, action in enumerate(actions):
            if action != "enroll_course" or not action_task_results[i] or not self._ok_step(i, constr_action_results):
                continue
            if self._get_selected_constraint_expectation(
                action_task_perms[i], "course_enrolled_by_user"
            ) is True:
                return False, "", None
        return True, "", None

    def filtersequence_enrolled_course_cannot_be_schedule_conflict_free(
        self,
        action_task_perms: list[dict[tuple, int]],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        """The same enrolled course always overlaps with itself in schedule checks."""
        for i, perm in enumerate(action_task_perms):
            if not self._ok_step(i, constr_action_results):
                continue
            enrolled = self._get_selected_constraint_expectation(perm, "course_enrolled_by_user") is True
            schedule_ok = self._get_selected_constraint_expectation(perm, "no_schedule_conflict") is True
            if enrolled and schedule_ok:
                return False, "", None
        return True, "", None

    def filtersequence_enrolled_course_cannot_be_exam_conflict_free(
        self,
        action_task_perms: list[dict[tuple, int]],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        """The same enrolled course always conflicts with itself in exam checks."""
        for i, perm in enumerate(action_task_perms):
            if not self._ok_step(i, constr_action_results):
                continue
            enrolled = self._get_selected_constraint_expectation(perm, "course_enrolled_by_user") is True
            exam_ok = self._get_selected_constraint_expectation(perm, "no_exam_conflict") is True
            if enrolled and exam_ok:
                return False, "", None
        return True, "", None

    def filtersequence_credits_within_limit_monotonicity(
        self,
        actions: list[str],
        action_task_perms: list[dict[tuple, int]],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        """

        With 1 user per sequence:
          - True→False requires some successful enroll_course in between.
          - False→True requires some successful drop_course in between.

        No per-user mapping needed.
        """
        last_enroll_pos = -1
        last_drop_pos = -1
        state: dict[tuple, tuple[int, int]] = {}  

        for i, act in enumerate(actions):
            if not self._ok_step(i, constr_action_results):
                continue

            if action_task_results[i] and (constr_action_results is None or constr_action_results[i]):
                if act == "enroll_course":
                    last_enroll_pos = i
                elif act == "drop_course":
                    last_drop_pos = i

            perm = action_task_perms[i]
            for c in [
                c for c in perm
                if isinstance(c, tuple) and len(c) >= 2 and c[1] == "credits_within_limit"
            ]:
                cur = perm[c]
                if c not in state:
                    state[c] = (cur, i)
                    continue

                prev, ppos = state[c]
                if cur == prev:
                    state[c] = (cur, i)
                    continue

                if cur < prev:
                    if not (ppos <= last_enroll_pos < i):
                        return False, "", None
                else:
                    if not (ppos <= last_drop_pos < i):
                        return False, "", None
                state[c] = (cur, i)

        return True, "", None

    def filtersequence_require_total_free_seats_for_enrolls(
        self,
        actions: list[str],
        action_task_perms: list[dict[tuple, int]],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        current_demand = 0
        K = 0
        for i, action in enumerate(actions):
            if not action_task_results[i] or not self._ok_step(i, constr_action_results):
                continue
            if (
                action == "enroll_course"
                and self._get_selected_constraint_expectation(
                    action_task_perms[i], "course_has_capacity"
                ) is True
            ):
                current_demand += 1
                K = max(K, current_demand)
            elif action == "drop_course":
                current_demand -= 1
        if K == 0:
            return True, "", None
        prompt = f"Ensure that the sum over all courses of max(capacity - enrolled, 0) is at least {K} at start."
        return True, prompt, partial(self.verifysequence_total_free_seats_at_least, needed=K)

    def verifysequence_total_free_seats_at_least(self, database: dict, needed: int) -> bool:
        courses = (database or {}).get("courses") or {}
        free = 0
        for c in courses.values():
            try:
                cap = int(c.get("capacity", 0) or 0)
                enr = int(c.get("enrolled", 0) or 0)
                free += max(cap - enr, 0)
            except Exception:
                continue
        return free >= needed

    def filtersequence_require_major_capacity_for_changes(
        self,
        actions: list[str],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        M = sum(
            1 for i, a in enumerate(actions)
            if a == "change_major"
            and action_task_results[i]
            and (constr_action_results is None or constr_action_results[i])
        )
        if M == 0:
            return True, "", None
        prompt = (
            f"Ensure that the sum over all majors of max(capacity - current_students, 0) is at least {M} at start. "
            "Preferably allocate spare seats in the target new_major(s)."
        )
        return True, prompt, partial(self.verifysequence_total_major_spare_capacity_at_least, needed=M)

    def verifysequence_total_major_spare_capacity_at_least(self, database: dict, needed: int) -> bool:
        majors = (database or {}).get("majors") or {}
        students = (database or {}).get("students") or {}
        counts: dict[str, int] = {}
        for s in students.values():
            m = s.get("major")
            if m:
                counts[m] = counts.get(m, 0) + 1

        spare_total = 0
        if counts:
            for name, m in majors.items():
                cap = int(m.get("capacity", 0) or 0)
                cur = int(counts.get(name, 0))
                spare_total += max(cap - cur, 0)
            return spare_total >= needed

        return any(int(m.get("capacity", 0) or 0) >= needed for m in majors.values())

    def filtersequence_terminal_after_request_graduation(
        self,
        actions: list[str],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        def _ok(idx: int) -> bool:
            return bool(action_task_results[idx]) and (constr_action_results is None or bool(constr_action_results[idx]))

        first = -1
        for i, a in enumerate(actions):
            if a == "request_graduation" and _ok(i):
                first = i
                break
        if first < 0:
            return True, "", None

        for j in range(first + 1, len(actions)):
            if _ok(j):
                return False, "", None
        return True, "", None

    def filtersequence_request_graduation_requires_ready_student(
        self,
        actions: list[str],
        action_task_results: list[int],
        action_task_perms: list[dict[tuple, int]],
        **_,
    ) -> tuple[bool, str, Optional[Callable]]:
        needs_ready_student = False
        for index, action in enumerate(actions):
            if action != "request_graduation" or index >= len(action_task_perms):
                continue
            if not action_task_results[index]:
                continue
            perm = action_task_perms[index]
            gen_ed = self._get_perm_value(perm, "gen_ed_requirements_met")
            credits = self._get_perm_value(perm, "credit_requirement_met")
            if gen_ed == 1 or credits == 1:
                needs_ready_student = True
                break
        if not needs_ready_student:
            return True, "", None
        prompt = (
            "Ensure the database contains at least one student with enough completed credits "
            "and at least 10 completed GEN courses so request_graduation can satisfy "
            "graduation readiness constraints."
        )
        return True, prompt, partial(self.verifysequence_request_graduation_ready_student_exists)

    def verifysequence_request_graduation_ready_student_exists(
        self,
        database: dict,
        dep_params: dict | None = None,
    ) -> bool:
        students = (database or {}).get("students") or {}
        if not isinstance(students, dict):
            return False
        required_credits = 180
        if isinstance(dep_params, dict) and isinstance(dep_params.get("graduation_credit_requirement"), (int, float)):
            required_credits = int(dep_params["graduation_credit_requirement"])
        for student in students.values():
            if not isinstance(student, dict):
                continue
            if str(student.get("graduation_status", "not_requested")).lower() != "not_requested":
                continue
            completed_courses = [str(course) for course in (student.get("completed_courses") or [])]
            gen_count = len([course for course in completed_courses if course.startswith("GEN")])
            try:
                completed_credits = int(student.get("completed_credits", 0) or 0)
            except (TypeError, ValueError):
                completed_credits = 0
            if gen_count >= 10 and completed_credits >= required_credits:
                return True
        return False

    def filtersequence_require_room_for_minor_declarations(
        self,
        actions: list[str],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        D = sum(
            1 for i, a in enumerate(actions)
            if a == "declare_minor"
            and action_task_results[i]
            and (constr_action_results is None or constr_action_results[i])
        )
        if D == 0:
            return True, "", None
        prompt = (
            "Ensure at least one student starts with enough room to add "
            f"{D} minor(s) given dep_params['max_minors']."
        )
        return True, prompt, partial(self.verifysequence_some_student_has_minor_room, needed=D)

    def verifysequence_some_student_has_minor_room(
        self,
        database: dict,
        dep_params: dict | None = None,
        needed: int = 1,
    ) -> bool:
        max_minors = int((dep_params or {}).get("max_minors", 2))
        students = (database or {}).get("students") or {}
        for s in students.values():
            try:
                cur = len(s.get("minors", []))
                if cur + needed <= max_minors:
                    return True
            except Exception:
                continue
        return False

    def filtersequence_successful_enroll_course_support(
        self,
        actions: list[str],
        action_task_perms: list[dict[tuple, int]],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        supported_constraints = {
            "has_completed_prerequisites",
            "course_has_capacity",
            "credits_within_limit",
            "no_schedule_conflict",
            "meets_division_requirements",
            "course_not_completed",
            "no_exam_conflict",
            "meets_major_restriction",
            "graduation_not_requested",
            "course_enrolled_by_user",
        }
        selected_constraints: list[dict[str, bool]] = []
        operations: list[tuple[int, str, dict[str, bool]]] = []
        for i, action in enumerate(actions):
            if not action_task_results[i] or not self._ok_step(i, constr_action_results):
                continue
            if action == "enroll_course":
                selected = {
                    constraint[1].removeprefix("not "): (
                        not bool(expected)
                        if constraint[1].startswith("not ")
                        else bool(expected)
                    )
                    for constraint, expected in action_task_perms[i].items()
                    if isinstance(constraint, tuple)
                    and len(constraint) >= 2
                    and constraint[0] == "single"
                    and isinstance(constraint[1], str)
                    and constraint[1].removeprefix("not ") in supported_constraints
                    and expected in (0, 1)
                }
                selected_constraints.append(selected)
                operations.append((i, action, selected))
            elif action == "drop_course":
                operations.append((i, action, {}))

        needed = len(selected_constraints)
        if not operations:
            return True, "", None
        prompt = (
            "Ensure one student can complete the selected university enrollment and drop operations "
            f"sequentially while satisfying each of the {needed} selected enrollment profiles."
        )
        return True, prompt, partial(
            self.verifysequence_successful_enroll_course_opportunities,
            needed=needed,
            selected_constraints=selected_constraints,
            operations=operations,
        )

    def verifysequence_successful_enroll_course_opportunities(
        self,
        database: dict,
        dep_params: dict | None = None,
        needed: int = 1,
        selected_constraints: list[dict[str, bool]] | None = None,
        operations: list[tuple[int, str, dict[str, bool]]] | None = None,
    ) -> bool:
        students = (database or {}).get("students") or {}
        courses = (database or {}).get("courses") or {}
        if not isinstance(students, dict) or not isinstance(courses, dict):
            return False
        max_credits = 18
        if isinstance(dep_params, dict) and isinstance(dep_params.get("max_credits_per_quarter"), (int, float)):
            max_credits = int(dep_params["max_credits_per_quarter"])

        if selected_constraints is None:
            selected_constraints = [
                {
                    "has_completed_prerequisites": True,
                    "course_has_capacity": True,
                    "credits_within_limit": True,
                    "no_schedule_conflict": True,
                    "meets_division_requirements": True,
                    "course_not_completed": True,
                    "no_exam_conflict": True,
                    "meets_major_restriction": True,
                    "graduation_not_requested": True,
                    "course_enrolled_by_user": False,
                }
                for _ in range(needed)
            ]
        if len(selected_constraints) != needed:
            return False
        if operations is None:
            operations = [
                (index, "enroll_course", selected)
                for index, selected in enumerate(selected_constraints)
            ]
        if sum(action == "enroll_course" for _index, action, _selected in operations) != needed:
            return False

        def _schedule_days(course: dict) -> set | None:
            try:
                schedule = course["schedule"]
                days = schedule["days"]
                if not isinstance(schedule, dict) or not isinstance(days, (list, tuple, set)):
                    return None
                return set(days)
            except (AttributeError, KeyError, TypeError, ValueError):
                return None

        def _schedule_times(course: dict) -> tuple[datetime, datetime] | None:
            try:
                start, end = [datetime.strptime(value, "%H:%M") for value in course["schedule"]["time"].split("-")]
                return start, end
            except (AttributeError, KeyError, TypeError, ValueError):
                return None

        def _schedule_conflict(course: dict, existing_courses: list[dict]) -> bool | None:
            if not existing_courses:
                return False
            candidate_times: tuple[datetime, datetime] | None = None
            for existing_course in existing_courses:
                existing_days = _schedule_days(existing_course)
                candidate_days = _schedule_days(course)
                if existing_days is None or candidate_days is None:
                    return None
                if not candidate_days & existing_days:
                    continue
                if candidate_times is None:
                    candidate_times = _schedule_times(course)
                    if candidate_times is None:
                        return None
                existing_times = _schedule_times(existing_course)
                if existing_times is None:
                    return None
                candidate_start, candidate_end = candidate_times
                existing_start, existing_end = existing_times
                if candidate_start < existing_end and existing_start < candidate_end:
                    return True
            return False

        def _exam_conflict(course: dict, existing_courses: list[dict]) -> bool | None:
            try:
                candidate_exam = datetime.fromisoformat(course["exam_schedule"])
            except (KeyError, TypeError, ValueError):
                return None
            for existing_course in existing_courses:
                try:
                    existing_exam = datetime.fromisoformat(existing_course["exam_schedule"])
                except (KeyError, TypeError, ValueError):
                    return None
                if candidate_exam == existing_exam:
                    return True
            return False

        unavailable = object()

        def _matches(selected: dict[str, bool], constraint_name: str, actual: object) -> bool:
            return (
                constraint_name not in selected
                or (actual is not unavailable and selected[constraint_name] == actual)
            )

        needs_active_enrollment_state = any(
            action == "drop_course"
            or any(
                constraint_name in selected
                for constraint_name in (
                    "course_enrolled_by_user",
                    "no_schedule_conflict",
                    "no_exam_conflict",
                )
            )
            for _position, action, selected in operations
        )
        needs_running_credit_state = any(
            "credits_within_limit" in selected
            for _position, _action, selected in operations
        )

        for student in students.values():
            if not isinstance(student, dict):
                continue

            initial_enrolled_courses: list[tuple[str, dict]] = []
            has_dangling_initial_enrollment = False
            initial_enrollment_state_unavailable = False
            if needs_active_enrollment_state:
                if (
                    "enrolled_courses" not in student
                    or student["enrolled_courses"] is None
                ):
                    initial_enrollment_state_unavailable = True
                    raw_enrolled_courses = []
                else:
                    raw_enrolled_courses = student["enrolled_courses"]
                if not isinstance(raw_enrolled_courses, (list, tuple, set)):
                    initial_enrollment_state_unavailable = True
                    has_dangling_initial_enrollment = True
                else:
                    for raw_course_code in raw_enrolled_courses:
                        course_code = str(raw_course_code)
                        course = courses.get(course_code)
                        if not isinstance(course, dict):
                            has_dangling_initial_enrollment = True
                            continue
                        initial_enrolled_courses.append((course_code, course))

            current_credits: int | None = 0
            current_credits_unavailable = False
            if needs_running_credit_state:
                if "current_credits" not in student or student["current_credits"] is None:
                    current_credits_unavailable = True
                    current_credits = None
                else:
                    try:
                        current_credits = int(student["current_credits"])
                    except (TypeError, ValueError):
                        current_credits = None

            def _completed_courses() -> set[str] | None | object:
                if "completed_courses" not in student or student["completed_courses"] is None:
                    return unavailable
                raw_completed_courses = student["completed_courses"]
                if not isinstance(raw_completed_courses, (list, tuple, set)):
                    return None
                return {str(code) for code in raw_completed_courses}

            def _course_credits(course: dict) -> int | None | object:
                if "credits" not in course or course["credits"] is None:
                    return unavailable
                try:
                    return int(course["credits"])
                except (TypeError, ValueError):
                    return None

            failed_states: set[tuple[int, tuple[str, ...], tuple[tuple[str, int], ...], int | None]] = set()

            def _can_complete(
                operation_index: int,
                active_enrollments: tuple[tuple[str, dict], ...],
                enrollment_deltas: dict[str, int],
                running_credits: int | None,
            ) -> bool:
                state_key = (
                    operation_index,
                    tuple(sorted(course_code for course_code, _course in active_enrollments)),
                    tuple(sorted((course_code, delta) for course_code, delta in enrollment_deltas.items() if delta)),
                    running_credits,
                )
                if state_key in failed_states:
                    return False
                if operation_index == len(operations):
                    return True

                _position, action, selected = operations[operation_index]
                if action == "drop_course":
                    for drop_index, (course_code, course) in enumerate(active_enrollments):
                        next_running_credits = running_credits
                        if needs_running_credit_state:
                            course_credits = _course_credits(course)
                            next_running_credits = (
                                None
                                if running_credits is None or not isinstance(course_credits, int)
                                else running_credits - course_credits
                            )
                        if _can_complete(
                            operation_index + 1,
                            (*active_enrollments[:drop_index], *active_enrollments[drop_index + 1:]),
                            {
                                **enrollment_deltas,
                                course_code: enrollment_deltas.get(course_code, 0) - 1,
                            },
                            next_running_credits,
                        ):
                            return True
                    failed_states.add(state_key)
                    return False

                for course_code, course in courses.items():
                    if (
                        not isinstance(course_code, str)
                        or not isinstance(course, dict)
                    ):
                        continue
                    if "graduation_not_requested" in selected and not _matches(
                        selected,
                        "graduation_not_requested",
                        unavailable
                        if (
                            "graduation_status" not in student
                            or student["graduation_status"] is None
                        )
                        else student["graduation_status"] == "not_requested",
                    ):
                        continue
                    if "course_not_completed" in selected:
                        completed = _completed_courses()
                        if not _matches(
                            selected,
                            "course_not_completed",
                            unavailable
                            if completed is unavailable
                            else isinstance(completed, set) and course_code not in completed,
                        ):
                            continue
                    if "course_enrolled_by_user" in selected:
                        is_enrolled = (
                            unavailable
                            if initial_enrollment_state_unavailable
                            else any(
                                active_course_code == course_code
                                for active_course_code, _active_course in active_enrollments
                            )
                        )
                        if not _matches(selected, "course_enrolled_by_user", is_enrolled):
                            continue
                    if "has_completed_prerequisites" in selected:
                        completed = _completed_courses()
                        prerequisites = course.get("prerequisites")
                        has_prerequisites = (
                            unavailable
                            if (
                                completed is unavailable
                                or "prerequisites" not in course
                                or prerequisites is None
                            )
                            else (
                                isinstance(completed, set)
                                and isinstance(prerequisites, (list, tuple, set))
                                and not any(prerequisite not in completed for prerequisite in prerequisites)
                            )
                        )
                        if not _matches(selected, "has_completed_prerequisites", has_prerequisites):
                            continue
                    if "course_has_capacity" in selected:
                        if (
                            "enrolled" not in course
                            or course["enrolled"] is None
                            or "capacity" not in course
                            or course["capacity"] is None
                        ):
                            has_capacity = unavailable
                        else:
                            try:
                                has_capacity = (
                                    int(course["enrolled"])
                                    + enrollment_deltas.get(course_code, 0)
                                    < int(course["capacity"])
                                )
                            except (TypeError, ValueError):
                                has_capacity = False
                        if not _matches(selected, "course_has_capacity", has_capacity):
                            continue
                    course_credits = _course_credits(course) if needs_running_credit_state else None
                    if "credits_within_limit" in selected:
                        credits_within_limit = (
                            unavailable
                            if current_credits_unavailable or course_credits is unavailable
                            else (
                                running_credits is not None
                                and isinstance(course_credits, int)
                                and running_credits + course_credits <= max_credits
                            )
                        )
                        if not _matches(selected, "credits_within_limit", credits_within_limit):
                            continue
                    if "meets_division_requirements" in selected:
                        if "division" not in course or course["division"] is None:
                            meets_division_requirements = unavailable
                        elif course["division"] != "upper":
                            meets_division_requirements = True
                        elif (
                            "completed_credits" not in student
                            or student["completed_credits"] is None
                        ):
                            meets_division_requirements = unavailable
                        else:
                            try:
                                meets_division_requirements = int(student["completed_credits"]) >= 90
                            except (TypeError, ValueError):
                                meets_division_requirements = False
                        if not _matches(
                            selected,
                            "meets_division_requirements",
                            meets_division_requirements,
                        ):
                            continue
                    if "meets_major_restriction" in selected:
                        restricted_to_majors = course.get("restricted_to_majors", [])
                        meets_major_restriction = (
                            unavailable
                            if (
                                "major" not in student
                                or student["major"] is None
                                or (
                                    "restricted_to_majors" in course
                                    and restricted_to_majors is None
                                )
                            )
                            else (
                                isinstance(restricted_to_majors, (list, tuple, set))
                                and student["major"] in restricted_to_majors
                            )
                        )
                        if not _matches(
                            selected,
                            "meets_major_restriction",
                            meets_major_restriction,
                        ):
                            continue

                    if "no_schedule_conflict" in selected:
                        existing_courses = [
                            active_course
                            for _active_course_code, active_course in active_enrollments
                        ]
                        schedule_conflict = (
                            None
                            if has_dangling_initial_enrollment
                            else _schedule_conflict(course, existing_courses)
                        )
                        if not _matches(
                            selected,
                            "no_schedule_conflict",
                            unavailable
                            if initial_enrollment_state_unavailable
                            else schedule_conflict is False,
                        ):
                            continue
                    if "no_exam_conflict" in selected:
                        existing_courses = [
                            active_course
                            for _active_course_code, active_course in active_enrollments
                        ]
                        exam_conflict = (
                            None
                            if has_dangling_initial_enrollment
                            else _exam_conflict(course, existing_courses)
                        )
                        if not _matches(
                            selected,
                            "no_exam_conflict",
                            unavailable
                            if initial_enrollment_state_unavailable
                            else exam_conflict is False,
                        ):
                            continue
                    next_running_credits = running_credits
                    if needs_running_credit_state:
                        next_running_credits = (
                            None
                            if running_credits is None or not isinstance(course_credits, int)
                            else running_credits + course_credits
                        )
                    if _can_complete(
                        operation_index + 1,
                        (*active_enrollments, (course_code, course)),
                        {
                            **enrollment_deltas,
                            course_code: enrollment_deltas.get(course_code, 0) + 1,
                        },
                        next_running_credits,
                    ):
                        return True
                failed_states.add(state_key)
                return False

            if _can_complete(0, tuple(initial_enrolled_courses), {}, current_credits):
                return True
        return False

    def filtersequence_require_exact_exam_conflict_for_negative_enroll(
        self,
        actions: list[str],
        action_task_perms: list[dict[tuple, int]],
        constr_action_results: list[int] | None = None,
        action_task_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        needs_initial_support = False
        has_prior_successful_enroll = False
        for i, action in enumerate(actions):
            if action != "enroll_course" or not self._ok_step(i, constr_action_results):
                continue
            if self._get_selected_constraint_expectation(
                action_task_perms[i], "no_exam_conflict"
            ) is False and not has_prior_successful_enroll:
                needs_initial_support = True
            if action_task_results is None or action_task_results[i]:
                has_prior_successful_enroll = True

        if not needs_initial_support:
            return True, "", None

        prompt = (
            "For any enroll_course step where no_exam_conflict is intentionally false, "
            "create an exact exam-time collision: at least one target course not already "
            "in the student's enrolled_courses must have the exact same ISO datetime string "
            "in courses[course_code]['exam_schedule'] as one of that student's enrolled "
            "courses. Same date with a different time is not an exam conflict; for example, "
            "2023-12-14T18:30 does not conflict with 2023-12-14T11:00."
        )
        return True, prompt, partial(self.verifysequence_has_exact_exam_conflict_candidate)

    def verifysequence_has_exact_exam_conflict_candidate(
        self,
        database: dict,
        dep_params: dict | None = None,
    ) -> bool:
        del dep_params
        students = (database or {}).get("students") or {}
        courses = (database or {}).get("courses") or {}
        if not isinstance(students, dict) or not isinstance(courses, dict):
            return False

        for student in students.values():
            if not isinstance(student, dict):
                continue
            enrolled_courses = student.get("enrolled_courses") or []
            enrolled_set = set(enrolled_courses)
            enrolled_exam_times: set[datetime] = set()
            for course_code in enrolled_courses:
                course = courses.get(course_code)
                if not isinstance(course, dict):
                    continue
                exam_schedule = course.get("exam_schedule")
                if not isinstance(exam_schedule, str) or not exam_schedule:
                    continue
                try:
                    enrolled_exam_times.add(datetime.fromisoformat(exam_schedule))
                except ValueError:
                    continue
            if not enrolled_exam_times:
                continue

            for course_code, course in courses.items():
                if course_code in enrolled_set or not isinstance(course, dict):
                    continue
                exam_schedule = course.get("exam_schedule")
                if not isinstance(exam_schedule, str) or not exam_schedule:
                    continue
                try:
                    candidate_exam = datetime.fromisoformat(exam_schedule)
                except ValueError:
                    continue
                if candidate_exam in enrolled_exam_times:
                    return True
        return False

    def filtersingle_enrollcourse_credit_headroom(
        self,
        action: str,
        action_task_perm: dict[tuple, int],
        action_task_result: int,
        database: dict,
        dep_params: dict,
        constr_action_result: int | bool,
        **kwargs,
    ) -> tuple[bool, str]:
        if not constr_action_result or action != "enroll_course" or not action_task_result:
            return True, ""

        requires_capacity = (
            self._get_selected_constraint_expectation(action_task_perm, "course_has_capacity") is True
        )
        requires_credits = (
            self._get_selected_constraint_expectation(action_task_perm, "credits_within_limit") is True
        )
        if not requires_capacity and not requires_credits:
            return True, ""

        students = (database or {}).get("students") or {}
        courses = (database or {}).get("courses") or {}
        if not students or not courses:
            return False, "Seed at least one student and one course."

        max_credits = dep_params.get(
            "max_credits_per_quarter",
            dep_params.get("max_credits", dep_params.get("max_credits_per_semester", 18)),
        )
        try:
            max_credits = int(max_credits)
        except Exception:
            max_credits = 18

        smallest = None
        for c in courses.values():
            if not isinstance(c, dict):
                continue
            if requires_capacity:
                if (
                    "capacity" not in c
                    or c["capacity"] is None
                    or "enrolled" not in c
                    or c["enrolled"] is None
                ):
                    continue
                try:
                    cap = int(c["capacity"])
                    enr = int(c["enrolled"])
                except (TypeError, ValueError):
                    continue
                if enr >= cap:
                    continue
            if not requires_credits:
                return True, ""
            if "credits" not in c or c["credits"] is None:
                continue
            try:
                cr = int(c["credits"])
                smallest = cr if smallest is None else min(smallest, cr)
            except (TypeError, ValueError):
                continue

        if smallest is None:
            return False, "No course with available capacity to enroll."

        for s in students.values():
            if not isinstance(s, dict) or "current_credits" not in s or s["current_credits"] is None:
                continue
            try:
                cur = int(s["current_credits"])
                if cur + smallest <= max_credits:
                    return True, ""
            except (TypeError, ValueError):
                continue

        return False, (
            f"No student has enough credit headroom to add even a {smallest}-credit course. "
            "Lower current_credits or raise dep_params['max_credits_per_quarter']."
        )
    
    def filtersequence_require_student_with_graduation_not_requested_for_enroll(
        self,
        actions: list[str],
        action_task_perms: list[dict[tuple, int]],
        action_task_results: list[int],
        constr_action_results: list[int] | None = None,
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        If any successful enroll_course step selects graduation_not_requested,
        require that the initial database contains at least one student whose
        graduation_status is 'not_requested'.

        This ensures the graduation_not_requested constraint is actually
        satisfiable for the user in that selected enrollment step.
        """
        has_successful_enroll = any(
            a == "enroll_course"
            and action_task_results[i]
            and (constr_action_results is None or constr_action_results[i])
            and self._get_selected_constraint_expectation(action_task_perms[i], "graduation_not_requested") is True
            for i, a in enumerate(actions)
        )

        if not has_successful_enroll:
            return True, "", None

        prompt = (
            "Ensure the database contains at least one student whose "
            "graduation_status is 'not_requested' so that the "
            "graduation_not_requested constraint can be satisfied for "
            "enroll_course steps."
        )
        return True, prompt, partial(self.verifysequence_exists_student_with_graduation_not_requested)

    def verifysequence_exists_student_with_graduation_not_requested(
        self,
        database: dict,
        dep_params: dict | None = None,
    ) -> bool:
        """
        DB-level checker used by filtersequence_require_student_with_graduation_not_requested_for_enroll.

        Returns True if there is at least one student with
        graduation_status == 'not_requested'.
        """
        students = (database or {}).get("students") or {}
        if not isinstance(students, dict) or not students:
            return False

        for s in students.values():
            if isinstance(s, dict) and s.get("graduation_status") == "not_requested":
                return True
        return False

    def filtersingle_dropcourse_requires_enrolled_any(
        self,
        action: str,
        action_task_result: int,
        database: dict,
        constr_action_result: int | bool,
        **kwargs,
    ) -> tuple[bool, str]:
        if not constr_action_result or action != "drop_course" or not action_task_result:
            return True, ""
        students = (database or {}).get("students") or {}
        for s in students.values():
            if isinstance(s, dict) and s.get("enrolled_courses"):
                return True, ""
        return False, "No student has any enrolled course to drop; seed at least one enrolled course."
