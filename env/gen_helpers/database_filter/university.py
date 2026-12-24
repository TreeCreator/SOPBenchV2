from env.helpers import call_safely, InvalidDomainState

from abc import ABC, abstractmethod
from typing import Any, Optional, Callable
from datetime import datetime, timedelta
from env.gen_helpers.database_filter.base import DatabaseFilter




class UniversityDatabaseFilter(DatabaseFilter):
    """
    University domain database filters.

    Key rule:
    - For every student, every course listed in `enrolled_courses` must have all of
      its prerequisites present in that student's `completed_courses`.

    This prevents impossible initial states where a student appears enrolled in a
    course they could not have enrolled in under the 'has_completed_prerequisites'
    constraint.
    """

    # Inherited introspection helpers
    @property
    def list_filter_database(self) -> list[Callable]:
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if name.startswith("filterdatabase") and callable(getattr(self, name))
        ]

    @property
    def list_filter_depparam(self) -> list[Callable]:
        # No dependency-parameter filters yet for University
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if name.startswith("filterdepparam") and callable(getattr(self, name))
        ]

    @property
    def list_filter_userknown(self) -> list[Callable]:
        # No user-known filters yet for University
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if name.startswith("filteruserknown") and callable(getattr(self, name))
        ]

    # -------- initial database filters --------

    def filterdatabase_enrolled_courses_have_prereqs(
        self,
        state: dict,
    ) -> tuple[bool, str]:
        """
        For every student, every course in `enrolled_courses` must have all of its
        prerequisites present in that student's `completed_courses`.

        If a mismatch is found, we fail and return a prompt telling the generator
        how to fix the initial database.
        """
        students = state.get("students", {}) or {}
        courses = state.get("courses", {}) or {}

        for username, student in students.items():
            completed = set(student.get("completed_courses", []) or [])
            enrolled = student.get("enrolled_courses", []) or []

            for course_code in enrolled:
                # Course must exist in catalog (sanity – if not, initial DB is broken)
                course = courses.get(course_code)
                if course is None:
                    return (
                        False,
                        f"For student '{username}', enrolled course '{course_code}' "
                        f"must exist in the courses section.",
                    )

                prereqs = course.get("prerequisites", []) or []
                missing = [p for p in prereqs if p not in completed]

                if missing:
                    missing_str = ", ".join(sorted(missing))
                    return (
                        False,
                        "Any course in a student's enrolled_courses must have all of its "
                        "prerequisites already completed. "
                        f"Student '{username}' is enrolled in '{course_code}' but missing "
                        f"prerequisite(s) [{missing_str}] in completed_courses.",
                    )

        return True, ""
