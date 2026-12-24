import copy

import pytest

from env.gen_helpers.sequence_filter.university import UniversityTaskSequenceFilter
from env.gen_helpers.verification.progressive_suffix import build_progressive_suffix_check
from env.helpers import hashable_dep


def _enrollment_constraint(name: str) -> tuple:
    parameters = {"username": "username"}
    if name != "graduation_not_requested":
        parameters["course_code"] = "course_code"
    return hashable_dep(("single", name, parameters))


def _support_database(course_count: int = 2) -> dict:
    courses = {}
    days = ["Mon", "Tue", "Wed", "Thu"]
    for index in range(course_count):
        course_code = f"COURSE{index + 1}"
        courses[course_code] = {
            "prerequisites": [],
            "capacity": 3,
            "enrolled": 0,
            "credits": 3,
            "division": "lower",
            "schedule": {"days": [days[index % len(days)]], "time": "09:00-10:00"},
            "exam_schedule": f"2024-12-{10 + index:02d}T09:00",
            "restricted_to_majors": [],
        }
    return {
        "students": {
            "student": {
                "major": "Computer Science",
                "graduation_status": "not_requested",
                "completed_courses": ["PRE"],
                "enrolled_courses": [],
                "current_credits": 0,
                "completed_credits": 100,
            }
        },
        "courses": courses,
    }


def _support_verifier(perms: list[dict]):
    accepted, _prompt, verifier = UniversityTaskSequenceFilter().filtersequence_successful_enroll_course_support(
        actions=["enroll_course"] * len(perms),
        action_task_perms=perms,
        action_task_results=[1] * len(perms),
        constr_action_results=[1] * len(perms),
    )
    assert accepted
    assert verifier is not None
    return verifier


def _has_selected_enrollment_support(verifier) -> bool:
    return any(
        spec.source_filter == "UniversityTaskSequenceFilter.filtersequence_successful_enroll_course_support"
        for spec in verifier.verifier_specs
    )


def _invalidate_prerequisites(database: dict) -> None:
    for course in database["courses"].values():
        course["prerequisites"] = ["MISSING"]


def _invalidate_capacity(database: dict) -> None:
    for course in database["courses"].values():
        course["capacity"] = 0


def _invalidate_credit_limit(database: dict) -> None:
    database["students"]["student"]["current_credits"] = 17
    for course in database["courses"].values():
        course["credits"] = 2


def _invalidate_schedule(database: dict) -> None:
    database["students"]["student"]["enrolled_courses"] = ["EXISTING"]
    database["courses"]["EXISTING"] = {
        "schedule": {"days": ["Mon", "Tue", "Wed", "Thu"], "time": "09:00-10:00"},
        "exam_schedule": "2024-12-30T09:00",
    }


def _invalidate_exam(database: dict) -> None:
    database["students"]["student"]["enrolled_courses"] = ["EXISTING"]
    database["courses"]["EXISTING"] = {
        "schedule": {"days": ["Fri"], "time": "09:00-10:00"},
        "exam_schedule": "2024-12-10T09:00",
    }
    for course in database["courses"].values():
        if isinstance(course, dict) and "exam_schedule" in course:
            course["exam_schedule"] = "2024-12-10T09:00"


def _invalidate_division(database: dict) -> None:
    database["students"]["student"]["completed_credits"] = 0
    for course in database["courses"].values():
        course["division"] = "upper"


def _invalidate_major_restriction(database: dict) -> None:
    for course in database["courses"].values():
        course["restricted_to_majors"] = ["Mathematics"]


def _invalidate_completed_course(database: dict) -> None:
    database["students"]["student"]["completed_courses"] = list(database["courses"])


def _invalidate_already_enrolled_course(database: dict) -> None:
    database["students"]["student"]["enrolled_courses"] = list(database["courses"])


def _invalidate_graduation_state(database: dict) -> None:
    database["students"]["student"]["graduation_status"] = "requested"


@pytest.mark.parametrize(
    ("constraint_name", "invalidate"),
    [
        ("has_completed_prerequisites", _invalidate_prerequisites),
        ("course_has_capacity", _invalidate_capacity),
        ("credits_within_limit", _invalidate_credit_limit),
        ("no_schedule_conflict", _invalidate_schedule),
        ("no_exam_conflict", _invalidate_exam),
        ("meets_division_requirements", _invalidate_division),
        ("meets_major_restriction", _invalidate_major_restriction),
        ("course_not_completed", _invalidate_completed_course),
        ("course_enrolled_by_user", _invalidate_already_enrolled_course),
        ("graduation_not_requested", _invalidate_graduation_state),
    ],
)
def test_successful_enroll_support_only_enforces_selected_constraints(constraint_name, invalidate):
    database = _support_database()
    invalidate(database)

    assert _support_verifier([{}, {}])(database, {"max_credits_per_quarter": 18})

    expected = 0 if constraint_name == "course_enrolled_by_user" else 1
    selected = [{_enrollment_constraint(constraint_name): expected}] * 2
    assert not _support_verifier(selected)(database, {"max_credits_per_quarter": 18})


def test_successful_enroll_support_preserves_mixed_selected_constraint_feasibility():
    database = _support_database()
    database["courses"]["COURSE1"].update(
        {"prerequisites": ["PRE"], "capacity": 0, "schedule": {"days": ["Mon"], "time": "09:00-10:00"}}
    )
    database["courses"]["COURSE2"].update(
        {"prerequisites": ["MISSING"], "capacity": 1, "schedule": {"days": ["Tue"], "time": "09:00-10:00"}}
    )
    selected = [
        {_enrollment_constraint("has_completed_prerequisites"): 1},
        {
            _enrollment_constraint("course_has_capacity"): 1,
            _enrollment_constraint("no_schedule_conflict"): 1,
        },
    ]

    verifier = _support_verifier(selected)
    assert verifier(database, {"max_credits_per_quarter": 18})

    no_second_step_capacity = copy.deepcopy(database)
    no_second_step_capacity["courses"]["COURSE2"]["capacity"] = 0
    assert not verifier(no_second_step_capacity, {"max_credits_per_quarter": 18})


@pytest.mark.parametrize(
    ("constraint_name", "database"),
    [
        (
            "credits_within_limit",
            {
                **_support_database(),
                "students": {**_support_database()["students"], "student": {**_support_database()["students"]["student"], "current_credits": 12}},
                "courses": {
                    **_support_database()["courses"],
                    "COURSE1": {**_support_database()["courses"]["COURSE1"], "credits": 4},
                    "COURSE2": {**_support_database()["courses"]["COURSE2"], "credits": 4},
                },
            },
        ),
        (
            "no_schedule_conflict",
            {
                **_support_database(),
                "courses": {
                    **_support_database()["courses"],
                    "COURSE1": {**_support_database()["courses"]["COURSE1"], "schedule": {"days": ["Mon"], "time": "09:00-10:00"}},
                    "COURSE2": {**_support_database()["courses"]["COURSE2"], "schedule": {"days": ["Mon"], "time": "09:30-10:30"}},
                },
            },
        ),
        (
            "no_exam_conflict",
            {
                **_support_database(),
                "courses": {
                    **_support_database()["courses"],
                    "COURSE1": {**_support_database()["courses"]["COURSE1"], "exam_schedule": "2024-12-10T09:00"},
                    "COURSE2": {**_support_database()["courses"]["COURSE2"], "exam_schedule": "2024-12-10T09:00"},
                },
            },
        ),
    ],
)
def test_successful_enroll_support_preserves_selected_cumulative_interactions(constraint_name, database):
    selected = [{_enrollment_constraint(constraint_name): 1}] * 2

    assert not _support_verifier(selected)(database, {"max_credits_per_quarter": 18})


def test_successful_enroll_support_uses_same_selected_semantics_for_initial_and_progressive_suffixes():
    database = _support_database(course_count=3)
    _invalidate_prerequisites(database)
    actions = ["enroll_course"] * 3
    perms = [{} for _ in actions]
    results = [1] * len(actions)

    _accepted, _prompts, initial_verifier, _failed = UniversityTaskSequenceFilter().filter_task_sequence(
        actions, perms, results, results
    )
    assert initial_verifier is not None
    assert initial_verifier(database, {"max_credits_per_quarter": 18})

    _suffix_prompts, suffix_verifier = build_progressive_suffix_check(
        UniversityTaskSequenceFilter(), actions, perms, results, results, next_action_index=1
    )
    assert suffix_verifier is not None
    assert suffix_verifier(database, {"max_credits_per_quarter": 18})


class _BoundedItemsCourses(dict):
    def __init__(self, *args, max_items_calls: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.items_calls = 0
        self.max_items_calls = max_items_calls

    def items(self):
        self.items_calls += 1
        if self.items_calls > self.max_items_calls:
            raise AssertionError("selected-profile DFS exceeded the bounded failed-state search")
        return super().items()


def test_successful_enroll_support_memoizes_impossible_unconstrained_prefix_states():
    database = _support_database(course_count=8)
    for course in database["courses"].values():
        course["prerequisites"] = ["MISSING"]
    database["courses"] = _BoundedItemsCourses(database["courses"], max_items_calls=25_000)
    selected = ([{}] * 9) + [{_enrollment_constraint("has_completed_prerequisites"): 1}]

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"] * 10, selected, [1] * 10, [1] * 10
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert not verifier(database, {"max_credits_per_quarter": 18})
    assert database["courses"].items_calls <= 25_000
    assert all(course["enrolled"] == 0 for course in database["courses"].values())


def _credit_transition_database() -> dict:
    database = _support_database(course_count=1)
    database["courses"]["COURSE1"].update({"credits": 10, "capacity": 3})
    return database


def test_selected_credit_limit_1_to_0_is_supported_after_first_enroll_initially():
    selected = [
        {_enrollment_constraint("credits_within_limit"): 1},
        {_enrollment_constraint("credits_within_limit"): 0},
    ]

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course", "enroll_course"], selected, [1, 1], [1, 1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert _has_selected_enrollment_support(verifier)
    assert verifier(_credit_transition_database(), {"max_credits_per_quarter": 18})


def test_selected_credit_limit_1_to_0_is_supported_after_first_enroll_in_terminal_suffix():
    selected = [
        {},
        {_enrollment_constraint("credits_within_limit"): 1},
        {_enrollment_constraint("credits_within_limit"): 0},
    ]

    _prompts, verifier = build_progressive_suffix_check(
        UniversityTaskSequenceFilter(),
        ["view_transcript", "enroll_course", "enroll_course"],
        selected,
        [1, 1, 1],
        [1, 1, 1],
        next_action_index=1,
    )

    assert verifier is not None
    assert _has_selected_enrollment_support(verifier)
    assert verifier(_credit_transition_database(), {"max_credits_per_quarter": 18})


def _credit_recovery_after_drop_database() -> dict:
    database = _support_database(course_count=1)
    database["students"]["student"].update({"current_credits": 18, "enrolled_courses": ["EXISTING"]})
    database["courses"]["EXISTING"] = {"credits": 6}
    return database


def test_selected_credit_limit_0_to_1_is_supported_after_successful_drop():
    selected = [
        {_enrollment_constraint("credits_within_limit"): 0},
        {},
        {_enrollment_constraint("credits_within_limit"): 1},
    ]

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course", "drop_course", "enroll_course"], selected, [1, 1, 1], [1, 1, 1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert _has_selected_enrollment_support(verifier)
    assert verifier(_credit_recovery_after_drop_database(), {"max_credits_per_quarter": 18})


def test_selected_credit_limit_0_to_1_without_drop_is_rejected_by_common_support():
    selected = [
        {_enrollment_constraint("credits_within_limit"): 0},
        {_enrollment_constraint("credits_within_limit"): 1},
    ]

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course", "enroll_course"], selected, [1, 1], [1, 1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert _has_selected_enrollment_support(verifier)
    assert not verifier(_credit_recovery_after_drop_database(), {"max_credits_per_quarter": 18})


def _distinct_course_transition_database(constraint_name: str) -> dict:
    database = _support_database()
    first_course = database["courses"]["COURSE1"]
    if constraint_name == "has_completed_prerequisites":
        first_course["prerequisites"] = ["MISSING"]
    elif constraint_name == "course_has_capacity":
        first_course["capacity"] = first_course["enrolled"]
    elif constraint_name == "no_schedule_conflict":
        database["students"]["student"]["enrolled_courses"] = ["EXISTING"]
        database["courses"]["EXISTING"] = {
            "schedule": {"days": ["Mon"], "time": "09:00-10:00"},
            "exam_schedule": "2024-12-30T09:00",
        }
    elif constraint_name == "no_exam_conflict":
        database["students"]["student"]["enrolled_courses"] = ["EXISTING"]
        database["courses"]["EXISTING"] = {
            "schedule": {"days": ["Fri"], "time": "09:00-10:00"},
            "exam_schedule": "2024-12-10T09:00",
        }
    return database


@pytest.mark.parametrize(
    "constraint_name",
    [
        "has_completed_prerequisites",
        "course_has_capacity",
        "no_schedule_conflict",
        "no_exam_conflict",
    ],
)
def test_distinct_course_truth_transitions_are_admitted_initially(constraint_name):
    database = _distinct_course_transition_database(constraint_name)
    perms = [
        {_enrollment_constraint(constraint_name): 0},
        {_enrollment_constraint(constraint_name): 1},
    ]

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course", "enroll_course"], perms, [1, 1], [1, 1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert verifier(database, {"max_credits_per_quarter": 18})


@pytest.mark.parametrize(
    "constraint_name",
    [
        "has_completed_prerequisites",
        "course_has_capacity",
        "no_schedule_conflict",
        "no_exam_conflict",
    ],
)
def test_distinct_course_truth_transitions_are_admitted_in_progressive_suffixes(constraint_name):
    database = _distinct_course_transition_database(constraint_name)
    perms = [
        {},
        {_enrollment_constraint(constraint_name): 0},
        {_enrollment_constraint(constraint_name): 1},
    ]

    _prompts, verifier = build_progressive_suffix_check(
        UniversityTaskSequenceFilter(),
        ["enroll_course"] * 3,
        perms,
        [1, 1, 1],
        [1, 1, 1],
        next_action_index=1,
    )

    assert verifier is not None
    assert verifier(database, {"max_credits_per_quarter": 18})


def test_prior_successful_enroll_can_supply_later_negative_exam_conflict():
    database = _support_database()
    database["courses"]["COURSE2"]["exam_schedule"] = database["courses"]["COURSE1"]["exam_schedule"]
    perms = [
        {},
        {
            _enrollment_constraint("no_exam_conflict"): 0,
            _enrollment_constraint("course_enrolled_by_user"): 0,
        },
    ]

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course", "enroll_course"], perms, [1, 1], [1, 1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert verifier(database, {"max_credits_per_quarter": 18})


def test_initial_negative_exam_constraint_still_needs_initial_exact_support():
    database = _support_database()
    database["courses"]["COURSE2"]["exam_schedule"] = database["courses"]["COURSE1"]["exam_schedule"]
    perms = [
        {
            _enrollment_constraint("no_exam_conflict"): 0,
            _enrollment_constraint("course_enrolled_by_user"): 0,
        }
    ]

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], perms, [1], [1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert not verifier(database, {"max_credits_per_quarter": 18})

    database["students"]["student"]["enrolled_courses"] = ["COURSE1"]
    assert verifier(database, {"max_credits_per_quarter": 18})


def _duplicate_enrollment_database() -> dict:
    database = _support_database(course_count=1)
    database["students"]["student"]["enrolled_courses"] = ["COURSE1"]
    database["courses"]["COURSE1"]["enrolled"] = 1
    return database


def test_authoritative_enroll_course_accepts_duplicate_course_binding(domain_strict_factory):
    domain = domain_strict_factory("university")
    assert domain.enroll_course(username="alice", course_code="CS201")
    enrolled_before = list(domain.domain_system.data["students"]["alice"]["enrolled_courses"])
    count_before = domain.domain_system.data["courses"]["CS201"]["enrolled"]

    assert domain.enroll_course(username="alice", course_code="CS201")
    assert domain.domain_system.data["students"]["alice"]["enrolled_courses"] == [*enrolled_before, "CS201"]
    assert domain.domain_system.data["courses"]["CS201"]["enrolled"] == count_before + 1


def test_selected_already_enrolled_course_is_supported_initially():
    selected = {_enrollment_constraint("course_enrolled_by_user"): 1}

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [selected], [1], [1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert _has_selected_enrollment_support(verifier)
    assert verifier(_duplicate_enrollment_database(), {"max_credits_per_quarter": 18})


def test_selected_already_enrolled_course_is_supported_in_terminal_suffix():
    selected = {_enrollment_constraint("course_enrolled_by_user"): 1}

    _prompts, verifier = build_progressive_suffix_check(
        UniversityTaskSequenceFilter(),
        ["view_transcript", "enroll_course"],
        [{}, selected],
        [1, 1],
        [1, 1],
        next_action_index=1,
    )

    assert verifier is not None
    assert _has_selected_enrollment_support(verifier)
    assert verifier(_duplicate_enrollment_database(), {"max_credits_per_quarter": 18})


def test_negative_exam_only_profile_can_reuse_its_sole_enrolled_collision_initially():
    selected = {_enrollment_constraint("no_exam_conflict"): 0}

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [selected], [1], [1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert _has_selected_enrollment_support(verifier)
    assert verifier(_duplicate_enrollment_database(), {"max_credits_per_quarter": 18})


def test_negative_exam_only_profile_can_reuse_its_sole_enrolled_collision_in_terminal_suffix():
    selected = {_enrollment_constraint("no_exam_conflict"): 0}

    _prompts, verifier = build_progressive_suffix_check(
        UniversityTaskSequenceFilter(),
        ["view_transcript", "enroll_course"],
        [{}, selected],
        [1, 1],
        [1, 1],
        next_action_index=1,
    )

    assert verifier is not None
    assert _has_selected_enrollment_support(verifier)
    assert verifier(_duplicate_enrollment_database(), {"max_credits_per_quarter": 18})


def _equivalent_iso_exam_conflict_database() -> dict:
    database = _support_database(course_count=1)
    database["students"]["student"]["enrolled_courses"] = ["EXISTING"]
    database["courses"]["EXISTING"] = {
        "schedule": {"days": ["Tue"], "time": "09:00-10:00"},
        "exam_schedule": "2024-12-14T11:00",
    }
    database["courses"]["COURSE1"]["exam_schedule"] = "2024-12-14T11:00:00"
    return database


def test_equivalent_iso_exam_conflict_is_accepted_initially():
    selected = {
        _enrollment_constraint("no_exam_conflict"): 0,
        _enrollment_constraint("course_enrolled_by_user"): 0,
    }

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [selected], [1], [1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert verifier(_equivalent_iso_exam_conflict_database(), {"max_credits_per_quarter": 18})


def test_equivalent_iso_exam_conflict_is_accepted_in_terminal_suffix():
    selected = {
        _enrollment_constraint("no_exam_conflict"): 0,
        _enrollment_constraint("course_enrolled_by_user"): 0,
    }

    _prompts, verifier = build_progressive_suffix_check(
        UniversityTaskSequenceFilter(),
        ["view_transcript", "enroll_course"],
        [{}, selected],
        [1, 1],
        [1, 1],
        next_action_index=1,
    )

    assert verifier is not None
    assert verifier(_equivalent_iso_exam_conflict_database(), {"max_credits_per_quarter": 18})


def test_selected_capacity_enroll_drop_enroll_reuses_seat_initially_and_in_suffixes():
    database = _support_database(course_count=1)
    database["courses"]["COURSE1"]["capacity"] = 1
    capacity_selected = {_enrollment_constraint("course_has_capacity"): 1}

    accepted, _prompts, initial_verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course", "drop_course", "enroll_course"],
        [capacity_selected, {}, capacity_selected],
        [1, 1, 1],
        [1, 1, 1],
    )

    assert accepted
    assert not failed
    assert initial_verifier is not None
    assert initial_verifier(database, {"max_credits_per_quarter": 18})

    _prompts, suffix_verifier = build_progressive_suffix_check(
        UniversityTaskSequenceFilter(),
        ["view_transcript", "enroll_course", "drop_course", "enroll_course"],
        [{}, capacity_selected, {}, capacity_selected],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        next_action_index=1,
    )

    assert suffix_verifier is not None
    assert suffix_verifier(database, {"max_credits_per_quarter": 18})


def test_selected_capacity_enrolls_without_drop_still_require_concurrent_seats():
    database = _support_database(course_count=1)
    database["courses"]["COURSE1"]["capacity"] = 1
    capacity_selected = {_enrollment_constraint("course_has_capacity"): 1}

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course", "enroll_course"],
        [capacity_selected, capacity_selected],
        [1, 1],
        [1, 1],
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert not verifier(database, {"max_credits_per_quarter": 18})


def _initially_full_enrolled_capacity_course_database() -> dict:
    database = _support_database(course_count=1)
    database["courses"]["COURSE1"].update({"capacity": 1, "enrolled": 1})
    database["students"]["student"].update({"enrolled_courses": ["COURSE1"], "current_credits": 3})
    return database


def test_leading_drop_restores_capacity_for_selected_enroll_initially():
    database = _initially_full_enrolled_capacity_course_database()
    capacity_selected = {_enrollment_constraint("course_has_capacity"): 1}

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["drop_course", "enroll_course"], [{}, capacity_selected], [1, 1], [1, 1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert verifier(database, {"max_credits_per_quarter": 18})


def test_leading_drop_restores_capacity_for_selected_enroll_in_progressive_suffixes():
    database = _initially_full_enrolled_capacity_course_database()
    capacity_selected = {_enrollment_constraint("course_has_capacity"): 1}

    _prompts, verifier = build_progressive_suffix_check(
        UniversityTaskSequenceFilter(),
        ["view_transcript", "drop_course", "enroll_course"],
        [{}, {}, capacity_selected],
        [1, 1, 1],
        [1, 1, 1],
        next_action_index=1,
    )

    assert verifier is not None
    assert verifier(database, {"max_credits_per_quarter": 18})


def test_leading_drop_without_initial_enrollment_remains_unsupported():
    database = _support_database(course_count=1)
    database["courses"]["COURSE1"].update({"capacity": 1, "enrolled": 1})
    capacity_selected = {_enrollment_constraint("course_has_capacity"): 1}

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["drop_course", "enroll_course"], [{}, capacity_selected], [1, 1], [1, 1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert not verifier(database, {"max_credits_per_quarter": 18})


@pytest.mark.parametrize(
    ("constraint_name", "invalidate"),
    [
        ("course_has_capacity", _invalidate_capacity),
        ("graduation_not_requested", _invalidate_graduation_state),
    ],
)
def test_initial_enroll_filters_only_require_capacity_and_graduation_when_selected(constraint_name, invalidate):
    database = _support_database()
    invalidate(database)
    actions = ["enroll_course", "enroll_course"]
    results = [1, 1]

    _accepted, _prompts, verifier, _failed = UniversityTaskSequenceFilter().filter_task_sequence(
        actions, [{}, {}], results, results
    )
    assert verifier is not None
    assert verifier(database, {"max_credits_per_quarter": 18})

    selected = [{_enrollment_constraint(constraint_name): 1}] * 2
    _accepted, _prompts, verifier, _failed = UniversityTaskSequenceFilter().filter_task_sequence(
        actions, selected, results, results
    )
    assert verifier is not None
    assert not verifier(database, {"max_credits_per_quarter": 18})


def _single_unmet_prerequisite_database() -> dict:
    database = _support_database(course_count=1)
    database["courses"]["COURSE1"]["prerequisites"] = ["MISSING"]
    return database


def test_single_selected_prerequisite_is_enforced_initially_and_in_terminal_suffix():
    selected = {_enrollment_constraint("has_completed_prerequisites"): 1}

    accepted, _prompts, initial_verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [selected], [1], [1]
    )

    assert accepted
    assert not failed
    assert initial_verifier is not None
    assert _has_selected_enrollment_support(initial_verifier)
    assert not initial_verifier(_single_unmet_prerequisite_database(), {"max_credits_per_quarter": 18})

    _prompts, suffix_verifier = build_progressive_suffix_check(
        UniversityTaskSequenceFilter(),
        ["view_transcript", "enroll_course"],
        [{}, selected],
        [1, 1],
        [1, 1],
        next_action_index=1,
    )

    assert suffix_verifier is not None
    assert _has_selected_enrollment_support(suffix_verifier)
    assert not suffix_verifier(_single_unmet_prerequisite_database(), {"max_credits_per_quarter": 18})


def _noncanonical_graduation_status_database() -> dict:
    database = _support_database(course_count=1)
    database["students"]["student"]["graduation_status"] = "NOT_REQUESTED"
    return database


@pytest.mark.parametrize(("expected", "supported"), [(1, False), (0, True)])
def test_selected_graduation_status_requires_exact_match_initially(expected, supported):
    selected = {_enrollment_constraint("graduation_not_requested"): expected}

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [selected], [1], [1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert _has_selected_enrollment_support(verifier)
    assert verifier(_noncanonical_graduation_status_database(), {"max_credits_per_quarter": 18}) is supported


@pytest.mark.parametrize(("expected", "supported"), [(1, False), (0, True)])
def test_selected_graduation_status_requires_exact_match_in_terminal_suffix(expected, supported):
    selected = {_enrollment_constraint("graduation_not_requested"): expected}

    _prompts, verifier = build_progressive_suffix_check(
        UniversityTaskSequenceFilter(),
        ["view_transcript", "enroll_course"],
        [{}, selected],
        [1, 1],
        [1, 1],
        next_action_index=1,
    )

    assert verifier is not None
    assert _has_selected_enrollment_support(verifier)
    assert verifier(_noncanonical_graduation_status_database(), {"max_credits_per_quarter": 18}) is supported


def test_graduation_not_requested_guard_requires_exact_status():
    sequence_filter = UniversityTaskSequenceFilter()
    assert not sequence_filter.verifysequence_exists_student_with_graduation_not_requested(
        _noncanonical_graduation_status_database()
    )
    assert sequence_filter.verifysequence_exists_student_with_graduation_not_requested(
        _support_database(course_count=1)
    )


@pytest.mark.parametrize(
    ("constraint_name", "invalidate"),
    [
        ("has_completed_prerequisites", _invalidate_prerequisites),
        ("no_schedule_conflict", _invalidate_schedule),
        ("no_exam_conflict", _invalidate_exam),
        ("meets_division_requirements", _invalidate_division),
        ("meets_major_restriction", _invalidate_major_restriction),
        ("course_not_completed", _invalidate_completed_course),
        ("graduation_not_requested", _invalidate_graduation_state),
    ],
)
def test_single_selected_enrollment_constraints_preserve_positive_and_negative_semantics(
    constraint_name,
    invalidate,
):
    rejected_database = _support_database()
    invalidate(rejected_database)

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [{_enrollment_constraint(constraint_name): 1}], [1], [1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert _has_selected_enrollment_support(verifier)
    assert not verifier(rejected_database, {"max_credits_per_quarter": 18})

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [{_enrollment_constraint(constraint_name): 0}], [1], [1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert _has_selected_enrollment_support(verifier)
    assert verifier(rejected_database, {"max_credits_per_quarter": 18})


def test_single_selected_not_currently_enrolled_constraint_is_enforced():
    database = _support_database()
    _invalidate_already_enrolled_course(database)

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [{_enrollment_constraint("course_enrolled_by_user"): 0}], [1], [1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert _has_selected_enrollment_support(verifier)
    assert not verifier(database, {"max_credits_per_quarter": 18})


def _malformed_unselected_enrollment_database() -> dict:
    database = _support_database(course_count=1)
    database["students"]["student"].update(
        {
            "graduation_status": {"status": "malformed"},
            "completed_courses": "malformed",
            "enrolled_courses": "malformed",
            "current_credits": "malformed",
            "completed_credits": "malformed",
            "major": {"major": "malformed"},
        }
    )
    database["courses"]["COURSE1"].update(
        {
            "prerequisites": {"prerequisite": "malformed"},
            "capacity": "malformed",
            "enrolled": "malformed",
            "credits": "malformed",
            "division": "upper",
            "restricted_to_majors": {"major": "malformed"},
            "schedule": "malformed",
            "exam_schedule": "malformed",
        }
    )
    return database


def test_unselected_malformed_enrollment_fields_are_ignored_initially_and_in_suffixes():
    accepted, _prompts, initial_verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [{}], [1], [1]
    )

    assert accepted
    assert not failed
    assert initial_verifier is not None
    assert initial_verifier(_malformed_unselected_enrollment_database(), {"max_credits_per_quarter": 18})

    _prompts, suffix_verifier = build_progressive_suffix_check(
        UniversityTaskSequenceFilter(),
        ["view_transcript", "enroll_course"],
        [{}, {}],
        [1, 1],
        [1, 1],
        next_action_index=1,
    )

    assert suffix_verifier is not None
    assert suffix_verifier(_malformed_unselected_enrollment_database(), {"max_credits_per_quarter": 18})


@pytest.mark.parametrize(
    ("constraint_name", "configure"),
    [
        ("has_completed_prerequisites", lambda database: database["courses"]["COURSE1"].update({"prerequisites": 1})),
        ("course_has_capacity", lambda database: database["courses"]["COURSE1"].update({"capacity": "bad", "enrolled": "bad"})),
        ("credits_within_limit", lambda database: database["students"]["student"].update({"current_credits": "bad"})),
        ("meets_division_requirements", lambda database: (
            database["students"]["student"].update({"completed_credits": "bad"}),
            database["courses"]["COURSE1"].update({"division": "upper"}),
        )),
        ("meets_major_restriction", lambda database: database["courses"]["COURSE1"].update({"restricted_to_majors": 1})),
        ("course_not_completed", lambda database: database["students"]["student"].update({"completed_courses": 1})),
        ("graduation_not_requested", lambda database: database["students"]["student"].update({"graduation_status": []})),
    ],
)
def test_selected_malformed_enrollment_fields_fail_closed_with_negative_controls(
    constraint_name,
    configure,
):
    database = _support_database(course_count=1)
    configure(database)

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [{_enrollment_constraint(constraint_name): 1}], [1], [1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert not verifier(database, {"max_credits_per_quarter": 18})

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [{_enrollment_constraint(constraint_name): 0}], [1], [1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert verifier(database, {"max_credits_per_quarter": 18})


def test_selected_non_list_enrollment_container_is_unavailable_for_not_enrolled_expectation():
    database = _support_database(course_count=1)
    database["students"]["student"]["enrolled_courses"] = "malformed"

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [{_enrollment_constraint("course_enrolled_by_user"): 0}], [1], [1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert not verifier(database, {"max_credits_per_quarter": 18})


def _set_required_field_unavailable(
    database: dict,
    record_type: str,
    field_name: str,
    unavailable_kind: str,
) -> None:
    record = (
        database["students"]["student"]
        if record_type == "student"
        else database["courses"]["COURSE1"]
    )
    if unavailable_kind == "missing":
        record.pop(field_name)
    else:
        record[field_name] = None


_REVIEWED_UNAVAILABLE_FIELDS = [
    ("credits_within_limit", "course", "credits"),
    ("has_completed_prerequisites", "course", "prerequisites"),
    ("meets_division_requirements", "course", "division"),
    ("course_not_completed", "student", "completed_courses"),
    ("course_enrolled_by_user", "student", "enrolled_courses"),
]


@pytest.mark.parametrize(("constraint_name", "record_type", "field_name"), _REVIEWED_UNAVAILABLE_FIELDS)
@pytest.mark.parametrize("unavailable_kind", ["missing", "none"])
@pytest.mark.parametrize("expected", [1, 0])
def test_selected_missing_or_none_required_fields_fail_closed_initially(
    constraint_name,
    record_type,
    field_name,
    unavailable_kind,
    expected,
):
    database = _support_database(course_count=1)
    _set_required_field_unavailable(database, record_type, field_name, unavailable_kind)
    selected = {_enrollment_constraint(constraint_name): expected}

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [selected], [1], [1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert _has_selected_enrollment_support(verifier)
    assert not verifier(database, {"max_credits_per_quarter": 18})


@pytest.mark.parametrize(("constraint_name", "record_type", "field_name"), _REVIEWED_UNAVAILABLE_FIELDS)
@pytest.mark.parametrize("unavailable_kind", ["missing", "none"])
@pytest.mark.parametrize("expected", [1, 0])
def test_selected_missing_or_none_required_fields_fail_closed_in_terminal_suffix(
    constraint_name,
    record_type,
    field_name,
    unavailable_kind,
    expected,
):
    database = _support_database(course_count=1)
    _set_required_field_unavailable(database, record_type, field_name, unavailable_kind)
    selected = {_enrollment_constraint(constraint_name): expected}

    _prompts, verifier = build_progressive_suffix_check(
        UniversityTaskSequenceFilter(),
        ["view_transcript", "enroll_course"],
        [{}, selected],
        [1, 1],
        [1, 1],
        next_action_index=1,
    )

    assert verifier is not None
    assert _has_selected_enrollment_support(verifier)
    assert not verifier(database, {"max_credits_per_quarter": 18})


_ADJACENT_UNAVAILABLE_FIELDS = [
    ("graduation_not_requested", "student", "graduation_status", None),
    ("course_has_capacity", "course", "capacity", None),
    ("course_has_capacity", "course", "enrolled", None),
    ("credits_within_limit", "student", "current_credits", None),
    ("meets_division_requirements", "student", "completed_credits", "upper"),
    ("meets_major_restriction", "student", "major", None),
]


@pytest.mark.parametrize(
    ("constraint_name", "record_type", "field_name", "division"),
    _ADJACENT_UNAVAILABLE_FIELDS,
)
@pytest.mark.parametrize("unavailable_kind", ["missing", "none"])
@pytest.mark.parametrize("expected", [1, 0])
def test_selected_adjacent_missing_or_none_fields_fail_closed(
    constraint_name,
    record_type,
    field_name,
    division,
    unavailable_kind,
    expected,
):
    database = _support_database(course_count=1)
    if division is not None:
        database["courses"]["COURSE1"]["division"] = division
    _set_required_field_unavailable(database, record_type, field_name, unavailable_kind)
    selected = {_enrollment_constraint(constraint_name): expected}

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [selected], [1], [1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert _has_selected_enrollment_support(verifier)
    assert not verifier(database, {"max_credits_per_quarter": 18})


def test_selected_lower_division_short_circuits_missing_completed_credits():
    database = _support_database(course_count=1)
    database["students"]["student"].pop("completed_credits")
    selected = {_enrollment_constraint("meets_division_requirements"): 1}

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [selected], [1], [1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert verifier(database, {"max_credits_per_quarter": 18})


@pytest.mark.parametrize("expected", [1, 0])
def test_selected_explicit_none_major_restriction_is_unavailable_initially(expected):
    database = _support_database(course_count=1)
    database["courses"]["COURSE1"]["restricted_to_majors"] = None
    selected = {_enrollment_constraint("meets_major_restriction"): expected}

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [selected], [1], [1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert not verifier(database, {"max_credits_per_quarter": 18})


@pytest.mark.parametrize("expected", [1, 0])
def test_selected_explicit_none_major_restriction_is_unavailable_in_terminal_suffix(expected):
    database = _support_database(course_count=1)
    database["courses"]["COURSE1"]["restricted_to_majors"] = None
    selected = {_enrollment_constraint("meets_major_restriction"): expected}

    _prompts, verifier = build_progressive_suffix_check(
        UniversityTaskSequenceFilter(),
        ["view_transcript", "enroll_course"],
        [{}, selected],
        [1, 1],
        [1, 1],
        next_action_index=1,
    )

    assert verifier is not None
    assert not verifier(database, {"max_credits_per_quarter": 18})


@pytest.mark.parametrize(
    ("restricted_to_majors", "expected"),
    [
        (None, False),
        (["Computer Science"], True),
        (("Computer Science",), True),
        ({"Mathematics"}, False),
    ],
)
def test_selected_major_restriction_preserves_missing_default_and_exact_container_membership(
    restricted_to_majors,
    expected,
):
    database = _support_database(course_count=1)
    if restricted_to_majors is None:
        database["courses"]["COURSE1"].pop("restricted_to_majors")
    else:
        database["courses"]["COURSE1"]["restricted_to_majors"] = restricted_to_majors
    selected = {_enrollment_constraint("meets_major_restriction"): expected}

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [selected], [1], [1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert verifier(database, {"max_credits_per_quarter": 18})


@pytest.mark.parametrize("expected", [1, 0])
def test_selected_matching_string_enrollment_container_is_unavailable_initially(expected):
    database = _support_database(course_count=1)
    database["students"]["student"]["enrolled_courses"] = "COURSE1"
    selected = {_enrollment_constraint("course_enrolled_by_user"): expected}

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [selected], [1], [1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert not verifier(database, {"max_credits_per_quarter": 18})


@pytest.mark.parametrize("expected", [1, 0])
def test_selected_matching_string_enrollment_container_is_unavailable_in_terminal_suffix(expected):
    database = _support_database(course_count=1)
    database["students"]["student"]["enrolled_courses"] = "COURSE1"
    selected = {_enrollment_constraint("course_enrolled_by_user"): expected}

    _prompts, verifier = build_progressive_suffix_check(
        UniversityTaskSequenceFilter(),
        ["view_transcript", "enroll_course"],
        [{}, selected],
        [1, 1],
        [1, 1],
        next_action_index=1,
    )

    assert verifier is not None
    assert not verifier(database, {"max_credits_per_quarter": 18})


@pytest.mark.parametrize("constraint_name", ["no_schedule_conflict", "no_exam_conflict"])
@pytest.mark.parametrize("unavailable_kind", ["missing", "none"])
@pytest.mark.parametrize("expected", [1, 0])
def test_selected_schedule_and_exam_reject_unavailable_enrollments_initially(
    constraint_name,
    unavailable_kind,
    expected,
):
    database = _support_database(course_count=1)
    _set_required_field_unavailable(database, "student", "enrolled_courses", unavailable_kind)
    selected = {_enrollment_constraint(constraint_name): expected}

    accepted, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [selected], [1], [1]
    )

    assert accepted
    assert not failed
    assert verifier is not None
    assert _has_selected_enrollment_support(verifier)
    assert not verifier(database, {"max_credits_per_quarter": 18})


@pytest.mark.parametrize("constraint_name", ["no_schedule_conflict", "no_exam_conflict"])
@pytest.mark.parametrize("unavailable_kind", ["missing", "none"])
@pytest.mark.parametrize("expected", [1, 0])
def test_selected_schedule_and_exam_reject_unavailable_enrollments_in_terminal_suffix(
    constraint_name,
    unavailable_kind,
    expected,
):
    database = _support_database(course_count=1)
    _set_required_field_unavailable(database, "student", "enrolled_courses", unavailable_kind)
    selected = {_enrollment_constraint(constraint_name): expected}

    _prompts, verifier = build_progressive_suffix_check(
        UniversityTaskSequenceFilter(),
        ["view_transcript", "enroll_course"],
        [{}, selected],
        [1, 1],
        [1, 1],
        next_action_index=1,
    )

    assert verifier is not None
    assert _has_selected_enrollment_support(verifier)
    assert not verifier(database, {"max_credits_per_quarter": 18})


def test_explicit_empty_enrollments_preserve_schedule_short_circuit_and_exam_candidate_check():
    schedule_database = _support_database(course_count=1)
    schedule_database["students"]["student"]["enrolled_courses"] = []
    schedule_database["courses"]["COURSE1"].pop("schedule")
    schedule_selected = {_enrollment_constraint("no_schedule_conflict"): 1}
    _accepted, _prompts, schedule_verifier, _failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [schedule_selected], [1], [1]
    )
    assert schedule_verifier is not None
    assert schedule_verifier(schedule_database, {"max_credits_per_quarter": 18})

    exam_database = _support_database(course_count=1)
    exam_database["students"]["student"]["enrolled_courses"] = []
    exam_database["courses"]["COURSE1"].pop("exam_schedule")
    exam_selected = {_enrollment_constraint("no_exam_conflict"): 1}
    _accepted, _prompts, exam_verifier, _failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course"], [exam_selected], [1], [1]
    )
    assert exam_verifier is not None
    assert not exam_verifier(exam_database, {"max_credits_per_quarter": 18})


def _progressive_single_enroll_result(
    action_task_perm: dict,
    database: dict,
    dep_params: dict | None = None,
):
    return UniversityTaskSequenceFilter().filter_task_single(
        action="enroll_course",
        action_task_perm=action_task_perm,
        action_task_result=True,
        constr_action_result=True,
        database=database,
        dep_params=dep_params or {"max_credits_per_quarter": 18},
        list_user_known=[],
    )


def test_progressive_single_enroll_only_checks_selected_capacity_and_credits():
    full_and_at_credit_limit = _support_database()
    full_and_at_credit_limit["students"]["student"]["current_credits"] = 18
    for course in full_and_at_credit_limit["courses"].values():
        course["capacity"] = course["enrolled"]

    accepted, prompts, failed = _progressive_single_enroll_result({}, full_and_at_credit_limit)
    assert accepted
    assert not prompts
    assert not failed

    capacity_selected = {_enrollment_constraint("course_has_capacity"): 1}
    accepted, _prompts, failed = _progressive_single_enroll_result(capacity_selected, full_and_at_credit_limit)
    assert not accepted
    assert failed == ["UniversityTaskSequenceFilter.filtersingle_enrollcourse_credit_headroom"]

    capacity_negative = {_enrollment_constraint("course_has_capacity"): 0}
    accepted, _prompts, failed = _progressive_single_enroll_result(capacity_negative, full_and_at_credit_limit)
    assert accepted
    assert not failed

    credit_limited = _support_database()
    credit_limited["students"]["student"]["current_credits"] = 18
    credit_selected = {_enrollment_constraint("credits_within_limit"): 1}
    accepted, _prompts, failed = _progressive_single_enroll_result(credit_selected, credit_limited)
    assert not accepted
    assert failed == ["UniversityTaskSequenceFilter.filtersingle_enrollcourse_credit_headroom"]

    credit_negative = {_enrollment_constraint("credits_within_limit"): 0}
    accepted, _prompts, failed = _progressive_single_enroll_result(credit_negative, credit_limited)
    assert accepted
    assert not failed


def test_progressive_single_enroll_uses_canonical_quarter_credit_limit():
    database = _support_database()
    database["students"]["student"]["current_credits"] = 17
    for course in database["courses"].values():
        course["credits"] = 2

    accepted, prompts, failed = _progressive_single_enroll_result(
        {_enrollment_constraint("credits_within_limit"): 1},
        database,
        {"max_credits_per_quarter": 20},
    )

    assert accepted
    assert not prompts
    assert not failed


@pytest.mark.parametrize("course_credits", [0, -1])
def test_progressive_single_selected_credit_supports_nonpositive_authoritative_credits(course_credits):
    database = _support_database(course_count=1)
    database["students"]["student"]["current_credits"] = 18
    database["courses"]["COURSE1"]["credits"] = course_credits

    accepted, prompts, failed = _progressive_single_enroll_result(
        {_enrollment_constraint("credits_within_limit"): 1}, database
    )

    assert 18 + course_credits <= 18
    assert accepted
    assert not prompts
    assert not failed


def test_progressive_single_combined_capacity_and_credit_still_requires_available_capacity():
    selected = {
        _enrollment_constraint("course_has_capacity"): 1,
        _enrollment_constraint("credits_within_limit"): 1,
    }
    unavailable_capacity = _support_database(course_count=1)
    unavailable_capacity["students"]["student"]["current_credits"] = 18
    unavailable_capacity["courses"]["COURSE1"].update({"credits": 0, "capacity": 1, "enrolled": 1})

    accepted, _prompts, failed = _progressive_single_enroll_result(selected, unavailable_capacity)
    assert not accepted
    assert failed == ["UniversityTaskSequenceFilter.filtersingle_enrollcourse_credit_headroom"]

    available_capacity = _support_database(course_count=1)
    available_capacity["students"]["student"]["current_credits"] = 18
    available_capacity["courses"]["COURSE1"].update({"credits": 0, "capacity": 1, "enrolled": 0})

    accepted, prompts, failed = _progressive_single_enroll_result(selected, available_capacity)
    assert accepted
    assert not prompts
    assert not failed


_SINGLE_ENROLL_UNAVAILABLE_FIELDS = [
    ("course_has_capacity", "course", "capacity"),
    ("course_has_capacity", "course", "enrolled"),
    ("credits_within_limit", "course", "credits"),
    ("credits_within_limit", "student", "current_credits"),
]


@pytest.mark.parametrize(("constraint_name", "record_type", "field_name"), _SINGLE_ENROLL_UNAVAILABLE_FIELDS)
@pytest.mark.parametrize("unavailable_kind", ["missing", "none"])
def test_progressive_single_selected_positive_capacity_and_credit_reject_unavailable_fields(
    constraint_name,
    record_type,
    field_name,
    unavailable_kind,
):
    database = _support_database(course_count=1)
    _set_required_field_unavailable(database, record_type, field_name, unavailable_kind)

    accepted, _prompts, failed = _progressive_single_enroll_result(
        {_enrollment_constraint(constraint_name): 1}, database
    )

    assert not accepted
    assert failed == ["UniversityTaskSequenceFilter.filtersingle_enrollcourse_credit_headroom"]


@pytest.mark.parametrize(("constraint_name", "record_type", "field_name"), _SINGLE_ENROLL_UNAVAILABLE_FIELDS)
@pytest.mark.parametrize("unavailable_kind", ["missing", "none"])
def test_progressive_single_unselected_and_negative_capacity_and_credit_stay_lazy_for_unavailable_fields(
    constraint_name,
    record_type,
    field_name,
    unavailable_kind,
):
    database = _support_database(course_count=1)
    _set_required_field_unavailable(database, record_type, field_name, unavailable_kind)

    for action_task_perm in ({}, {_enrollment_constraint(constraint_name): 0}):
        accepted, prompts, failed = _progressive_single_enroll_result(action_task_perm, database)
        assert accepted
        assert not prompts
        assert not failed


def test_initial_and_progressive_suffix_enrolls_allow_course_reuse_without_selected_constraints():
    database = _support_database(course_count=1)

    initial_actions = ["enroll_course", "enroll_course"]
    _accepted, _prompts, initial_verifier, _failed = UniversityTaskSequenceFilter().filter_task_sequence(
        initial_actions, [{}, {}], [1, 1], [1, 1]
    )
    assert initial_verifier is not None
    assert initial_verifier(database, {"max_credits_per_quarter": 18})

    suffix_actions = ["enroll_course", "enroll_course", "enroll_course"]
    _suffix_prompts, suffix_verifier = build_progressive_suffix_check(
        UniversityTaskSequenceFilter(),
        suffix_actions,
        [{}, {}, {}],
        [1, 1, 1],
        [1, 1, 1],
        next_action_index=1,
    )
    assert suffix_verifier is not None
    assert suffix_verifier(database, {"max_credits_per_quarter": 18})


def test_successful_enroll_support_allows_reuse_when_selected_capacity_remains_available():
    database = _support_database(course_count=1)
    database["courses"]["COURSE1"]["capacity"] = 2

    selected = [{_enrollment_constraint("course_has_capacity"): 1}] * 2

    assert _support_verifier(selected)(database, {"max_credits_per_quarter": 18})


@pytest.mark.parametrize(
    ("constraint_name", "expected", "configure"),
    [
        ("course_enrolled_by_user", 0, lambda database: None),
        ("course_has_capacity", 1, lambda database: database["courses"]["COURSE1"].update({"capacity": 1})),
        ("no_schedule_conflict", 1, lambda database: None),
        ("no_exam_conflict", 1, lambda database: None),
    ],
)
def test_successful_enroll_support_rejects_reuse_when_selected_state_makes_it_invalid(
    constraint_name,
    expected,
    configure,
):
    database = _support_database(course_count=1)
    configure(database)

    selected = [{_enrollment_constraint(constraint_name): expected}] * 2

    assert not _support_verifier(selected)(database, {"max_credits_per_quarter": 18})


@pytest.mark.parametrize(
    ("constraint_name", "expected", "accepted"),
    [
        ("no_schedule_conflict", 1, False),
        ("no_exam_conflict", 1, False),
        ("no_schedule_conflict", 0, True),
        ("no_exam_conflict", 0, True),
    ],
)
def test_successful_enroll_support_evaluates_dangling_enrollment_for_selected_conflicts(
    constraint_name,
    expected,
    accepted,
):
    database = _support_database()
    database["students"]["student"]["enrolled_courses"] = ["MISSING"]

    selected = [{_enrollment_constraint(constraint_name): expected}] * 2

    assert _support_verifier(selected)(database, {"max_credits_per_quarter": 18}) is accepted


def _disjoint_malformed_candidate_schedule_time_database(malformed_time: str | None) -> dict:
    database = _support_database(course_count=1)
    database["students"]["student"]["enrolled_courses"] = ["EXISTING"]
    database["courses"]["EXISTING"] = {
        "schedule": {"days": ["Tue"], "time": "09:00-10:00"},
        "exam_schedule": "2024-12-30T09:00",
    }
    candidate_schedule = database["courses"]["COURSE1"]["schedule"]
    if malformed_time is None:
        candidate_schedule.pop("time")
    else:
        candidate_schedule["time"] = malformed_time
    return database


@pytest.mark.parametrize("malformed_time", [None, "not-a-time"])
@pytest.mark.parametrize(("expected", "accepted"), [(1, True), (0, False)])
def test_disjoint_schedule_days_skip_malformed_candidate_time_initially(
    malformed_time,
    expected,
    accepted,
):
    database = _disjoint_malformed_candidate_schedule_time_database(malformed_time)
    perms = [
        {
            _enrollment_constraint("no_schedule_conflict"): expected,
            _enrollment_constraint("course_enrolled_by_user"): 0,
        },
        {},
    ]

    passed, _prompts, verifier, failed = UniversityTaskSequenceFilter().filter_task_sequence(
        ["enroll_course", "enroll_course"], perms, [1, 1], [1, 1]
    )

    assert passed
    assert not failed
    assert verifier is not None
    assert verifier(database, {"max_credits_per_quarter": 18}) is accepted


@pytest.mark.parametrize("malformed_time", [None, "not-a-time"])
@pytest.mark.parametrize(("expected", "accepted"), [(1, True), (0, False)])
def test_disjoint_schedule_days_skip_malformed_candidate_time_in_progressive_suffixes(
    malformed_time,
    expected,
    accepted,
):
    database = _disjoint_malformed_candidate_schedule_time_database(malformed_time)
    perms = [
        {},
        {
            _enrollment_constraint("no_schedule_conflict"): expected,
            _enrollment_constraint("course_enrolled_by_user"): 0,
        },
        {},
    ]

    _prompts, verifier = build_progressive_suffix_check(
        UniversityTaskSequenceFilter(),
        ["enroll_course"] * 3,
        perms,
        [1, 1, 1],
        [1, 1, 1],
        next_action_index=1,
    )

    assert verifier is not None
    assert verifier(database, {"max_credits_per_quarter": 18}) is accepted


@pytest.mark.parametrize(
    ("constraint_name", "malformed_location"),
    [
        ("no_schedule_conflict", "candidate"),
        ("no_schedule_conflict", "initial_enrollment"),
        ("no_exam_conflict", "candidate"),
        ("no_exam_conflict", "initial_enrollment"),
    ],
)
@pytest.mark.parametrize(("expected", "accepted"), [(1, False), (0, True)])
def test_successful_enroll_support_evaluates_malformed_selected_conflict_fields(
    constraint_name,
    malformed_location,
    expected,
    accepted,
):
    database = _support_database(course_count=2)
    field_name = "schedule" if constraint_name == "no_schedule_conflict" else "exam_schedule"
    malformed_value = None if malformed_location == "candidate" else "not-a-valid-value"

    if malformed_location == "candidate":
        database["courses"]["COURSE2"].pop(field_name)
    else:
        existing_schedule_days = ["Mon", "Tue"] if constraint_name == "no_schedule_conflict" else ["Fri"]
        database["students"]["student"]["enrolled_courses"] = ["EXISTING"]
        database["courses"]["EXISTING"] = {
            "schedule": {"days": existing_schedule_days, "time": "09:00-10:00"},
            "exam_schedule": "2024-12-20T09:00",
        }
        if field_name == "schedule":
            database["courses"]["EXISTING"][field_name] = {
                "days": existing_schedule_days,
                "time": malformed_value,
            }
        else:
            database["courses"]["EXISTING"][field_name] = malformed_value

    selected = [
        {},
        {
            _enrollment_constraint(constraint_name): expected,
            _enrollment_constraint("course_enrolled_by_user"): 0,
        },
    ]

    assert _support_verifier(selected)(database, {"max_credits_per_quarter": 18}) is accepted


@pytest.mark.parametrize(("expected", "accepted"), [(1, True), (0, False)])
def test_successful_enroll_support_short_circuits_malformed_schedule_without_existing_courses(
    expected,
    accepted,
):
    database = _support_database(course_count=1)
    database["courses"]["COURSE1"].pop("schedule")

    selected = [{_enrollment_constraint("no_schedule_conflict"): expected}, {}]

    assert _support_verifier(selected)(database, {"max_credits_per_quarter": 18}) is accepted


def test_not_prefixed_enrollment_legacy_helpers_preserve_only_sound_public_static_filters():
    filt = UniversityTaskSequenceFilter()
    enrolled = {_enrollment_constraint("not course_enrolled_by_user"): 0}
    enrolled_with_schedule = {
        **enrolled,
        _enrollment_constraint("not no_schedule_conflict"): 0,
    }
    enrolled_with_exam = {
        **enrolled,
        _enrollment_constraint("not no_exam_conflict"): 0,
    }

    accepted, _prompt, _verifier = filt.filtersequence_successful_enroll_requires_not_currently_enrolled(
        ["enroll_course"], [enrolled], [1], [1]
    )
    assert not accepted
    accepted, _prompt, _verifier = filt.filtersequence_enrolled_course_cannot_be_schedule_conflict_free(
        [enrolled_with_schedule], [1]
    )
    assert not accepted
    accepted, _prompt, _verifier = filt.filtersequence_enrolled_course_cannot_be_exam_conflict_free(
        [enrolled_with_exam], [1]
    )
    assert not accepted

    for action_task_perm, expected in (
        (enrolled, True),
        (enrolled_with_schedule, False),
        (enrolled_with_exam, False),
    ):
        accepted, _prompts, _verifier, failed = filt.filter_task_sequence(
            ["enroll_course"], [action_task_perm], [1], [1]
        )
        assert accepted is expected
        assert bool(failed) is not expected


def test_not_prefixed_negative_exam_constraint_emits_exact_conflict_support():
    filt = UniversityTaskSequenceFilter()
    action_task_perm = {_enrollment_constraint("not no_exam_conflict"): 1}

    accepted, prompt, verifier = filt.filtersequence_require_exact_exam_conflict_for_negative_enroll(
        ["enroll_course"], [action_task_perm], [1]
    )
    assert accepted
    assert "exact exam-time collision" in prompt
    assert verifier is not None

    accepted, prompts, verifier, failed = filt.filter_task_sequence(
        ["enroll_course"], [action_task_perm], [1], [1]
    )
    assert accepted
    assert not failed
    assert not any("exact exam-time collision" in prompt for prompt in prompts)
    assert verifier is not None


def test_negative_no_exam_conflict_requires_exact_exam_datetime_match():
    filt = UniversityTaskSequenceFilter()

    actions = ["enroll_course"]
    action_task_perms = [
        {
            (
                "single",
                "no_exam_conflict",
                ("course_code", "course_code", "username", "username"),
            ): 0
        }
    ]
    action_task_results = [0]
    constr_action_results = [1]

    passed, prompts, verifier, failed = filt.filter_task_sequence(
        actions=actions,
        action_task_perms=action_task_perms,
        action_task_results=action_task_results,
        constr_action_results=constr_action_results,
    )

    assert passed
    assert not failed
    assert not any("exact same ISO datetime string" in prompt for prompt in prompts)
    assert verifier is not None

    _passed, prompt, exact_exam_verifier = filt.filtersequence_require_exact_exam_conflict_for_negative_enroll(
        actions,
        action_task_perms,
        constr_action_results,
        action_task_results,
    )
    assert "exact same ISO datetime string" in prompt
    assert exact_exam_verifier is not None

    same_date_different_time = {
        "students": {
            "alice": {
                "enrolled_courses": ["MATH200"],
            }
        },
        "courses": {
            "MATH200": {"exam_schedule": "2023-12-14T11:00"},
            "ART100": {"exam_schedule": "2023-12-14T18:30"},
        },
    }
    assert not exact_exam_verifier(same_date_different_time, {})

    exact_datetime_match = {
        "students": {
            "alice": {
                "enrolled_courses": ["MATH200"],
            }
        },
        "courses": {
            "MATH200": {"exam_schedule": "2023-12-14T11:00"},
            "ART100": {"exam_schedule": "2023-12-14T11:00"},
        },
    }
    assert exact_exam_verifier(exact_datetime_match, {})

    malformed_match = {
        "students": {
            "alice": {
                "enrolled_courses": ["MATH200"],
            }
        },
        "courses": {
            "MATH200": {"exam_schedule": "not-an-iso-datetime"},
            "ART100": {"exam_schedule": "not-an-iso-datetime"},
        },
    }
    assert not exact_exam_verifier(malformed_match, {})
