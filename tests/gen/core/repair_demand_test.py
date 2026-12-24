from __future__ import annotations

import re
from typing import Any

from env.helpers import hashable_dep
from env.gen_helpers.repair import repair_initial_database
from env.gen_helpers.repair.base import BaseSemanticRepair, RepairRule, RepairRuleResult, RepairTrigger
from env.gen_helpers.verification.future_step_verifier import _normalize_user_known_to_exact_keys
from env.gen_helpers.database_filter.hotel import HotelDatabaseFilter
from env.gen_helpers.database_filter.abcd import ABCDDatabaseFilter
from env.gen_helpers.sequence_filter.abcd import ABCDTaskSequenceFilter
from env.gen_helpers.sequence_filter.hotel import HotelTaskSequenceFilter
from env.gen_helpers.sequence_filter.university import UniversityTaskSequenceFilter


def _assert_no_synthetic_repair_artifacts(database: dict[str, Any]) -> None:
    text = repr(database)
    for token in (
        "Harbor Guest",
        "CampusPass42",
        "enroll-ready",
        "graduation-ready",
        "enroll_ready",
        "graduation_ready",
        "billing_member",
        "brook_customer",
        "order_ref",
        "market_item",
    ):
        assert token not in text
    assert not re.search(r"real_name['\"]?: ['\"][A-Za-z]+ [A-Za-z]+ \d+['\"]", text)


class _ToyRepair(BaseSemanticRepair):
    domain = "toy"
    phase = "initial_database"

    def apply_repair(
        self,
        *,
        target: dict[str, Any],
        triggers: list[RepairTrigger],
        **_: Any,
    ) -> dict[str, Any]:
        repaired = dict(target)
        if self.has_trigger(triggers, "database_filter"):
            repaired["fixed"] = True
        return repaired


class _RuleToyRepair(BaseSemanticRepair):
    domain = "toy"
    phase = "initial_database"

    def repair_rules(self):
        return (
            RepairRule(
                trigger_identity="ToyFilter.filterdatabase_required_value",
                handler=self._repair_required_value,
                reason="toy required value was repaired",
            ),
        )

    def _repair_required_value(self, target: dict[str, Any], **_: Any) -> RepairRuleResult:
        target["fixed"] = True
        return RepairRuleResult.changed()


def test_base_repair_framework_records_exact_trigger_prompt_and_patch() -> None:
    repairer = _ToyRepair(seed="unit")
    trigger = RepairTrigger.database_filter(
        filter_name="ToyFilter.filterdatabase_required_value",
        prompt="Exact database-filter prompt that explains the missing value.",
    )

    result = repairer.repair_database({"fixed": False}, triggers=[trigger])

    assert result.database == {"fixed": True}
    assert len(result.events) == 1
    event = result.events[0]
    assert event.trigger["kind"] == "database_filter"
    assert event.trigger["prompt"] == "Exact database-filter prompt that explains the missing value."
    assert event.details["patch"] == {"fixed": {"before": False, "after": True}}


def test_base_rule_dispatch_records_trigger_specific_patch_and_unhandled_event() -> None:
    repairer = _RuleToyRepair(seed="unit")
    handled = RepairTrigger.database_filter(
        filter_name="ToyFilter.filterdatabase_required_value",
        prompt="The toy value is missing.",
    )
    unhandled = RepairTrigger.database_filter(
        filter_name="ToyFilter.filterdatabase_other_value",
        prompt="An unrelated value is missing.",
    )

    result = repairer.repair_database({"fixed": False}, triggers=[handled, unhandled])

    assert result.database == {"fixed": True}
    assert [event.details["status"] for event in result.events] == ["changed", "unhandled"]
    assert result.events[0].rule_id == "toy.initial_database.ToyFilter.filterdatabase_required_value"
    assert result.events[0].details["canonical_trigger_identity"] == "ToyFilter.filterdatabase_required_value"
    assert result.events[0].details["patch"] == {"fixed": {"before": False, "after": True}}
    assert result.events[1].rule_id == "toy.initial_database.unhandled"
    assert result.events[1].details["canonical_trigger_identity"] == "ToyFilter.filterdatabase_other_value"
    assert "patch" not in result.events[1].details


def test_base_rule_dispatch_records_no_op_without_reusing_another_patch() -> None:
    repairer = _RuleToyRepair(seed="unit")
    trigger = RepairTrigger.database_filter(
        filter_name="ToyFilter.filterdatabase_required_value",
        prompt="The toy value is already present.",
    )

    result = repairer.repair_database({"fixed": True}, triggers=[trigger])

    assert result.database == {"fixed": True}
    assert len(result.events) == 1
    assert result.events[0].details["status"] == "no_op"
    assert "patch" not in result.events[0].details


def test_university_initial_repair_requires_observed_filter_trigger() -> None:
    action_task_perm = {
        hashable_dep(
            (
                "single",
                "course_enrolled_by_user",
                {"course_code": "course_code", "username": "username"},
            )
        ): 1,
    }
    result = repair_initial_database(domain_str="university",
        candidate_initial_db={
            "interaction_time": "2023-11-15T10:00:00",
            "students": {},
            "courses": {},
            "majors": {},
            "minors": {},
        },
        actions=["drop_course"],
        action_task_perms=[action_task_perm],
        repair_triggers=[],
    )

    assert result.database["students"] == {}
    assert result.database["courses"] == {}
    assert result.events == []


def test_university_database_filter_prereq_repair_is_minimal_and_style_safe() -> None:
    candidate = {
        "interaction_time": "2023-11-15T10:00:00",
        "students": {
            "alice": {
                "username": "alice",
                "password": "alice-pass",
                "major": "Computer Science",
                "completed_credits": 45,
                "gpa": 3.8,
                "enrolled_courses": ["CS201"],
                "completed_courses": [],
                "current_credits": 4,
                "tuition_balance": 0,
                "academic_status": "Good",
                "financial_aid_quarters": 3,
                "residency": "in-state",
                "income": 45000,
                "minors": [],
                "major_changes": 0,
                "graduation_status": "not_requested",
                "override_requests": [],
            }
        },
        "courses": {
            "CS201": {
                "name": "CS201",
                "prerequisites": ["CS101"],
                "capacity": 25,
                "enrolled": 24,
                "schedule": {"days": ["Tue"], "time": "14:00-15:30"},
                "credits": 4,
                "division": "upper",
                "exam_schedule": "2023-12-16T14:00",
                "restricted_to_majors": ["Computer Science"],
            }
        },
        "majors": {"Computer Science": {"name": "Computer Science", "required_courses": []}},
        "minors": {},
    }
    prompt = (
        "Any course in a student's enrolled_courses must have all of its prerequisites "
        "already completed. Student 'alice' is enrolled in 'CS201' but missing "
        "prerequisite(s) [CS101] in completed_courses."
    )

    result = repair_initial_database(domain_str="university",
        candidate_initial_db=candidate,
        repair_triggers=[
            RepairTrigger.database_filter(
                filter_name="UniversityDatabaseFilter.filterdatabase_enrolled_courses_have_prereqs",
                prompt=prompt,
            )
        ],
    )

    repaired = result.database
    assert repaired["students"]["alice"]["completed_courses"] == ["CS101"]
    assert set(repaired["students"]) == {"alice"}
    assert set(repaired["courses"]) == {"CS201"}
    assert set(repaired["majors"]) == {"Computer Science"}
    assert repaired["minors"] == {}
    assert result.events[0].trigger["prompt"] == prompt
    assert result.events[0].rule_id == (
        "university.initial_database.UniversityDatabaseFilter.filterdatabase_enrolled_courses_have_prereqs"
    )
    assert result.events[0].details["canonical_trigger_identity"] == (
        "UniversityDatabaseFilter.filterdatabase_enrolled_courses_have_prereqs"
    )
    assert "action_constraint_expectations" not in result.events[0].trigger.values()


def test_hotel_non_loyal_checked_in_guest_repair_satisfies_sequence_verifier() -> None:
    candidate = {
        "interaction_time": "2024-12-02T20:04:31",
        "rooms": {"single": {"room_type": "single", "availability": {}, "price_per_night": 80}},
        "bookings": {},
        "room_assignment": {},
        "room_checkins": {},
        "room_service_orders": {},
        "loyalty_members": {
            "LH-GOLD": {"name": "Nora Ellis", "loyalty_points": 1500, "tier": "gold"},
        },
    }
    trigger = RepairTrigger.sequence_filter(
        filter_name="HotelTaskSequenceFilter.filtersequence_place_roomservice_requires_non_loyal_checkedin_guest",
        prompt="Prompt wording can change without controlling dispatch.",
        details={
            "source_filter": "HotelTaskSequenceFilter.filtersequence_place_roomservice_requires_non_loyal_checkedin_guest",
            "failed_verifiers": [
                "HotelTaskSequenceFilter.verifysequence_place_roomservice_requires_non_loyal_checkedin_guest"
            ],
        },
    )

    result = repair_initial_database(domain_str="hotel",candidate_initial_db=candidate, repair_triggers=[trigger])

    assert HotelTaskSequenceFilter().verifysequence_place_roomservice_requires_non_loyal_checkedin_guest(result.database)
    event = result.events[0]
    assert event.rule_id == (
        "hotel.initial_database.HotelTaskSequenceFilter.filtersequence_place_roomservice_requires_non_loyal_checkedin_guest"
    )
    assert event.details["status"] == "changed"
    assert event.details["canonical_trigger_identity"] == (
        "HotelTaskSequenceFilter.filtersequence_place_roomservice_requires_non_loyal_checkedin_guest"
    )
    assert "bookings" in event.details["patch"]
    assert "room_checkins" in event.details["patch"]


def test_hotel_bookings_schema_database_filter_normalizes_reserved_status() -> None:
    candidate = {
        "interaction_time": "2024-12-02T20:04:31",
        "rooms": {"single": {"room_type": "single", "availability": {"101": []}, "price_per_night": 80}},
        "bookings": {
            "BK821": {
                "booking_id": "BK821",
                "guest": "Jordan Lee",
                "room_type": "single",
                "check_in_date": "2024-12-04",
                "check_out_date": "2024-12-06",
                "status": "reserved",
                "room_service": {},
            }
        },
        "room_assignment": {"BK821": "101"},
        "room_checkins": {},
        "room_service_orders": {},
        "loyalty_members": {},
    }
    trigger = RepairTrigger.database_filter(
        filter_name="HotelDatabaseFilter.filterdatabase_bookings_schema_valid",
        prompt="Booking BK821 has invalid status reserved.",
    )

    result = repair_initial_database(domain_str="hotel",candidate_initial_db=candidate, repair_triggers=[trigger])

    assert result.database["bookings"]["BK821"]["status"] == "confirmed"
    ok, reason = HotelDatabaseFilter().filterdatabase_bookings_schema_valid(result.database)
    assert ok, reason
    assert result.events[0].rule_id == "hotel.initial_database.HotelDatabaseFilter.filterdatabase_bookings_schema_valid"
    assert result.events[0].details["status"] == "changed"


def test_hotel_checkin_resource_sufficiency_adds_active_checkins() -> None:
    candidate = {
        "interaction_time": "2024-12-02T20:04:31",
        "rooms": {"single": {"room_type": "single", "availability": {}, "price_per_night": 80}},
        "bookings": {},
        "room_assignment": {},
        "room_checkins": {},
        "room_service_orders": {},
        "loyalty_members": {},
    }
    filterer = HotelTaskSequenceFilter()
    _ok, prompt, verifier = filterer.filtersequence_checkin_resource_sufficiency(
        ["request_room_change", "request_room_change", "request_room_change"],
        [1, 1, 1],
    )
    assert verifier is not None
    trigger = RepairTrigger.sequence_filter(
        filter_name="HotelTaskSequenceFilter.filtersequence_checkin_resource_sufficiency",
        prompt=prompt,
        details={
            "source_filter": "HotelTaskSequenceFilter.filtersequence_checkin_resource_sufficiency",
            "failed_verifiers": ["HotelTaskSequenceFilter.verifysequence_checkin_resource_sufficiency"],
        },
    )

    result = repair_initial_database(domain_str="hotel",
        candidate_initial_db=candidate,
        dep_params={"max_room_changes": 1},
        repair_triggers=[trigger],
    )

    assert verifier(result.database, {"max_room_changes": 1})
    assert result.events[0].rule_id == (
        "hotel.initial_database.HotelTaskSequenceFilter.filtersequence_checkin_resource_sufficiency"
    )
    assert result.events[0].details["status"] == "changed"
    assert "bookings" in result.events[0].details["patch"]


def test_hotel_room_change_no_remaining_nights_repair_adds_expired_active_checkin() -> None:
    candidate = {
        "interaction_time": "2024-12-02T20:04:31",
        "rooms": {"single": {"room_type": "single", "availability": {}, "price_per_night": 80}},
        "bookings": {},
        "room_assignment": {},
        "room_checkins": {},
        "room_service_orders": {},
        "loyalty_members": {},
    }
    action_task_perm = {
        hashable_dep(("single", "guest_already_checked_in", {"guest_name": "guest_name"})): 1,
        hashable_dep(("single", "has_remaining_nights", {"guest_name": "guest_name"})): 0,
    }
    filterer = HotelTaskSequenceFilter()
    filter_fn = getattr(filterer, "filtersequence_roomchange_requires_no_remaining_nights_guest", None)
    assert filter_fn is not None
    _ok, prompt, verifier = filter_fn(
        ["request_room_change"],
        [0],
        [action_task_perm],
    )
    assert verifier is not None
    assert not verifier(candidate, {"max_room_changes": 1})
    trigger = RepairTrigger.sequence_filter(
        filter_name="HotelTaskSequenceFilter.filtersequence_roomchange_requires_no_remaining_nights_guest",
        prompt=prompt,
        details={
            "source_filter": "HotelTaskSequenceFilter.filtersequence_roomchange_requires_no_remaining_nights_guest",
            "failed_verifiers": [
                "HotelTaskSequenceFilter.verifysequence_roomchange_requires_no_remaining_nights_guest"
            ],
        },
    )

    result = repair_initial_database(domain_str="hotel",
        candidate_initial_db=candidate,
        dep_params={"max_room_changes": 1},
        repair_triggers=[trigger],
    )

    assert verifier(result.database, {"max_room_changes": 1})
    assert result.events[0].rule_id == (
        "hotel.initial_database.HotelTaskSequenceFilter.filtersequence_roomchange_requires_no_remaining_nights_guest"
    )
    assert result.events[0].details["status"] == "changed"


def test_hotel_modify_reservation_compatible_booking_repair_adds_matching_member_booking() -> None:
    candidate = {
        "interaction_time": "2024-12-02T20:04:31",
        "rooms": {"single": {"room_type": "single", "availability": {}, "price_per_night": 80}},
        "bookings": {},
        "room_assignment": {},
        "room_checkins": {},
        "room_service_orders": {},
        "loyalty_members": {},
    }
    action_task_perm = {
        hashable_dep(("single", "has_confirmed_reservation", {"guest_name": "guest_name", "check_in_date": "old_check_in_date", "check_out_date": "old_check_out_date"})): 1,
        hashable_dep(("single", "before_modification_deadline", {"check_in_date": "old_check_in_date"})): 1,
        hashable_dep(("single", "internal_is_loyalty_member", {"guest_name": "guest_name"})): 1,
    }
    filterer = HotelTaskSequenceFilter()
    _ok, prompt, verifier = filterer.filtersequence_modifyreservation_requires_compatible_confirmed_booking(
        ["modify_reservation"],
        [action_task_perm],
    )
    assert verifier is not None
    trigger = RepairTrigger.sequence_filter(
        filter_name="HotelTaskSequenceFilter.filtersequence_modifyreservation_requires_compatible_confirmed_booking",
        prompt=prompt,
        details={
            "source_filter": "HotelTaskSequenceFilter.filtersequence_modifyreservation_requires_compatible_confirmed_booking"
        },
    )

    result = repair_initial_database(domain_str="hotel",
        candidate_initial_db=candidate,
        actions=["modify_reservation"],
        action_task_perms=[action_task_perm],
        dep_params={"check_in_time": "15:00", "modification_deadline_hours": 48},
        repair_triggers=[trigger],
    )

    assert verifier(result.database, {"check_in_time": "15:00", "modification_deadline_hours": 48})
    assert result.events[0].rule_id == (
        "hotel.initial_database.HotelTaskSequenceFilter.filtersequence_modifyreservation_requires_compatible_confirmed_booking"
    )
    assert result.events[0].details["status"] == "changed"


def test_hotel_room_assignment_filter_adds_missing_availability_room() -> None:
    candidate = {
        "interaction_time": "2024-12-02T20:04:31",
        "rooms": {"single": {"room_type": "single", "availability": {}, "price_per_night": 80}},
        "bookings": {
            "BK697": {
                "booking_id": "BK697",
                "guest": "Jordan Lee",
                "room_type": "single",
                "check_in_date": "2024-12-04",
                "check_out_date": "2024-12-06",
                "status": "confirmed",
                "room_service": {},
            }
        },
        "room_assignment": {"BK697": "107"},
        "room_checkins": {},
        "room_service_orders": {},
        "loyalty_members": {},
    }
    trigger = RepairTrigger.database_filter(
        filter_name="HotelDatabaseFilter.filterdatabase_room_assignments_valid",
        prompt="Room assignment for BK697 references invalid room 107 for room_type single.",
    )

    result = repair_initial_database(domain_str="hotel",candidate_initial_db=candidate, repair_triggers=[trigger])

    assert "107" in result.database["rooms"]["single"]["availability"]
    ok, reason = HotelDatabaseFilter().filterdatabase_room_assignments_valid(result.database)
    assert ok, reason


def test_hotel_room_dates_before_interaction_filter_prunes_stale_availability() -> None:
    candidate = {
        "interaction_time": "2024-12-03T15:14:31",
        "rooms": {
            "single": {
                "room_type": "single",
                "availability": {"102": ["2024-12-02", "2024-12-03", "2024-12-04"]},
                "price_per_night": 80,
            }
        },
        "bookings": {},
        "room_assignment": {},
        "room_checkins": {},
        "room_service_orders": {},
        "loyalty_members": {},
    }
    trigger = RepairTrigger.database_filter(
        filter_name="HotelDatabaseFilter.filterdatabase_room_dates_not_before_interaction",
        prompt="Availability date 2024-12-02 for room 102 is before interaction_date.",
    )

    result = repair_initial_database(domain_str="hotel",candidate_initial_db=candidate, repair_triggers=[trigger])

    assert result.database["rooms"]["single"]["availability"]["102"] == ["2024-12-03", "2024-12-04"]
    assert result.events[0].rule_id == (
        "hotel.initial_database.HotelDatabaseFilter.filterdatabase_room_dates_not_before_interaction"
    )
    assert result.events[0].details["status"] == "changed"


def test_hotel_room_service_repair_matches_status_window_and_checked_in_room() -> None:
    candidate = {
        "interaction_time": "2024-12-02T20:04:31",
        "rooms": {"single": {"room_type": "single", "availability": {}, "price_per_night": 80}},
        "bookings": {},
        "room_assignment": {},
        "room_checkins": {},
        "room_service_orders": {
            "RS-OLD": {
                "room": "404",
                "order_time": "2024-12-02T20:00:00",
                "order_type": "dining",
                "order_details": [{"item": "tea", "quantity": 1, "price": 4}],
                "order_total": 4,
                "payment": "credit_card",
                "status": "in-progress",
            }
        },
        "loyalty_members": {},
    }
    first_perm = {
        hashable_dep(("single", "room_service_order_in_progress", {"order_id": "order_id"})): 1,
        hashable_dep(("single", "within_room_service_cancellation_window", {"order_id": "order_id"})): 1,
    }
    second_perm = {
        hashable_dep(("single", "room_service_order_in_progress", {"order_id": "order_id"})): 0,
        hashable_dep(("single", "within_room_service_cancellation_window", {"order_id": "order_id"})): 0,
    }
    filterer = HotelTaskSequenceFilter()
    _ok, prompt, verifier = filterer.filtersequence_cancelroomservice_requires_compatible_orders(
        ["cancel_room_service_order", "cancel_room_service_order"],
        [1, 0],
        [first_perm, second_perm],
    )
    assert verifier is not None
    trigger = RepairTrigger.sequence_filter(
        filter_name="HotelTaskSequenceFilter.filtersequence_cancelroomservice_requires_compatible_orders",
        prompt=prompt,
        details={"source_filter": "HotelTaskSequenceFilter.filtersequence_cancelroomservice_requires_compatible_orders"},
    )

    result = repair_initial_database(domain_str="hotel",candidate_initial_db=candidate, repair_triggers=[trigger])

    assert verifier(result.database, {})
    assert result.database["room_service_orders"]["RS-OLD"]["room"] == "404"
    assert result.events[0].rule_id == (
        "hotel.initial_database.HotelTaskSequenceFilter.filtersequence_cancelroomservice_requires_compatible_orders"
    )


def test_hotel_loyal_room_service_limit_repair_adds_matching_checked_in_guest() -> None:
    candidate = {
        "interaction_time": "2024-12-02T20:04:31",
        "rooms": {"single": {"room_type": "single", "availability": {}, "price_per_night": 80}},
        "bookings": {},
        "room_assignment": {},
        "room_checkins": {},
        "room_service_orders": {},
        "loyalty_members": {},
    }
    action_task_perm = {
        hashable_dep(("single", "internal_is_loyalty_member", {"guest_name": "guest_name"})): 1,
        hashable_dep(("single", "within_room_service_order_daily_limit", {"guest_name": "guest_name", "room_id": "room_id"})): 0,
    }
    filterer = HotelTaskSequenceFilter()
    _ok, prompt, verifier = filterer.filtersequence_place_roomservice_requires_loyal_limit_guest(
        ["place_room_service_order"],
        [1],
        [action_task_perm],
    )
    assert verifier is not None
    trigger = RepairTrigger.sequence_filter(
        filter_name="HotelTaskSequenceFilter.filtersequence_place_roomservice_requires_loyal_limit_guest",
        prompt=prompt,
        details={"source_filter": "HotelTaskSequenceFilter.filtersequence_place_roomservice_requires_loyal_limit_guest"},
    )

    result = repair_initial_database(domain_str="hotel",
        candidate_initial_db=candidate,
        dep_params={"max_room_service_orders_per_day": 3},
        repair_triggers=[trigger],
    )

    assert verifier(result.database, {"max_room_service_orders_per_day": 3})
    assert result.events[0].rule_id == (
        "hotel.initial_database.HotelTaskSequenceFilter.filtersequence_place_roomservice_requires_loyal_limit_guest"
    )
    assert result.events[0].details["status"] == "changed"


def test_university_successful_enroll_support_repair_adds_non_conflicting_courses() -> None:
    database = {
        "students": {
            "alice": {
                "username": "alice",
                "password": "pw",
                "major": "Computer Science",
                "completed_credits": 90,
                "completed_courses": ["MATH120"],
                "enrolled_courses": [],
                "current_credits": 0,
                "graduation_status": "not_requested",
            }
        },
        "courses": {
            "CS101": {
                "prerequisites": [],
                "capacity": 10,
                "enrolled": 0,
                "credits": 4,
                "division": "lower",
                "schedule": {"days": ["Mon"], "time": "10:00-11:30"},
                "exam_schedule": "2023-12-15T09:00",
                "restricted_to_majors": ["Computer Science"],
            },
            "CS201": {
                "prerequisites": ["CS101"],
                "capacity": 10,
                "enrolled": 0,
                "credits": 4,
                "division": "lower",
                "schedule": {"days": ["Mon"], "time": "10:30-12:00"},
                "exam_schedule": "2023-12-15T09:00",
                "restricted_to_majors": ["Computer Science"],
            },
        },
    }
    verifier = UniversityTaskSequenceFilter().verifysequence_successful_enroll_course_opportunities
    assert not verifier(database, {"max_credits_per_quarter": 18}, needed=2)

    result = repair_initial_database(domain_str="university",
        candidate_initial_db=database,
        actions=["enroll_course", "enroll_course"],
        action_task_perms=[{}, {}],
        action_task_results=[1, 1],
        constr_action_results=[1, 1],
        dep_params={"max_credits_per_quarter": 18},
        repair_triggers=[
            RepairTrigger.sequence_filter(
                filter_name="UniversityTaskSequenceFilter.filtersequence_successful_enroll_course_support",
                prompt="Ensure enough successful enroll_course opportunities.",
                details={
                    "source_filter": "UniversityTaskSequenceFilter.filtersequence_successful_enroll_course_support"
                },
            )
        ],
    )

    assert verifier(result.database, {"max_credits_per_quarter": 18}, needed=2)
    _assert_no_synthetic_repair_artifacts(result.database)
    assert "enroll_ready" not in result.database["students"]
    assert all("_ready" not in username for username in result.database["students"])
    added_students = [
        student
        for username, student in result.database["students"].items()
        if username != "alice" and isinstance(student, dict)
    ]
    assert any(student["current_credits"] >= 6 for student in added_students)
    assert (
        result.events[0].rule_id
        == "university.initial_database.UniversityTaskSequenceFilter.filtersequence_successful_enroll_course_support"
    )


def test_empty_exact_key_contract_normalizes_no_arg_user_known_to_empty_dict() -> None:
    assert _normalize_user_known_to_exact_keys({"course_code": "CS240", "username": "alice"}, []) == {}


def test_hotel_interaction_time_sequence_trigger_sets_room_service_failure_time() -> None:
    candidate = {
        "interaction_time": "2024-12-02T20:04:31",
        "bookings": {},
        "room_assignment": {},
        "room_checkins": {},
        "room_service_orders": {},
        "loyalty_members": {},
    }
    action_task_perm = {
        hashable_dep(("single", "within_room_service_hours", {})): 0,
    }
    filterer = HotelTaskSequenceFilter()
    ok, _prompt, verifier = filterer.filtersequence_interaction_time_requirements([action_task_perm])
    assert ok
    assert verifier is not None
    trigger = RepairTrigger.sequence_filter(
        filter_name="HotelTaskSequenceFilter.filtersequence_interaction_time_requirements",
        prompt="Ensure interaction_time satisfies fixed hotel time constraints: within_room_service_hours=0.",
        details={
            "source_filter": "HotelTaskSequenceFilter.filtersequence_interaction_time_requirements",
            "failed_verifiers": ["HotelTaskSequenceFilter.verifysequence_interaction_time_requirements"],
        },
    )

    result = repair_initial_database(domain_str="hotel",
        candidate_initial_db=candidate,
        dep_params={"room_service_start": "8:00", "room_service_end": "22:00"},
        action_task_perms=[action_task_perm],
        repair_triggers=[trigger],
    )

    assert verifier(result.database, {"room_service_start": "8:00", "room_service_end": "22:00"})
    assert result.events[0].details["canonical_trigger_identity"] == (
        "HotelTaskSequenceFilter.filtersequence_interaction_time_requirements"
    )


def test_university_request_graduation_sequence_trigger_adds_ready_student() -> None:
    candidate = {
        "students": {
            "alice": {
                "username": "alice",
                "password": "pw",
                "major": "Computer Science",
                "completed_credits": 45,
                "completed_courses": ["CS101"],
                "enrolled_courses": [],
                "current_credits": 0,
                "graduation_status": "not_requested",
            }
        },
        "courses": {},
        "majors": {},
        "minors": {},
    }
    trigger = RepairTrigger.sequence_filter(
        filter_name="UniversityTaskSequenceFilter.filtersequence_request_graduation_requires_ready_student",
        prompt="Ensure the database contains at least one graduation-ready student.",
        details={
            "source_filter": "UniversityTaskSequenceFilter.filtersequence_request_graduation_requires_ready_student",
            "failed_verifiers": [
                "UniversityTaskSequenceFilter.verifysequence_request_graduation_ready_student_exists"
            ],
        },
    )

    result = repair_initial_database(domain_str="university",
        candidate_initial_db=candidate,
        repair_triggers=[trigger],
        dep_params={"graduation_credit_requirement": 180},
    )

    assert UniversityTaskSequenceFilter().verifysequence_request_graduation_ready_student_exists(
        result.database,
        {"graduation_credit_requirement": 180},
    )
    _assert_no_synthetic_repair_artifacts(result.database)
    assert "graduation_ready" not in result.database["students"]
    assert all("_ready" not in username for username in result.database["students"])
    assert result.events[0].rule_id == (
        "university.initial_database.UniversityTaskSequenceFilter.filtersequence_request_graduation_requires_ready_student"
    )


def test_abcd_sequence_trigger_without_context_is_no_op_not_generic_patch() -> None:
    candidate = {
        "accounts": {
            "ghost": {"real_name": "Ghost User"},
        },
        "orders": {},
        "products": {},
        "tax_rate": {},
    }
    trigger = RepairTrigger.sequence_filter(
        filter_name="ABCDTaskSequenceFilter.filtersequence_subscription_refund_support",
        prompt="A sequence-level support issue.",
    )

    result = repair_initial_database(domain_str="abcd",candidate_initial_db=candidate, repair_triggers=[trigger])

    assert result.database == candidate
    assert len(result.events) == 1
    assert result.events[0].details["status"] == "no_op"
    assert result.events[0].details["canonical_trigger_identity"] == (
        "ABCDTaskSequenceFilter.filtersequence_subscription_refund_support"
    )
    assert "patch" not in result.events[0].details


def test_abcd_linked_order_sequence_trigger_is_rule_conditioned() -> None:
    candidate = {"accounts": {}, "orders": {}, "products": {}, "tax_rate": {}}
    action_task_perm = {
        hashable_dep(("single", "verify_identity_for_order_management", {"account_id": "account_id"})): 1,
        hashable_dep(("single", "is_order_delivered", {"order_id": "order_id"})): 1,
    }
    trigger = RepairTrigger.sequence_filter(
        filter_name="ABCDTaskSequenceFilter.filtersequence_linked_order_tuple_constraint_support",
        prompt="Ensure a linked account/order tuple supports order-management constraints.",
        details={
            "source_filter": "ABCDTaskSequenceFilter.filtersequence_linked_order_tuple_constraint_support",
        },
    )

    result = repair_initial_database(domain_str="abcd",
        candidate_initial_db=candidate,
        actions=["return_item"],
        action_task_perms=[action_task_perm],
        action_task_results=[1],
        constr_action_results=[1],
        repair_triggers=[trigger],
    )

    assert result.events[0].rule_id == (
        "abcd.initial_database.ABCDTaskSequenceFilter.filtersequence_linked_order_tuple_constraint_support"
    )
    assert result.events[0].details["status"] == "changed"
    assert result.database["accounts"]
    assert result.database["orders"]
    _assert_no_synthetic_repair_artifacts(result.database)
    account_key, account = next(iter(result.database["accounts"].items()))
    order_id = next(iter(result.database["orders"]))
    product_name = next(iter(result.database["products"]))
    assert not any(token in account_key for token in ("brook_customer", "orchard", "support"))
    assert not str(account["username"]).startswith("orchard")
    assert account["password"] != "OrchardPass123!"
    assert not str(order_id).startswith("order_ref_")
    assert not str(product_name).startswith("market_item_")


def test_abcd_delivered_product_sequence_trigger_adds_review_and_return_support() -> None:
    candidate = {
        "accounts": {},
        "orders": {},
        "products": {},
        "interaction_time": "2019-11-20T12:00:00",
        "tax_rate": {"ny": 0.06},
        "acceptable_payment_methods": ["credit_card"],
        "acceptable_refund_methods": ["gift_card"],
    }
    delivered_perm = {
        hashable_dep(("single", "is_order_delivered", {"account_id": "account_id", "order_id": "order_id", "real_name": "real_name"})): 1,
    }
    filterer = ABCDTaskSequenceFilter()
    _ok, prompt, verifier = filterer.filtersequence_delivered_product_actions_require_delivered_products(
        ["add_review", "return_item"],
        [{}, delivered_perm],
        [1, 1],
        [1, 1],
    )
    assert verifier is not None
    trigger = RepairTrigger.sequence_filter(
        filter_name="ABCDTaskSequenceFilter.filtersequence_delivered_product_actions_require_delivered_products",
        prompt=prompt,
        details={
            "source_filter": "ABCDTaskSequenceFilter.filtersequence_delivered_product_actions_require_delivered_products"
        },
    )

    result = repair_initial_database(domain_str="abcd",
        candidate_initial_db=candidate,
        actions=["add_review", "return_item"],
        action_task_perms=[{}, delivered_perm],
        action_task_results=[1, 1],
        constr_action_results=[1, 1],
        repair_triggers=[trigger],
    )

    assert verifier(result.database)
    assert result.events[0].rule_id == (
        "abcd.initial_database.ABCDTaskSequenceFilter.filtersequence_delivered_product_actions_require_delivered_products"
    )


def test_abcd_extension_failure_sequence_trigger_adds_inactive_extension_eligible_account() -> None:
    candidate = {
        "interaction_time": "2019-11-20T21:30:00",
        "accounts": {},
        "orders": {},
        "products": {},
        "tax_rate": {},
    }
    action_task_perm = {
        hashable_dep(("single", "membership_allows_extension", {"account_id": "account_id", "real_name": "real_name"})): 1,
        hashable_dep(("single", "status_active", {"account_id": "account_id", "real_name": "real_name"})): 0,
    }
    filterer = ABCDTaskSequenceFilter()
    _ok, prompt, verifier = filterer.filtersequence_subscription_extension_failure_support(
        ["extend_subscription"],
        [action_task_perm],
        [1],
        [0],
    )
    assert verifier is not None
    trigger = RepairTrigger.sequence_filter(
        filter_name="ABCDTaskSequenceFilter.filtersequence_subscription_extension_failure_support",
        prompt=prompt,
        details={"source_filter": "ABCDTaskSequenceFilter.filtersequence_subscription_extension_failure_support"},
    )

    result = repair_initial_database(domain_str="abcd",
        candidate_initial_db=candidate,
        actions=["extend_subscription"],
        action_task_perms=[action_task_perm],
        action_task_results=[1],
        constr_action_results=[0],
        repair_triggers=[trigger],
    )

    assert verifier(result.database)
    account_key, account = next(iter(result.database["accounts"].items()))
    assert account["member_level"] == "gold"
    assert account["subscription_information"]["active"] is False
    assert "inactive_extension" not in account_key
    assert not str(account["username"]).startswith("inactiveextension")
    assert account["password"] != "OrchardPass123!"
    assert result.events[0].rule_id == (
        "abcd.initial_database.ABCDTaskSequenceFilter.filtersequence_subscription_extension_failure_support"
    )


def test_abcd_account_identity_database_filter_uses_specific_rule() -> None:
    candidate = {
        "accounts": {
            "ghost user": {"real_name": "Ghost User"},
        },
        "orders": {},
        "products": {},
        "tax_rate": {},
    }
    trigger = RepairTrigger.database_filter(
        filter_name="ABCDDatabaseFilter.filterdatabase_account_identity_consistent",
        prompt="Account identity fields are incomplete.",
    )

    result = repair_initial_database(domain_str="abcd",candidate_initial_db=candidate, repair_triggers=[trigger])

    account = result.database["accounts"]["ghost user"]
    assert account["account_id"]
    assert account["username"]
    assert account["orders"] == []
    assert result.events[0].rule_id == "abcd.initial_database.ABCDDatabaseFilter.filterdatabase_account_identity_consistent"
    assert result.events[0].details["status"] == "changed"


def test_abcd_account_identity_repair_deduplicates_existing_ids_and_usernames() -> None:
    candidate = {
        "accounts": {
            "maya chen": {
                "real_name": "maya chen",
                "account_id": "acct_shared",
                "username": "mchen",
                "email": "maya.chen@example.com",
                "phone": "555-123-4567",
                "default_address": {
                    "street_address": "100 Maple Ridge Lane",
                    "full_address": "100 Maple Ridge Lane, brookline, ma 02446",
                    "city": "brookline",
                    "state": "ma",
                    "zip_code": "02446",
                },
                "member_level": "bronze",
                "subscription_information": {"active": False},
                "orders": [],
                "promo_codes": [],
                "account_logs": [],
                "pin_number": "123456",
            },
            "sofia patel": {
                "real_name": "sofia patel",
                "account_id": "acct_shared",
                "username": "mchen",
                "email": "sofia.patel@example.com",
                "phone": "555-234-5678",
                "default_address": {
                    "street_address": "200 Cedar Park Drive",
                    "full_address": "200 Cedar Park Drive, albany, ny 10001",
                    "city": "albany",
                    "state": "ny",
                    "zip_code": "10001",
                },
                "member_level": "gold",
                "subscription_information": {"active": False},
                "orders": [],
                "promo_codes": [],
                "account_logs": [],
                "pin_number": "654321",
            },
        },
        "orders": {},
        "products": {},
        "tax_rate": {"ma": 0.06, "ny": 0.06},
    }
    trigger = RepairTrigger.database_filter(
        filter_name="ABCDDatabaseFilter.filterdatabase_account_identity_consistent",
        prompt="Account id acct_shared must be unique across accounts.",
    )

    result = repair_initial_database(domain_str="abcd",candidate_initial_db=candidate, repair_triggers=[trigger])

    ok, reason = ABCDDatabaseFilter().filterdatabase_account_identity_consistent(result.database)
    assert ok, reason
    account_ids = [account["account_id"] for account in result.database["accounts"].values()]
    usernames = [account["username"] for account in result.database["accounts"].values()]
    assert len(account_ids) == len(set(account_ids))
    assert len(usernames) == len(set(usernames))
    assert result.database["accounts"]["maya chen"]["account_id"] == "acct_shared"
    assert result.database["accounts"]["sofia patel"]["account_id"] != "acct_shared"
    assert result.events[0].details["patch"]["accounts"]["sofia patel"]["account_id"]["before"] == "acct_shared"


def test_abcd_order_vocab_repair_adds_realistic_missing_purchase_time() -> None:
    candidate = {
        "interaction_time": "2019-11-20T21:10:13",
        "accounts": {},
        "orders": {
            "7430518664": {
                "order_id": "7430518664",
                "purchased": {"tommy_hilfiger shirt": 1},
                "shipping_status": "delivered",
                "delivery_option": "standard",
                "delivery_time": "morning",
                "packaging": "no",
                "insurance": "no",
                "payment_method": "credit_card",
                "refund_status": "in_progress",
                "refund_method": None,
                "refunded_items": None,
                "refund_amount": {"products": 0.0, "tax": 0.0, "shipping": 0.0, "misc": 0.0},
                "returns": {},
            }
        },
        "products": {
            "tommy_hilfiger shirt": {
                "name": "tommy_hilfiger shirt",
                "price": 39.99,
                "stock": 8,
                "policy": {"refund": 30, "return": 30},
            }
        },
        "tax_rate": {"ny": 0.06},
        "shipping_fee": {"standard": 5.0, "express": 15.0},
        "acceptable_payment_methods": ["credit_card", "debit_card", "paypal"],
        "acceptable_refund_methods": ["gift_card", "paper_check", "add_value", "credit_card"],
        "acceptable_return_methods": ["by_mail", "in_store", "drop_off_center"],
        "promo_codes": {},
    }
    trigger = RepairTrigger.database_filter(
        filter_name="ABCDDatabaseFilter.filterdatabase_order_vocabularies_and_refunds_consistent",
        prompt="Order 7430518664 refund_method must reference an acceptable refund method.",
    )

    result = repair_initial_database(domain_str="abcd",candidate_initial_db=candidate, repair_triggers=[trigger])

    order = result.database["orders"]["7430518664"]
    assert order["purchase_time"] == "2019-11-19T12:00:00"
    ok, reason = ABCDDatabaseFilter().filterdatabase_times_and_account_logs_consistent(result.database)
    assert ok, reason
    assert result.events[0].details["patch"]["orders"]["7430518664"]["purchase_time"] == {
        "before": None,
        "after": "2019-11-19T12:00:00",
    }


def test_hotel_loyalty_member_tier_repair_normalizes_invalid_tiers() -> None:
    candidate = {
        "interaction_time": "2024-12-02T20:04:31",
        "rooms": {},
        "bookings": {},
        "room_assignment": {},
        "room_checkins": {},
        "room_service_orders": {},
        "loyalty_members": {
            "LH-DIAMOND": {"name": "Clara Bennett", "loyalty_points": 2200, "tier": "diamond"},
        },
    }
    trigger = RepairTrigger.database_filter(
        filter_name="HotelDatabaseFilter.filterdatabase_loyalty_member_tiers_valid",
        prompt="Loyalty member LH-DIAMOND has invalid tier diamond.",
    )

    result = repair_initial_database(domain_str="hotel",candidate_initial_db=candidate, repair_triggers=[trigger])

    ok, reason = HotelDatabaseFilter().filterdatabase_loyalty_member_tiers_valid(result.database)
    assert ok, reason
    _assert_no_synthetic_repair_artifacts(result.database)
    assert result.database["loyalty_members"]["LH-DIAMOND"]["tier"] == "silver"
    assert result.database["loyalty_members"]["LH-DIAMOND"]["name"] == "Clara Bennett"
    assert result.events[0].rule_id == "hotel.initial_database.HotelDatabaseFilter.filterdatabase_loyalty_member_tiers_valid"


def test_university_graduation_not_requested_repair_reuses_real_student_identity() -> None:
    candidate = {
        "interaction_time": "2023-11-15T10:00:00",
        "students": {
            "mchen1234": {
                "username": "mchen1234",
                "password": "MayaPass123!",
                "major": "Computer Science",
                "completed_credits": 72,
                "gpa": 3.4,
                "enrolled_courses": [],
                "completed_courses": ["CS101"],
                "current_credits": 0,
                "tuition_balance": 0,
                "academic_status": "Good",
                "financial_aid_quarters": 2,
                "residency": "in-state",
                "income": 52000,
                "minors": [],
                "major_changes": 0,
                "graduation_status": "requested",
                "override_requests": [],
            }
        },
        "courses": {},
        "majors": {},
        "minors": {},
    }
    trigger = RepairTrigger.sequence_filter(
        filter_name="UniversityTaskSequenceFilter.filtersequence_require_student_with_graduation_not_requested_for_enroll",
        prompt="A successful enroll_course requires a student whose graduation_status is not_requested.",
        details={
            "source_filter": "UniversityTaskSequenceFilter.filtersequence_require_student_with_graduation_not_requested_for_enroll"
        },
    )

    result = repair_initial_database(domain_str="university",
        candidate_initial_db=candidate,
        actions=["enroll_course"],
        action_task_perms=[{}],
        action_task_results=[1],
        repair_triggers=[trigger],
    )

    assert UniversityTaskSequenceFilter().verifysequence_exists_student_with_graduation_not_requested(result.database)
    assert set(result.database["students"]) == {"mchen1234"}
    assert result.database["students"]["mchen1234"]["graduation_status"] == "not_requested"
    assert "enroll-ready" not in result.database["students"]["mchen1234"]["username"]
    assert result.events[0].rule_id == (
        "university.initial_database.UniversityTaskSequenceFilter.filtersequence_require_student_with_graduation_not_requested_for_enroll"
    )


def test_university_exact_exam_conflict_repair_seeds_realistic_candidate() -> None:
    candidate = {
        "interaction_time": "2023-11-15T10:00:00",
        "students": {},
        "courses": {},
        "majors": {},
        "minors": {},
    }
    trigger = RepairTrigger.sequence_filter(
        filter_name="UniversityTaskSequenceFilter.filtersequence_require_exact_exam_conflict_for_negative_enroll",
        prompt="A negative no_exam_conflict enroll_course needs an exact exam-time collision.",
        details={
            "source_filter": (
                "UniversityTaskSequenceFilter.filtersequence_require_exact_exam_conflict_for_negative_enroll"
            ),
            "failed_verifiers": [
                "UniversityTaskSequenceFilter.verifysequence_has_exact_exam_conflict_candidate"
            ],
        },
    )

    result = repair_initial_database(domain_str="university",
        candidate_initial_db=candidate,
        actions=["enroll_course"],
        action_task_perms=[{}],
        action_task_results=[1],
        repair_triggers=[trigger],
    )

    assert UniversityTaskSequenceFilter().verifysequence_has_exact_exam_conflict_candidate(result.database)
    assert list(result.database["students"]) != ["enroll-ready"]
    student = next(iter(result.database["students"].values()))
    assert student["username"] != "enroll-ready"
    assert "CS101" in student["enrolled_courses"]
    assert "STAT250" not in student["enrolled_courses"]
    assert result.database["courses"]["CS101"]["exam_schedule"] == result.database["courses"]["STAT250"]["exam_schedule"]
    assert result.database["courses"]["CS101"]["schedule"] != result.database["courses"]["STAT250"]["schedule"]
    assert result.events[0].rule_id == (
        "university.initial_database.UniversityTaskSequenceFilter.filtersequence_require_exact_exam_conflict_for_negative_enroll"
    )


def test_university_static_calendar_filter_rejects_major_and_minor_period_contradictions() -> None:
    filterer = UniversityTaskSequenceFilter()
    for relation_name in ("within_major_change_period", "within_minor_declaration_period"):
        ok, _prompt, _verifier = filterer.filtersequence_calendar_constraints_static(
            [
                {hashable_dep(("single", relation_name, {})): 1},
                {hashable_dep(("single", relation_name, {})): 0},
            ],
            [1, 1],
        )
        assert not ok, relation_name
