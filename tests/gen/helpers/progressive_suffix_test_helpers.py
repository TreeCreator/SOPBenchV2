from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from env.gen_helpers.sequence_filter.library import LibraryTaskSequenceFilter
from env.helpers import hashable_dep


@dataclass(frozen=True)
class CancelReservationScenario:
    actions: list[str]
    action_task_perms: list[dict[tuple, int]]
    action_task_results: list[int]
    constr_action_results: list[int]
    d0: dict[str, Any]
    d1_bad: dict[str, Any]
    d1_good: dict[str, Any]
    d2_good: dict[str, Any]
    d3_good: dict[str, Any]
    dep_params: dict[str, Any]
    bad_user_known: dict[str, Any]
    good_user_known_first: dict[str, Any]
    good_user_known_second: dict[str, Any]
    good_user_known_third: dict[str, Any]
    full_sequence_prompt: str
    suffix_retry_prompt: str


def build_cancel_reservation_scenario() -> CancelReservationScenario:
    actions = ["cancel_reservation", "cancel_reservation", "cancel_reservation"]
    action_task_perms = [
        {
            hashable_dep(("single", "logged_in_user", {"username": "username"})): 1,
            hashable_dep(("single", "slots_reserved", {"username": "username", "room_id": "room_id", "resv_date": "resv_date", "slots": "slots"})): 1,
        }
        for _ in actions
    ]
    action_task_results = [1, 1, 1]
    constr_action_results = [1, 1, 1]
    d0 = {
        "accounts": {
            "alice": {
                "username": "alice",
                "room_reservation": {
                    "R1": {
                        "reservation_detail": {
                            "times": {
                                "2024-10-10": ["09:00", "10:00", "11:00"]
                            }
                        }
                    }
                },
            }
        }
    }
    d1_bad = {
        "accounts": {
            "alice": {
                "username": "alice",
                "room_reservation": {
                    "R1": {
                        "reservation_detail": {
                            "times": {
                                "2024-10-10": ["11:00"]
                            }
                        }
                    }
                },
            }
        }
    }
    d1_good = {
        "accounts": {
            "alice": {
                "username": "alice",
                "room_reservation": {
                    "R1": {
                        "reservation_detail": {
                            "times": {
                                "2024-10-10": ["10:00", "11:00"]
                            }
                        }
                    }
                },
            }
        }
    }
    d2_good = {
        "accounts": {
            "alice": {
                "username": "alice",
                "room_reservation": {
                    "R1": {
                        "reservation_detail": {
                            "times": {
                                "2024-10-10": ["11:00"]
                            }
                        }
                    }
                },
            }
        }
    }
    d3_good = {
        "accounts": {
            "alice": {
                "username": "alice",
                "room_reservation": {}
            }
        }
    }
    dep_params = {"max_reservation_slots": 3}
    bad_user_known = {"username": "alice", "room_id": "R1", "resv_date": "2024-10-10", "slots": ["09:00", "10:00"]}
    good_user_known_first = {"username": "alice", "room_id": "R1", "resv_date": "2024-10-10", "slots": ["09:00"]}
    good_user_known_second = {"username": "alice", "room_id": "R1", "resv_date": "2024-10-10", "slots": ["10:00"]}
    good_user_known_third = {"username": "alice", "room_id": "R1", "resv_date": "2024-10-10", "slots": ["11:00"]}
    full_sequence_prompt = (
        "Ensure the initial library database includes at least one user with 3 existing room "
        "reservation(s) if you plan to cancel bookings without reserving a room beforehand."
    )
    suffix_retry_prompt = (
        "Ensure the current post-action database state includes at least one user with 2 existing room "
        "reservation(s) if you plan to cancel bookings without reserving a room beforehand."
    )
    return CancelReservationScenario(
        actions=actions,
        action_task_perms=action_task_perms,
        action_task_results=action_task_results,
        constr_action_results=constr_action_results,
        d0=d0,
        d1_bad=d1_bad,
        d1_good=d1_good,
        d2_good=d2_good,
        d3_good=d3_good,
        dep_params=dep_params,
        bad_user_known=bad_user_known,
        good_user_known_first=good_user_known_first,
        good_user_known_second=good_user_known_second,
        good_user_known_third=good_user_known_third,
        full_sequence_prompt=full_sequence_prompt,
        suffix_retry_prompt=suffix_retry_prompt,
    )


def expected_suffix_instruction(instruction_index: int, prompt_text: str) -> str:
    return (
        f"{instruction_index}. [IMPORTANT] Requirement that must still hold after this action:\n"
        f"- {prompt_text}"
    )


def expected_retry_prompt(original_prompt: str, instruction_index: int, prompt_text: str) -> str:
    return original_prompt + "\n\n" + expected_suffix_instruction(instruction_index, prompt_text)


def build_initial_task_payload(database: dict[str, Any], dep_params: dict[str, Any], user_known: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        initial_database_str=json.dumps(database),
        dependency_parameters_str=json.dumps(dep_params),
        user_known_str=json.dumps(user_known),
        valid_user_known_existence_explanation_str="exists",
        valid_user_known_existence_decision_bool=True,
    )


def build_iterative_task_payload(user_known: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        initial_database_str="{}",
        dependency_parameters_str="{}",
        user_known_str=json.dumps(user_known),
        valid_user_known_existence_explanation_str="exists",
        valid_user_known_existence_decision_bool=True,
    )


def build_cancel_reservation_sequence_filter() -> LibraryTaskSequenceFilter:
    return LibraryTaskSequenceFilter()


def deep_copy_db(db: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(db)
