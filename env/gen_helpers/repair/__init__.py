from __future__ import annotations

from typing import Any, Mapping, Sequence

from .base import (
    BaseSemanticRepair,
    DatabaseRepairResult,
    RepairEvent,
    RepairRule,
    RepairRuleResult,
    RepairTrigger,
    canonical_trigger_identity,
)
from .abcd import ABCDInitialDatabaseRepair
from .hotel import (
    HotelInitialDatabaseRepair,
)
from .university import (
    UniversityInitialDatabaseRepair,
)


def repair_initial_database(
    *,
    domain_str: str,
    candidate_initial_db: Mapping[str, Any],
    repair_triggers: Sequence[RepairTrigger],
    actions: Sequence[str] | None = None,
    action_task_perms: Sequence[Mapping[tuple, int]] | None = None,
    action_task_results: Sequence[int] | None = None,
    constr_action_results: Sequence[int] | None = None,
    dep_params: Mapping[str, Any] | None = None,
) -> DatabaseRepairResult:
    if not repair_triggers:
        return DatabaseRepairResult(database=dict(candidate_initial_db), events=[])
    common_kwargs = {
        "triggers": repair_triggers,
        "actions": actions or (),
        "action_task_perms": action_task_perms or (),
        "action_task_results": action_task_results,
        "constr_action_results": constr_action_results,
        "dep_params": dep_params,
    }
    if domain_str == "abcd":
        return ABCDInitialDatabaseRepair(seed="abcd-initial").repair_database(
            candidate_initial_db,
            **common_kwargs,
        )
    if domain_str == "hotel":
        return HotelInitialDatabaseRepair(seed="hotel-initial").repair_database(
            candidate_initial_db,
            **common_kwargs,
        )
    if domain_str == "university":
        return UniversityInitialDatabaseRepair(seed="university-initial").repair_database(
            candidate_initial_db,
            **common_kwargs,
        )
    return DatabaseRepairResult(database=dict(candidate_initial_db), events=[])


__all__ = [
    "DatabaseRepairResult",
    "BaseSemanticRepair",
    "RepairEvent",
    "RepairRule",
    "RepairRuleResult",
    "RepairTrigger",
    "canonical_trigger_identity",
    "repair_initial_database",
]
