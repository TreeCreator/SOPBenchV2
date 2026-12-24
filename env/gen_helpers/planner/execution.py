from __future__ import annotations

from typing import Any

from env.gen_helpers.planner.types import BlueprintExecutionState


def initialize_execution_state(_planning_result: Any) -> BlueprintExecutionState:
    return BlueprintExecutionState(accepted_prefix_length=0)


def advance_execution_state(
    execution_state: BlueprintExecutionState,
    _planning_result: Any,
    accepted_step_index: int,
) -> BlueprintExecutionState:
    del execution_state
    return BlueprintExecutionState(accepted_prefix_length=accepted_step_index + 1)
