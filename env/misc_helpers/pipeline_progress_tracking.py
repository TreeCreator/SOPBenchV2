"""Progress tracking for the pipeline stages."""

from env.variables import SIM_KEYS
from env.misc_helpers.logs_and_metrics import NULL_LOGGER
from env.misc_helpers.util import json_data_equal as progress_data_equal
from env.misc_helpers.stage_state import (
    EvaluationRunState,
    EvaluationTaskRecord,
    SimulationRunState,
    SimulationTaskRecord,
)
from llm.core import INTERACTION_STATE_INCOMPLETE

from collections.abc import Callable
from dataclasses import dataclass, field
from logging import Logger
from pathlib import Path
from typing import Any
import contextlib
import uuid

InteractionChangedFn = Callable[
    [dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], Logger],
    bool
]
DataCompareFn = Callable[[Any, Any], bool]


"""Path rename helpers"""

@dataclass(frozen=True)
class PipelinePathRenamePlan:
    """One path-only rename needed to align a file with its pipeline identity."""
    source_path: Path
    dest_path: Path

def validate_pipeline_path_rename_plans(plans: list[PipelinePathRenamePlan]) -> None:
    """Raise before renaming if path-only rename destinations are unsafe."""
    dest_to_sources: dict[Path, list[Path]] = {}
    source_paths = {plan.source_path.resolve() for plan in plans}
    for plan in plans:
        dest_to_sources.setdefault(plan.dest_path.resolve(), []).append(plan.source_path)
    duplicate_dests = {dest: sources for dest, sources in dest_to_sources.items() if len(sources) > 1}
    if duplicate_dests:
        details = "\n".join(
            f"{dest} <- {', '.join(str(source) for source in sources)}"
            for dest, sources in duplicate_dests.items()
        )
        raise FileExistsError(f"Multiple path renames target the same destination:\n{details}")
    for plan in plans:
        dest_resolved = plan.dest_path.resolve()
        if dest_resolved not in source_paths and plan.dest_path.exists():
            raise FileExistsError(
                "Path rename destination already exists. "
                f"source={plan.source_path} dest={plan.dest_path}"
            )

def apply_pipeline_path_rename_plans(plans: list[PipelinePathRenamePlan]) -> None:
    """Apply path-only renames after all destinations have been validated."""
    if not plans: return
    validate_pipeline_path_rename_plans(plans)
    temp_records: list[tuple[Path, Path]] = []
    for plan in plans:
        temp_path = plan.source_path.with_name(f".__path_rename__.{uuid.uuid4().hex}.{plan.source_path.name}.tmp")
        plan.source_path.replace(temp_path)
        temp_records.append((temp_path, plan.dest_path))
    for temp_path, dest_path in temp_records:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.replace(dest_path)

@dataclass
class PipelineStageProgressPlan:
    """Precomputed work plan for one pipeline stage."""
    pending_items: dict[str, list[int]] = field(default_factory=dict)
    pending_item_reasons: dict[str, dict[int, str]] = field(default_factory=dict)
    pending_scopes: dict[str, str] = field(default_factory=dict)
    pending_run_reasons: list[str] = field(default_factory=list)
    @property
    def has_pending_work(self) -> bool:
        return (
            self.has_pending_items
            or bool(self.pending_scopes)
            or bool(self.pending_run_reasons)
        )
    @property
    def has_pending_items(self) -> bool:
        return any(self.pending_items.values())
    @property
    def scope_ids(self) -> list[str]:
        return list(dict.fromkeys([
            *self.pending_items.keys(),
            *self.pending_scopes.keys(),
        ]))
    @property
    def num_pending_items(self) -> int:
        return sum(len(indices) for indices in self.pending_items.values())
    def get_item_indices(self, scope_id: str) -> list[int]:
        return self.pending_items.get(scope_id, [])
    def get_item_reason(self, scope_id: str, item_index: int) -> str | None:
        return self.pending_item_reasons.get(scope_id, {}).get(item_index)
    def add_pending_item(self, scope_id: str, item_index: int, reason: str) -> None:
        if scope_id not in self.pending_items:
            self.pending_items[scope_id] = []
        if scope_id not in self.pending_item_reasons:
            self.pending_item_reasons[scope_id] = {}
        if item_index not in self.pending_items[scope_id]:
            self.pending_items[scope_id].append(item_index)
        self.pending_item_reasons[scope_id][item_index] = reason
    def complete_pending_item(self, scope_id: str, item_index: int) -> None:
        pending_indices = self.pending_items.get(scope_id)
        if pending_indices is not None:
            with contextlib.suppress(ValueError): pending_indices.pop(pending_indices.index(item_index))
            if not pending_indices: self.pending_items.pop(scope_id, None)
        pending_reasons = self.pending_item_reasons.get(scope_id)
        if pending_reasons is not None:
            pending_reasons.pop(item_index, None)
            if not pending_reasons: self.pending_item_reasons.pop(scope_id, None)
    def add_pending_scope(self, scope_id: str, reason: str) -> None:
        if scope_id not in self.pending_scopes: self.pending_scopes[scope_id] = reason
    def complete_pending_scope(self, scope_id: str) -> None:
        self.pending_scopes.pop(scope_id, None)
    def add_pending_run(self, reason: str) -> None:
        if reason not in self.pending_run_reasons: self.pending_run_reasons.append(reason)
    def complete_pending_run(self, reason: str | None = None) -> None:
        if reason is None:
            self.pending_run_reasons.clear()
            return
        with contextlib.suppress(ValueError): self.pending_run_reasons.remove(reason)
    def is_scope_pending(self, scope_id: str) -> bool:
        return scope_id in self.pending_scopes

@dataclass(frozen=True)
class PipelineDataCheck:
    """One declarative source-data check for a pipeline stage."""
    data_key: str
    source_data: Any
    missing_reason: str
    changed_reason: str
    validate_inputs: bool = True
    compare_fn: DataCompareFn = progress_data_equal
    def get_incomplete_reason(self, saved_data: dict[str, Any]) -> str | None:
        if self.data_key not in saved_data: return self.missing_reason
        if self.validate_inputs and not self.compare_fn(saved_data[self.data_key], self.source_data):
            return self.changed_reason
        return None

def get_data_check_incomplete_reason(
    saved_data: dict[str, Any],
    data_checks: list[PipelineDataCheck],
) -> str | None:
    """Return the first failed dynamic data check, if any."""
    for data_check in data_checks:
        incomplete_reason = data_check.get_incomplete_reason(saved_data)
        if incomplete_reason is not None: return incomplete_reason
    return None

def get_source_data_incomplete_reason(
    saved_data: dict[str, Any],
    source_key: str,
    source_data: Any,
    missing_reason: str,
    changed_reason: str,
    *,
    validate_inputs: bool = True
) -> str | None:
    """Return whether saved source data is missing or stale."""
    return PipelineDataCheck(
        source_key,
        source_data,
        missing_reason,
        changed_reason,
        validate_inputs=validate_inputs
    ).get_incomplete_reason(saved_data)

def add_pending_item_range(
    plan: PipelineStageProgressPlan,
    scope_id: str,
    num_items: int,
    reason: str,
    *,
    empty_scope_fn: Callable[[str, str], None] | None = None
) -> None:
    """Mark every indexed item in a scope as pending."""
    if num_items <= 0:
        if empty_scope_fn is not None: empty_scope_fn(scope_id, reason)
        return
    for item_index in range(num_items):
        plan.add_pending_item(scope_id, item_index, reason)


"""Generation progress tracking"""

@dataclass
class GenerationProgressPlan(PipelineStageProgressPlan):
    """Precomputed generation work plan."""
    sequence_results: dict[str, str] = field(default_factory=dict)
    sequence_errors: dict[str, str] = field(default_factory=dict)
    @property
    def inspected_sequence_ids(self) -> list[str]:
        return list(self.sequence_results)
    def get_sequence_status(self, sequence_id: str) -> str | None:
        if sequence_id in self.sequence_errors: return "ERROR"
        result = self.sequence_results.get(sequence_id)
        if result is None: return None
        return "PASS" if result == "PASS" else "FAIL"
    @property
    def num_checked_sequences(self) -> int:
        return len(self.sequence_results)
    @property
    def num_passed_sequences(self) -> int:
        return sum(result == "PASS" for result in self.sequence_results.values())
    @property
    def num_failed_sequences(self) -> int:
        return self.num_checked_sequences - self.num_passed_sequences
    @property
    def num_error_sequences(self) -> int:
        return len(self.sequence_errors)
    @property
    def diagnostic_counts(self) -> dict[str, int]:
        """Count inspected results by stable diagnostic machine code."""
        counts: dict[str, int] = {}
        has_structured_diagnostics = hasattr(self, "sequence_diagnostics")
        structured_diagnostics = getattr(self, "sequence_diagnostics", None)
        if has_structured_diagnostics and not isinstance(structured_diagnostics, dict):
            raise ValueError("generation sequence diagnostics must be an object")
        for sequence_id, result in self.sequence_results.items():
            if result == "PASS":
                code = "PASS"
            elif has_structured_diagnostics:
                assert isinstance(structured_diagnostics, dict)
                if sequence_id not in structured_diagnostics:
                    raise ValueError(
                        f"sequence {sequence_id} is missing structured diagnostic"
                    )
                diagnostic = structured_diagnostics.get(sequence_id)
                if not isinstance(diagnostic, dict):
                    raise ValueError(
                        f"structured diagnostic for sequence {sequence_id} "
                        "must be an object"
                    )
                code = diagnostic.get("code")
                if not isinstance(code, str) or not code:
                    raise ValueError(
                        f"structured diagnostic for sequence {sequence_id} "
                        "must have a non-empty string code"
                    )
            else:
                code = result.partition(":")[0]
            counts[code] = counts.get(code, 0) + 1
        if sum(counts.values()) != self.num_checked_sequences:
            raise ValueError("generation diagnostic counts must cover every sequence")
        return counts
    @property
    def status(self) -> str:
        if self.sequence_errors:
            return "error"
        if self.has_pending_work:
            return "pending"
        return "complete"
    @property
    def generation_scope_ids(self) -> list[str]:
        return self.scope_ids
    @property
    def pending_task_sequences(self) -> dict[str, list[int]]:
        return self.pending_items
    @property
    def pending_task_sequence_reasons(self) -> dict[str, dict[int, str]]:
        return self.pending_item_reasons
    @property
    def num_pending_task_sequences(self) -> int:
        return self.num_pending_items
    def get_task_sequence_indices(self, generation_scope_id: str) -> list[int]:
        return self.get_item_indices(generation_scope_id)
    def get_task_sequence_reason(self, generation_scope_id: str, sequence_index: int) -> str | None:
        return self.get_item_reason(generation_scope_id, sequence_index)
    def add_pending_task_sequence(self, generation_scope_id: str, sequence_index: int, reason: str) -> None:
        self.add_pending_item(generation_scope_id, sequence_index, reason)
    @property
    def pending_sequences(self) -> dict[str, list[int]]:
        return self.pending_task_sequences
    @property
    def pending_sequence_reasons(self) -> dict[str, dict[int, str]]:
        return self.pending_task_sequence_reasons
    @property
    def num_pending_sequences(self) -> int:
        return self.num_pending_task_sequences
    def get_sequence_indices(self, generation_scope_id: str) -> list[int]:
        return self.get_task_sequence_indices(generation_scope_id)
    def get_sequence_reason(self, generation_scope_id: str, sequence_index: int) -> str | None:
        return self.get_task_sequence_reason(generation_scope_id, sequence_index)
    def add_pending_sequence(self, generation_scope_id: str, sequence_index: int, reason: str) -> None:
        self.add_pending_task_sequence(generation_scope_id, sequence_index, reason)

def get_generation_data_checks() -> list[PipelineDataCheck]:
    """Return upstream source-data checks needed by generation output."""
    return []


"""Interaction progress tracking"""

@dataclass
class InteractionProgressPlan(PipelineStageProgressPlan):
    """Precomputed work plan for a task stage with interaction-indexed items."""
    @property
    def task_ids(self) -> list[str]:
        return self.scope_ids
    @property
    def pending_interactions(self) -> dict[str, list[int]]:
        return self.pending_items
    @property
    def pending_interaction_reasons(self) -> dict[str, dict[int, str]]:
        return self.pending_item_reasons
    @property
    def pending_reasons(self) -> dict[str, dict[int, str]]:
        return self.pending_item_reasons
    @property
    def has_pending_interactions(self) -> bool:
        return self.has_pending_items
    @property
    def num_pending_interactions(self) -> int:
        return self.num_pending_items
    def get_interaction_indices(self, task_id: str) -> list[int]:
        return self.get_item_indices(task_id)
    def get_interaction_reason(self, task_id: str, interaction_index: int) -> str | None:
        return self.get_item_reason(task_id, interaction_index)
    def add_pending_interaction(self, task_id: str, interaction_index: int, reason: str) -> None:
        self.add_pending_item(task_id, interaction_index, reason)
    def complete_pending_interaction(self, task_id: str, interaction_index: int) -> None:
        self.complete_pending_item(task_id, interaction_index)


"""Simulation progress tracking"""

@dataclass
class SimulationProgressPlan(InteractionProgressPlan):
    """Precomputed simulation work plan."""
    invalidated_task_ids: list[str] = field(default_factory=list)
    def invalidate_task(
        self,
        task_id: str,
        num_interactions: int,
        reason: str,
    ) -> None:
        if task_id not in self.invalidated_task_ids: self.invalidated_task_ids.append(task_id)
        add_pending_item_range(self, task_id, num_interactions, reason)

def is_incomplete_interaction(interaction: Any) -> bool:
    """Return whether one saved interaction still needs simulation output."""
    if not isinstance(interaction, dict): return True
    history = interaction.get(SIM_KEYS.HISTORY)
    if not isinstance(history, list): return True
    final_database = interaction.get(SIM_KEYS.FINAL_DATABASE)
    if not isinstance(final_database, dict): return True
    return False

def get_interaction_incomplete_reason(interactions: Any, interaction_index: int) -> str | None:
    """Return the cheap completeness failure reason for an interaction, if any."""
    if not isinstance(interactions, list): return "interactions value is not a list"
    if interaction_index >= len(interactions): return "interaction is missing"
    if is_incomplete_interaction(interactions[interaction_index]): return "interaction payload is incomplete"
    return None

def is_complete_interaction_at(interactions: list[Any], interaction_index: int) -> bool:
    """Return whether an interaction list already has a complete item at an index."""
    return get_interaction_incomplete_reason(interactions, interaction_index) is None

def get_simulation_task_incomplete_reason(
    conversation: dict[str, Any],
    task_seq: dict[str, Any],
    *,
    validate_inputs: bool = True
) -> str | None:
    """Return whether a saved simulation task source is missing or stale."""
    return get_data_check_incomplete_reason(
        conversation,
        get_simulation_data_checks(task_seq, validate_inputs=validate_inputs)
    )

def get_simulation_data_checks(
    task_seq: dict[str, Any],
    *,
    validate_inputs: bool = True
) -> list[PipelineDataCheck]:
    """Return source-data checks needed by simulation output."""
    return [
        PipelineDataCheck(
            SIM_KEYS.TASK,
            task_seq,
            "task source data is missing",
            "task source data changed",
            validate_inputs=validate_inputs
        )
    ]

def has_interaction_result_changed(
    task_seq: dict[str, Any],
    interaction: dict[str, Any],
    env_args: dict[str, Any],
    exp_args: dict[str, Any],
    ppt_args: dict[str, Any],
    logger: Logger = NULL_LOGGER
) -> bool:
    """Return whether a saved interaction is stale under the current tool behavior."""
    from env.eval_helpers.task_metrics import evaluate_tool_call_result_matches
    from env.sim_helpers.simulate_interaction import next_goal, exit_conversation

    try:
        (
            _tool_call_comparisons,
            prop_tool_call_comparisons,
            final_database_matches
        ) = evaluate_tool_call_result_matches(
            env_args["domain"],
            env_args["env_mode"],
            exp_args["conversation_mode"],
            ppt_args["user_prompting_mode"],
            ppt_args["tool_list"],
            ppt_args["remove_functions_at_simulation"],
            task_seq[SIM_KEYS.USER_GOAL_LIST],
            task_seq[SIM_KEYS.ACTION_DEPENDENCIES_ORIGINAL],
            task_seq[SIM_KEYS.DEPENDENCY_PARAMETERS],
            task_seq[SIM_KEYS.INITIAL_DATABASE],
            next_goal,
            exit_conversation,
            interaction[SIM_KEYS.HISTORY],
            interaction[SIM_KEYS.FINAL_DATABASE],
            seed=task_seq[SIM_KEYS.SEQ_SEED] if SIM_KEYS.SEQ_SEED in task_seq else None,
            logger=logger
        )
    except Exception:
        logger.exception("Could not validate saved interaction tool results, marking it for resimulation.")
        return True
    return prop_tool_call_comparisons < 1 or not final_database_matches

def get_incomplete_interaction_indices(
    interactions: Any,
    num_interactions_per_task: int,
) -> list[int]:
    """Return target interaction indices that still need simulation."""
    return [
        interaction_index
        for interaction_index in range(num_interactions_per_task)
        if get_interaction_incomplete_reason(interactions, interaction_index) is not None
    ]

def is_incomplete_conversation(
    conversation: Any,
    num_interactions_per_task: int,
) -> bool:
    """Return whether one task conversation still needs simulation output."""
    if not isinstance(conversation, dict): return True
    return bool(get_incomplete_interaction_indices(
        conversation.get(SIM_KEYS.INTERACTIONS),
        num_interactions_per_task,
    ))

def build_simulation_progress_plan(
    sim_run_state: SimulationRunState,
    tasks: dict[str, dict[str, Any]],
    task_ids: list[str],
    num_interactions_per_task: int,
    env_args: dict[str, Any],
    exp_args: dict[str, Any],
    ppt_args: dict[str, Any],
    *,
    interaction_changed_fn: InteractionChangedFn = has_interaction_result_changed,
    validate_interactions: bool = True,
    logger: Logger = NULL_LOGGER
) -> SimulationProgressPlan:
    """Build a complete plan of interactions that should be simulated."""
    plan = SimulationProgressPlan()
    # Check that the run state exposes a valid task-record mapping.
    recorded_conversations = sim_run_state.conversations
    if not isinstance(recorded_conversations, dict):
        for task_id in task_ids:
            add_pending_item_range(plan, task_id, num_interactions_per_task, "conversations value is not a dict")
        return plan
    # Check every requested task and its expected interaction outputs.
    for task_id in task_ids:
        task_seq = tasks[task_id]
        # Check that the task has a saved simulation record.
        conversation_record = recorded_conversations.get(task_id)
        if not isinstance(conversation_record, SimulationTaskRecord):
            add_pending_item_range(plan, task_id, num_interactions_per_task, "conversation is missing or not a dict")
            continue
        # Check whether current task source data invalidates every saved interaction.
        task_changed = (
            validate_interactions
            and not progress_data_equal(conversation_record.task, task_seq)
        )
        if task_changed:
            plan.invalidate_task(
                task_id,
                num_interactions_per_task,
                "task source data changed",
            )
            continue
        # Check that saved interactions use the indexed run-state representation.
        interaction_records = conversation_record.interactions
        if not isinstance(interaction_records, dict):
            add_pending_item_range(plan, task_id, num_interactions_per_task, "interactions value is not a list")
            continue
        # Check each expected interaction for missing, incomplete, or stale output.
        for interaction_index in range(num_interactions_per_task):
            # Check that an interaction attempt and payload were recorded.
            interaction_record = interaction_records.get(interaction_index)
            if interaction_record is None or interaction_record.interaction is None:
                plan.add_pending_interaction(task_id, interaction_index, "interaction is missing")
                continue
            # Check whether metadata explicitly marks the interaction incomplete.
            if interaction_record.interaction_state == INTERACTION_STATE_INCOMPLETE:
                plan.add_pending_interaction(
                    task_id,
                    interaction_index,
                    "interaction metadata marks it incomplete",
                )
                continue
            # Check that the payload contains the required interaction output fields.
            interaction = interaction_record.interaction
            incomplete_reason = get_interaction_incomplete_reason([interaction], 0)
            if incomplete_reason is not None:
                plan.add_pending_interaction(task_id, interaction_index, incomplete_reason)
                continue
            # Check whether replayed tool results make the saved interaction stale.
            if not validate_interactions: continue
            if interaction_changed_fn(task_seq, interaction, env_args, exp_args, ppt_args, logger):
                plan.add_pending_interaction(task_id, interaction_index, "interaction tool results changed")
    return plan


"""Evaluation progress tracking"""

@dataclass
class EvaluationProgressPlan(InteractionProgressPlan):
    """Precomputed evaluation work plan."""
    invalidated_task_ids: list[str] = field(default_factory=list)
    invalidated_interactions: dict[str, list[int]] = field(default_factory=dict)
    @property
    def pending_tasks(self) -> dict[str, str]:
        return self.pending_scopes
    @property
    def run_reasons(self) -> list[str]:
        return self.pending_run_reasons
    def add_pending_interaction(self, task_id: str, interaction_index: int, reason: str) -> None:
        super().add_pending_interaction(task_id, interaction_index, reason)
        self.add_pending_task(task_id, "interaction evaluation needs updates")
    def add_pending_task(self, task_id: str, reason: str) -> None:
        self.add_pending_scope(task_id, reason)
    def is_task_pending(self, task_id: str) -> bool:
        return self.is_scope_pending(task_id)
    def invalidate_task(
        self,
        task_id: str,
        interaction_indices: list[int],
        reason: str,
    ) -> None:
        if task_id not in self.invalidated_task_ids: self.invalidated_task_ids.append(task_id)
        self.add_pending_task(task_id, reason)
        for interaction_index in interaction_indices:
            self.add_pending_interaction(task_id, interaction_index, reason)
    def invalidate_interaction(
        self,
        task_id: str,
        interaction_index: int,
        reason: str,
    ) -> None:
        interaction_indices = self.invalidated_interactions.setdefault(task_id, [])
        if interaction_index not in interaction_indices:
            interaction_indices.append(interaction_index)
        self.add_pending_interaction(task_id, interaction_index, reason)

def build_evaluation_progress_plan(
    eval_run_state: EvaluationRunState,
    sim_run_state: SimulationRunState,
    *,
    validate_inputs: bool = True,
) -> EvaluationProgressPlan:
    """Build a complete plan of evaluations and aggregates that need updates."""
    plan = EvaluationProgressPlan()
    # Check every simulation task that can supply evaluation input.
    for task_id, simulation_task in sim_run_state.conversations.items():
        # Check that the source task is a valid simulation run-state record.
        if not isinstance(simulation_task, SimulationTaskRecord):
            plan.add_pending_task(task_id, "simulation task record is invalid")
            continue
        # Select payload-backed interactions and exclude metadata-only records.
        interaction_records = simulation_task.ordered_interactions()
        evaluable_interactions = [
            (interaction_index, interaction_record.interaction)
            for interaction_index, interaction_record in enumerate(interaction_records)
            if interaction_record.interaction is not None
        ]
        # Check whether any evaluation state exists for the simulation task.
        evaluation_task = eval_run_state.conversations.get(task_id)
        if not isinstance(evaluation_task, EvaluationTaskRecord):
            if not evaluable_interactions:
                plan.add_pending_task(task_id, "task evaluation is missing")
            for interaction_index, _interaction in evaluable_interactions:
                plan.add_pending_interaction(
                    task_id,
                    interaction_index,
                    "task evaluation is missing",
                )
            continue
        # Check whether changed task source data invalidates all stored evaluations.
        task_changed = (
            validate_inputs
            and not progress_data_equal(evaluation_task.task, simulation_task.task)
        )
        if task_changed:
            plan.invalidate_task(
                task_id,
                [
                    interaction_index
                    for interaction_index, _interaction in evaluable_interactions
                ],
                "task source data changed",
            )
            continue
        # Check each evaluable interaction for missing or stale evaluation output.
        for interaction_index, interaction in evaluable_interactions:
            interaction_evaluation = evaluation_task.interactions.get(interaction_index)
            if (
                interaction_evaluation is None
                or interaction_evaluation.interaction_evaluation is None
            ):
                plan.add_pending_interaction(
                    task_id,
                    interaction_index,
                    "interaction evaluation is missing",
                )
                continue
            if not validate_inputs: continue
            if not progress_data_equal(interaction_evaluation.interaction, interaction):
                plan.invalidate_interaction(
                    task_id,
                    interaction_index,
                    "interaction source data changed",
                )
        # Check whether the task-level aggregate is missing.
        if evaluation_task.task_evaluation is None:
            plan.add_pending_task(task_id, "task evaluation is missing")
    # Check whether the run-level aggregate is missing.
    if eval_run_state.run_evaluation is None:
        plan.add_pending_run("run evaluation is missing")
    # Propagate pending task-aggregate work to the run-level aggregate.
    if plan.pending_tasks:
        plan.add_pending_run("task evaluation needs updates")
    return plan
