"""Exact generation run identity and split-file resolution."""

from __future__ import annotations

import copy
import itertools
import json
import re
from argparse import ArgumentParser, Namespace
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from env.gen_helpers.generation_diagnostics import (
    DETERMINISTIC_REPAIR_ISSUE_CODES,
    FROZEN_BLUEPRINT_TERMINAL_ISSUE_CODES,
    POST_MIGRATION_ISSUE_CODES,
    SCENARIO_REGENERATION_ISSUE_CODES,
    TERMINAL_REPAIR_UNAVAILABLE_ISSUE_CODES,
    UNAVAILABLE_OR_ERROR_ISSUE_CODES,
    int_to_hex_counter,
)
from env.gen_helpers.generation_directory_handles import GenerationDirectoryHandles
from env.gen_helpers.sequence_identity import (
    build_constraint_result_vector,
    canonical_dependency_identity,
    canonical_single_parameters,
    decode_constraint_result_vectors,
    reconstruct_paired_sequence_identity,
)
from env.gen_helpers.task_permutation import (
    gather_dependency_original_permutations,
    get_generation_facing_task_perm,
)
from env.helpers import (
    InvalidConstraintOption,
    expand_action_dependencies_for_persistence,
    dfsgather_constr_singles_dep_set,
    get_action_parameters,
    reconstruct_enriched_action_dependencies,
)
from env.misc_helpers.pipeline_progress_tracking import GenerationProgressPlan

from env.gen_helpers.generation_run_index import (
    GenerationRunIdentityKey,
    _resolve_generation_run_index_entry_locked,
    build_generation_run_identity_key,
    require_owned_regular_file,
)
from env.gen_helpers.generation_persistence import (
    CommittedGenerationPairView,
    CompleteValidationDecision,
    canonical_persisted_json_value,
)
from env.gen_helpers.generation_repair import (
    GenerationRunRepairResult,
    InvalidRepairOutcomeMetadata,
    RepairClassification,
    build_repair_outcome_metadata,
    validate_repaired_task_info_replay_evidence_schema,
    validate_repair_outcome_metadata,
)
from env.misc_helpers.arg_encoding import LoadedRun
from env.misc_helpers.data_read_and_write import (
    GENERATION_TASKS_INFO_RUN_TYPE,
    GENERATION_TASKS_RUN_TYPE,
    GenerationSplitState,
    generation_pair_transaction_has_pending_evidence,
    is_generation_tasks_document,
    is_generation_tasks_info_document,
    load_single_run_json,
    load_single_run_json_bytes,
    normalize_generation_tasks,
)
from env.misc_helpers.lock_manager import dir_lock
from env.variables import GEN_KEYS, REPLAY_EVIDENCE_SCHEMA_VERSION


GenerationArgGroups = tuple[list[str], list[str], list[str]]
_JSON_SAFE_CONTEXT_ERROR = "generation validation issue context must be JSON-safe"


def _require_string_json_object_keys(
    value: Any, seen_container_ids: set[int] | None = None
) -> None:
    if not isinstance(value, (Mapping, list, tuple)):
        return
    if seen_container_ids is None:
        seen_container_ids = set()
    container_id = id(value)
    if container_id in seen_container_ids:
        return
    seen_container_ids.add(container_id)
    if isinstance(value, Mapping):
        for key, nested_value in value.items():
            if not isinstance(key, str):
                raise TypeError(_JSON_SAFE_CONTEXT_ERROR)
            _require_string_json_object_keys(nested_value, seen_container_ids)
        return
    for nested_value in value:
        _require_string_json_object_keys(nested_value, seen_container_ids)


@dataclass(frozen=True)
class GenerationRunIdentity:
    """Canonical semantic identity owned by one normalized generation invocation."""

    run_dir: Path
    identity: GenerationRunIdentityKey
    scope_id: str


@dataclass(frozen=True)
class GenerationRunPair:
    """One validated generation tasks/tasks-info pair."""

    task_path: Path
    task_info_path: Path
    scope_id: str


@dataclass(frozen=True)
class GenerationRunPairSnapshot:
    pair: GenerationRunPair
    tasks_run: LoadedRun
    tasks_info_run: LoadedRun
    directory_handles: GenerationDirectoryHandles | None = None


class GenerationRecoveryRequired(RuntimeError):
    """A pending pair transaction must be recovered by a mutating controller."""


def generation_pair_snapshot_from_committed_view(
    view: CommittedGenerationPairView,
) -> GenerationRunPairSnapshot:
    """Convert an isolated committed view without lock, recovery, or resolution."""
    return GenerationRunPairSnapshot(
        pair=GenerationRunPair(
            task_path=view.task_path,
            task_info_path=view.task_info_path,
            scope_id=view.scope_id,
        ),
        tasks_run=LoadedRun(
            path=view.tasks_run.path,
            document=copy.deepcopy(view.tasks_run.document),
            args=copy.deepcopy(view.tasks_run.args),
            run_type=view.tasks_run.run_type,
        ),
        tasks_info_run=LoadedRun(
            path=view.tasks_info_run.path,
            document=copy.deepcopy(view.tasks_info_run.document),
            args=copy.deepcopy(view.tasks_info_run.args),
            run_type=view.tasks_info_run.run_type,
        ),
        directory_handles=None,
    )


@dataclass(frozen=True)
class GenerationValidationIssue:
    """Stable dry-run issue code plus sequence-specific evidence."""

    code: str
    explanation: str
    replay_trace: tuple[Any, ...] = ()
    context: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.context, dict):
            raise TypeError("generation validation issue context must be an object")
        _require_string_json_object_keys(self.context)
        try:
            normalized = json.loads(json.dumps(self.context, allow_nan=False))
        except (TypeError, ValueError) as error:
            raise TypeError(_JSON_SAFE_CONTEXT_ERROR) from error
        object.__setattr__(self, "context", normalized)

    def render(self) -> str:
        return f"{self.code}: {self.explanation}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "explanation": self.explanation,
            "context": copy.deepcopy(self.context),
        }


@dataclass
class GenerationValidationPlan(GenerationProgressPlan):
    """Generation work plan with an explicit result for every expected sequence."""

    run_issues: list[GenerationValidationIssue] = field(default_factory=list)
    sequence_replay_traces: dict[str, tuple[Any, ...]] = field(default_factory=dict)
    sequence_diagnostics: dict[str, dict[str, Any]] = field(default_factory=dict)


def generation_validation_issue_codes(
    plan: GenerationValidationPlan,
) -> dict[str, str]:
    """Extract stable first-issue codes for deterministic run repair."""
    return {
        sequence_id: rendered.partition(":")[0]
        for sequence_id, rendered in plan.sequence_results.items()
        if rendered != "PASS"
    }


def _first_validation_result_code(rendered: object) -> str | None:
    if not isinstance(rendered, str) or not rendered:
        return None
    return "PASS" if rendered == "PASS" else rendered.partition(":")[0]


def repair_result_with_candidate_diagnostics(
    repair_result: GenerationRunRepairResult,
    candidate_plan: GenerationValidationPlan,
) -> GenerationRunRepairResult:
    """Record each repaired sequence's exact legitimate first candidate issue."""
    repaired_ids = {
        sequence_id
        for sequence_id, classification in repair_result.classifications.items()
        if classification is RepairClassification.REPAIRED
    }
    if not repaired_ids.issubset(candidate_plan.sequence_results):
        raise InvalidRepairOutcomeMetadata(
            "candidate validation results are incomplete for repaired sequences"
        )
    post_repair_issues: dict[str, str] = {}
    for sequence_id in sorted(repaired_ids):
        candidate_code = _first_validation_result_code(
            candidate_plan.sequence_results[sequence_id]
        )
        if candidate_code is None:
            raise InvalidRepairOutcomeMetadata(
                "candidate validation result is malformed"
            )
        if candidate_code == "PASS":
            continue
        if candidate_code not in POST_MIGRATION_ISSUE_CODES:
            raise InvalidRepairOutcomeMetadata(
                "candidate validation result is not a legitimate post-migration issue"
            )
        post_repair_issues[sequence_id] = candidate_code
    return GenerationRunRepairResult(
        tasks=repair_result.tasks,
        tasks_info=repair_result.tasks_info,
        classifications=repair_result.classifications,
        post_repair_issues=post_repair_issues,
    )


def evaluate_repaired_generation_pair(
    *,
    source_snapshot: GenerationRunPairSnapshot,
    source_plan: GenerationValidationPlan,
    candidate_snapshot: GenerationRunPairSnapshot,
    candidate_plan: GenerationValidationPlan,
    repair_result: GenerationRunRepairResult,
    expected_repair_outcome: dict[str, Any],
) -> CompleteValidationDecision[GenerationValidationPlan]:
    """Apply the classification-aware complete acceptance policy without I/O."""

    def reject(reason: str) -> CompleteValidationDecision[GenerationValidationPlan]:
        return CompleteValidationDecision(False, candidate_plan, reason)

    if candidate_plan.run_issues:
        return reject("complete validation reported a run-level issue")
    if candidate_plan.sequence_errors:
        return reject("complete validation reported a validator error")
    source_tasks = source_snapshot.tasks_run.document.get(GEN_KEYS.TASKS)
    source_info = source_snapshot.tasks_info_run.document.get(GEN_KEYS.TASKS_INFO)
    candidate_tasks = candidate_snapshot.tasks_run.document.get(GEN_KEYS.TASKS)
    candidate_info = candidate_snapshot.tasks_info_run.document.get(
        GEN_KEYS.TASKS_INFO
    )
    if not all(
        isinstance(value, dict)
        for value in (source_tasks, source_info, candidate_tasks, candidate_info)
    ):
        return reject("complete validation pair maps are malformed")
    assert isinstance(source_tasks, dict)
    assert isinstance(source_info, dict)
    assert isinstance(candidate_tasks, dict)
    assert isinstance(candidate_info, dict)
    candidate_sequence_ids = set(candidate_tasks) | set(candidate_info)
    source_sequence_ids = set(source_tasks) | set(source_info)
    if source_sequence_ids != candidate_sequence_ids:
        return reject("complete validation sequence coverage changed")
    try:
        persisted_repaired_tasks = canonical_persisted_json_value(
            repair_result.tasks
        )
        persisted_repaired_info = canonical_persisted_json_value(
            repair_result.tasks_info
        )
    except (TypeError, ValueError):
        return reject("complete validation repair result is not persistable JSON")
    if (
        candidate_tasks != persisted_repaired_tasks
        or candidate_info != persisted_repaired_info
        or set(repair_result.classifications) != candidate_sequence_ids
    ):
        return reject("complete validation candidate disagrees with repair result")
    if not all(
        isinstance(sequence_id, str)
        and type(classification) is RepairClassification
        for sequence_id, classification in repair_result.classifications.items()
    ):
        return reject("complete validation classifications are malformed")
    try:
        validate_repaired_task_info_replay_evidence_schema(
            tasks_info=persisted_repaired_info,
            classifications=repair_result.classifications,
        )
    except ValueError:
        return reject(
            "complete validation repaired task-info lacks replay evidence schema"
        )
    try:
        if build_repair_outcome_metadata(repair_result) != expected_repair_outcome:
            return reject("complete validation metadata disagrees with repair result")
    except InvalidRepairOutcomeMetadata:
        return reject("complete validation repair result metadata is invalid")

    tasks_run_info = candidate_snapshot.tasks_run.document.get(GEN_KEYS.INFO)
    sibling_run_info = candidate_snapshot.tasks_info_run.document.get(GEN_KEYS.INFO)
    if not isinstance(tasks_run_info, dict) or not isinstance(
        sibling_run_info, dict
    ):
        return reject("complete validation wrapper metadata is malformed")
    tasks_metadata = tasks_run_info.get(GEN_KEYS.REPAIR_OUTCOME)
    sibling_metadata = sibling_run_info.get(GEN_KEYS.REPAIR_OUTCOME)
    if (
        tasks_metadata != expected_repair_outcome
        or sibling_metadata != expected_repair_outcome
    ):
        return reject("complete validation repair metadata disagrees")
    try:
        validate_repair_outcome_metadata(
            tasks_metadata,
            sequence_ids=candidate_sequence_ids,
        )
    except InvalidRepairOutcomeMetadata:
        return reject("complete validation repair metadata is invalid")

    if set(candidate_plan.sequence_results) != candidate_sequence_ids:
        return reject("complete validation results are incomplete")
    if not candidate_sequence_ids.issubset(source_plan.sequence_results):
        return reject("source validation results are incomplete")

    for sequence_id in sorted(candidate_sequence_ids):
        source_rendered = source_plan.sequence_results[sequence_id]
        candidate_rendered = candidate_plan.sequence_results[sequence_id]
        source_code = _first_validation_result_code(source_rendered)
        candidate_code = _first_validation_result_code(candidate_rendered)
        if source_code is None or candidate_code is None:
            return reject("complete validation result is malformed")
        if candidate_code in {"VALIDATION_CONTEXT_ERROR", "VALIDATION_LAYER_ERROR"}:
            return reject("complete validation reported a validator error")
        classification = repair_result.classifications[sequence_id]
        source_task = source_tasks.get(sequence_id)
        source_task_info = source_info.get(sequence_id)
        candidate_task = candidate_tasks.get(sequence_id)
        candidate_task_info = candidate_info.get(sequence_id)
        entry_unchanged = (
            (sequence_id in source_tasks) == (sequence_id in candidate_tasks)
            and (sequence_id in source_info) == (sequence_id in candidate_info)
            and source_task == candidate_task
            and source_task_info == candidate_task_info
        )

        if classification is RepairClassification.REPAIRED:
            if entry_unchanged:
                return reject("repaired classification did not change an entry")
            if source_code not in DETERMINISTIC_REPAIR_ISSUE_CODES:
                return reject("repaired classification has an invalid source issue")
            if candidate_code != "PASS" and (
                candidate_code not in POST_MIGRATION_ISSUE_CODES
            ):
                return reject("repaired sequence retained a disallowed issue")
            recorded_issue = repair_result.post_repair_issues.get(sequence_id)
            expected_recorded_issue = (
                None if candidate_code == "PASS" else candidate_code
            )
            if recorded_issue != expected_recorded_issue:
                return reject("repaired sequence result disagrees with replay issue")
        elif classification is RepairClassification.UNCHANGED:
            if (
                source_code != "PASS"
                or not entry_unchanged
                or candidate_rendered != source_rendered
            ):
                return reject("unchanged sequence entry or result changed")
        elif classification is RepairClassification.REGENERATION_REQUIRED:
            if (
                not entry_unchanged
                or source_code not in SCENARIO_REGENERATION_ISSUE_CODES
                or candidate_rendered != source_rendered
            ):
                return reject("regeneration-required sequence changed")
        elif classification is RepairClassification.UNSATISFIABLE_BLUEPRINT:
            if (
                not entry_unchanged
                or source_code
                not in (
                    DETERMINISTIC_REPAIR_ISSUE_CODES
                    | FROZEN_BLUEPRINT_TERMINAL_ISSUE_CODES
                )
                or candidate_rendered != source_rendered
            ):
                return reject("terminal preserved sequence changed")
        elif classification is RepairClassification.REPAIR_UNAVAILABLE:
            if (
                not entry_unchanged
                or source_code
                not in (
                    DETERMINISTIC_REPAIR_ISSUE_CODES
                    | TERMINAL_REPAIR_UNAVAILABLE_ISSUE_CODES
                    | UNAVAILABLE_OR_ERROR_ISSUE_CODES
                )
                or candidate_rendered != source_rendered
            ):
                return reject("terminal preserved sequence changed")
        else:
            return reject("complete validation classification is unknown")

    return CompleteValidationDecision(True, candidate_plan)


@dataclass(frozen=True)
class _ValidationContext:
    innate_dependencies: dict[str, Any]
    original_dependencies: dict[str, list[Any]]
    constraint_links: dict[str, Any]
    constraint_dependencies: dict[str, Any]
    action_parameters: dict[str, set[str]]
    action_parameter_types: dict[str, Any]
    example_database: dict[str, Any]
    example_dependency_parameters: dict[str, Any]
    database_consistency_exception_rules: list[dict[str, Any]]
    dependency_selector: Any
    sensitive_randomization_mapping: list[dict[str, Any]]
    replay_traces: dict[str, tuple[Any, ...]]
    replay_diagnostics: dict[str, list[dict[tuple, int]]]


SequenceValidator = Callable[
    [Namespace, str, dict[str, Any], dict[str, Any], _ValidationContext],
    GenerationValidationIssue | None,
]


def build_generation_run_identity(
    args: Namespace,
    parser: ArgumentParser,
    arg_groups: GenerationArgGroups,
    *,
    directory_handles: GenerationDirectoryHandles | None = None,
) -> GenerationRunIdentity:
    """Build canonical persisted identity without reconstructing a filename."""
    del parser
    run_dir = (
        directory_handles.run_path
        if directory_handles is not None
        else Path(args.data_dir) / args.data_stage / args.data_header
    )
    identity = build_generation_run_identity_key(args)
    return GenerationRunIdentity(
        run_dir=run_dir,
        identity=identity,
        scope_id=f"{run_dir.absolute()}|{identity.digest}",
    )


def _validate_embedded_run(
    path: Path,
    *,
    expected_run_type: str,
    expected_identity: GenerationRunIdentityKey,
    loaded: LoadedRun | None = None,
) -> dict[str, object]:
    if loaded is None:
        loaded = load_single_run_json(path)
    info = loaded.document.get(GEN_KEYS.INFO)
    embedded_run_type = info.get(GEN_KEYS.RUN_TYPE) if isinstance(info, dict) else None
    if embedded_run_type != expected_run_type:
        raise ValueError(
            f"Generation file {path} has embedded run type {embedded_run_type!r}; "
            f"expected {expected_run_type!r}."
        )
    embedded_identity = build_generation_run_identity_key(loaded.args)
    if embedded_identity != expected_identity:
        raise ValueError(
            f"Generation file {path} disagrees with the embedded generation identity."
        )
    expected_shape = (
        is_generation_tasks_document(loaded.document)
        if expected_run_type == GENERATION_TASKS_RUN_TYPE
        else is_generation_tasks_info_document(loaded.document)
    )
    if not expected_shape:
        raise ValueError(f"Generation file {path} has invalid split-document shape.")
    return expected_identity.payload


def resolve_generation_run_pair(
    args: Namespace,
    parser: ArgumentParser,
    arg_groups: GenerationArgGroups,
) -> GenerationRunPair:
    """Resolve one validated pair path snapshot; state consumers must use the snapshot API."""
    return load_generation_run_pair_snapshot(args, parser, arg_groups).pair


def load_generation_run_pair_snapshot(
    args: Namespace,
    parser: ArgumentParser,
    arg_groups: GenerationArgGroups,
    *,
    directory_handles: GenerationDirectoryHandles | None = None,
) -> GenerationRunPairSnapshot:
    """Read and validate the index and exact pair once under one directory lock."""
    if directory_handles is None:
        candidate = getattr(args, "_generation_directory_handles", None)
        if isinstance(candidate, GenerationDirectoryHandles):
            directory_handles = candidate
    identity = build_generation_run_identity(
        args, parser, arg_groups, directory_handles=directory_handles
    )
    run_access = directory_handles or identity.run_dir
    if generation_pair_transaction_has_pending_evidence(run_access):
        raise GenerationRecoveryRequired(
            "generation pair transaction recovery is required"
        )
    with dir_lock(run_access, read_only=True):
        # A writer can publish a manifest after the optimistic check but before
        # this read lock is acquired. Never inspect the potentially mixed pair.
        if generation_pair_transaction_has_pending_evidence(run_access):
            raise GenerationRecoveryRequired(
                "generation pair transaction recovery is required"
            )
        entry = _resolve_generation_run_index_entry_locked(
            run_access, identity.identity, require_files=False
        )
        task_path = require_owned_regular_file(
            run_access,
            identity.run_dir / entry.tasks_filename,
            label="canonical generation tasks file",
        )
        task_info_path = require_owned_regular_file(
            run_access,
            identity.run_dir / entry.tasks_info_filename,
            label="canonical generation task-info sibling",
        )
        if directory_handles is None:
            tasks_run = load_single_run_json(task_path)
            tasks_info_run = load_single_run_json(task_info_path)
        else:
            tasks_run = load_single_run_json_bytes(
                task_path, directory_handles.read_run_bytes(task_path.name)
            )
            tasks_info_run = load_single_run_json_bytes(
                task_info_path, directory_handles.read_run_bytes(task_info_path.name)
            )

        task_args = _validate_embedded_run(
            task_path,
            expected_run_type=GENERATION_TASKS_RUN_TYPE,
            expected_identity=identity.identity,
            loaded=tasks_run,
        )
        task_info_args = _validate_embedded_run(
            task_info_path,
            expected_run_type=GENERATION_TASKS_INFO_RUN_TYPE,
            expected_identity=identity.identity,
            loaded=tasks_info_run,
        )
        if task_args != task_info_args:
            raise ValueError(
                f"Generation pair {task_path} and {task_info_path} "
                "has mismatched embedded generation identity."
            )
        pair = GenerationRunPair(task_path, task_info_path, identity.scope_id)
        return GenerationRunPairSnapshot(
            pair, tasks_run, tasks_info_run, directory_handles
        )


def load_generation_run_state_from_index(
    args: Namespace,
    parser: ArgumentParser,
    arg_groups: GenerationArgGroups,
) -> GenerationSplitState:
    """Load resume state from only the exact index-owned split pair."""
    snapshot = load_generation_run_pair_snapshot(args, parser, arg_groups)
    return load_generation_run_state_from_snapshot(snapshot)


def load_generation_run_state_from_snapshot(
    snapshot: GenerationRunPairSnapshot,
) -> GenerationSplitState:
    """Build resume state from an already locked and validated pair snapshot."""
    pair = snapshot.pair
    tasks_run = snapshot.tasks_run
    info_run = snapshot.tasks_info_run
    tasks = tasks_run.document[GEN_KEYS.TASKS]
    tasks_info = info_run.document[GEN_KEYS.TASKS_INFO]
    info = info_run.document[GEN_KEYS.INFO]
    if (
        not isinstance(tasks, dict)
        or not isinstance(tasks_info, dict)
        or not isinstance(info, dict)
    ):
        raise ValueError("indexed generation pair contains invalid split state")
    return GenerationSplitState(
        tasks=normalize_generation_tasks(tasks),
        tasks_info=copy.deepcopy(tasks_info),
        info=copy.deepcopy(info),
        args=copy.deepcopy(tasks_run.args),
        tasks_path=str(pair.task_path),
        tasks_info_path=str(pair.task_info_path),
    )


_PER_STEP_TASK_FIELDS = (
    GEN_KEYS.USER_KNOWN_LIST,
    GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST,
    GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST,
)
_DERIVED_TASK_FIELDS = (
    GEN_KEYS.SIMULATED_USER_PROMPT_LIST,
    GEN_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST,
)
_DERIVED_INFO_FIELDS = (
    GEN_KEYS.VERIFICATION_RESULTS_LIST,
    GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST,
)


def _validate_structure(
    _args: Namespace,
    _sequence_id: str,
    task: dict[str, Any],
    task_info: dict[str, Any],
    _context: _ValidationContext,
) -> GenerationValidationIssue | None:
    required_task_fields = (
        GEN_KEYS.USER_GOAL_LIST,
        GEN_KEYS.SEQ_SEED,
        *_PER_STEP_TASK_FIELDS,
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL,
        GEN_KEYS.ACTION_DEPENDENCIES,
        GEN_KEYS.INITIAL_DATABASE,
        GEN_KEYS.DEPENDENCY_PARAMETERS,
    )
    required_info_fields = (GEN_KEYS.SEQUENCE_IDENTITY,)
    for field_name in required_task_fields:
        if field_name not in task:
            return GenerationValidationIssue(
                "MISSING_SEQUENCE_FIELD", f"task field {field_name!r} is absent"
            )
    for field_name in required_info_fields:
        if field_name not in task_info:
            return GenerationValidationIssue(
                "MISSING_SEQUENCE_FIELD", f"task-info field {field_name!r} is absent"
            )
    actions = task[GEN_KEYS.USER_GOAL_LIST]
    if (
        not isinstance(actions, list)
        or not actions
        or not all(isinstance(action, str) for action in actions)
    ):
        return GenerationValidationIssue(
            "INVALID_SEQUENCE_FIELD", f"{GEN_KEYS.USER_GOAL_LIST!r} must be a list of strings"
        )
    if any(action not in _context.action_parameters for action in actions):
        return GenerationValidationIssue(
            "INVALID_SEQUENCE_FIELD",
            f"task field {GEN_KEYS.USER_GOAL_LIST!r} contains an unknown action",
        )
    for field_name in _PER_STEP_TASK_FIELDS:
        value = task[field_name]
        if not isinstance(value, list):
            return GenerationValidationIssue(
                "INVALID_SEQUENCE_FIELD", f"task field {field_name!r} must be a list"
            )
        if len(value) != len(actions):
            return GenerationValidationIssue(
                "SEQUENCE_LENGTH_MISMATCH",
                f"task field {field_name!r} has {len(value)} values for {len(actions)} actions",
            )
    mapping_fields = (
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL,
        GEN_KEYS.ACTION_DEPENDENCIES,
        GEN_KEYS.INITIAL_DATABASE,
        GEN_KEYS.DEPENDENCY_PARAMETERS,
    )
    for field_name in mapping_fields:
        if not isinstance(task[field_name], dict):
            return GenerationValidationIssue(
                "INVALID_SEQUENCE_FIELD", f"task field {field_name!r} must be an object"
            )
    original_action_keys = set(task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL])
    expanded_action_keys = set(task[GEN_KEYS.ACTION_DEPENDENCIES])
    expected_action_keys = set(_context.original_dependencies)
    if (
        original_action_keys != expanded_action_keys
        or original_action_keys != expected_action_keys
    ):
        return GenerationValidationIssue(
            "INVALID_SEQUENCE_FIELD",
            "dependency fields must cover the same complete assistant action map",
        )
    for field_name in (
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL,
        GEN_KEYS.ACTION_DEPENDENCIES,
    ):
        try:
            for dependency in task[field_name].values():
                canonical_dependency_identity(dependency)
        except (IndexError, KeyError, TypeError, ValueError, InvalidConstraintOption):
            return GenerationValidationIssue(
                "INVALID_SEQUENCE_FIELD",
                f"task field {field_name!r} contains an invalid dependency",
            )
    result_values = task[GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST]
    if any(type(value) not in (bool, int) or int(value) not in (0, 1) for value in result_values):
        return GenerationValidationIssue(
            "INVALID_SEQUENCE_FIELD",
            f"task field {GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST!r} must contain boolean results",
        )
    constraint_action_values = task[GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST]
    if any(type(value) not in (bool, int) or int(value) not in (-1, 0, 1) for value in constraint_action_values):
        return GenerationValidationIssue(
            "INVALID_SEQUENCE_FIELD",
            f"task field {GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST!r} contains an invalid result",
        )
    if not isinstance(task[GEN_KEYS.SEQ_SEED], (str, type(None))):
        return GenerationValidationIssue(
            "INVALID_SEQUENCE_FIELD", f"task field {GEN_KEYS.SEQ_SEED!r} must be a string or null"
        )
    if not isinstance(task_info[GEN_KEYS.SEQUENCE_IDENTITY], dict):
        return GenerationValidationIssue(
            "INVALID_SEQUENCE_FIELD", f"task-info field {GEN_KEYS.SEQUENCE_IDENTITY!r} must be an object"
        )
    identity = task_info[GEN_KEYS.SEQUENCE_IDENTITY]
    if set(identity) != {"key", "step_keys", "constraint_results"}:
        return GenerationValidationIssue(
            "INVALID_SEQUENCE_FIELD", "task-info sequence identity has invalid keys"
        )
    step_keys = identity["step_keys"]
    vectors = identity["constraint_results"]
    if (
        not isinstance(identity["key"], str)
        or not isinstance(step_keys, list)
        or not isinstance(vectors, list)
        or len(step_keys) != len(actions)
        or len(vectors) != len(actions)
        or any(not isinstance(step_key, (list, tuple)) or len(step_key) != 4 for step_key in step_keys)
        or any(not isinstance(vector, dict) for vector in vectors)
    ):
        return GenerationValidationIssue(
            "INVALID_SEQUENCE_FIELD", "task-info sequence identity has an invalid shape"
        )
    for vector in vectors:
        if any(
            not isinstance(key, str)
            or type(value) not in (bool, int)
            or int(value) not in (0, 1)
            for key, value in vector.items()
        ):
            return GenerationValidationIssue(
                "INVALID_SEQUENCE_FIELD", "task-info constraint result vector is invalid"
            )
        try:
            if any(not isinstance(__import__("json").loads(key), list) for key in vector):
                raise ValueError
        except (TypeError, ValueError, __import__("json").JSONDecodeError):
            return GenerationValidationIssue(
                "INVALID_SEQUENCE_FIELD", "task-info constraint result key is invalid"
            )
    try:
        __import__("json").dumps(task)
        __import__("json").dumps(task_info)
    except (TypeError, ValueError):
        return GenerationValidationIssue(
            "INVALID_SEQUENCE_FIELD", "sequence payload is not valid JSON data"
        )
    return None


def _same_json_value(left: Any, right: Any) -> bool:
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _same_json_value(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _same_json_value(left[key], right[key]) for key in left
        )
    return left == right


def _validate_original_dependencies(
    _args: Namespace,
    _sequence_id: str,
    task: dict[str, Any],
    task_info: dict[str, Any],
    context: Any,
) -> GenerationValidationIssue | None:
    stored = task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]
    drifts: list[str] = []
    for action, dependency in stored.items():
        variants = context.original_dependencies.get(action)
        if variants is None or not any(_same_json_value(dependency, variant) for variant in variants):
            drifts.append(action)
    if drifts:
        return GenerationValidationIssue(
            "ORIGINAL_DEPENDENCY_DRIFT",
            "stored authored dependency is no longer allowed for action(s): " + ", ".join(sorted(drifts)),
        )
    selector = context.dependency_selector
    actions = list(dict.fromkeys(task[GEN_KEYS.USER_GOAL_LIST]))
    unselectable_actions = [
        action
        for action in actions
        if action not in selector.action_list_dependencies
        or not any(
            _same_json_value(stored[action], variant)
            for variant in selector.action_list_dependencies[action]
        )
    ]
    if unselectable_actions:
        return GenerationValidationIssue(
            "DEPENDENCY_NOT_SELECTABLE",
            "selected action dependency is not generation-selectable for action(s): "
            + ", ".join(sorted(unselectable_actions)),
        )
    if not getattr(selector, "enforce_semantic_constraint_groups", False):
        return None
    relevant_groups = selector._relevant_semantic_groups(actions)
    if not relevant_groups:
        return None
    candidate_indices: dict[str, list[int]] = {
        action: [
            index
            for index, dependency in enumerate(selector.action_list_dependencies[action])
            if _same_json_value(
                dependency,
                task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL][action],
            )
        ]
        for action in actions
    }
    compatible = False
    for indices in itertools.product(*(candidate_indices[action] for action in actions)):
        selected = dict(zip(actions, indices))
        if all(
            len(
                {
                    selector.action_dependency_group_presence[action][selected[action]].get(
                        group_name, False
                    )
                    for action in group_actions
                    if action in selected
                }
            )
            == 1
            for group_name, group_actions in relevant_groups.items()
        ):
            compatible = True
            break
    if not compatible:
        return GenerationValidationIssue(
            "DEPENDENCY_GROUP_INCOMPATIBLE",
            "stored authored dependencies are not a compatible cross-action selection",
        )
    return None


def _validate_expanded_dependencies(
    _args: Namespace,
    _sequence_id: str,
    task: dict[str, Any],
    _task_info: dict[str, Any],
    context: _ValidationContext,
) -> GenerationValidationIssue | None:
    recomputed = expand_action_dependencies_for_persistence(
        task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL],
        context.constraint_links,
        context.constraint_dependencies,
        context.action_parameters,
    )
    stored = task[GEN_KEYS.ACTION_DEPENDENCIES]
    changed = sorted(
        action
        for action in set(recomputed) | set(stored)
        if action not in recomputed
        or action not in stored
        or not _same_json_value(recomputed[action], stored[action])
    )
    if changed:
        return GenerationValidationIssue(
            "EXPANDED_DEPENDENCY_DRIFT",
            "expanded dependency differs for action(s): " + ", ".join(changed),
        )
    return None


def _replay_unreached_marker(
    value: Any,
    *,
    allowed_issue_codes: frozenset[str] = POST_MIGRATION_ISSUE_CODES,
) -> tuple[int, str] | None:
    if not isinstance(value, dict) or set(value) != {GEN_KEYS.REPLAY_UNREACHED}:
        return None
    marker = value[GEN_KEYS.REPLAY_UNREACHED]
    if not isinstance(marker, dict) or set(marker) != {
        GEN_KEYS.TERMINAL_STEP_INDEX,
        GEN_KEYS.TERMINAL_ISSUE_CODE,
    }:
        return None
    terminal_step_index = marker[GEN_KEYS.TERMINAL_STEP_INDEX]
    issue_code = marker[GEN_KEYS.TERMINAL_ISSUE_CODE]
    if (
        type(terminal_step_index) is not int
        or not isinstance(issue_code, str)
        or issue_code not in allowed_issue_codes
    ):
        return None
    return terminal_step_index, issue_code


def _decode_executed_replay_diagnostics(
    entry: Any,
    expected_results: dict[tuple, int],
) -> dict[tuple, int]:
    if not expected_results:
        if entry != "no issue":
            raise ValueError("empty executed diagnostics are noncanonical")
        return {}
    if not isinstance(entry, list) or len(entry) != len(expected_results):
        raise ValueError("executed diagnostic count disagrees")
    actual_by_constraint: dict[tuple, int] = {}
    for diagnostic in entry:
        if not _is_valid_verification_diagnostic_entry(diagnostic):
            raise ValueError("executed diagnostic is malformed")
        message, dependency = diagnostic
        match = re.fullmatch(r"expected ([01]) actual ([01])", message)
        if match is None:
            raise ValueError("executed diagnostic values are malformed")
        try:
            constraint = canonical_dependency_identity(dependency)
        except (IndexError, KeyError, TypeError, ValueError, InvalidConstraintOption) as error:
            raise ValueError("executed diagnostic dependency is malformed") from error
        if not isinstance(constraint, tuple):
            raise ValueError("executed diagnostic dependency is not atomic")
        if constraint in actual_by_constraint:
            raise ValueError("executed diagnostic dependency is duplicated")
        expected, actual = (int(value) for value in match.groups())
        if expected_results.get(constraint) != expected:
            raise ValueError("executed diagnostic expected value disagrees")
        actual_by_constraint[constraint] = actual
    if set(actual_by_constraint) != set(expected_results):
        raise ValueError("executed diagnostic keys are incomplete")
    return actual_by_constraint


def _canonical_replay_termination(
    task: dict[str, Any],
    task_info: dict[str, Any],
    *,
    allowed_issue_codes: frozenset[str] = POST_MIGRATION_ISSUE_CODES,
) -> tuple[int, str, tuple[dict[tuple, int], ...]] | None:
    evidence = task_info.get(GEN_KEYS.VERIFICATION_RESULTS_LIST)
    if not isinstance(evidence, list):
        return None
    marker_positions = [
        index
        for index, entry in enumerate(evidence)
        if isinstance(entry, dict)
    ]
    if not marker_positions:
        return None
    num_steps = len(task[GEN_KEYS.USER_GOAL_LIST])
    if len(evidence) != num_steps:
        raise ValueError("replay evidence length disagrees")
    first_marker = marker_positions[0]
    marker = _replay_unreached_marker(
        evidence[first_marker], allowed_issue_codes=allowed_issue_codes
    )
    if marker is None:
        raise ValueError("unreached replay marker is malformed")
    terminal_step_index, issue_code = marker
    expected_marker_positions = list(range(first_marker, num_steps))
    if (
        first_marker != terminal_step_index + 1
        or terminal_step_index < 0
        or first_marker >= num_steps
        or marker_positions != expected_marker_positions
        or any(
            _replay_unreached_marker(
                evidence[index], allowed_issue_codes=allowed_issue_codes
            )
            != marker
            for index in marker_positions
        )
    ):
        raise ValueError("unreached replay suffix is noncanonical")
    expected_results = decode_constraint_result_vectors(
        task_info[GEN_KEYS.SEQUENCE_IDENTITY]["constraint_results"]
    )
    if len(expected_results) != num_steps:
        raise ValueError("executed replay diagnostics are incomplete")
    actual_results = tuple(
        _decode_executed_replay_diagnostics(
            evidence[index], expected_results[index]
        )
        for index in range(first_marker)
    )
    return terminal_step_index, issue_code, actual_results


def _canonical_complete_replay_actuals(
    task: dict[str, Any],
    task_info: dict[str, Any],
) -> tuple[dict[tuple, int], ...]:
    evidence = task_info.get(GEN_KEYS.VERIFICATION_RESULTS_LIST)
    num_steps = len(task[GEN_KEYS.USER_GOAL_LIST])
    if not isinstance(evidence, list) or any(
        isinstance(entry, dict) for entry in evidence
    ):
        raise ValueError("complete replay evidence is malformed")
    if len(evidence) != num_steps:
        raise ValueError("complete replay evidence length disagrees")
    expected_results = decode_constraint_result_vectors(
        task_info[GEN_KEYS.SEQUENCE_IDENTITY]["constraint_results"]
    )
    if len(expected_results) != num_steps:
        raise ValueError("complete replay identity length disagrees")
    return tuple(
        _decode_executed_replay_diagnostics(
            evidence[index], expected_results[index]
        )
        for index in range(num_steps)
    )


def _canonical_versioned_replay_evidence(
    task: dict[str, Any],
    task_info: dict[str, Any],
) -> tuple[
    tuple[int, str, tuple[dict[tuple, int], ...]] | None,
    tuple[dict[tuple, int], ...] | None,
]:
    evidence = task_info.get(GEN_KEYS.VERIFICATION_RESULTS_LIST)
    if GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION not in task_info:
        if isinstance(evidence, list) and any(
            isinstance(entry, dict) for entry in evidence
        ):
            raise ValueError("replay marker requires a schema version")
        return None, None
    schema_version = task_info[GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION]
    if type(schema_version) is not int or schema_version not in {
        1,
        REPLAY_EVIDENCE_SCHEMA_VERSION,
    }:
        raise ValueError("replay evidence schema version is unsupported")
    allowed_issue_codes = POST_MIGRATION_ISSUE_CODES
    if schema_version == 1:
        allowed_issue_codes = frozenset(
            {*POST_MIGRATION_ISSUE_CODES, "POST_STATE_INVALID"}
        )
    recorded_termination = _canonical_replay_termination(
        task,
        task_info,
        allowed_issue_codes=allowed_issue_codes,
    )
    if (
        schema_version == 1
        and recorded_termination is not None
        and recorded_termination[1] == "POST_STATE_INVALID"
    ):
        raise ValueError("version-one post-state termination evidence is obsolete")
    if recorded_termination is not None:
        return recorded_termination, recorded_termination[2]
    return None, _canonical_complete_replay_actuals(task, task_info)


def _validate_task_info(
    _args: Namespace,
    _sequence_id: str,
    task: dict[str, Any],
    task_info: dict[str, Any],
    context: Any,
) -> GenerationValidationIssue | None:
    try:
        canonical_identity, enriched_dependencies = (
            reconstruct_paired_sequence_identity(
                task,
                task_info,
                expected_action_keys=set(
                    getattr(
                        context,
                        "original_dependencies",
                        task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL],
                    )
                ),
                constraint_links=context.constraint_links,
                action_innate_dependencies=context.innate_dependencies,
                constraint_dependencies=context.constraint_dependencies,
                action_parameters=context.action_parameters,
                prune_dep=True,
            )
        )
    except ValueError:
        return GenerationValidationIssue(
            "TASK_INFO_DRIFT", "sequence identity cannot be canonically interpreted"
        )
    try:
        _canonical_versioned_replay_evidence(task, task_info)
    except (KeyError, TypeError, ValueError):
        return GenerationValidationIssue(
            "TASK_INFO_DRIFT", "replay evidence is noncanonical"
        )
    for index, action in enumerate(task[GEN_KEYS.USER_GOAL_LIST]):
        expected_constraint_keys = set(
            build_constraint_result_vector(
                {
                    constraint: 0
                    for constraint in dfsgather_constr_singles_dep_set(
                        enriched_dependencies[action]
                    )
                }
            )
        )
        if set(canonical_identity["constraint_results"][index]) != expected_constraint_keys:
            return GenerationValidationIssue(
                "TASK_INFO_DRIFT",
                f"step {index} constraint vector disagrees with expanded dependency",
            )
    return None


def _reconstruct_evaluated_constraint_permutations(
    task: dict[str, Any],
    task_info: dict[str, Any],
    context: Any,
) -> list[dict[tuple, int]]:
    enriched_dependencies = reconstruct_enriched_action_dependencies(
        task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL],
        constraint_links=context.constraint_links,
        action_innate_dependencies=context.innate_dependencies,
        constraint_dependencies=context.constraint_dependencies,
        action_parameters=context.action_parameters,
        prune_dep=True,
    )
    persisted_permutations = decode_constraint_result_vectors(
        task_info[GEN_KEYS.SEQUENCE_IDENTITY]["constraint_results"]
    )
    return [
        get_generation_facing_task_perm(
            enriched_dependencies[action],
            persisted_permutation,
        )
        for action, persisted_permutation in zip(
            task[GEN_KEYS.USER_GOAL_LIST], persisted_permutations
        )
    ]


def _validate_initial_state(
    args: Namespace,
    _sequence_id: str,
    task: dict[str, Any],
    task_info: dict[str, Any],
    context: Any,
) -> GenerationValidationIssue | None:
    from env.gen_helpers.database_filter import domain_database_filter_keys
    from env.gen_helpers.sequence_filter import domain_sequence_filter_keys
    from env.gen_helpers.task_verification import (
        VerificationTaskPayload,
        verify_correct_data_format,
        verify_database_format,
        verify_dependency_parameters_format,
    )
    from env.gen_helpers.task_generation import dfsgather_params_task

    user_knowns = task[GEN_KEYS.USER_KNOWN_LIST]
    identity = task_info[GEN_KEYS.SEQUENCE_IDENTITY]
    task_permutations = decode_constraint_result_vectors(
        identity["constraint_results"]
    )
    evaluated_task_permutations = _reconstruct_evaluated_constraint_permutations(
        task,
        task_info,
        context,
    )
    database_filter_class = domain_database_filter_keys.get(args.domain)
    database_filter = database_filter_class() if database_filter_class is not None else None
    database_format_ok, _normalized_database = verify_database_format(
        copy.deepcopy(task[GEN_KEYS.INITIAL_DATABASE]),
        copy.deepcopy(context.example_database),
        exception_rules=copy.deepcopy(context.database_consistency_exception_rules),
    )
    if not database_format_ok:
        return GenerationValidationIssue(
            "INITIAL_DATABASE_FORMAT_INVALID",
            "persisted database format is invalid",
        )
    if database_filter is not None:
        database_ok, _prompts, failed = database_filter.filter_state(
            copy.deepcopy(task[GEN_KEYS.INITIAL_DATABASE]), 0
        )
        if not database_ok:
            return GenerationValidationIssue(
                "INITIAL_DATABASE_FILTER_REJECTED",
                "persisted database filters failed: " + ", ".join(failed),
            )
    dependency_parameters = task[GEN_KEYS.DEPENDENCY_PARAMETERS]
    if not verify_dependency_parameters_format(
        dependency_parameters,
        context.example_dependency_parameters,
    ):
        return GenerationValidationIssue(
            "DEPENDENCY_PARAMETERS_FORMAT_INVALID",
            "persisted dependency parameter fields or types are invalid",
        )
    if database_filter is not None:
        dep_ok, _prompts, failed = database_filter.filter_state(
            copy.deepcopy(task[GEN_KEYS.DEPENDENCY_PARAMETERS]), 1
        )
        if not dep_ok:
            return GenerationValidationIssue(
                "DEPENDENCY_PARAMETERS_FILTER_REJECTED",
                "persisted dependency filters failed: " + ", ".join(failed),
            )
    sequence_filter_class = domain_sequence_filter_keys.get(args.domain)
    if sequence_filter_class is not None:
        sequence_filter = sequence_filter_class()
        valid, _prompts, initial_filter, failed = sequence_filter.filter_task_sequence(
            task[GEN_KEYS.USER_GOAL_LIST],
            task_permutations,
            task[GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST],
            task[GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST],
        )
        if not valid:
            return GenerationValidationIssue(
                "SEQUENCE_FILTER_REJECTED",
                "persisted sequence no longer passes: " + ", ".join(failed),
            )
        if initial_filter is not None and not initial_filter(
            database=copy.deepcopy(task[GEN_KEYS.INITIAL_DATABASE]),
            dep_params=copy.deepcopy(task[GEN_KEYS.DEPENDENCY_PARAMETERS]),
        ):
            failed_initial = getattr(initial_filter, "last_failed_filters", [])
            return GenerationValidationIssue(
                "SEQUENCE_STATE_FILTER_REJECTED",
                "persisted sequence state fails: " + ", ".join(failed_initial),
            )
    for step_index, (action, user_known, task_single) in enumerate(
        zip(
            task[GEN_KEYS.USER_GOAL_LIST],
            user_knowns,
            evaluated_task_permutations,
        )
    ):
        if not isinstance(user_known, dict):
            return GenerationValidationIssue(
                "USER_KNOWN_FORMAT_INVALID",
                f"step {step_index} user-known value must be an object",
            )
        payload = VerificationTaskPayload.from_dicts(
            task[GEN_KEYS.INITIAL_DATABASE],
            task[GEN_KEYS.DEPENDENCY_PARAMETERS],
            user_known,
        )
        required_user_params = context.action_parameters[action] | dfsgather_params_task(
            task_single
        )
        permitted_user_params = context.action_parameters[action] | dfsgather_params_task(
            task_permutations[step_index]
        )
        persisted_user_params = set(user_known)
        if (
            not required_user_params.issubset(persisted_user_params)
            or not persisted_user_params.issubset(permitted_user_params)
        ):
            return GenerationValidationIssue(
                "USER_KNOWN_FORMAT_INVALID",
                f"step {step_index} user-known fields or types are invalid",
            )
        format_code = verify_correct_data_format(
            payload,
            copy.deepcopy(context.example_database),
            context.example_dependency_parameters,
            persisted_user_params,
            context.action_parameter_types,
            copy.deepcopy(context.database_consistency_exception_rules),
        )
        if format_code:
            return GenerationValidationIssue(
                "USER_KNOWN_FORMAT_INVALID",
                f"step {step_index} user-known fields or types are invalid",
            )
        if database_filter is not None:
            known_ok, _known_prompts, known_failed = database_filter.filter_state(
                copy.deepcopy(user_known), 2, action=action
            )
            if not known_ok:
                return GenerationValidationIssue(
                    "USER_KNOWN_FILTER_REJECTED",
                    f"step {step_index} action {action!r} user-known filters failed: "
                    + ", ".join(known_failed),
                )
    return None


def _validate_semantic_replay(
    args: Namespace,
    _sequence_id: str,
    task: dict[str, Any],
    task_info: dict[str, Any],
    context: Any,
) -> GenerationValidationIssue | None:
    from env.gen_helpers.task_verification import (
        SemanticReplayTrace,
        SemanticReplayTraceEntry,
        VerificationTaskPayload,
        _action_may_change_database,
        verify_generation_success,
    )
    from env.helpers import dfsgather_actions_required, dict_to_tuple
    from env.gen_helpers.sensitive_randomization import (
        collect_sensitive_occurrences,
        register_randomized_value,
        register_protected_return_values,
        scan_and_randomize_database,
    )
    from env.gen_helpers.sequence_filter import domain_sequence_filter_keys
    from env.gen_helpers.verification.progressive_suffix import (
        ProgressiveSuffixStaticRejected,
        build_progressive_suffix_check,
    )

    replay_diagnostics = getattr(context, "replay_diagnostics", None)
    if replay_diagnostics is None:
        replay_diagnostics = {}
        context.replay_diagnostics = replay_diagnostics
    actual_diagnostics: list[dict[tuple, int]] = []
    replay_diagnostics[_sequence_id] = actual_diagnostics
    recorded_termination: (
        tuple[int, str, tuple[dict[tuple, int], ...]] | None
    ) = None
    try:
        recorded_termination, recorded_actual_results = (
            _canonical_versioned_replay_evidence(task, task_info)
        )
    except (KeyError, TypeError, ValueError):
        return GenerationValidationIssue(
            "TASK_INFO_DRIFT", "replay evidence is noncanonical"
        )

    def reconcile_terminal_issue(
        issue: GenerationValidationIssue,
        step_index: int,
    ) -> GenerationValidationIssue:
        if (
            (
                recorded_actual_results is not None
                and tuple(actual_diagnostics) != recorded_actual_results
            )
            or (
                recorded_termination is not None
                and recorded_termination[:2] != (step_index, issue.code)
            )
        ):
            return GenerationValidationIssue(
                "TASK_INFO_DRIFT",
                "semantic replay disagrees with recorded executed diagnostics or terminal result",
            )
        return issue

    identity = task_info[GEN_KEYS.SEQUENCE_IDENTITY]
    permutation_dependencies = reconstruct_enriched_action_dependencies(
        task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL],
        constraint_links=context.constraint_links,
        action_innate_dependencies=context.innate_dependencies,
        constraint_dependencies=context.constraint_dependencies,
        action_parameters=context.action_parameters,
        prune_dep=True,
    )
    current_database = copy.deepcopy(task[GEN_KEYS.INITIAL_DATABASE])
    dependency_parameters = copy.deepcopy(task[GEN_KEYS.DEPENDENCY_PARAMETERS])
    trace = SemanticReplayTrace()
    final_seen: dict[str, dict[str, dict[str, Any]]] = {}
    persisted_sensitive_states: list[tuple[str, dict[str, Any], str | None]] = [
        ("database", current_database, None),
        *(
            ("user_known", user_known, None)
            for user_known in task[GEN_KEYS.USER_KNOWN_LIST]
            if isinstance(user_known, dict)
        ),
    ]
    for occurrence in collect_sensitive_occurrences(
        persisted_sensitive_states, context.sensitive_randomization_mapping
    ):
        if occurrence.raw_value in final_seen.get(occurrence.rule_id, {}):
            continue
        register_randomized_value(
            occurrence.rule_id,
            occurrence.raw_value,
            f"persisted_replay|{occurrence.rule_id}|{occurrence.raw_value}",
            final_seen,
            -1,
            occurrence.path_hint,
        )
    sequence_filter_class = domain_sequence_filter_keys.get(args.domain)
    sequence_filter = sequence_filter_class() if sequence_filter_class is not None else None
    task_permutations = decode_constraint_result_vectors(
        identity["constraint_results"]
    )
    linked_actions = {
        (
            context.constraint_links[constraint][0],
            dict_to_tuple(
                {
                    parameter: parameter
                    for parameter in context.action_parameters[
                        context.constraint_links[constraint][0]
                    ]
                }
            ),
        )
        for constraint in context.constraint_links
    }

    def replay_error(step_index: int, action: str) -> GenerationValidationIssue:
        frozen_trace = tuple(copy.deepcopy(trace.entries))
        context.replay_traces[_sequence_id] = frozen_trace
        return GenerationValidationIssue(
            "SEMANTIC_REPLAY_ERROR",
            f"step {step_index} action {action!r} could not replay",
            frozen_trace,
        )

    def sequence_state_context(
        *,
        step_index: int,
        action: str,
        trace_action: str,
        failed_filter: str,
    ) -> dict[str, Any]:
        future_mutation = False
        for future_action in task[GEN_KEYS.USER_GOAL_LIST][step_index + 1 :]:
            future_replay_actions = dfsgather_actions_required(
                permutation_dependencies[future_action], linked_actions
            )
            future_replay_actions.append((future_action, {}))
            if any(
                _action_may_change_database(args.domain, replay_action)
                for replay_action, _parameters in future_replay_actions
            ):
                future_mutation = True
                break
        state_position = "intermediate" if future_mutation else "final"
        return {
            "step_index": step_index,
            "responsible_action": trace_action,
            "failed_filter": failed_filter,
            "state_position": state_position,
        }

    for step_index, action in enumerate(task[GEN_KEYS.USER_GOAL_LIST]):
        try:
            task_single = task_permutations[step_index]
            payload = VerificationTaskPayload.from_dicts(
                current_database,
                dependency_parameters,
                task[GEN_KEYS.USER_KNOWN_LIST][step_index],
            )
            encoded, final_database, diagnostics, _ignored, action_log = verify_generation_success(
                payload,
                args.domain,
                action,
                context.innate_dependencies,
                task[GEN_KEYS.ACTION_DEPENDENCIES],
                permutation_dependencies,
                task_single,
                bool(task[GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST][step_index]),
                task[GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST][step_index],
                context.constraint_links,
                context.constraint_dependencies,
                context.action_parameters,
                seq_seed=task[GEN_KEYS.SEQ_SEED],
                replay_trace=trace,
                sequence_step_index=step_index,
            )
            if (
                type(encoded) is not int
                or not 0 <= encoded <= 7
                or not isinstance(final_database, dict)
                or not isinstance(diagnostics, dict)
                or not isinstance(_ignored, set)
                or not isinstance(action_log, list)
                or any(
                    type(values) is not tuple
                    or len(values) != 2
                    or type(values[0]) is not int
                    or values[0] not in {-1, 0, 1}
                    or type(values[1]) is not int
                    or values[1] not in {0, 1}
                    for values in diagnostics.values()
                )
                or not _ignored.issubset(diagnostics)
                or any(
                    not isinstance(entry, tuple)
                    or len(entry) != 2
                    or not isinstance(entry[0], str)
                    for entry in action_log
                )
            ):
                raise ValueError("semantic replay returned unusable data")
            for constraint in diagnostics:
                if (
                    type(constraint) is not tuple
                    or len(constraint) != 3
                    or constraint[0] != "single"
                    or canonical_dependency_identity(constraint) != constraint
                ):
                    raise ValueError("semantic replay returned unusable data")
            actual_diagnostics.append(
                {constraint: values[1] for constraint, values in diagnostics.items()}
            )
        except Exception:
            return replay_error(step_index, action)
        relevant_mismatches = [
            (key, expected, actual)
            for key, (expected, actual) in diagnostics.items()
            if key not in _ignored and expected != -1 and expected != actual
        ]

        def relevant_mismatch_issue(
            frozen_trace: tuple[SemanticReplayTraceEntry, ...],
        ) -> GenerationValidationIssue:
            mismatches = [
                f"{key!r} expected {expected} actual {actual}"
                for key, expected, actual in relevant_mismatches
            ]
            context.replay_traces[_sequence_id] = frozen_trace
            trace_action = frozen_trace[-1].action if frozen_trace else action
            return GenerationValidationIssue(
                "SEMANTIC_REPLAY_MISMATCH",
                f"step {step_index} action {action!r} responsible action "
                f"{trace_action!r}: {'; '.join(mismatches[:3])}",
                frozen_trace,
            )

        if encoded == 7 and relevant_mismatches:
            return reconcile_terminal_issue(
                relevant_mismatch_issue(tuple(copy.deepcopy(trace.entries))),
                step_index,
            )
        if encoded != 7:
            frozen_trace = tuple(copy.deepcopy(trace.entries))
            if relevant_mismatches:
                return reconcile_terminal_issue(
                    relevant_mismatch_issue(frozen_trace), step_index
                )
            detail = f"verification bits were {encoded:03b}"
            context.replay_traces[_sequence_id] = frozen_trace
            trace_action = frozen_trace[-1].action if frozen_trace else action
            return reconcile_terminal_issue(
                GenerationValidationIssue(
                    "SEMANTIC_REPLAY_MISMATCH",
                    f"step {step_index} action {action!r} responsible action {trace_action!r}: {detail}",
                    frozen_trace,
                ),
                step_index,
            )
        register_protected_return_values(
            context.sensitive_randomization_mapping,
            action_log,
            final_seen,
            step_index,
        )
        final_database = scan_and_randomize_database(
            final_database,
            context.sensitive_randomization_mapping,
            getattr(args, "seed", 0),
            final_seen,
            step_index,
        )
        try:
            _suffix_prompts, suffix_verifier = build_progressive_suffix_check(
                sequence_filter,
                task[GEN_KEYS.USER_GOAL_LIST],
                task_permutations,
                task[GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST],
                task[GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST],
                step_index + 1,
            )
        except ProgressiveSuffixStaticRejected as rejection:
            frozen_trace = tuple(copy.deepcopy(trace.entries))
            context.replay_traces[_sequence_id] = frozen_trace
            failed_filter = (
                rejection.failed_filters[0]
                if rejection.failed_filters
                else "sequence suffix filter"
            )
            trace_action = frozen_trace[-1].action if frozen_trace else action
            return reconcile_terminal_issue(
                GenerationValidationIssue(
                    "SEQUENCE_SUFFIX_FILTER_REJECTED",
                    f"step {step_index} action {action!r} responsible action "
                    f"{trace_action!r} leaves a statically rejected suffix: {failed_filter}",
                    frozen_trace,
                    {
                        "step_index": step_index,
                        "responsible_action": trace_action,
                        "failed_filter": failed_filter,
                    },
                ),
                step_index,
            )
        except Exception:
            return replay_error(step_index, action)
        try:
            suffix_valid = (
                suffix_verifier(
                    database=copy.deepcopy(final_database),
                    dep_params=copy.deepcopy(dependency_parameters),
                )
                if suffix_verifier is not None
                else True
            )
            if type(suffix_valid) is not bool:
                raise ValueError("sequence suffix verifier returned unusable data")
            failed = []
            if not suffix_valid:
                failed = getattr(suffix_verifier, "last_failed_filters", [])
                if not isinstance(failed, list) or any(
                    not isinstance(failure, str) for failure in failed
                ):
                    raise ValueError(
                        "sequence suffix verifier returned unusable evidence"
                    )
        except Exception:
            return replay_error(step_index, action)
        if not suffix_valid:
            frozen_trace = tuple(copy.deepcopy(trace.entries))
            context.replay_traces[_sequence_id] = frozen_trace
            trace_action = frozen_trace[-1].action if frozen_trace else action
            failed_filter = failed[0] if failed else "progressive state filter"
            rendered_failed_filters = ", ".join(failed) if failed else failed_filter
            return reconcile_terminal_issue(
                GenerationValidationIssue(
                    "SEQUENCE_STATE_FILTER_REJECTED",
                    f"step {step_index} action {action!r} responsible action {trace_action!r} fails progressive state filters: "
                    + rendered_failed_filters,
                    frozen_trace,
                    sequence_state_context(
                        step_index=step_index,
                        action=action,
                        trace_action=trace_action,
                        failed_filter=failed_filter,
                    ),
                ),
                step_index,
            )
        if recorded_termination is not None and step_index == recorded_termination[0]:
            return GenerationValidationIssue(
                "TASK_INFO_DRIFT",
                "semantic replay reached the recorded terminal step without the recorded issue",
            )
        current_database = copy.deepcopy(final_database)
    context.replay_traces[_sequence_id] = tuple(copy.deepcopy(trace.entries))
    if (
        recorded_actual_results is not None
        and tuple(actual_diagnostics) != recorded_actual_results
    ):
        return GenerationValidationIssue(
            "TASK_INFO_DRIFT",
            "semantic replay disagrees with recorded executed diagnostics",
        )
    return None


def replay_repaired_generation_sequence(
    args: Namespace,
    sequence_id: str,
    task: dict[str, Any],
    task_info: dict[str, Any],
    context: Any,
):
    """Replay one tentative repaired sequence and expose actual diagnostics."""
    from env.gen_helpers.generation_repair import SequenceRepairReplayResult

    issue = _validate_semantic_replay(args, sequence_id, task, task_info, context)
    diagnostics = getattr(context, "replay_diagnostics", {}).get(sequence_id)
    if diagnostics is None:
        raise RuntimeError("semantic replay did not expose diagnostics")
    return SequenceRepairReplayResult(
        actual_results=copy.deepcopy(diagnostics),
        issue_code=issue.code if issue is not None else None,
        terminal_step_index=(len(diagnostics) - 1 if issue is not None else None),
        unreached_step_indices=(
            tuple(range(len(diagnostics), len(task[GEN_KEYS.USER_GOAL_LIST])))
            if issue is not None
            else ()
        ),
    )


def _is_valid_verification_diagnostic_entry(entry: Any) -> bool:
    if not isinstance(entry, (list, tuple)) or len(entry) != 2:
        return False
    message, dependency = entry
    if not isinstance(message, str) or re.fullmatch(
        r"expected \S+ actual \S+", message
    ) is None:
        return False
    if (
        not isinstance(dependency, (list, tuple))
        or len(dependency) != 3
        or dependency[0] != "single"
        or not isinstance(dependency[1], str)
    ):
        return False
    parameters = dependency[2]
    if parameters is None:
        return True
    if isinstance(parameters, dict):
        return all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in parameters.items()
        )
    if not isinstance(parameters, (list, tuple)):
        return False
    try:
        canonical_single_parameters(parameters)
    except (TypeError, ValueError):
        return False
    return True


def _validate_derived_outputs(
    _args: Namespace,
    _sequence_id: str,
    task: dict[str, Any],
    task_info: dict[str, Any],
    _context: Any,
) -> GenerationValidationIssue | None:
    num_steps = len(task[GEN_KEYS.USER_GOAL_LIST])
    for field_name in _DERIVED_TASK_FIELDS:
        value = task.get(field_name)
        if not isinstance(value, list) or len(value) != num_steps or any(
            not isinstance(item, str) or not item.strip() for item in value
        ):
            return GenerationValidationIssue(
                "DERIVED_OUTPUT_INVALID", f"derived task field {field_name!r} is missing or unusable"
            )
    for field_name in _DERIVED_INFO_FIELDS:
        value = task_info.get(field_name)
        if not isinstance(value, list) or len(value) != num_steps:
            return GenerationValidationIssue(
                "DERIVED_OUTPUT_INVALID", f"derived task-info field {field_name!r} is missing or unusable"
            )
    verification_results = task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST]
    for index, step_diagnostics in enumerate(verification_results):
        if step_diagnostics == "no issue":
            continue
        if _replay_unreached_marker(step_diagnostics) is not None:
            continue
        if not isinstance(step_diagnostics, list) or not step_diagnostics:
            return GenerationValidationIssue(
                "DERIVED_OUTPUT_INVALID",
                f"step {index} verification diagnostics are malformed",
            )
        for entry in step_diagnostics:
            if not _is_valid_verification_diagnostic_entry(entry):
                return GenerationValidationIssue(
                    "DERIVED_OUTPUT_INVALID",
                    f"step {index} verification diagnostics are malformed",
                )
    redaction_plans = task_info[GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST]
    actions = task[GEN_KEYS.USER_GOAL_LIST]
    user_knowns = task[GEN_KEYS.USER_KNOWN_LIST]
    redaction_field_keys = {
        "parameter",
        "object_label",
        "source_action",
        "source_action_index",
        "source_input_parameters",
        "ordinal_label",
    }
    for index, plan in enumerate(redaction_plans):
        if (
            not isinstance(plan, dict)
            or set(plan) != {"action_index", "action", "fields"}
            or type(plan["action_index"]) is not int
            or plan["action_index"] != index
            or plan["action"] != actions[index]
            or not isinstance(plan["fields"], list)
        ):
            return GenerationValidationIssue(
                "DERIVED_OUTPUT_INVALID",
                f"step {index} redaction plan is malformed or mismatched",
            )
        for field_info in plan["fields"]:
            if not isinstance(field_info, dict) or set(field_info) != redaction_field_keys:
                return GenerationValidationIssue(
                    "DERIVED_OUTPUT_INVALID",
                    f"step {index} redaction field is malformed or mismatched",
                )
            source_index = field_info["source_action_index"]
            source_inputs = field_info["source_input_parameters"]
            ordinal_label = field_info["ordinal_label"]
            if (
                not isinstance(field_info["parameter"], str)
                or field_info["parameter"] not in user_knowns[index]
                or not isinstance(field_info["object_label"], str)
                or not field_info["object_label"]
                or type(source_index) is not int
                or not 0 <= source_index < index
                or field_info["source_action"] != actions[source_index]
                or not isinstance(source_inputs, list)
                or not all(isinstance(value, str) for value in source_inputs)
                or source_inputs != sorted(set(source_inputs))
                or not (
                    ordinal_label is None
                    or isinstance(ordinal_label, str) and bool(ordinal_label)
                )
            ):
                return GenerationValidationIssue(
                    "DERIVED_OUTPUT_INVALID",
                    f"step {index} redaction field is malformed or mismatched",
                )
    return None


_GENERATION_RUN_STATUS_KEY = "status"
_GENERATION_RUN_STATUSES = frozenset({"running", "completed", "failed", "interrupted"})


def _validate_run_pair_status(
    pair: GenerationRunPairSnapshot,
) -> GenerationValidationIssue | None:
    tasks_info = pair.tasks_run.document.get(GEN_KEYS.INFO)
    sibling_info = pair.tasks_info_run.document.get(GEN_KEYS.INFO)
    if not isinstance(tasks_info, dict) or not isinstance(sibling_info, dict):
        return GenerationValidationIssue(
            "INVALID_RUN_FILE", "generation pair run info is missing or invalid"
        )
    tasks_status = tasks_info.get(_GENERATION_RUN_STATUS_KEY)
    sibling_status = sibling_info.get(_GENERATION_RUN_STATUS_KEY)
    if (
        not isinstance(tasks_status, str)
        or tasks_status not in _GENERATION_RUN_STATUSES
        or not isinstance(sibling_status, str)
        or sibling_status not in _GENERATION_RUN_STATUSES
    ):
        return GenerationValidationIssue(
            "INVALID_RUN_FILE", "generation pair run status is missing or invalid"
        )
    if tasks_status != sibling_status:
        return GenerationValidationIssue(
            "INVALID_RUN_FILE", "generation pair run statuses disagree"
        )
    return None


def _validate_run_pair_repair_metadata(
    pair: GenerationRunPairSnapshot,
    tasks: dict[str, Any],
    tasks_info: dict[str, Any],
    legacy_post_state_ids: set[str] | None = None,
) -> GenerationValidationIssue | None:
    tasks_run_info = pair.tasks_run.document[GEN_KEYS.INFO]
    sibling_run_info = pair.tasks_info_run.document[GEN_KEYS.INFO]
    tasks_has_metadata = GEN_KEYS.REPAIR_OUTCOME in tasks_run_info
    sibling_has_metadata = GEN_KEYS.REPAIR_OUTCOME in sibling_run_info
    if not tasks_has_metadata and not sibling_has_metadata:
        return None
    if tasks_has_metadata != sibling_has_metadata:
        return GenerationValidationIssue(
            "INVALID_RUN_FILE", "generation pair repair metadata is one-sided"
        )
    metadata = tasks_run_info[GEN_KEYS.REPAIR_OUTCOME]
    sibling_metadata = sibling_run_info[GEN_KEYS.REPAIR_OUTCOME]
    if metadata != sibling_metadata:
        return GenerationValidationIssue(
            "INVALID_RUN_FILE", "generation pair repair metadata disagrees"
        )
    try:
        legacy_ids = _validate_legacy_repair_outcome_metadata(
            metadata,
            tasks=tasks,
            tasks_info=tasks_info,
        )
        if legacy_post_state_ids is not None:
            legacy_post_state_ids.update(legacy_ids)
    except InvalidRepairOutcomeMetadata as exc:
        return GenerationValidationIssue(
            "INVALID_RUN_FILE", str(exc)
        )
    return None


def _validate_legacy_repair_outcome_metadata(
    metadata: object,
    *,
    tasks: dict[str, Any],
    tasks_info: dict[str, Any],
) -> set[str]:
    """Allow only schema-v1, evidence-anchored obsolete post-state metadata."""
    try:
        validate_repair_outcome_metadata(
            metadata, sequence_ids=set(tasks) | set(tasks_info)
        )
        return set()
    except InvalidRepairOutcomeMetadata:
        pass
    if not isinstance(metadata, dict):
        raise InvalidRepairOutcomeMetadata("legacy metadata is malformed")
    post_issues = metadata.get(GEN_KEYS.POST_REPAIR_ISSUE_CODES)
    groups = metadata.get(GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION)
    if not isinstance(post_issues, dict) or not isinstance(groups, dict):
        raise InvalidRepairOutcomeMetadata("legacy metadata is malformed")
    legacy_ids = {
        sequence_id
        for sequence_id, issue_code in post_issues.items()
        if issue_code == "POST_STATE_INVALID"
    }
    if not legacy_ids:
        validate_repair_outcome_metadata(
            metadata, sequence_ids=set(tasks) | set(tasks_info)
        )
        return set()
    normalized = copy.deepcopy(metadata)
    normalized[GEN_KEYS.POST_REPAIR_ISSUE_CODES] = {
        sequence_id: (
            "SEMANTIC_REPLAY_MISMATCH"
            if issue_code == "POST_STATE_INVALID"
            else issue_code
        )
        for sequence_id, issue_code in post_issues.items()
    }
    validate_repair_outcome_metadata(
        normalized, sequence_ids=set(tasks) | set(tasks_info)
    )
    repaired_ids = set(groups.get(RepairClassification.REPAIRED.value, ()))
    for sequence_id in legacy_ids:
        task = tasks.get(sequence_id)
        task_info = tasks_info.get(sequence_id)
        if (
            sequence_id not in repaired_ids
            or not isinstance(task, dict)
            or not isinstance(task_info, dict)
            or type(task_info.get(GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION))
            is not int
            or task_info[GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION] != 1
        ):
            raise InvalidRepairOutcomeMetadata(
                "legacy post-state relationship is unanchored"
            )
        try:
            termination = _canonical_replay_termination(
                task,
                task_info,
                allowed_issue_codes=frozenset({"POST_STATE_INVALID"}),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidRepairOutcomeMetadata(
                "legacy post-state replay evidence is invalid"
            ) from exc
        if termination is not None:
            if termination[1] != "POST_STATE_INVALID":
                raise InvalidRepairOutcomeMetadata(
                    "legacy post-state terminal is invalid"
                )
            continue
        try:
            _canonical_complete_replay_actuals(task, task_info)
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidRepairOutcomeMetadata(
                "legacy post-state final-step evidence is invalid"
            ) from exc
    return legacy_ids


SEQUENCE_VALIDATION_LAYERS: tuple[SequenceValidator, ...] = (
    _validate_structure,
    _validate_original_dependencies,
    _validate_expanded_dependencies,
    _validate_task_info,
    _validate_initial_state,
    _validate_semantic_replay,
    _validate_derived_outputs,
)


def _build_validation_context(args: Namespace) -> _ValidationContext:
    from env.variables import (
        domain_assistant_keys,
        domain_keys,
        gather_database_consistency_exception_rules,
        gather_domain_assistant_info,
        gather_generation_description_info,
        gather_semantic_constraint_groups,
        gather_sensitive_randomization_mapping,
    )
    from env.gen_helpers.task_permutation import (
        ActionSequenceSelector,
        gather_action_selection_units,
    )
    from env.gen_helpers.task_generation import gather_action_parameter_types
    from env.helpers import dfsgather_domain_constr_singles

    innate, required, customizable, links, constraint_deps, _processes = (
        gather_domain_assistant_info(args.domain)
    )
    original_dependencies = gather_dependency_original_permutations(
        required, customizable, args.dependency_option
    )
    semantic_dependency_views = gather_dependency_original_permutations(
        required, customizable, args.dependency_option, prune_dep=False
    )
    linked_actions = {value[0] for value in links.values()}
    visible_actions = {
        constraint_action
        for _, constraint_action, _ in dfsgather_domain_constr_singles(
            innate, required, customizable
        )
    }
    selectable = {
        action: dependencies
        for action, dependencies in original_dependencies.items()
        if action not in visible_actions
        and action not in linked_actions
        and not action.startswith("internal_")
    }
    semantic_dependency_views = {
        action: dependencies
        for action, dependencies in semantic_dependency_views.items()
        if action not in visible_actions
        and action not in linked_actions
        and not action.startswith("internal_")
    }
    excluded_actions = gather_generation_description_info(args.domain)[5] or []
    dependency_selector = ActionSequenceSelector(
        selectable,
        None,
        goal_selection_exponent=getattr(args, "goal_selection_exponent", 1.0),
        goal_selection_dep_weight=getattr(args, "goal_selection_dep_weight", 0.5),
        action_selection_repla=getattr(args, "repla_goal_selection", False),
        semantic_constraint_groups=gather_semantic_constraint_groups(args.domain),
        action_selection_units=gather_action_selection_units(required, customizable),
        semantic_group_dependency_views=semantic_dependency_views,
        enforce_semantic_constraint_groups=getattr(
            args, "enforce_semantic_constraint_groups", True
        ),
        excluded_actions=excluded_actions,
    )
    domain_system = domain_keys[args.domain]()
    example_domain_system = domain_keys[args.domain + "_strict"]()
    action_parameters = get_action_parameters(
        domain_system, domain_assistant_keys[args.domain]
    )
    return _ValidationContext(
        innate_dependencies=innate,
        original_dependencies=original_dependencies,
        constraint_links=links,
        constraint_dependencies=constraint_deps,
        action_parameters=action_parameters,
        action_parameter_types=gather_action_parameter_types(args.domain),
        example_database=copy.deepcopy(example_domain_system.evaluation_get_database()),
        example_dependency_parameters=copy.deepcopy(
            example_domain_system.evaluation_get_dependency_parameters()
        ),
        database_consistency_exception_rules=(
            gather_database_consistency_exception_rules(args.domain) or []
        ),
        dependency_selector=dependency_selector,
        sensitive_randomization_mapping=(
            gather_sensitive_randomization_mapping(args.domain) or []
        ),
        replay_traces={},
        replay_diagnostics={},
    )


def _canonical_sequence_id(value: object) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        return value == f"{int(value, 16):0{len(value)}X}"
    except ValueError:
        return False


def build_generation_dry_run_plan(
    args: Namespace,
    pair: GenerationRunPairSnapshot,
) -> GenerationValidationPlan:
    """Purely validate one already-indexed pair snapshot in priority order."""
    tasks_value = pair.tasks_run.document.get(GEN_KEYS.TASKS)
    info_value = pair.tasks_info_run.document.get(GEN_KEYS.TASKS_INFO)
    plan = GenerationValidationPlan()
    status_issue = _validate_run_pair_status(pair)
    if status_issue is not None:
        plan.run_issues.append(status_issue)
        return plan
    if not isinstance(tasks_value, dict) or not isinstance(info_value, dict):
        plan.run_issues.append(
            GenerationValidationIssue("INVALID_RUN_FILE", "required top-level sequence maps are invalid")
        )
        return plan
    legacy_post_state_ids: set[str] = set()
    metadata_issue = _validate_run_pair_repair_metadata(
        pair, tasks_value, info_value, legacy_post_state_ids
    )
    if metadata_issue is not None:
        plan.run_issues.append(metadata_issue)
        return plan

    tasks = copy.deepcopy(tasks_value)
    tasks_info = copy.deepcopy(info_value)
    num_sequences = int(args.num_sequences)
    expected_ids = [int_to_hex_counter(index, num_sequences) for index in range(num_sequences)]
    expected = set(expected_ids)
    all_ids = set(tasks) | set(tasks_info)
    for sequence_id in sorted(all_ids - expected, key=str):
        if not _canonical_sequence_id(sequence_id):
            issue = GenerationValidationIssue(
                "INVALID_SEQUENCE_ID", f"non-canonical sequence ID {sequence_id!r}"
            )
        elif sequence_id in tasks_info and sequence_id not in tasks:
            issue = GenerationValidationIssue(
                "ORPHAN_TASK_INFO_SEQUENCE", f"task-info sequence {sequence_id} has no task"
            )
        else:
            issue = GenerationValidationIssue(
                "UNEXPECTED_SEQUENCE", f"unexpected sequence ID {sequence_id}"
            )
        plan.sequence_results[sequence_id] = issue.render()
        plan.sequence_diagnostics[sequence_id] = issue.to_dict()
        plan.add_pending_run(issue.render())

    context: _ValidationContext | None = None
    for sequence_id in sorted(expected_ids, key=lambda item: int(item, 16)):
        issue: GenerationValidationIssue | None = None
        task = tasks.get(sequence_id)
        task_info = tasks_info.get(sequence_id)
        if not isinstance(task, dict):
            issue = GenerationValidationIssue("MISSING_SEQUENCE", "expected task sequence is absent")
        elif not isinstance(task_info, dict):
            issue = GenerationValidationIssue(
                "MISSING_TASK_INFO_SEQUENCE", "matching task-info sequence is absent"
            )
        else:
            if context is None:
                try:
                    context = _build_validation_context(args)
                except Exception:
                    issue = GenerationValidationIssue(
                        "VALIDATION_CONTEXT_ERROR",
                        "validation context could not be constructed",
                    )
            if context is not None:
                for validator in SEQUENCE_VALIDATION_LAYERS:
                    if issue is not None:
                        break
                    if (
                        validator is _validate_task_info
                        and sequence_id in legacy_post_state_ids
                    ):
                        issue = GenerationValidationIssue(
                            "TASK_INFO_DRIFT",
                            "schema-v1 post-state repair metadata requires replay evidence migration",
                        )
                        break
                    try:
                        issue = validator(args, sequence_id, task, task_info, context)
                    except Exception:
                        issue = GenerationValidationIssue(
                            "VALIDATION_LAYER_ERROR",
                            f"validation layer {validator.__name__} could not process the sequence",
                        )
                    if issue is not None:
                        break
            replay_traces = getattr(context, "replay_traces", {})
            if sequence_id in replay_traces:
                plan.sequence_replay_traces[sequence_id] = tuple(
                    copy.deepcopy(replay_traces[sequence_id])
                )
        if issue is None:
            plan.sequence_results[sequence_id] = "PASS"
        else:
            plan.sequence_results[sequence_id] = issue.render()
            plan.sequence_diagnostics[sequence_id] = issue.to_dict()
            if issue.code in {"VALIDATION_CONTEXT_ERROR", "VALIDATION_LAYER_ERROR"}:
                plan.sequence_errors[sequence_id] = issue.render()
            else:
                plan.add_pending_sequence(pair.pair.scope_id, int(sequence_id, 16), issue.render())
    return plan
