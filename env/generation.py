"""
Generates the multi-goal task
"""

import inspect
import asyncio
import threading
import hashlib

from env.misc_helpers.basic_read_and_write import read_data_file
from env.misc_helpers.gen_cost_tracking import (
    GenerationCostSummary,
    GenerationCostTracker,
)
from env.variables import (
    GEN_KEYS,
    domain_keys,
    domain_assistant_keys,
    gather_domain_assistant_info,
    gather_assistant_description_info,
    gather_generation_description_info,
    gather_semantic_constraint_groups,
    gather_sensitive_randomization_mapping,
    gather_database_consistency_exception_rules,
)
from env.gen_helpers.generation_dry_run import (
    GenerationRecoveryRequired,
    GenerationValidationIssue,
    _build_validation_context,
    build_generation_dry_run_plan,
    evaluate_repaired_generation_pair,
    generation_pair_snapshot_from_committed_view,
    generation_validation_issue_codes,
    load_generation_run_pair_snapshot,
    load_generation_run_state_from_snapshot,
    repair_result_with_candidate_diagnostics,
    replay_repaired_generation_sequence,
)
_LOAD_GENERATION_RUN_PAIR_SNAPSHOT_IMPL = load_generation_run_pair_snapshot
from env.gen_helpers.generation_diagnostics import (
    DETERMINISTIC_REPAIR_ISSUE_CODES,
    MODEL_EXECUTION_DISABLED_DISPOSITION,
    REGENERATION_UNAVAILABLE_DISPOSITION,
    REPAIR_UNAVAILABLE_DISPOSITION,
    SCENARIO_REGENERATION_ISSUE_CODES,
    TERMINAL_REPAIR_UNAVAILABLE_ISSUE_CODES,
)
from env.gen_helpers.generation_maintenance import (
    ScenarioRegenerator,
    attach_generation_maintenance_dispositions,
    partition_generation_maintenance_issues,
)
from env.gen_helpers.generation_directory_handles import GenerationDirectoryHandles
from env.gen_helpers.generation_model_policy import require_model_execution_allowed
from env.gen_helpers.generation_persistence import recover_generation_pair_transaction
_RECOVER_GENERATION_PAIR_TRANSACTION_IMPL = recover_generation_pair_transaction
from env.helpers import (
    modify_prompt,
    dfsgather_domain_constr_singles,
    dict_to_tuple,
    tuple_to_dict,
    orig_dep,
    dependency_mapping_prompt_value,
    hashable_dep,
    is_emptyconstr,
    is_constr,
    convert_dep_jlist_to_ptuple,
    convert_task_jkstr_to_pktuple,
    get_action_parameters,
    OptionChecker,
    expand_action_dependencies_for_persistence,
    gather_action_default_dependencies,
    reconstruct_enriched_action_dependencies,
    gather_action_default_process_graphs,
    get_dict_str,
    get_title_str,
    get_table_from_columns_str,
    dfsgather_dep_tree_vis,
    RESET,
    RED,
    GREEN,
)
from env.gen_helpers import (
    gather_dependency_original_permutations,
    gather_action_selection_units,
    ActionSequenceSelector,
    get_action_task_sequence_details,
    TaskSequenceFilter,
    SequenceFilterVerifier,
    domain_sequence_filter_keys,
    DatabaseFilter,
    domain_database_filter_keys,
    get_database_prompt,
    get_dep_params_prompt,
    get_user_known_prompt,
    modify_prompt_inter_task,
    modify_prompt_sequence_constr,
    modify_prompt_progressive_suffix_requirement,
    Task,
    TaskInitial,
    TaskIterative,
    BlueprintInitialState,
    UserKnownSequenceDraft,
    VerificationTaskPayload,
    get_task_obj_str,
    gather_verb_constrs,
    dfsgather_params_task,
    gather_action_parameter_types,
    verbalized_list_values,
    dfsreplace_placeholder_taskobj,
    apply_sensitive_randomization_state,
    apply_sensitive_randomization_taskobj,
    register_protected_return_values,
    scan_and_randomize_database,
    summarize_final_seen,
    summarize_final_seen_delta,
    GenerationFailureException,
    build_generation_llm_handler,
    get_failed_subtree,
    get_generation_facing_task_perm,
    build_sequence_identity,
    reason_previous_valid_state,
    reason_filter_single,
    rewrite_sequence_prompt_for_post_action_state,
    call_llm,
    verify_correct_data_format,
    verify_generation_success,
    ActionReturnRecord,
    action_return_log_to_records,
    PlannerEvidencePacket,
    PlannerStepContext,
    SequencePlanningResult,
    BlueprintExecutionState,
    initialize_execution_state,
    advance_execution_state,
)
from env.gen_helpers.sequence_identity import (
    admit_sequence_identity,
    reconstruct_paired_sequence_identity,
    validate_unique_sequence_identities,
)
from env.gen_helpers.planning import evidence as _planning_evidence
from env.gen_helpers.planning.evidence import (
    _build_constraint_progression,
    _constraint_description_template,
    _filter_described_constraint_task,
    _flatten_failed_constraint_task,
    _gather_constraint_placeholders,
    _render_constraint_progression_description,
)
from env.gen_helpers.planner.checkpoints import compute_user_known_generation_span_end
from env.gen_helpers.generation_diagnostics import (
    int_to_hex_counter,
    _emit_pipeline_status,
    _format_pipeline_prefix,
    _format_step_span,
    _get_generation_print_labels,
    _build_generation_run_id,
    resolve_generation_diagnostics_identity,
    build_generation_log_prefix,
    setup_generation_diagnostics,
)
from env.gen_helpers.generation_logging import (
    log_transform_event,
    _log_generation_prompt,
    _json_ready_for_generation_log,
    _format_generation_log_value,
    _is_inline_generation_log_value,
    _log_future_aware_generation_failure,
)
from env.gen_helpers.generation_costs import (
    _get_generation_costs_dir,
    _find_matching_generation_cost_summary,
    _log_usage_cost_summary,
    finalize_generation_cost_outputs,
    setup_generation_cost_tracking,
)
from env.gen_helpers.generation_outputs import build_generation_output_payloads, store_generation_output_payloads
from env.gen_helpers.generation_postprocess import (
    build_action_descriptions,
    build_user_known_parameter_descriptions,
)
from env.gen_helpers.generation_persistence import (
    CompletePairValidationRejected,
    CompleteValidationDecision,
    GenerationPersistenceManager,
    build_repaired_generation_pair_view,
    canonical_persisted_json_value,
    persist_repaired_generation_pair_snapshot,
    persist_generation_cost_state as _persist_generation_cost_state,
    persist_generation_state as _persist_generation_state,
)
_PERSIST_REPAIRED_GENERATION_PAIR_SNAPSHOT_IMPL = (
    persist_repaired_generation_pair_snapshot
)
from env.gen_helpers.generation_repair import (
    GenerationRunRepairResult,
    RepairClassification as GenerationRepairClassification,
    build_repair_outcome_metadata,
    repair_generation_run,
    validate_scenario_regeneration_result,
)
from env.gen_helpers.planner.dependency_schema import (
    dependency_parameter_key_errors,
    dependency_parameter_keys,
    render_dependency_parameter_key_retry_guidance,
)
from env.gen_helpers.planner.types import ConstraintProgressionRow
from env.gen_helpers.verification import (
    _future_aware_constraint_signature,
    _future_aware_verification_mismatches,
    _normalize_user_known_to_exact_keys,
    build_progressive_suffix_check,
    build_progressive_suffix_retry_prompts,
    log_progressive_suffix_failure_event,
)
from env.gen_helpers.repair import repair_initial_database
from env.gen_helpers.repair.base import (
    RepairTrigger,
    _constraint_expectations,
    _expectation_value,
    _float_or_default,
    _literal_constraint_value,
    RepairEvent,
)
from env.misc_helpers.logs_and_metrics import (
    setup_logger,
    set_logger,
    reset_logger,
    get_logger,
    log_file_only_message,
    set_transform_logger,
    reset_transform_logger,
    close_logger_handlers,
    set_provider_meter_metrics,
    setup_provider_meter_metrics,
    get_metrics,
)
import json
import random
import secrets
import copy
import logging
import os
import time
import math
import re
from argparse import ArgumentParser
from collections.abc import Mapping
from tqdm import tqdm
from textwrap import dedent
from typing import Optional, Any, Sequence, cast
from collections.abc import Awaitable, Callable
from env.helpers.types import Dep
from colorama import init
from datetime import datetime, timedelta
from pathlib import Path
from dataclasses import dataclass, field, replace
from contextlib import contextmanager

from env.gen_helpers.chat_types import (
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)
from opentelemetry.sdk.metrics import Counter, Histogram
from env.gen_helpers.generation_progress import GenerationProgressUpdate


"""Micellanous generation helper functions"""
def _get_interactive_runtime_if_available():
    try:
        from env.gen_helpers.interactive.runtime import get_interactive_runtime
    except Exception:
        return None
    return get_interactive_runtime()


def build_planner_evidence_packet(
    *,
    domain_str: str,
    actions: list[str],
    action_task_perms: list[dict[tuple, int]],
    action_task_results: list[int],
    constr_action_results: list[int],
    list_sequence_prompt: list[str],
    action_dependency_trees: Mapping[str, Dep],
    prompting_static_info: tuple,
    prompting_constructed_info: tuple,
) -> PlannerEvidencePacket:
    _planning_evidence.get_failed_subtree = get_failed_subtree
    _planning_evidence.get_generation_facing_task_perm = get_generation_facing_task_perm
    _planning_evidence.gather_verb_constrs = gather_verb_constrs
    return _planning_evidence.build_planner_evidence_packet(
        domain_str=domain_str,
        actions=actions,
        action_task_perms=action_task_perms,
        action_task_results=action_task_results,
        constr_action_results=constr_action_results,
        list_sequence_prompt=list_sequence_prompt,
        action_dependency_trees=action_dependency_trees,
        prompting_static_info=prompting_static_info,
        prompting_constructed_info=prompting_constructed_info,
    )


"""LLM generation"""

from env.generation_planned import (
    async_generate_task_sequence_planned,
    async_plan_sequence_admission,
)

from env.generation_baseline import (
    async_generate_task_sequence,
)


"""Handles the generation, input parameters and output tasks"""


@dataclass(frozen=True)
class _TargetedRuntimeContext:
    authority: Any
    database_filter: Any
    prompting_static_info: tuple[Any, ...]
    prompting_constructed_info: tuple[Any, ...]
    verification_static_info: tuple[Any, ...]


@dataclass
class _TargetedRegenerationSource:
    args: Any
    parser: ArgumentParser
    arg_groups: tuple[list[str], list[str], list[str]]
    directory_handles: GenerationDirectoryHandles | None
    source_snapshot: Any = None
    source_plan: Any = None
    sequence_ids: tuple[str, ...] = ()
    targets: tuple[Any, ...] = ()
    context: _TargetedRuntimeContext | None = None
    acceptance: Any = None
    preflight_error: BaseException | None = None
    settlement_error: BaseException | None = None
    report: Any = None
    dispositions: dict[str, str] = field(default_factory=dict)
    ordinary_continuation_ids: frozenset[str] = frozenset()
    operation_id: str | None = None
    sensitive_information: tuple[str, ...] = ()
    sequence_log_diagnostics: dict[str, Mapping[str, Any]] = field(
        default_factory=dict
    )

    @property
    def source_id(self) -> str:
        if self.source_snapshot is None:
            return f"ordinary:{id(self)}"
        from env.gen_helpers.generation_run_index import (
            build_generation_run_identity_key,
        )

        return build_generation_run_identity_key(
            self.source_snapshot.tasks_run.args
        ).digest


@dataclass(frozen=True)
class _TargetedGenerationLoggingContext:
    generation_logger: logging.Logger
    transform_logger: logging.Logger
    generation_log_path: Path
    transform_log_path: Path
    diagnostic_record: dict[str, Any]

    def diagnostic(self) -> dict[str, Any]:
        return self.diagnostic_record


@dataclass
class _TargetedLogFailureState:
    errors: list[BaseException] = field(default_factory=list)

    def record(self, error: BaseException) -> None:
        if not any(existing is error for existing in self.errors):
            self.errors.append(error)

    def incomplete_error(self) -> RuntimeError:
        details = "; ".join(
            f"{type(error).__name__}: {error}" for error in self.errors
        )
        return RuntimeError(f"targeted logging is incomplete: {details}")


class _TargetedLogRedactionFilter(logging.Filter):
    def __init__(self, sensitive_values: Sequence[str]):
        super().__init__()
        self._sensitive_values = tuple(
            sorted(
                {
                    value
                    for value in sensitive_values
                    if type(value) is str and value
                },
                key=len,
                reverse=True,
            )
        )

    def filter(self, record: logging.LogRecord) -> bool:
        rendered = record.getMessage()
        for value in self._sensitive_values:
            rendered = rendered.replace(value, "<redacted>")
        record.msg = rendered
        record.args = ()
        return True


def _targeted_sensitive_log_values(source: Any) -> tuple[str, ...]:
    values: set[str] = {"key_personal"}
    args = source.args
    for field_name in getattr(source, "sensitive_information", ()):
        if type(field_name) is str and field_name:
            value = getattr(args, field_name, None)
            if type(value) is str and value:
                values.add(value)

    def collect(value: Any) -> None:
        if type(value) is str:
            if value:
                values.add(value)
            return
        if type(value) is dict:
            for item in value.values():
                collect(item)
            return
        if type(value) in {list, tuple}:
            for item in value:
                collect(item)

    collect(getattr(args, "api_keys", {}))
    return tuple(values)


@contextmanager
def _targeted_generation_logging_scope(
    source: _TargetedRegenerationSource,
    sequence_id: str,
):
    operation_id = source.operation_id
    if (
        type(operation_id) is not str
        or re.fullmatch(r"[A-Za-z0-9_-]+", operation_id) is None
    ):
        raise ValueError("targeted logging operation ID is unavailable")
    target = next(
        (
            item
            for item in source.targets
            if item.sequence_id == sequence_id
        ),
        None,
    )
    if target is None:
        raise ValueError("targeted logging sequence identity is unavailable")
    source_digest = target.source_run_identity.digest
    sequence_digest = hashlib.sha256(sequence_id.encode("utf-8")).hexdigest()[:16]
    sequence_dir = (
        Path(source.args.diagnostics_dir)
        / "targeted_regeneration"
        / "logs"
        / operation_id
        / source_digest
        / f"sequence-{sequence_digest}"
    )
    logger_identity = f"{operation_id}-{source_digest[:16]}-{sequence_digest}"
    failure_state = _TargetedLogFailureState()
    redaction_filter = _TargetedLogRedactionFilter(
        _targeted_sensitive_log_values(source)
    )
    generation_logger, generation_path = setup_logger(
        sequence_dir,
        prefix=f"generation-{logger_identity}",
        include_timestamp=False,
        cleanup_prefix=f"generation-{logger_identity}",
        console_print=False,
        num_max_files=1,
        handler_filters=(redaction_filter,),
        handler_error_callback=failure_state.record,
    )
    try:
        transform_logger, transform_path = setup_logger(
            sequence_dir,
            prefix=f"transformation-{logger_identity}",
            include_timestamp=False,
            cleanup_prefix=f"transformation-{logger_identity}",
            console_print=False,
            num_max_files=1,
            handler_filters=(redaction_filter,),
            handler_error_callback=failure_state.record,
        )
    except BaseException as error:
        close_logger_handlers(
            generation_logger,
            error_callback=failure_state.record,
        )
        if failure_state.errors:
            error.add_note(str(failure_state.incomplete_error()))
        raise
    if generation_path is None or transform_path is None:
        close_logger_handlers(
            generation_logger,
            error_callback=failure_state.record,
        )
        close_logger_handlers(
            transform_logger,
            error_callback=failure_state.record,
        )
        raise RuntimeError("targeted file logging was not initialized")
    logger_token = set_logger(generation_logger)
    try:
        transform_token = set_transform_logger(transform_logger)
    except BaseException:
        reset_logger(logger_token)
        close_logger_handlers(
            transform_logger,
            error_callback=failure_state.record,
        )
        close_logger_handlers(
            generation_logger,
            error_callback=failure_state.record,
        )
        raise
    diagnostic_record: dict[str, Any] = {
        "phase": "targeted_logging",
        "disposition": "LOG_PATHS",
        "generation_log_path": str(generation_path),
        "transform_log_path": str(transform_path),
    }
    context = _TargetedGenerationLoggingContext(
        generation_logger=generation_logger,
        transform_logger=transform_logger,
        generation_log_path=Path(generation_path),
        transform_log_path=Path(transform_path),
        diagnostic_record=diagnostic_record,
    )
    primary_error: BaseException | None = None
    try:
        generation_logger.info(
            "Targeted generation logging started: operation=%s source=%s sequence=%s",
            operation_id,
            source_digest,
            sequence_id,
        )
        if failure_state.errors:
            raise failure_state.incomplete_error()
        yield context
    except BaseException as error:
        primary_error = error
        raise
    finally:
        try:
            generation_logger.info(
                "Targeted generation logging ended: operation=%s source=%s sequence=%s",
                operation_id,
                source_digest,
                sequence_id,
            )
        finally:
            try:
                reset_transform_logger(transform_token)
            finally:
                try:
                    reset_logger(logger_token)
                finally:
                    close_logger_handlers(
                        transform_logger,
                        error_callback=failure_state.record,
                    )
                    close_logger_handlers(
                        generation_logger,
                        error_callback=failure_state.record,
                    )
        if failure_state.errors:
            diagnostic_record.update(
                {
                    "disposition": "LOGGING_FAILURE",
                    "errors": tuple(
                        {
                            "error_type": type(error).__name__,
                            "error": str(error),
                        }
                        for error in failure_state.errors
                    ),
                }
            )
            incomplete_error = failure_state.incomplete_error()
            if primary_error is None:
                raise incomplete_error
            if incomplete_error is not primary_error:
                primary_error.add_note(str(incomplete_error))


def _build_targeted_runtime_context(args: Any, snapshot: Any) -> _TargetedRuntimeContext:
    """Reconstruct ordinary future-aware inputs without constructing a provider."""
    from env.gen_helpers.targeted_regeneration import FrozenBlueprintAuthority

    validation_context = _build_validation_context(args)
    sequence_filter_class = domain_sequence_filter_keys.get(args.domain)
    if sequence_filter_class is None:
        raise ValueError("targeted regeneration sequence filter is unavailable")
    sequence_filter = sequence_filter_class()
    database_filter_class = domain_database_filter_keys.get(args.domain)
    database_filter = database_filter_class() if database_filter_class else None
    asst_descr_info = gather_assistant_description_info(args.domain)
    gen_descr_info = gather_generation_description_info(args.domain)
    prompting_static_info = (*asst_descr_info[:2], *gen_descr_info)
    strict_system = domain_keys[args.domain + "_strict"]()
    state_tracker = strict_system.evaluation_get_state_tracker()
    tracker_constraints = {
        name
        for name in dir(state_tracker)
        if callable(getattr(state_tracker, name)) and not name.startswith("_")
    }
    prompting_constructed_info = (
        validation_context.action_parameters,
        validation_context.action_parameter_types,
        strict_system.evaluation_get_database(),
        strict_system.evaluation_get_database_descriptions(),
        strict_system.evaluation_get_dependency_parameters(),
        tracker_constraints,
    )
    innate, _required, _customizable, links, constraint_deps, _processes = (
        gather_domain_assistant_info(args.domain)
    )
    verification_static_info = (
        validation_context.action_parameter_types,
        args.domain,
        innate,
        links,
        constraint_deps,
    )
    tasks = snapshot.tasks_run.document.get(GEN_KEYS.TASKS)
    tasks_info = snapshot.tasks_info_run.document.get(GEN_KEYS.TASKS_INFO)
    if type(tasks) is not dict or type(tasks_info) is not dict:
        raise ValueError("targeted regeneration source maps are malformed")
    authority = FrozenBlueprintAuthority(
        tasks=tasks,
        tasks_info=tasks_info,
        run_args=snapshot.tasks_run.args,
        validation_context=validation_context,
        sequence_filter=sequence_filter,
        prompting_static_info=prompting_static_info,
        prompting_constructed_info=prompting_constructed_info,
    )
    return _TargetedRuntimeContext(
        authority=authority,
        database_filter=database_filter,
        prompting_static_info=prompting_static_info,
        prompting_constructed_info=prompting_constructed_info,
        verification_static_info=verification_static_info,
    )


def _targeted_candidate_validator(
    args: Any,
    source_snapshot: Any,
    source_plan: Any,
    target_id: str,
    candidate_task: Mapping[str, Any],
    candidate_task_info: Mapping[str, Any],
) -> CompleteValidationDecision[Any]:
    tasks = copy.deepcopy(source_snapshot.tasks_run.document[GEN_KEYS.TASKS])
    tasks_info = copy.deepcopy(
        source_snapshot.tasks_info_run.document[GEN_KEYS.TASKS_INFO]
    )
    tasks[target_id] = canonical_persisted_json_value(candidate_task)
    tasks_info[target_id] = canonical_persisted_json_value(candidate_task_info)
    result = GenerationRunRepairResult(
        tasks=tasks,
        tasks_info=tasks_info,
        classifications={
            sequence_id: (
                GenerationRepairClassification.REPAIRED
                if sequence_id == target_id
                else GenerationRepairClassification.UNCHANGED
            )
            for sequence_id in tasks
        },
        post_repair_issues={},
    )
    repair_outcome = build_repair_outcome_metadata(result)
    view = build_repaired_generation_pair_view(
        source_snapshot,
        tasks,
        tasks_info,
        repair_outcome=repair_outcome,
    )
    plan = build_generation_dry_run_plan(
        args, generation_pair_snapshot_from_committed_view(view)
    )
    if plan.run_issues or plan.sequence_errors:
        return CompleteValidationDecision(False, plan, "candidate validation failed")
    if plan.sequence_results.get(target_id) != "PASS":
        return CompleteValidationDecision(False, plan, "target candidate did not pass")
    for sequence_id, rendered in source_plan.sequence_results.items():
        if sequence_id != target_id and plan.sequence_results.get(sequence_id) != rendered:
            return CompleteValidationDecision(
                False, plan, "candidate changed an unrelated diagnostic"
            )
    return CompleteValidationDecision(True, plan)


async def _close_targeted_handlers(
    handlers: Sequence[Any],
    *,
    primary_error: BaseException | None = None,
    raise_without_primary: bool = True,
) -> tuple[BaseException, ...]:
    closed: set[int] = set()
    cleanup_errors: list[BaseException] = []
    for handler in handlers:
        if handler is None or id(handler) in closed:
            continue
        closed.add(id(handler))
        close = getattr(handler, "close", None)
        if close is None:
            continue
        try:
            value = close()
            if inspect.isawaitable(value):
                await value
        except BaseException as error:
            cleanup_errors.append(error)
    if primary_error is not None:
        for error in cleanup_errors:
            primary_error.add_note(f"targeted provider cleanup failed: {error!r}")
        return tuple(cleanup_errors)
    if cleanup_errors and raise_without_primary:
        first = cleanup_errors[0]
        for error in cleanup_errors[1:]:
            first.add_note(f"additional targeted provider cleanup failed: {error!r}")
        raise first
    return tuple(cleanup_errors)


async def _build_targeted_regeneration_handlers(
    args: Any,
) -> tuple[Any, Any, Any]:
    handlers: list[Any] = []
    try:
        client = build_generation_llm_handler(args, args.generation_model)
        handlers.append(client)
        planner_client = build_generation_llm_handler(
            args, getattr(args, "planner_model", args.generation_model)
        )
        handlers.append(planner_client)
        critic_client = build_generation_llm_handler(
            args, getattr(args, "critic_model", args.generation_model)
        )
        handlers.append(critic_client)
    except BaseException as error:
        await _close_targeted_handlers(handlers, primary_error=error)
        raise
    return client, planner_client, critic_client


def _discover_targeted_regeneration_source_sync(
    row: Any,
) -> _TargetedRegenerationSource:
    if len(row) not in {3, 4}:
        raise ValueError("targeted regeneration row is malformed")
    args, parser, arg_groups = row[:3]
    sensitive_information = tuple(row[3]) if len(row) == 4 else ()
    source = _TargetedRegenerationSource(
        args=args,
        parser=parser,
        arg_groups=arg_groups,
        directory_handles=None,
        sensitive_information=sensitive_information,
    )
    if getattr(args, "new_run", False):
        return source
    run_dir = Path(args.data_dir) / args.data_stage / args.data_header
    if not run_dir.exists():
        return source
    try:
        handles = GenerationDirectoryHandles.open(
            args.data_dir, args.data_stage, args.data_header
        )
    except (FileNotFoundError, ValueError):
        source.report = _unavailable_generation_repair_report(
            args,
            arg_groups,
            None,
            "Selected generation run is unavailable for maintenance inspection.",
        )
        return source
    source.directory_handles = handles

    def defer_scenario(
        *,
        args: Any,
        source_snapshot: Any,
        source_plan: Any,
        sequence_ids: frozenset[str],
    ) -> _TargetedRegenerationSource:
        source.args = args
        source.source_snapshot = source_snapshot
        source.source_plan = source_plan
        source.sequence_ids = tuple(
            sorted(sequence_ids, key=lambda item: int(item, 16))
        )
        return source

    try:
        result = _run_generation_maintenance_pass_with_directories(
            args,
            parser,
            arg_groups,
            scenario_regenerator=defer_scenario,
            accepted_historical_original_drift_sequence_ids=frozenset(),
            directory_handles=handles,
        )
    except BaseException as error:
        try:
            handles.close()
        except BaseException as cleanup_error:
            error.add_note(f"targeted source cleanup failed: {cleanup_error!r}")
        source.directory_handles = None
        raise
    if result is source:
        return source
    source.report = result
    handles.close()
    source.directory_handles = None
    return source


def _normalize_targeted_regeneration_discovery_failure_sync(
    row: Any,
    error: Exception,
) -> _TargetedRegenerationSource:
    """Keep an ordered fail-closed slot for an ordinary discovery failure."""
    args, parser, arg_groups = row[:3]
    sensitive_information = tuple(row[3]) if len(row) == 4 else ()
    source = _TargetedRegenerationSource(
        args=args,
        parser=parser,
        arg_groups=arg_groups,
        directory_handles=None,
        preflight_error=error,
        sensitive_information=sensitive_information,
    )
    source.report = _unavailable_generation_repair_report(
        args,
        arg_groups,
        None,
        f"{type(error).__name__}: {error}",
    )
    return source


def _prepare_targeted_regeneration_source_sync(
    source: _TargetedRegenerationSource,
) -> _TargetedRegenerationSource:
    if not source.sequence_ids:
        return source
    if source.source_snapshot is None or source.source_plan is None:
        raise ValueError("targeted source discovery is incomplete")
    from env.gen_helpers.generation_run_index import build_generation_run_identity_key
    from env.gen_helpers.targeted_regeneration import FrozenBlueprintTarget

    source_identity = build_generation_run_identity_key(
        source.source_snapshot.tasks_run.args
    )
    run_label = f"{source.args.domain} {source.args.data_header}"
    source.targets = tuple(
        FrozenBlueprintTarget(source_identity, sequence_id, run_label)
        for sequence_id in source.sequence_ids
    )
    source.context = _build_targeted_runtime_context(
        source.args, source.source_snapshot
    )
    return source


def _aggregate_targeted_regeneration_preflight_sync(
    sources: Sequence[_TargetedRegenerationSource],
) -> Any:
    from env.gen_helpers.targeted_regeneration import (
        CumulativeRegenerationRun,
        preflight_frozen_blueprints,
    )

    target_sources = [source for source in sources if source.sequence_ids]
    if not target_sources:
        return type(
            "EmptyTargetedPreflight",
            (),
            {"status": "READY", "blueprints": {}},
        )()
    authorities = {}
    for source in target_sources:
        for target in source.targets:
            if source.preflight_error is not None:
                authorities[target] = (
                    lambda error=source.preflight_error: (
                        (_item for _item in ()).throw(error)
                    )
                )
            elif source.context is None:
                authorities[target] = lambda: (_item for _item in ()).throw(
                    ValueError("targeted source context is unavailable")
                )
            else:
                authorities[target] = (
                    lambda authority=source.context.authority: authority
                )
    preflight = preflight_frozen_blueprints(authorities)
    if preflight.status != "READY" or preflight.blueprints is None:
        return preflight
    for source in target_sources:
        source_targets = frozenset(source.targets)
        source.acceptance = CumulativeRegenerationRun(
            source_snapshot=source.source_snapshot,
            source_plan=source.source_plan,
            targets=source_targets,
            blueprints={target: preflight.blueprints[target] for target in source_targets},
            validation_plan_builder=lambda view, args=source.args: (
                build_generation_dry_run_plan(
                    args, generation_pair_snapshot_from_committed_view(view)
                )
            ),
        )
    return preflight


async def _execute_targeted_regeneration_sequence_with_providers(
    source: _TargetedRegenerationSource,
    sequence_id: str,
    preflight: Any,
) -> Any:
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintRegenerationResult,
        build_future_aware_regeneration_runtime,
        regenerate_fixed_blueprint,
    )

    target_by_id = {target.sequence_id: target for target in source.targets}
    target = target_by_id[sequence_id]
    context = source.context
    if context is None or source.acceptance is None:
        return FixedBlueprintRegenerationResult(
            status="REGENERATION_UNAVAILABLE",
            target=target,
            reason="targeted source preparation is incomplete",
        )
    args = source.args
    handlers: list[Any] = []
    primary_error: BaseException | None = None
    outcome: Any = None
    pending_process_control: BaseException | None = None
    try:
        client, planner_client, critic_client = (
            await _build_targeted_regeneration_handlers(args)
        )
        handlers.extend((client, planner_client, critic_client))
        chatgpt_kwargs = _build_model_completion_params(
            args.generation_model,
            temperature=args.temperature,
            top_p=args.top_p,
            max_completion_tokens=args.max_completion_tokens,
        )
        planner_chatgpt_kwargs = _build_model_completion_params(
            getattr(args, "planner_model", args.generation_model),
            temperature=args.temperature,
            top_p=args.top_p,
            max_completion_tokens=args.max_completion_tokens,
        )
        critic_chatgpt_kwargs = _build_model_completion_params(
            getattr(args, "critic_model", args.generation_model),
            temperature=args.temperature,
            top_p=args.top_p,
            max_completion_tokens=args.max_completion_tokens,
        )
        runtime = build_future_aware_regeneration_runtime(
            database_filter=context.database_filter,
            client=client,
            planner_client=planner_client,
            critic_client=critic_client,
            chatgpt_kwargs=chatgpt_kwargs,
            planner_chatgpt_kwargs=planner_chatgpt_kwargs,
            critic_chatgpt_kwargs=critic_chatgpt_kwargs,
            prompting_static_info=context.prompting_static_info,
            prompting_constructed_info=context.prompting_constructed_info,
            verification_static_info=context.verification_static_info,
            indent_amount=args.indent_amount,
            assist_name=context.prompting_static_info[0],
            global_seed=args.seed,
            complete_validator=lambda task, info: _targeted_candidate_validator(
                args,
                source.source_snapshot,
                source.source_plan,
                sequence_id,
                task,
                info,
            ),
        )
        outcome = await regenerate_fixed_blueprint(
            preflight=preflight,
            target=target,
            runtime_factory=lambda: runtime,
            regeneration_limit_task=5,
            regeneration_limit_taskseq_multiplier=2,
            regeneration_planner_max_retries=5,
            run_acceptance=source.acceptance,
            capture_cancellation=True,
        )
    except asyncio.CancelledError as error:
        primary_error = error
        pending_process_control = error
    except Exception as error:
        outcome = FixedBlueprintRegenerationResult(
            status="REGENERATION_UNAVAILABLE",
            target=target,
            reason=f"{type(error).__name__}: {error}",
        )
    except BaseException as error:
        primary_error = error
        pending_process_control = error
    finally:
        cleanup_errors = await _close_targeted_handlers(
            handlers,
            primary_error=primary_error,
            raise_without_primary=False,
        )
        if outcome is not None and cleanup_errors:
            outcome = replace(
                outcome,
                cleanup_diagnostics=tuple(
                    {
                        "phase": "provider_cleanup",
                        "disposition": "CLEANUP_FAILURE",
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                    for error in cleanup_errors
                ),
            )
    if pending_process_control is not None:
        raise pending_process_control
    return outcome


async def _execute_targeted_regeneration_sequence(
    source: _TargetedRegenerationSource,
    sequence_id: str,
    preflight: Any,
) -> Any:
    operation_id = getattr(source, "operation_id", None)
    if type(operation_id) is not str or not operation_id:
        return await _execute_targeted_regeneration_sequence_with_providers(
            source, sequence_id, preflight
        )
    with _targeted_generation_logging_scope(
        source, sequence_id
    ) as logging_context:
        diagnostic = logging_context.diagnostic()
        source.sequence_log_diagnostics[sequence_id] = diagnostic
        outcome = await _execute_targeted_regeneration_sequence_with_providers(
            source, sequence_id, preflight
        )
        if outcome is not None:
            outcome = replace(
                outcome,
                operation_diagnostics=(
                    *outcome.operation_diagnostics,
                    diagnostic,
                ),
            )
        return outcome


def _commit_targeted_regeneration_source_sync(
    source: _TargetedRegenerationSource,
    outcomes: dict[str, Any],
) -> Any:
    if source.acceptance is None:
        raise ValueError("targeted cumulative acceptance is unavailable")
    if not isinstance(source.directory_handles, GenerationDirectoryHandles):
        raise ValueError("targeted descriptor-bound source is unavailable")
    return source.acceptance.commit(
        outcomes,
        directory_handles=source.directory_handles,
    )


def _seal_targeted_regeneration_source_sync(
    source: _TargetedRegenerationSource,
    outcomes: dict[str, Any],
    commit_result: Any,
    operation_id: str,
    *,
    cancelled: bool,
) -> tuple[Any, Any]:
    from env.gen_helpers.generation_diagnostics import (
        write_targeted_regeneration_diagnostics,
    )
    from env.gen_helpers.targeted_regeneration import (
        build_regeneration_run_diagnostics,
    )

    committed = bool(getattr(commit_result, "committed", False))
    statuses = {key: outcome.status for key, outcome in outcomes.items()}
    if committed:
        final_disposition = (
            "COMMITTED"
            if all(status == "REGENERATED" for status in statuses.values())
            else "COMMITTED_PARTIAL_SUCCESS"
        )
    else:
        final_disposition = "NO_COMMIT"
    diagnostics = build_regeneration_run_diagnostics(
        operation_id=operation_id,
        outcomes=outcomes,
        final_disposition=final_disposition,
        committed_transaction_identity=getattr(
            commit_result, "transaction_identity", None
        ),
    )
    write_targeted_regeneration_diagnostics(
        source.args.diagnostics_dir,
        diagnostics,
    )
    try:
        report = _finalize_targeted_regeneration_report_sync(
            source,
            outcomes,
        )
    except BaseException as error:
        setattr(error, "_targeted_regeneration_diagnostics", diagnostics)
        raise
    return report, diagnostics


def _finalize_targeted_regeneration_report_sync(
    source: _TargetedRegenerationSource,
    outcomes: dict[str, Any],
) -> Any:
    from env.misc_helpers.pipeline_progress_display import print_progress_report

    final_snapshot = source.source_snapshot
    final_plan = source.source_plan
    if isinstance(source.directory_handles, GenerationDirectoryHandles):
        final_snapshot = _load_generation_snapshot_with_recovery(
            source.args,
            source.parser,
            source.arg_groups,
            run_dir=source.directory_handles.run_path,
            directory_handles=source.directory_handles,
        )
        final_plan = build_generation_dry_run_plan(source.args, final_snapshot)
    if source.ordinary_continuation_ids:
        remaining_issue_ids = set(generation_validation_issue_codes(final_plan))
        if remaining_issue_ids == set(source.ordinary_continuation_ids):
            return None
    dispositions = dict(source.dispositions)
    dispositions.update(
        {
            sequence_id: outcome.status
            for sequence_id, outcome in outcomes.items()
            if outcome.status != "REGENERATED"
        }
    )
    if dispositions:
        final_plan.run_issues.append(
            GenerationValidationIssue(
                REGENERATION_UNAVAILABLE_DISPOSITION,
                "one or more selected sequences remain unavailable after maintenance",
            )
        )
    report = attach_generation_maintenance_dispositions(
        _generation_repair_report(
            source.args, source.arg_groups, final_snapshot, final_plan
        ),
        dispositions,
    )
    if getattr(source.args, "display_dry_run_report", True):
        print_progress_report(report)
    return report


def _write_targeted_regeneration_batch_evidence_sync(
    operation_id: str,
    diagnostics: Sequence[Any],
    sources: Sequence[_TargetedRegenerationSource],
) -> None:
    from env.gen_helpers.generation_costs import (
        build_targeted_regeneration_cost_operation,
        write_targeted_regeneration_cost_operation,
    )

    if not diagnostics:
        return
    targeted_sources = [source for source in sources if source.sequence_ids]
    diagnostics_dirs = {source.args.diagnostics_dir for source in targeted_sources}
    if len(diagnostics_dirs) != 1:
        raise ValueError("targeted regeneration batch evidence contexts disagree")

    def common_source_model(field_name: str) -> str | None:
        values = {
            diagnostics_row.source_run_identity[field_name]
            for diagnostics_row in diagnostics
        }
        return next(iter(values)) if len(values) == 1 else None

    operation = build_targeted_regeneration_cost_operation(
        operation_id=operation_id,
        source_diagnostics=tuple(diagnostics),
        primary_model=common_source_model("generation_model"),
        planner_model=common_source_model("planner_model"),
        critic_model=common_source_model("critic_model"),
    )
    write_targeted_regeneration_cost_operation(
        next(iter(diagnostics_dirs)), operation
    )


def _unavailable_targeted_regeneration_outcomes(
    source: Any,
    reason: str,
) -> dict[str, Any]:
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintRegenerationResult,
    )

    target_by_id = {
        target.sequence_id: target for target in getattr(source, "targets", ())
    }
    outcomes: dict[str, Any] = {}
    for sequence_id in source.sequence_ids:
        target = target_by_id.get(sequence_id)
        if target is None:
            target = type(
                "UnavailableTarget",
                (),
                {"sequence_id": sequence_id},
            )()
            outcomes[sequence_id] = type(
                "UnavailableOutcome",
                (),
                {
                    "status": "REGENERATION_UNAVAILABLE",
                    "target": target,
                    "attempts": (),
                    "reason": reason,
                },
            )()
        else:
            outcomes[sequence_id] = FixedBlueprintRegenerationResult(
                status="REGENERATION_UNAVAILABLE",
                target=target,
                reason=reason,
            )
    return outcomes


def _cancelled_targeted_regeneration_outcomes(source: Any) -> dict[str, Any]:
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintRegenerationResult,
    )

    target_by_id = {
        target.sequence_id: target for target in getattr(source, "targets", ())
    }
    outcomes: dict[str, Any] = {}
    for sequence_id in source.sequence_ids:
        target = target_by_id.get(sequence_id)
        if target is None:
            target = type(
                "CancelledTarget", (), {"sequence_id": sequence_id}
            )()
            outcomes[sequence_id] = type(
                "CancelledOutcome",
                (),
                {
                    "status": "CANCELLED",
                    "target": target,
                    "attempts": (),
                    "reason": "operation cancelled",
                },
            )()
        else:
            log_diagnostic = getattr(
                source, "sequence_log_diagnostics", {}
            ).get(sequence_id)
            outcomes[sequence_id] = FixedBlueprintRegenerationResult(
                status="CANCELLED",
                target=target,
                reason="operation cancelled",
                operation_diagnostics=(
                    (log_diagnostic,) if log_diagnostic is not None else ()
                ),
            )
    return outcomes


def _cancelled_targeted_regeneration_outcome(outcome: Any) -> Any:
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintRegenerationResult,
    )

    if type(outcome) is FixedBlueprintRegenerationResult:
        return FixedBlueprintRegenerationResult(
            status="CANCELLED",
            target=outcome.target,
            attempts=outcome.attempts,
            resolved_generation_limit_task=outcome.resolved_generation_limit_task,
            resolved_generation_limit_taskseq=(
                outcome.resolved_generation_limit_taskseq
            ),
            reason="operation cancelled before source commit",
            cleanup_diagnostics=outcome.cleanup_diagnostics,
            operation_diagnostics=outcome.operation_diagnostics,
        )
    return type(
        "CancelledOutcome",
        (),
        {
            "status": "CANCELLED",
            "target": outcome.target,
            "attempts": tuple(getattr(outcome, "attempts", ())),
            "reason": "operation cancelled before source commit",
        },
    )()


def _close_targeted_regeneration_source_sync(source: Any) -> None:
    handles = getattr(source, "directory_handles", None)
    if isinstance(handles, GenerationDirectoryHandles):
        handles.close()


async def _targeted_regeneration_commit_checkpoint() -> None:
    await asyncio.sleep(0)


class _TargetedRegenerationCommitAdmission:
    """Serialize child control observation with blocking commit admission."""

    def __init__(self, control_signal: asyncio.Event) -> None:
        self.control_signal = control_signal
        self._lock = threading.Lock()
        self._control_observed = False

    def observe_control(self) -> None:
        with self._lock:
            self._control_observed = True
            self.control_signal.set()

    def try_admit_commit(self) -> bool:
        with self._lock:
            return not self._control_observed


async def _gather_targeted_source_outcomes(
    tasks: dict[str, asyncio.Task[Any]],
    *,
    peer_tasks: Sequence[asyncio.Task[Any]] | None = None,
    control_signal: asyncio.Event | None = None,
    commit_admission: _TargetedRegenerationCommitAdmission | None = None,
) -> dict[str, Any]:
    """Own every sequence task until success or process-control cleanup."""
    task_ids = {task: sequence_id for sequence_id, task in tasks.items()}
    pending = set(task_ids)
    outcomes: dict[str, Any] = {}
    all_owned = tuple(peer_tasks) if peer_tasks is not None else tuple(task_ids)
    while pending:
        done, pending = await asyncio.wait(
            pending,
            return_when=asyncio.FIRST_COMPLETED,
        )
        process_control: BaseException | None = None
        for task in done:
            try:
                outcomes[task_ids[task]] = task.result()
            except BaseException as error:
                if process_control is None:
                    process_control = error
                else:
                    process_control.add_note(
                        f"additional targeted sequence control: {error!r}"
                    )
        if process_control is not None:
            if commit_admission is not None:
                commit_admission.observe_control()
            elif control_signal is not None:
                control_signal.set()
            for peer in all_owned:
                if not peer.done():
                    peer.cancel()
            await asyncio.gather(*all_owned, return_exceptions=True)
            for task, sequence_id in task_ids.items():
                if sequence_id in outcomes or not task.done():
                    continue
                try:
                    outcomes[sequence_id] = task.result()
                except BaseException:
                    continue
            setattr(
                process_control,
                "_targeted_regeneration_completed_outcomes",
                dict(outcomes),
            )
            raise process_control
    return {sequence_id: outcomes[sequence_id] for sequence_id in tasks}


async def _await_targeted_blocking_phase(awaitable: Awaitable[Any]) -> tuple[Any, bool]:
    """Let narrow blocking work finish safely while retaining cancellation."""
    task = asyncio.ensure_future(awaitable)
    cancelled = False
    while True:
        try:
            return await asyncio.shield(task), cancelled
        except asyncio.CancelledError:
            cancelled = True
            if task.done():
                return task.result(), cancelled
            continue


def _retain_targeted_secondary_failure(
    primary: BaseException | None,
    error: BaseException,
    *,
    phase: str,
) -> BaseException:
    if primary is None:
        return error
    if error is not primary:
        primary.add_note(
            f"targeted regeneration {phase} also failed: {error!r}"
        )
    return primary


_TARGETED_REGENERATION_COMMIT_NOT_ADMITTED = object()


def _commit_targeted_regeneration_source_if_admitted_sync(
    commit_admission: _TargetedRegenerationCommitAdmission,
    source: _TargetedRegenerationSource,
    outcomes: dict[str, Any],
) -> Any:
    if not commit_admission.try_admit_commit():
        return _TARGETED_REGENERATION_COMMIT_NOT_ADMITTED
    return _commit_targeted_regeneration_source_sync(source, outcomes)


async def _finalize_targeted_regeneration_batch(
    sources: Sequence[_TargetedRegenerationSource],
    *,
    outcomes_by_source: dict[int, dict[str, Any]],
    commits_by_source: dict[int, Any],
    operation_id: str,
    cancellation_requested: bool,
    cancel_uncommitted: bool | None = None,
    primary_error: BaseException | None = None,
) -> tuple[list[Any], bool]:
    """Seal every source and the one cost operation before report errors escape."""
    from env.gen_helpers.generation_diagnostics import (
        TargetedRegenerationDiagnostics,
    )

    reports: list[Any] = []
    diagnostics: list[TargetedRegenerationDiagnostics] = []
    should_cancel_uncommitted = (
        cancellation_requested
        if cancel_uncommitted is None
        else cancel_uncommitted
    )
    for source in sources:
        if not source.sequence_ids:
            reports.append(source.report)
            continue
        source_outcomes = outcomes_by_source.get(id(source))
        if source_outcomes is None:
            source_outcomes = _cancelled_targeted_regeneration_outcomes(source)
        elif should_cancel_uncommitted and id(source) not in commits_by_source:
            source_outcomes = {
                sequence_id: _cancelled_targeted_regeneration_outcome(outcome)
                for sequence_id, outcome in source_outcomes.items()
            }
        try:
            sealed, phase_cancelled = await _await_targeted_blocking_phase(
                asyncio.to_thread(
                    _seal_targeted_regeneration_source_sync,
                    source,
                    source_outcomes,
                    commits_by_source.get(id(source)),
                    operation_id,
                    cancelled=should_cancel_uncommitted,
                )
            )
            cancellation_requested = cancellation_requested or phase_cancelled
            report, source_diagnostics = sealed
            reports.append(report)
            diagnostics.append(source_diagnostics)
        except BaseException as error:
            source_diagnostics = getattr(
                error,
                "_targeted_regeneration_diagnostics",
                None,
            )
            if type(source_diagnostics) is TargetedRegenerationDiagnostics:
                diagnostics.append(source_diagnostics)
            primary_error = _retain_targeted_secondary_failure(
                primary_error,
                error,
                phase="source finalization",
            )
            reports.append(source.report)
    if diagnostics:
        try:
            _written, phase_cancelled = await _await_targeted_blocking_phase(
                asyncio.to_thread(
                    _write_targeted_regeneration_batch_evidence_sync,
                    operation_id,
                    tuple(diagnostics),
                    tuple(sources),
                )
            )
            cancellation_requested = cancellation_requested or phase_cancelled
        except BaseException as error:
            primary_error = _retain_targeted_secondary_failure(
                primary_error,
                error,
                phase="aggregate cost finalization",
            )
    if primary_error is not None:
        setattr(
            primary_error,
            "_targeted_regeneration_cancellation_requested",
            cancellation_requested,
        )
        raise primary_error
    return reports, cancellation_requested


async def run_generation_targeted_regeneration_batch(
    rows: Sequence[Any],
    *,
    max_concurrent: int,
    operation_id: str,
    limiter: asyncio.Semaphore | None = None,
) -> list[Any]:
    """Discover, preflight, schedule, and seal one selected native-async batch."""
    if type(max_concurrent) is not int or max_concurrent <= 0:
        raise ValueError("max_concurrent must be a positive integer")
    if (
        type(operation_id) is not str
        or re.fullmatch(r"[A-Za-z0-9_-]+", operation_id) is None
    ):
        raise ValueError("targeted regeneration operation ID is invalid")
    selected_rows = tuple(rows)
    if not selected_rows:
        return []

    cancellation_requested = False
    control_signal = asyncio.Event()
    commit_admission = _TargetedRegenerationCommitAdmission(control_signal)
    sources: list[_TargetedRegenerationSource] = []
    primary_error: BaseException | None = None
    reports: list[Any] = []
    try:
        discoveries, phase_cancelled = await _await_targeted_blocking_phase(
            asyncio.gather(
                *(
                    asyncio.to_thread(
                        _discover_targeted_regeneration_source_sync, row
                    )
                    for row in selected_rows
                ),
                return_exceptions=True,
            )
        )
        cancellation_requested = cancellation_requested or phase_cancelled
        discovery_errors: list[Exception] = []
        for row, item in zip(selected_rows, discoveries):
            if isinstance(item, asyncio.CancelledError):
                cancellation_requested = True
            elif isinstance(item, Exception):
                discovery_errors.append(item)
                sources.append(
                    _normalize_targeted_regeneration_discovery_failure_sync(
                        row, item
                    )
                )
            elif isinstance(item, BaseException):
                primary_error = _retain_targeted_secondary_failure(
                    primary_error, item, phase="discovery"
                )
            else:
                sources.append(item)
        for source in sources:
            source.operation_id = operation_id

        if primary_error is None and not cancellation_requested:
            prepared_results, phase_cancelled = (
                await _await_targeted_blocking_phase(
                    asyncio.gather(
                        *(
                            asyncio.to_thread(
                                _prepare_targeted_regeneration_source_sync,
                                source,
                            )
                            for source in sources
                        ),
                        return_exceptions=True,
                    )
                )
            )
            cancellation_requested = cancellation_requested or phase_cancelled
        else:
            prepared_results = ()

        preparation_errors: list[BaseException] = list(discovery_errors)
        for source, item in zip(sources, prepared_results):
            if isinstance(item, asyncio.CancelledError):
                cancellation_requested = True
                source.preflight_error = item
            elif isinstance(item, Exception):
                preparation_errors.append(item)
                source.preflight_error = item
            elif isinstance(item, BaseException):
                primary_error = _retain_targeted_secondary_failure(
                    primary_error, item, phase="preparation"
                )
                source.preflight_error = item

        preflight: Any = None
        if primary_error is None and not cancellation_requested:
            try:
                preflight, phase_cancelled = await _await_targeted_blocking_phase(
                    asyncio.to_thread(
                        _aggregate_targeted_regeneration_preflight_sync,
                        sources,
                    )
                )
                cancellation_requested = cancellation_requested or phase_cancelled
            except Exception as error:
                preparation_errors.append(error)
            except BaseException as error:
                primary_error = _retain_targeted_secondary_failure(
                    primary_error, error, phase="aggregate preflight"
                )

        preflight_ready = (
            primary_error is None
            and not preparation_errors
            and getattr(preflight, "status", None) == "READY"
            and getattr(preflight, "blueprints", None) is not None
        )
        target_sources = [source for source in sources if source.sequence_ids]
        shared_limiter = limiter or asyncio.Semaphore(max_concurrent)
        outcomes_by_source: dict[int, dict[str, Any]] = {}
        commits_by_source: dict[int, Any] = {}
        sequence_tasks: dict[int, dict[str, asyncio.Task[Any]]] = {}

        if preflight_ready and not cancellation_requested:
            async def limited(source: Any, sequence_id: str) -> Any:
                async with shared_limiter:
                    return await _execute_targeted_regeneration_sequence(
                        source, sequence_id, preflight
                    )

            for source in target_sources:
                sequence_tasks[id(source)] = {
                    sequence_id: asyncio.create_task(
                        limited(source, sequence_id)
                    )
                    for sequence_id in source.sequence_ids
                }
            all_sequence_tasks = tuple(
                task
                for source_tasks in sequence_tasks.values()
                for task in source_tasks.values()
            )

            async def settle_source(source: Any) -> None:
                nonlocal cancellation_requested
                tasks = sequence_tasks[id(source)]
                try:
                    outcomes = await _gather_targeted_source_outcomes(
                        tasks,
                        peer_tasks=all_sequence_tasks,
                        control_signal=control_signal,
                        commit_admission=commit_admission,
                    )
                except BaseException as error:
                    completed = getattr(
                        error,
                        "_targeted_regeneration_completed_outcomes",
                        None,
                    )
                    if type(completed) is dict:
                        outcomes_by_source[id(source)] = dict(completed)
                    raise
                outcomes_by_source[id(source)] = outcomes
                if any(
                    outcome.status == "CANCELLED"
                    for outcome in outcomes.values()
                ):
                    commit_admission.observe_control()
                await _targeted_regeneration_commit_checkpoint()
                if cancellation_requested or control_signal.is_set():
                    return
                commit, commit_cancelled = await _await_targeted_blocking_phase(
                    asyncio.to_thread(
                        _commit_targeted_regeneration_source_if_admitted_sync,
                        commit_admission,
                        source,
                        outcomes,
                    )
                )
                cancellation_requested = (
                    cancellation_requested or commit_cancelled
                )
                if commit is _TARGETED_REGENERATION_COMMIT_NOT_ADMITTED:
                    return
                commits_by_source[id(source)] = commit

            settlers = [
                asyncio.create_task(settle_source(source))
                for source in target_sources
            ]
            settlement = asyncio.gather(*settlers, return_exceptions=True)
            try:
                settlement_results = await asyncio.shield(settlement)
            except asyncio.CancelledError:
                cancellation_requested = True
                commit_admission.observe_control()
                for tasks in sequence_tasks.values():
                    for task in tasks.values():
                        if not task.done():
                            task.cancel()
                settlement_results, phase_cancelled = (
                    await _await_targeted_blocking_phase(settlement)
                )
                cancellation_requested = (
                    cancellation_requested or phase_cancelled
                )
            for source, result in zip(target_sources, settlement_results):
                if isinstance(result, asyncio.CancelledError):
                    cancellation_requested = True
                    source.settlement_error = result
                    source_outcomes = _cancelled_targeted_regeneration_outcomes(
                        source
                    )
                    source_outcomes.update(
                        {
                            sequence_id: (
                                _cancelled_targeted_regeneration_outcome(outcome)
                            )
                            for sequence_id, outcome in outcomes_by_source.get(
                                id(source), {}
                            ).items()
                        }
                    )
                    outcomes_by_source[id(source)] = source_outcomes
                elif isinstance(result, BaseException):
                    source.settlement_error = result
                    source_outcomes = _cancelled_targeted_regeneration_outcomes(
                        source
                    )
                    source_outcomes.update(
                        {
                            sequence_id: (
                                _cancelled_targeted_regeneration_outcome(outcome)
                            )
                            for sequence_id, outcome in outcomes_by_source.get(
                                id(source), {}
                            ).items()
                        }
                    )
                    outcomes_by_source[id(source)] = source_outcomes
                    primary_error = _retain_targeted_secondary_failure(
                        primary_error, result, phase="source settlement"
                    )
        elif cancellation_requested:
            for source in target_sources:
                outcomes_by_source[id(source)] = (
                    _cancelled_targeted_regeneration_outcomes(source)
                )
        elif primary_error is None:
            reason = (
                f"{type(preparation_errors[0]).__name__}: "
                f"{preparation_errors[0]}"
                if preparation_errors
                else (
                    "aggregate frozen-blueprint preflight did not release "
                    "the batch"
                )
            )
            for source in target_sources:
                outcomes_by_source[id(source)] = (
                    _unavailable_targeted_regeneration_outcomes(source, reason)
                )

        if primary_error is None or outcomes_by_source:
            try:
                reports, cancellation_requested = (
                    await _finalize_targeted_regeneration_batch(
                        sources,
                        outcomes_by_source=outcomes_by_source,
                        commits_by_source=commits_by_source,
                        operation_id=operation_id,
                        cancellation_requested=cancellation_requested,
                        cancel_uncommitted=(
                            cancellation_requested or control_signal.is_set()
                        ),
                        primary_error=primary_error,
                    )
                )
            except BaseException as error:
                cancellation_requested = cancellation_requested or bool(
                    getattr(
                        error,
                        "_targeted_regeneration_cancellation_requested",
                        False,
                    )
                )
                primary_error = _retain_targeted_secondary_failure(
                    primary_error, error, phase="controller finalization"
                )
    except asyncio.CancelledError:
        cancellation_requested = True
    except BaseException as error:
        primary_error = _retain_targeted_secondary_failure(
            primary_error, error, phase="controller"
        )
    finally:
        if sources:
            closed, phase_cancelled = await _await_targeted_blocking_phase(
                asyncio.gather(
                    *(
                        asyncio.to_thread(
                            _close_targeted_regeneration_source_sync,
                            source,
                        )
                        for source in sources
                    ),
                    return_exceptions=True,
                )
            )
            cancellation_requested = cancellation_requested or phase_cancelled
            for error in closed:
                if isinstance(error, BaseException):
                    primary_error = _retain_targeted_secondary_failure(
                        primary_error, error, phase="source cleanup"
                    )
    if cancellation_requested:
        cancellation = asyncio.CancelledError()
        if primary_error is not None:
            cancellation.add_note(
                f"targeted regeneration also failed: {primary_error!r}"
            )
            for note in getattr(primary_error, "__notes__", ()):
                cancellation.add_note(note)
        raise cancellation
    if primary_error is not None:
        raise primary_error
    return reports


def _generation_repair_report(args, arg_groups, snapshot, plan):
    from env.misc_helpers.pipeline_progress_display import (
        build_generation_progress_report,
    )

    important_args = {
        key: getattr(args, key)
        for key in arg_groups[0]
        if hasattr(args, key)
    }
    return build_generation_progress_report(
        important_args,
        str(snapshot.pair.task_path),
        str(snapshot.pair.task_info_path),
        plan,
    )


def _unavailable_generation_repair_report(
    args,
    arg_groups,
    snapshot,
    reason: str,
):
    from env.misc_helpers.pipeline_progress_display import (
        build_generation_progress_report,
        print_progress_report,
    )

    important_args = {
        key: getattr(args, key)
        for key in arg_groups[0]
        if hasattr(args, key)
    }
    report = build_generation_progress_report(
        important_args,
        str(snapshot.pair.task_path) if snapshot is not None else None,
        str(snapshot.pair.task_info_path) if snapshot is not None else None,
        None,
        reason,
    )
    if getattr(args, "display_dry_run_report", True):
        print_progress_report(report)
    return report


def _repair_generation_pair_snapshot(
    args,
    snapshot,
    plan,
    *,
    accepted_historical_original_drift_sequence_ids: frozenset[str] = frozenset(),
):
    tasks = snapshot.tasks_run.document.get(GEN_KEYS.TASKS)
    tasks_info = snapshot.tasks_info_run.document.get(GEN_KEYS.TASKS_INFO)
    if not isinstance(tasks, dict) or not isinstance(tasks_info, dict):
        raise ValueError("indexed generation pair has invalid sequence maps")
    innate, required, customizable, links, constraint_deps, _processes = (
        gather_domain_assistant_info(args.domain)
    )
    current_variants = gather_dependency_original_permutations(
        required, customizable, args.dependency_option
    )
    context = _build_validation_context(args)
    return repair_generation_run(
        tasks=tasks,
        tasks_info=tasks_info,
        sequence_issue_codes=generation_validation_issue_codes(plan),
        original_drift_migration_domain=args.domain,
        accepted_historical_original_drift_sequence_ids=(
            accepted_historical_original_drift_sequence_ids
        ),
        current_original_variants=current_variants,
        # No authoritative historical role source exists in persisted runs.
        # Never guess old roles from current or stored dependency structures.
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies=required,
        current_customizable_dependencies=customizable,
        constraint_links=links,
        constraint_dependencies=constraint_deps,
        action_innate_dependencies=innate,
        action_parameters=context.action_parameters,
        replay_callback=lambda sequence_id, task, task_info, _display_results: (
            replay_repaired_generation_sequence(
                args, sequence_id, task, task_info, context
            )
        ),
    )


def _scenario_regeneration_validation_decision(
    *,
    source_snapshot,
    source_plan,
    candidate_snapshot,
    candidate_plan,
    repair_result: GenerationRunRepairResult,
    sequence_ids: frozenset[str],
    expected_repair_outcome: dict[str, Any],
):
    def reject(reason: str):
        return CompleteValidationDecision(False, candidate_plan, reason)

    source_tasks = source_snapshot.tasks_run.document.get(GEN_KEYS.TASKS)
    source_tasks_info = source_snapshot.tasks_info_run.document.get(
        GEN_KEYS.TASKS_INFO
    )
    candidate_tasks = candidate_snapshot.tasks_run.document.get(GEN_KEYS.TASKS)
    candidate_tasks_info = candidate_snapshot.tasks_info_run.document.get(
        GEN_KEYS.TASKS_INFO
    )
    if not isinstance(source_tasks, dict) or not isinstance(source_tasks_info, dict):
        return reject("scenario regeneration source pair maps are malformed")
    try:
        if (
            candidate_tasks != canonical_persisted_json_value(repair_result.tasks)
            or candidate_tasks_info
            != canonical_persisted_json_value(repair_result.tasks_info)
        ):
            return reject("scenario regeneration candidate disagrees with result")
    except (TypeError, ValueError):
        return reject("scenario regeneration result is not persistable JSON")
    source_issue_codes = {
        sequence_id: (
            "PASS" if rendered == "PASS" else rendered.partition(":")[0]
        )
        for sequence_id, rendered in source_plan.sequence_results.items()
    }
    try:
        validate_scenario_regeneration_result(
            source_tasks=source_tasks,
            source_tasks_info=source_tasks_info,
            source_issue_codes=source_issue_codes,
            sequence_ids=sequence_ids,
            result=repair_result,
        )
        if build_repair_outcome_metadata(repair_result) != expected_repair_outcome:
            return reject("scenario regeneration metadata disagrees with result")
    except ValueError as error:
        return reject(str(error))
    if candidate_plan.run_issues or candidate_plan.sequence_errors:
        return reject("scenario regeneration complete validation failed")
    source_ids = set(source_tasks)
    if set(candidate_plan.sequence_results) != source_ids:
        return reject("scenario regeneration validation results are incomplete")
    for sequence_id in source_ids:
        candidate_rendered = candidate_plan.sequence_results[sequence_id]
        if sequence_id in sequence_ids:
            if candidate_rendered != "PASS":
                return reject("scenario regeneration selected sequence did not pass")
        elif candidate_rendered != source_plan.sequence_results[sequence_id]:
            return reject("scenario regeneration changed an unrelated diagnostic")
    tasks_run_info = candidate_snapshot.tasks_run.document.get(GEN_KEYS.INFO)
    tasks_info_run_info = candidate_snapshot.tasks_info_run.document.get(GEN_KEYS.INFO)
    if (
        not isinstance(tasks_run_info, dict)
        or not isinstance(tasks_info_run_info, dict)
        or tasks_run_info.get(GEN_KEYS.REPAIR_OUTCOME) != expected_repair_outcome
        or tasks_info_run_info.get(GEN_KEYS.REPAIR_OUTCOME)
        != expected_repair_outcome
    ):
        return reject("scenario regeneration committed metadata disagrees")
    return CompleteValidationDecision(True, candidate_plan)


def _commit_generation_maintenance_wave(
    args,
    source_snapshot,
    source_plan,
    repair_result: GenerationRunRepairResult,
    *,
    authorized_sequence_ids: frozenset[str],
    directory_handles: GenerationDirectoryHandles,
):
    """Complete-validate and commit exactly one authorized repair wave."""
    repaired_ids = frozenset(
        sequence_id
        for sequence_id, classification in repair_result.classifications.items()
        if classification is GenerationRepairClassification.REPAIRED
    )
    if not repaired_ids or repaired_ids != authorized_sequence_ids:
        raise ValueError("generation maintenance repaired IDs disagree with authorization")
    source_codes = {
        sequence_id: (
            "PASS" if rendered == "PASS" else rendered.partition(":")[0]
        )
        for sequence_id, rendered in source_plan.sequence_results.items()
    }
    scenario_wave = all(
        source_codes.get(sequence_id)
        in SCENARIO_REGENERATION_ISSUE_CODES
        for sequence_id in repaired_ids
    )
    deterministic_wave = all(
        source_codes.get(sequence_id) in DETERMINISTIC_REPAIR_ISSUE_CODES
        for sequence_id in repaired_ids
    )
    if scenario_wave == deterministic_wave:
        raise ValueError("generation maintenance wave mixes or misroutes issue classes")

    candidate_result = repair_result
    if deterministic_wave:
        provisional_result = GenerationRunRepairResult(
            tasks=repair_result.tasks,
            tasks_info=repair_result.tasks_info,
            classifications=repair_result.classifications,
            post_repair_issues={},
        )
        provisional_outcome = build_repair_outcome_metadata(provisional_result)
        provisional_view = build_repaired_generation_pair_view(
            source_snapshot,
            provisional_result.tasks,
            provisional_result.tasks_info,
            repair_outcome=provisional_outcome,
        )
        provisional_snapshot = generation_pair_snapshot_from_committed_view(
            provisional_view
        )
        provisional_plan = build_generation_dry_run_plan(args, provisional_snapshot)
        candidate_result = repair_result_with_candidate_diagnostics(
            repair_result, provisional_plan
        )

    repair_outcome = build_repair_outcome_metadata(candidate_result)
    candidate_view = build_repaired_generation_pair_view(
        source_snapshot,
        candidate_result.tasks,
        candidate_result.tasks_info,
        repair_outcome=repair_outcome,
    )
    candidate_snapshot = generation_pair_snapshot_from_committed_view(candidate_view)
    candidate_plan = build_generation_dry_run_plan(args, candidate_snapshot)

    def evaluate(candidate_snapshot, candidate_plan):
        if scenario_wave:
            return _scenario_regeneration_validation_decision(
                source_snapshot=source_snapshot,
                source_plan=source_plan,
                candidate_snapshot=candidate_snapshot,
                candidate_plan=candidate_plan,
                repair_result=candidate_result,
                sequence_ids=repaired_ids,
                expected_repair_outcome=repair_outcome,
            )
        return evaluate_repaired_generation_pair(
            source_snapshot=source_snapshot,
            source_plan=source_plan,
            candidate_snapshot=candidate_snapshot,
            candidate_plan=candidate_plan,
            repair_result=candidate_result,
            expected_repair_outcome=repair_outcome,
        )

    precommit_decision = evaluate(candidate_snapshot, candidate_plan)
    if not precommit_decision.accepted:
        raise CompletePairValidationRejected(
            "precommit validator rejected the tentative pair",
            artifact=precommit_decision.artifact,
        )

    def complete_validator(view):
        committed_snapshot = generation_pair_snapshot_from_committed_view(view)
        committed_plan = build_generation_dry_run_plan(args, committed_snapshot)
        return evaluate(committed_snapshot, committed_plan)

    persist_kwargs: dict[str, Any] = {
        "repair_outcome": repair_outcome,
        "complete_validator": complete_validator,
        "precommit_decision": precommit_decision,
    }
    if (
        persist_repaired_generation_pair_snapshot
        is _PERSIST_REPAIRED_GENERATION_PAIR_SNAPSHOT_IMPL
        or "directory_handles"
        in inspect.signature(persist_repaired_generation_pair_snapshot).parameters
    ):
        persist_kwargs["directory_handles"] = directory_handles
    return persist_repaired_generation_pair_snapshot(
        source_snapshot,
        candidate_result.tasks,
        candidate_result.tasks_info,
        **persist_kwargs,
    )


def run_generation_maintenance_pass_sync(
    args,
    parser: ArgumentParser,
    arg_groups: tuple[list[str], list[str], list[str]],
    *,
    scenario_regenerator: ScenarioRegenerator | None = None,
    accepted_historical_original_drift_sequence_ids: frozenset[str] = frozenset(),
):
    """Run one source-frozen model-free maintenance pass synchronously."""
    if getattr(args, "new_run", False):
        return None
    run_dir = Path(args.data_dir) / args.data_stage / args.data_header
    if not run_dir.exists():
        return None
    try:
        with GenerationDirectoryHandles.open(
            args.data_dir, args.data_stage, args.data_header
        ) as directory_handles:
            setattr(args, "_generation_directory_handles", directory_handles)
            try:
                return _run_generation_maintenance_pass_with_directories(
                    args,
                    parser,
                    arg_groups,
                    scenario_regenerator=scenario_regenerator,
                    accepted_historical_original_drift_sequence_ids=(
                        accepted_historical_original_drift_sequence_ids
                    ),
                    directory_handles=directory_handles,
                )
            finally:
                delattr(args, "_generation_directory_handles")
    except (FileNotFoundError, ValueError):
        return _unavailable_generation_repair_report(
            args,
            arg_groups,
            None,
            "Selected generation run is unavailable for maintenance inspection.",
        )


def _run_generation_maintenance_pass_with_directories(
    args,
    parser: ArgumentParser,
    arg_groups: tuple[list[str], list[str], list[str]],
    *,
    scenario_regenerator: Callable[..., Any] | None,
    accepted_historical_original_drift_sequence_ids: frozenset[str],
    directory_handles: GenerationDirectoryHandles,
) -> Any:
    from env.misc_helpers.pipeline_progress_display import print_progress_report

    try:
        source_snapshot = _load_generation_snapshot_with_recovery(
            args,
            parser,
            arg_groups,
            run_dir=directory_handles.run_path,
            directory_handles=directory_handles,
        )
        source_plan = build_generation_dry_run_plan(args, source_snapshot)
        source_codes = {
            sequence_id: (
                "PASS" if rendered == "PASS" else rendered.partition(":")[0]
            )
            for sequence_id, rendered in source_plan.sequence_results.items()
        }
        partitions = partition_generation_maintenance_issues(source_codes)
    except Exception:
        return _unavailable_generation_repair_report(
            args,
            arg_groups,
            None,
            "Selected generation run could not be validated for maintenance.",
        )

    tasks_info_run_info = source_snapshot.tasks_info_run.document.get(GEN_KEYS.INFO)
    run_status = (
        tasks_info_run_info.get("status")
        if isinstance(tasks_info_run_info, dict)
        else None
    )
    if source_plan.run_issues:
        report = _generation_repair_report(
            args, arg_groups, source_snapshot, source_plan
        )
        if getattr(args, "display_dry_run_report", True):
            print_progress_report(report)
        return report
    if not source_codes and run_status != "completed":
        return None
    if partitions.missing and partitions.missing == frozenset(source_codes) and (
        run_status != "completed"
    ):
        return None

    current_snapshot = source_snapshot
    current_plan = source_plan
    dispositions: dict[str, str] = {
        sequence_id: REPAIR_UNAVAILABLE_DISPOSITION
        for sequence_id in partitions.terminal
    }
    if run_status == "completed":
        dispositions.update(
            {
                sequence_id: REPAIR_UNAVAILABLE_DISPOSITION
                for sequence_id in partitions.missing
            }
        )
    elif partitions.missing and not bool(
        getattr(args, "allow_model_execution", False)
    ):
        dispositions.update(
            {
                sequence_id: MODEL_EXECUTION_DISABLED_DISPOSITION
                for sequence_id in partitions.missing
            }
        )

    if partitions.deterministic:
        try:
            deterministic_result = _repair_generation_pair_snapshot(
                args,
                source_snapshot,
                source_plan,
                accepted_historical_original_drift_sequence_ids=(
                    accepted_historical_original_drift_sequence_ids
                ),
            )
            repaired_ids = frozenset(
                sequence_id
                for sequence_id, classification in (
                    deterministic_result.classifications.items()
                )
                if classification is GenerationRepairClassification.REPAIRED
            )
            for sequence_id in partitions.deterministic - repaired_ids:
                classification = deterministic_result.classifications.get(sequence_id)
                if classification in {
                    GenerationRepairClassification.REPAIR_UNAVAILABLE,
                    GenerationRepairClassification.UNSATISFIABLE_BLUEPRINT,
                }:
                    dispositions[sequence_id] = (
                        GenerationRepairClassification.REPAIR_UNAVAILABLE.value
                        if classification
                        is GenerationRepairClassification.REPAIR_UNAVAILABLE
                        else GenerationRepairClassification.UNSATISFIABLE_BLUEPRINT.value
                    )
            if repaired_ids:
                _commit_generation_maintenance_wave(
                    args,
                    source_snapshot,
                    source_plan,
                    deterministic_result,
                    authorized_sequence_ids=repaired_ids,
                    directory_handles=directory_handles,
                )
                current_snapshot = _load_generation_snapshot_with_recovery(
                    args,
                    parser,
                    arg_groups,
                    run_dir=directory_handles.run_path,
                    directory_handles=directory_handles,
                )
                current_plan = build_generation_dry_run_plan(args, current_snapshot)
        except Exception:
            return _unavailable_generation_repair_report(
                args,
                arg_groups,
                source_snapshot,
                "Deterministic maintenance could not be validated and persisted safely.",
            )

    if partitions.scenario and scenario_regenerator is not None:
        try:
            scenario_result = scenario_regenerator(
                args=args,
                source_snapshot=current_snapshot,
                source_plan=current_plan,
                sequence_ids=partitions.scenario,
            )
            if type(scenario_result) is _TargetedRegenerationSource:
                scenario_result.dispositions.update(dispositions)
                if (
                    partitions.missing
                    and run_status != "completed"
                    and bool(getattr(args, "allow_model_execution", False))
                ):
                    scenario_result.ordinary_continuation_ids = partitions.missing
                return scenario_result
            _commit_generation_maintenance_wave(
                args,
                current_snapshot,
                current_plan,
                scenario_result,
                authorized_sequence_ids=partitions.scenario,
                directory_handles=directory_handles,
            )
            current_snapshot = _load_generation_snapshot_with_recovery(
                args,
                parser,
                arg_groups,
                run_dir=directory_handles.run_path,
                directory_handles=directory_handles,
            )
            current_plan = build_generation_dry_run_plan(args, current_snapshot)
        except Exception:
            return _unavailable_generation_repair_report(
                args,
                arg_groups,
                current_snapshot,
                "Scenario maintenance could not be validated and persisted safely.",
            )
    elif partitions.scenario:
        dispositions.update(
            {
                sequence_id: REGENERATION_UNAVAILABLE_DISPOSITION
                for sequence_id in partitions.scenario
            }
        )

    if (
        partitions.missing
        and run_status != "completed"
        and bool(getattr(args, "allow_model_execution", False))
    ):
        remaining_issue_ids = set(generation_validation_issue_codes(current_plan))
        if remaining_issue_ids == set(partitions.missing):
            return None

    final_snapshot = current_snapshot
    final_plan = current_plan
    if dispositions:
        disposition = (
            MODEL_EXECUTION_DISABLED_DISPOSITION
            if MODEL_EXECUTION_DISABLED_DISPOSITION in dispositions.values()
            else REGENERATION_UNAVAILABLE_DISPOSITION
            if REGENERATION_UNAVAILABLE_DISPOSITION in dispositions.values()
            else REPAIR_UNAVAILABLE_DISPOSITION
        )
        final_plan.run_issues.append(
            GenerationValidationIssue(
                disposition,
                "one or more selected sequences remain unavailable after maintenance",
            )
        )
    report = attach_generation_maintenance_dispositions(
        _generation_repair_report(args, arg_groups, final_snapshot, final_plan),
        dispositions,
    )
    if getattr(args, "display_dry_run_report", True):
        print_progress_report(report)
    return report


def run_deterministic_generation_repair_pass(
    args,
    parser: ArgumentParser,
    arg_groups: tuple[list[str], list[str], list[str]],
    *,
    accepted_historical_original_drift_sequence_ids: frozenset[str] = frozenset(),
):
    """Compatibility entry point for the production model-free pass."""
    return run_generation_maintenance_pass_sync(
        args,
        parser,
        arg_groups,
        scenario_regenerator=None,
        accepted_historical_original_drift_sequence_ids=(
            accepted_historical_original_drift_sequence_ids
        ),
    )


def _run_deterministic_generation_repair_pass_with_directories(
    args,
    parser: ArgumentParser,
    arg_groups: tuple[list[str], list[str], list[str]],
    *,
    accepted_historical_original_drift_sequence_ids: frozenset[str],
    directory_handles: GenerationDirectoryHandles,
):
    from env.misc_helpers.pipeline_progress_display import print_progress_report

    run_dir = directory_handles.run_path
    try:
        snapshot = _load_generation_snapshot_with_recovery(
            args,
            parser,
            arg_groups,
            run_dir=run_dir,
            directory_handles=directory_handles,
        )
    except Exception:
        return _unavailable_generation_repair_report(
            args,
            arg_groups,
            None,
            "Selected generation run is unavailable for deterministic inspection.",
        )

    try:
        plan = build_generation_dry_run_plan(args, snapshot)
    except Exception:
        return _unavailable_generation_repair_report(
            args,
            arg_groups,
            snapshot,
            "Selected generation run could not be validated deterministically.",
        )
    issue_codes = generation_validation_issue_codes(plan)
    tasks_info_run_info = snapshot.tasks_info_run.document.get(GEN_KEYS.INFO)
    run_status = (
        tasks_info_run_info.get("status")
        if isinstance(tasks_info_run_info, dict)
        else None
    )
    if getattr(plan, "run_issues", None):
        report = _generation_repair_report(args, arg_groups, snapshot, plan)
        if getattr(args, "display_dry_run_report", True):
            print_progress_report(report)
        return report
    if not issue_codes and run_status != "completed":
        return None
    if (
        issue_codes
        and set(issue_codes.values()) == {"MISSING_SEQUENCE"}
        and run_status != "completed"
    ):
        return None

    if not any(
        issue_code in DETERMINISTIC_REPAIR_ISSUE_CODES
        for issue_code in issue_codes.values()
    ):
        if any(
            issue_code in TERMINAL_REPAIR_UNAVAILABLE_ISSUE_CODES
            or (run_status == "completed" and issue_code == "MISSING_SEQUENCE")
            for issue_code in issue_codes.values()
        ):
            plan.run_issues.append(
                GenerationValidationIssue(
                    GenerationRepairClassification.REPAIR_UNAVAILABLE.value,
                    "one or more selected sequences are terminally unavailable for repair",
                )
            )
        report = _generation_repair_report(args, arg_groups, snapshot, plan)
        if getattr(args, "display_dry_run_report", True):
            print_progress_report(report)
        return report

    try:
        repaired = _repair_generation_pair_snapshot(
            args,
            snapshot,
            plan,
            accepted_historical_original_drift_sequence_ids=(
                accepted_historical_original_drift_sequence_ids
            ),
        )
    except Exception:
        return _unavailable_generation_repair_report(
            args,
            arg_groups,
            snapshot,
            "Selected generation run repair context is unavailable.",
        )
    repaired_ids = {
        sequence_id
        for sequence_id, classification in repaired.classifications.items()
        if classification is GenerationRepairClassification.REPAIRED
    }
    if repaired_ids:
        try:
            callback_independent_repair = GenerationRunRepairResult(
                tasks=repaired.tasks,
                tasks_info=repaired.tasks_info,
                classifications=repaired.classifications,
                post_repair_issues={},
            )
            provisional_outcome = build_repair_outcome_metadata(
                callback_independent_repair
            )
            provisional_view = build_repaired_generation_pair_view(
                snapshot,
                callback_independent_repair.tasks,
                callback_independent_repair.tasks_info,
                repair_outcome=provisional_outcome,
            )
            provisional_snapshot = generation_pair_snapshot_from_committed_view(
                provisional_view
            )
            candidate_plan = build_generation_dry_run_plan(
                args, provisional_snapshot
            )
            repaired = repair_result_with_candidate_diagnostics(
                repaired, candidate_plan
            )
            repair_outcome = build_repair_outcome_metadata(repaired)
            candidate_view = build_repaired_generation_pair_view(
                snapshot,
                repaired.tasks,
                repaired.tasks_info,
                repair_outcome=repair_outcome,
            )
            candidate_snapshot = generation_pair_snapshot_from_committed_view(
                candidate_view
            )

            def complete_validator(view):
                candidate_snapshot = generation_pair_snapshot_from_committed_view(
                    view
                )
                candidate_plan = build_generation_dry_run_plan(
                    args, candidate_snapshot
                )
                return evaluate_repaired_generation_pair(
                    source_snapshot=snapshot,
                    source_plan=plan,
                    candidate_snapshot=candidate_snapshot,
                    candidate_plan=candidate_plan,
                    repair_result=repaired,
                    expected_repair_outcome=repair_outcome,
                )

            precommit_decision = evaluate_repaired_generation_pair(
                source_snapshot=snapshot,
                source_plan=plan,
                candidate_snapshot=candidate_snapshot,
                candidate_plan=candidate_plan,
                repair_result=repaired,
                expected_repair_outcome=repair_outcome,
            )
            if not precommit_decision.accepted:
                raise CompletePairValidationRejected(
                    "precommit validator rejected the tentative pair",
                    artifact=precommit_decision.artifact,
                )
            persist_kwargs: dict[str, Any] = {
                "repair_outcome": repair_outcome,
                "complete_validator": complete_validator,
                "precommit_decision": precommit_decision,
            }
            if (
                persist_repaired_generation_pair_snapshot
                is _PERSIST_REPAIRED_GENERATION_PAIR_SNAPSHOT_IMPL
                or "directory_handles"
                in inspect.signature(
                    persist_repaired_generation_pair_snapshot
                ).parameters
            ):
                persist_kwargs["directory_handles"] = directory_handles
            plan = persist_repaired_generation_pair_snapshot(
                snapshot,
                repaired.tasks,
                repaired.tasks_info,
                **persist_kwargs,
            )
        except Exception:
            return _unavailable_generation_repair_report(
                args,
                arg_groups,
                snapshot,
                "Repaired generation pair could not be validated and persisted safely.",
            )

    terminal = {
        sequence_id: classification
        for sequence_id, classification in repaired.classifications.items()
        if classification
        in {
            GenerationRepairClassification.REPAIR_UNAVAILABLE,
            GenerationRepairClassification.UNSATISFIABLE_BLUEPRINT,
        }
    }
    if terminal:
        dispositions = set(terminal.values())
        disposition = (
            GenerationRepairClassification.REPAIR_UNAVAILABLE
            if GenerationRepairClassification.REPAIR_UNAVAILABLE in dispositions
            else GenerationRepairClassification.UNSATISFIABLE_BLUEPRINT
        )
        plan.run_issues.append(
            GenerationValidationIssue(
                disposition.value,
                "one or more selected sequences could not be repaired deterministically",
            )
        )

    report = _generation_repair_report(args, arg_groups, snapshot, plan)
    if getattr(args, "display_dry_run_report", True):
        print_progress_report(report)
    return report


def _load_generation_snapshot_with_recovery(
    args,
    parser: ArgumentParser,
    arg_groups: tuple[list[str], list[str], list[str]],
    *,
    run_dir: Path,
    directory_handles: GenerationDirectoryHandles | None = None,
):
    """Recover pending state in normal mode, then perform a read-only load."""
    for attempt in range(2):
        recovery_target = (
            directory_handles
            if directory_handles is not None
            and recover_generation_pair_transaction
            is _RECOVER_GENERATION_PAIR_TRANSACTION_IMPL
            else run_dir
        )
        recover_generation_pair_transaction(recovery_target)
        try:
            if (
                directory_handles is not None
                and load_generation_run_pair_snapshot
                is _LOAD_GENERATION_RUN_PAIR_SNAPSHOT_IMPL
            ):
                return load_generation_run_pair_snapshot(
                    args,
                    parser,
                    arg_groups,
                    directory_handles=directory_handles,
                )
            return load_generation_run_pair_snapshot(args, parser, arg_groups)
        except GenerationRecoveryRequired:
            if attempt == 1:
                raise
    raise AssertionError("normal generation recovery retry was exhausted")


def _gather_resume_sequence_keys(
    tasks: dict[str, Any],
    tasks_info: dict[str, Any],
    *,
    constraint_links: Mapping[str, Any],
    action_innate_dependencies: Mapping[str, Dep],
    constraint_dependencies: Mapping[str, Dep],
    action_parameters: Mapping[str, set[str]],
    expected_action_keys: set[str],
    prune_dep: bool,
) -> set[str]:
    if set(tasks) != set(tasks_info):
        raise ValueError("generation resume task/task-info sequence IDs disagree")

    identities = {}
    for sequence_id, task in tasks.items():
        try:
            canonical_identity, _enriched_dependencies = (
                reconstruct_paired_sequence_identity(
                    task,
                    tasks_info[sequence_id],
                    expected_action_keys=expected_action_keys,
                    constraint_links=constraint_links,
                    action_innate_dependencies=action_innate_dependencies,
                    constraint_dependencies=constraint_dependencies,
                    action_parameters=action_parameters,
                    prune_dep=prune_dep,
                )
            )
        except ValueError as error:
            raise ValueError(
                f"generation resume sequence {sequence_id!r} cannot be canonically reconstructed: {error}"
            ) from error
        identities[sequence_id] = canonical_identity

    validate_unique_sequence_identities(identities)
    return {identity["key"] for identity in identities.values()}


def _build_model_completion_params(
    model_name: str,
    *,
    temperature: float,
    top_p: float,
    max_completion_tokens: int,
) -> dict[str, Any]:
    params = {
        "model": model_name,
        "temperature": temperature,
        "top_p": top_p,
        "max_completion_tokens": max_completion_tokens,
    }
    return params


async def async_generation_handler(
    args,
    parser: ArgumentParser,
    arg_groups: tuple[list[str], list[str], list[str]],
    sensitive_information:list[str],
    *,
    directory_handles: GenerationDirectoryHandles | None = None,
    resume_run_available: bool | None = None,
):
    """
    Handles the input and output of the generation process.
    
    The key idea is to diversity our dependencies while diversifying expected outcomes:
    * Each task uses a set of action dependencies for the multi-goal interaction.
    * Each goal will have a probability being successful or not.
    
    For diversity and realistic expectations:
    * Unused action dependencies will be prioritized
    * The key idea is to generate a set number of multi-goal tasks, because generating all possible combinations is infeasible.
    """
    require_model_execution_allowed(args, purpose="ordinary generation")
    if getattr(args, "generation_type", None) not in {"legacy", "future_aware", "interactive"}:
        raise ValueError("generation_type must be one of: legacy, future_aware, interactive")
    if not hasattr(args, "new_run"):
        args.new_run = False
    # parsing the input
    write_output_bool = args.write_output_disable
    print_pipeline = args.print_pipeline_disable
    data_dir = os.path.join(args.data_dir, args.data_stage, args.data_header)
    if write_output_bool and directory_handles is None:
        run_existed = Path(data_dir).is_dir()
        Path(data_dir).mkdir(parents=True, exist_ok=True)
        with GenerationDirectoryHandles.open(
            args.data_dir, args.data_stage, args.data_header
        ) as opened_directories:
            return await async_generation_handler(
                args,
                parser,
                arg_groups,
                sensitive_information,
                directory_handles=opened_directories,
                resume_run_available=run_existed,
            )
    encoded_arg_keys, hidden_arg_keys, exposed_arg_keys = arg_groups
    generation_state = None
    if not args.new_run and (
        resume_run_available
        if resume_run_available is not None
        else os.path.isdir(data_dir)
    ):
        snapshot = _load_generation_snapshot_with_recovery(
            args,
            parser,
            arg_groups,
            run_dir=Path(data_dir),
            directory_handles=directory_handles,
        )
        generation_state = load_generation_run_state_from_snapshot(snapshot)
    option_checker = OptionChecker(3, args.testing_options_chosen if print_pipeline else 0) # left to right, first bit is testing mode, second bit is debug mode
    planner_model = getattr(args, "planner_model", None) or args.gpt_model
    critic_model = getattr(args, "critic_model", None) or args.gpt_model
    chatgpt_kwargs = _build_model_completion_params(
        args.gpt_model,
        temperature=args.temperature,
        top_p=args.top_p,
        max_completion_tokens=args.max_completion_tokens,
    )
    planner_chatgpt_kwargs = _build_model_completion_params(
        planner_model,
        temperature=args.temperature,
        top_p=args.top_p,
        max_completion_tokens=args.max_completion_tokens,
    )
    critic_chatgpt_kwargs = _build_model_completion_params(
        critic_model,
        temperature=args.temperature,
        top_p=args.top_p,
        max_completion_tokens=args.max_completion_tokens,
    )
    if args.seed > 0: random.seed(args.seed)
    prune_dep = True
    # setup the logging and metrics
    diagnostics_context = setup_generation_diagnostics(
        args=args,
        parser=parser,
        encoded_arg_keys=encoded_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        sensitive_information=sensitive_information,
        option_checker=option_checker,
        print_pipeline=print_pipeline,
        init_color=init,
        setup_logger_func=setup_logger,
        set_logger_func=set_logger,
        set_transform_logger_func=set_transform_logger,
        setup_provider_meter_metrics_func=setup_provider_meter_metrics,
        set_provider_meter_metrics_func=set_provider_meter_metrics,
    )
    timestamp = diagnostics_context.timestamp
    logger = diagnostics_context.logger
    log_path = diagnostics_context.log_path
    transform_log_path = diagnostics_context.transform_log_path
    metrics_path = diagnostics_context.metrics_path
    provider = diagnostics_context.provider
    args_dict = diagnostics_context.args_dict
    progress_job_id = diagnostics_context.progress_job_id
    progress_sink = getattr(args, "progress_sink", None)
    client = build_generation_llm_handler(args, args.generation_model, logger=logger)
    planner_client = build_generation_llm_handler(args, getattr(args, "planner_model", args.generation_model), logger=logger)
    critic_client = build_generation_llm_handler(args, getattr(args, "critic_model", args.generation_model), logger=logger)

    async def emit_progress_update(phase: str, completed: int, total: int) -> None:
        if progress_sink is None:
            return
        await progress_sink.emit(
            GenerationProgressUpdate(
                job_id=progress_job_id,
                phase=phase,
                completed=completed,
                total=total,
            )
        )

    # gathering domain information
    logger.info("Generation setup checkpoint: gathering domain assistant metadata.")
    aid, ard, acd, cl, cd, cp = gather_domain_assistant_info(args.domain)
    domain_system, domain_assistant = domain_keys[args.domain](), domain_assistant_keys[args.domain]
    action_parameters = get_action_parameters(domain_system, domain_assistant)
    cl_actions = set(cl[constr][0] for constr in cl)
    logger.info("Generation setup checkpoint: domain assistant metadata gathered.")
    # finding the combinations and results of each dependency
    logger.info("Generation setup checkpoint: gathering dependency permutations and visible constraints.")
    action_list_dependencies_original = aldo = gather_dependency_original_permutations(ard, acd, args.dependency_option)
    semantic_group_dependency_views = gather_dependency_original_permutations(ard, acd, args.dependency_option, prune_dep=False)
    action_selection_units = gather_action_selection_units(ard, acd)
    visible_constraints = dfsgather_domain_constr_singles(aid, ard, acd) # gathering all single constraints over the domain
    visible_constraints = {constr_action for _, constr_action, _ in visible_constraints} # filtering for only the actions
    action_list_dependencies_original = {action: aldo[action] for action in aldo
        if action not in visible_constraints and action not in cl_actions and not action.startswith("internal_")} # leave only actions
    semantic_group_dependency_views = {action: semantic_group_dependency_views[action] for action in semantic_group_dependency_views
        if action not in visible_constraints and action not in cl_actions and not action.startswith("internal_")}
    action_dependencies_original_full_default = gather_action_default_dependencies(
        ard,
        acd,
        default_dependency_option=args.dependency_option if args.dependency_option == "required" else "full",
        prune_dep=prune_dep
    )
    logger.info("Generation setup checkpoint: dependency permutations and visible constraints gathered.")
    # task sequence filter
    logger.info("Generation setup checkpoint: constructing filters and prompt context.")
    sequence_filter_class = domain_sequence_filter_keys.get(args.domain)
    sequence_filter:Optional[TaskSequenceFilter] = sequence_filter_class() if sequence_filter_class else None
    # database filter
    database_filter_class = domain_database_filter_keys.get(args.domain)
    database_filter:Optional[DatabaseFilter] = database_filter_class() if database_filter_class else None
    # prompting information needed for LLM generation
    asst_descr_info = gather_assistant_description_info(args.domain)
    gen_descr_info = (_, _, _, _, _, gea, _) = gather_generation_description_info(args.domain)
    prompting_static_info = (*asst_descr_info[:2], *gen_descr_info)
    example_domain_system_strict = domain_keys[args.domain+"_strict"]()
    example_database = example_domain_system_strict.evaluation_get_database()
    example_database_descriptions = example_domain_system_strict.evaluation_get_database_descriptions()
    example_dep_params = example_domain_system_strict.evaluation_get_dependency_parameters()
    example_state_tracker = example_domain_system_strict.evaluation_get_state_tracker()
    set_state_tracker_constr_str = set(func for func in dir(example_state_tracker)
        if callable(getattr(example_state_tracker, func)) and not func.startswith("_"))
    action_parameter_types = gather_action_parameter_types(args.domain) # gathers the action parameter types for LLM user known generation
    for key in action_parameter_types: # assumes all type "object" are just dictionaries
        if isinstance(action_parameter_types[key], str):
            if action_parameter_types[key] == "object": action_parameter_types[key] = "dictionary"
            continue
        list_parameter_type = []
        for k in range(len(action_parameter_types[key])):
            list_parameter_type.append(action_parameter_types[key][k] if action_parameter_types[key][k] != "object" else "dictionary")
        action_parameter_types[key] = list_parameter_type
    prompting_constructed_info = (
        action_parameters,
        action_parameter_types,
        example_database,
        example_database_descriptions,
        example_dep_params,
        set_state_tracker_constr_str,
    )
    # verification information to verify the generation success
    verification_static_info = (
        action_parameter_types,
        args.domain,
        aid,
        cl,
        cd,
    )
    logger.info("Generation setup checkpoint: filters and prompt context constructed.")
    # tracking which dependencies have been used
    logger.info("Generation setup checkpoint: constructing action sequence selector.")
    action_process_graphs_full = gather_action_default_process_graphs(domain_system, domain_assistant, "full")
    semantic_constraint_groups = gather_semantic_constraint_groups(args.domain)
    action_sequence_selector = ActionSequenceSelector(
        action_list_dependencies_original,
        action_process_graphs_full,
        goal_selection_exponent=getattr(args, "goal_selection_exponent", 1.0),
        goal_selection_dep_weight=getattr(args, "goal_selection_dep_weight", 0.5),
        action_selection_repla=args.repla_goal_selection,
        semantic_constraint_groups=semantic_constraint_groups,
        action_selection_units=action_selection_units,
        semantic_group_dependency_views=semantic_group_dependency_views,
        enforce_semantic_constraint_groups=getattr(args, "enforce_semantic_constraint_groups", True),
        excluded_actions=gea
    )
    logger.info("Generation setup checkpoint: action sequence selector constructed.")
    # setup the output sctructure
    tasks: dict[str, Any] = {} # keys are task IDs, hexadecimal counter
    tasksinfo: dict[str, Any] = {}
    requested_task_sequences = args.num_sequences
    generation_run_info: dict[str, Any] = {
        "log_path": log_path,
        "transform_log_path": transform_log_path,
        "metrics_path": metrics_path,
        "start_time": time.time(),
        "end_time": None,
        "status": "running",
    }
    interactive_runtime = _get_interactive_runtime_if_available()
    if interactive_runtime is not None:
        generation_run_info["interactive_log_path"] = str(interactive_runtime.event_logger.log_path)
        if interactive_runtime.prompt_logger is not None:
            generation_run_info["interactive_prompt_log_path"] = str(interactive_runtime.prompt_logger.log_path)
    costs_gen_dir, generation_cost_tracker = setup_generation_cost_tracking(
        args=args,
        timestamp=timestamp,
        requested_task_sequences=requested_task_sequences,
        start_time=generation_run_info["start_time"],
    )
    persistence_manager = GenerationPersistenceManager(
        write_output_bool=write_output_bool,
        data_dir=data_dir,
        parser=parser,
        args=args,
        encoded_arg_keys=encoded_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        args_dict=args_dict,
        generation_run_info=generation_run_info,
        generation_cost_tracker=generation_cost_tracker,
        costs_gen_dir=costs_gen_dir,
        logger=logger,
        directory_handles=directory_handles,
    )
    num_task_sequences = args.num_sequences
    max_num_gen_attempts = math.ceil(num_task_sequences / args.min_taskseq_gensuccprop)
    task_counter = 0
    num_gen_failure = 0
    seen_sequence_keys: set[str] = set()
    # reading the manually created task sequences
    manual_data = {}
    manual_data_keys = []
    if args.manual_task_input:
        manual_dir = os.path.join(args.data_dir, args.manual_task_dir)
        manual_data_json = read_data_file(manual_dir, args.manual_task_file)
        logger.info(f"manual domain task data chosen, directory {manual_dir} at file {args.manual_task_file} chosen")
        # copy over all data
        manual_data = copy.deepcopy(manual_data_json)
        # special handling of "action_dependencies_original_part" and "action_task_perms"
        for task_seq_key in manual_data_json:
            manual_data_json_task_seq = manual_data_json[task_seq_key]
            # action_dependencies_original_part
            mdjts_adop = manual_data_json_task_seq["action_dependencies_original_part"]
            manual_data[task_seq_key]["action_dependencies_original_part"] =\
                {action: convert_dep_jlist_to_ptuple(mdjts_adop[action]) for action in mdjts_adop}
            # action_task_perms
            mdjts_at = manual_data_json_task_seq["action_task_perms"]
            manual_data[task_seq_key]["action_task_perms"] =\
                [convert_task_jkstr_to_pktuple(task_json) for task_json in mdjts_at]
        # reasigning the environmental variables based on the manual task inputs
        manual_data_keys = list(manual_data.keys())
        num_task_sequences = len(manual_data_keys)
        requested_task_sequences = num_task_sequences
        generation_cost_tracker.requested_sequences = requested_task_sequences
        max_num_gen_attempts = math.ceil(num_task_sequences / args.min_taskseq_gensuccprop)
    # By default, continue a previous matching run when one exists.
    if not args.new_run:
        if generation_state is not None:
            tasks, tasksinfo = generation_state.tasks, generation_state.tasks_info
            logger.info(
                f"Previous wrapped generation files loaded from {generation_state.tasks_path} "
                f"and {generation_state.tasks_info_path}."
            )
            persistence_manager.tasks_path_str = generation_state.tasks_path
            persistence_manager.tasks_info_path_str = generation_state.tasks_info_path
            if tasks:
                # check if the settings match, checking task sequence length and number of tasks
                task_seq_lengths = {len(tasks[task_key][GEN_KEYS.USER_GOAL_LIST]) for task_key in tasks}
                if args.num_tasks_in_single_sequence not in task_seq_lengths:
                    logger.info(f"Tasks sequences at the task file have a different length ({', '.join([str(l) for l in task_seq_lengths])})"\
                        + f" than the one specified ({args.num_tasks_in_single_sequence}).")
                    return
                if len(tasks) > num_task_sequences:
                    logger.info(f"More task sequences ({len(tasks)}) were found at the task file"\
                        + f" than the number of sequences specified ({num_task_sequences}).")
                    return
                task_counter = len(tasks)
            else:
                logger.info("Previous generation state is empty; resuming from the start of the run.")
            seen_sequence_keys = _gather_resume_sequence_keys(
                tasks,
                tasksinfo,
                constraint_links=cl,
                action_innate_dependencies=aid,
                constraint_dependencies=cd,
                action_parameters=action_parameters,
                expected_action_keys=set(action_dependencies_original_full_default),
                prune_dep=prune_dep,
            )
            previous_start_time = generation_state.info.get("start_time")
            if previous_start_time is not None:
                generation_run_info["start_time"] = previous_start_time
                generation_cost_tracker.start_time = previous_start_time
            matching_cost_summary = _find_matching_generation_cost_summary(
                costs_gen_dir=costs_gen_dir,
                domain=args.domain,
                requested_sequences=requested_task_sequences,
                start_time=generation_run_info.get("start_time"),
            )
            if generation_state.info.get("start_time") is not None and matching_cost_summary is None:
                raise GenerationFailureException(
                    "Resume found persisted generation state but no matching generation cost sidecar. "
                    "Refusing to resume because cost totals could be undercounted."
                )
            if matching_cost_summary is not None:
                generation_cost_tracker.run_id = matching_cost_summary.run_id
                persistence_manager.resumed_cost_summary = matching_cost_summary
                logger.info(
                    f"Resuming generation cost sidecar run {matching_cost_summary.run_id} "
                    f"from {costs_gen_dir}."
                )
    await persistence_manager.persist_generation_state_async(
        task_counter=task_counter,
        requested_task_sequences=requested_task_sequences,
        seen_sequence_keys=seen_sequence_keys,
        tasks=tasks,
        tasks_info=tasksinfo,
    )
    await persistence_manager.persist_generation_cost_state_async(
        requested_task_sequences=requested_task_sequences,
        task_counter=task_counter,
        status="running",
    )
    # attempt to loop through each action
    all_usage: list[Any] = []
    run_status = "running"
    run_status_reason: Optional[str] = None
    final_cost_summary: Optional[GenerationCostSummary] = None
    progress_completed = task_counter
    progress_total = num_task_sequences
    progress_started = False
    pbar = tqdm(initial=task_counter, total=num_task_sequences, disable=not print_pipeline)
    try:
        await emit_progress_update("start", progress_completed, progress_total)
        progress_started = True
        while task_counter < num_task_sequences and num_gen_failure < max_num_gen_attempts - num_task_sequences:
            logger.info(get_title_str("Task Sequence Generation started."))
            status_callback = lambda message: _emit_pipeline_status(message, logger, print_pipeline)
            # single manual data chosen
            manual_data_single = {} if not args.manual_task_input else manual_data[manual_data_keys[task_counter]]
            interactive_runtime = _get_interactive_runtime_if_available()
            # choose the tasks, record which dependencies have been used
            actions, action_dependencies_original_part, _action_dep_inds =\
                action_sequence_selector.get_task_sequence(k=args.num_tasks_in_single_sequence)\
                if not args.manual_task_input else (manual_data_single["actions"], manual_data_single["action_dependencies_original_part"], {})
            # action dependencies original, evaluation, and permutation needs to be constructed in order based on constraint dependencies
            action_dependencies_original_full = copy.deepcopy(action_dependencies_original_full_default)
            action_dependencies_original_full |= action_dependencies_original_part
            action_dependencies_full = expand_action_dependencies_for_persistence(
                action_dependencies_original_full,
                cl,
                cd,
                action_parameters,
                prune_dep=prune_dep,
            )
            action_dependencies_permutation_full = reconstruct_enriched_action_dependencies(
                action_dependencies_original_full,
                constraint_links=cl,
                action_innate_dependencies=aid,
                constraint_dependencies=cd,
                action_parameters=action_parameters,
                prune_dep=prune_dep,
            )
            # after the action dependencies are properly constructed, we retrieve the task details
            action_task_perms, action_task_results, constr_action_results = [], [], []
            if not args.manual_task_input:
                list_dep_fail_or_succ = [bool(random.random() <= args.prop_succ_goals) if action_dependencies_full[action] else 1
                    for action in actions] # values of action_task_results, none dependencies cannot fail
                action_task_perms, action_task_results = get_action_task_sequence_details(
                    actions,
                    action_dependencies_permutation_full,
                    aid,
                    list_dep_fail_or_succ
                )
                constr_action_results = [] # separate for dep result and constraint action result
                for i in range(len(actions)):
                    if actions[i] not in visible_constraints and actions[i] not in cl_actions: constr_action_results.append(-1)
                    elif not list_dep_fail_or_succ[i]: constr_action_results.append(0)
                    else: constr_action_results.append(int(random.random() <= args.prop_succ_goals))
            else:
                action_task_perms = manual_data_single["action_task_perms"]
                action_task_results = manual_data_single["action_task_results"]
                constr_action_results = manual_data_single["constr_action_results"]
            # log the permutation information
            table_headers = ["Action", "Dependency Result", "Constraint Action Result"]
            table = [actions, action_task_results, constr_action_results]
            table_str = get_table_from_columns_str(table, table_headers)
            logger.info(f"Action and their enumerated dependency and constraint action result:\n{table_str}")
            # check the task sequence filter
            seq_valid, list_seq_prompt, sequence_filter_verifier, failed_filters = sequence_filter.filter_task_sequence(
                actions,
                action_task_perms,
                action_task_results,
                constr_action_results
            ) if sequence_filter else (True, [], None, [])
            if not seq_valid:
                failed_filters_str = "These filters failed:\n" + '\n'.join(failed_filters)
                sequence_filter_fail_str = f"This task sequence was filtered out and deemed as impossible.\n{failed_filters_str}"
                logger.info(sequence_filter_fail_str)
                await persistence_manager.persist_generation_cost_state_async(
                    requested_task_sequences=requested_task_sequences,
                    task_counter=task_counter,
                    status="running",
                )
                continue
            status_callback(_format_pipeline_prefix("SETUP", "Permitted task sequence:"))
            status_callback(table_str)
            admitted_planning_result: Optional[SequencePlanningResult] = None
            planner_evidence: Optional[PlannerEvidencePacket] = None
            if args.generation_type == "future_aware":
                planner_evidence = build_planner_evidence_packet(
                    domain_str=args.domain,
                    actions=actions,
                    action_task_perms=action_task_perms,
                    action_task_results=action_task_results,
                    constr_action_results=constr_action_results,
                    list_sequence_prompt=list_seq_prompt,
                    action_dependency_trees=action_dependencies_permutation_full,
                    prompting_static_info=prompting_static_info,
                    prompting_constructed_info=prompting_constructed_info,
                )
                admission = await async_plan_sequence_admission(
                    domain_str=args.domain,
                    actions=actions,
                    action_task_perms=action_task_perms,
                    action_task_results=action_task_results,
                    constr_action_results=constr_action_results,
                    list_sequence_prompt=list_seq_prompt,
                    planner_evidence=planner_evidence,
                    client=planner_client,
                    planner_chatgpt_kwargs=planner_chatgpt_kwargs,
                    critic_chatgpt_kwargs=critic_chatgpt_kwargs,
                    planner_max_retries=getattr(args, "planner_max_retries", 3),
                    status_callback=status_callback,
                )
                all_usage.extend(admission.usage_entries)
                generation_cost_tracker.extend(admission.usage_entries)
                if not admission.admitted:
                    if admission.planning_result is not None and admission.planning_result.decision == "reject":
                        status_callback(_format_pipeline_prefix("SETUP", "Planner rejected candidate sequence. Sampling a new sequence."))
                    else:
                        status_callback(_format_pipeline_prefix("SETUP", "Planner structural admission failed. Sampling a new sequence."))
                        num_gen_failure += 1
                    await persistence_manager.persist_generation_cost_state_async(
                        requested_task_sequences=requested_task_sequences,
                        task_counter=task_counter,
                        status="running",
                    )
                    continue
                status_callback(_format_pipeline_prefix("GENERATION", "Starting formal generation."))
                admitted_planning_result = admission.planning_result
            if interactive_runtime is not None:
                interactive_runtime.begin_admitted_sequence("admitted_sequence_candidate")
            # construct verification information
            verification_constructed_info = (
                action_dependencies_full,
                action_dependencies_permutation_full,
                action_parameters,
            )
            list_initial_db: list[dict] = []
            dep_param: dict = {}
            list_user_known: list[dict] = []
            list_post_generation_info: list[dict[str, Any]] = []
            list_veri_res_best: list[dict[tuple, tuple] | bool] = []
            list_user_known_redaction_plan_info: list[dict[str, Any]] = []
            usage_multi_task_generation: list[Any] = []
            def _commit_sequence_usage() -> None:
                nonlocal usage_multi_task_generation
                if not usage_multi_task_generation:
                    return
                all_usage.extend(usage_multi_task_generation)
                generation_cost_tracker.extend(usage_multi_task_generation)
                usage_multi_task_generation = []
            # generate the task
            list_initial_db = []
            dep_param = {}
            list_user_known = []
            list_post_generation_info = []
            list_veri_res_best = []
            list_user_known_redaction_plan_info = []
            usage_multi_task_generation = []
            seq_seed: str | None = None
            try:
                seq_seed = secrets.token_hex(16)
                if args.generation_type == "future_aware" and admitted_planning_result is not None:
                    compact_post_generation_writer = None
                    if not option_checker.check_option(0) and option_checker.check_option(1):
                        compact_post_generation_label = _get_generation_print_labels()[2]
                        compact_post_generation_writer = lambda action: tqdm.write(f"{compact_post_generation_label} {action}")
                    (
                        list_initial_db,
                        dep_param,
                        list_user_known,
                        list_post_generation_info,
                        list_veri_res_best,
                        usage_multi_task_generation,
                        list_user_known_redaction_plan_info,
                    ) = await async_generate_task_sequence_planned(
                        actions,
                        action_task_perms,
                        action_task_results,
                        constr_action_results,
                        sequence_filter,
                        list_seq_prompt,
                        sequence_filter_verifier,
                        database_filter,
                        client,
                        chatgpt_kwargs,
                        critic_chatgpt_kwargs,
                        args.indent_amount,
                        prompting_static_info,
                        prompting_constructed_info,
                        verification_static_info,
                        verification_constructed_info,
                        prompting_static_info[0],
                        args.generation_limit_task,
                        args.generation_limit_taskseq,
                        args.seed,
                        admitted_planning_result,
                        planner_evidence,
                        status_callback,
                        compact_post_generation_writer,
                        usage_collector=usage_multi_task_generation,
                        seq_seed=seq_seed,
                        critic_client=critic_client,
                    )
                else:
                    (
                        list_initial_db,
                        dep_param,
                        list_user_known,
                        list_post_generation_info,
                        list_veri_res_best,
                        usage_multi_task_generation,
                        list_user_known_redaction_plan_info,
                    ) = await async_generate_task_sequence(
                        actions=actions,
                        action_task_perms=action_task_perms,
                        action_task_results=action_task_results,
                        constr_action_results=constr_action_results,
                        sequence_filter=sequence_filter,
                        list_sequence_prompt=list_seq_prompt,
                        sequence_filter_verifier=sequence_filter_verifier,
                        database_filter=database_filter,
                        client=client,
                        chatgpt_kwargs=chatgpt_kwargs,
                        indent_amount=args.indent_amount,
                        prompting_static_info=prompting_static_info,
                        prompting_constructed_info=prompting_constructed_info,
                        verification_static_info=verification_static_info,
                        verification_constructed_info=verification_constructed_info,
                        assist_name=prompting_static_info[0],
                        generation_limit_task=args.generation_limit_task,
                        generation_limit_taskseq=args.generation_limit_taskseq,
                        failure_mode=args.failure_mode,
                        global_seed=args.seed,
                        option_checker=option_checker,
                        usage_collector=usage_multi_task_generation,
                        seq_seed=seq_seed,
                    )
            except GenerationFailureException as e:
                partial_usage = list(getattr(e, "partial_usage", []) or [])
                if partial_usage and not usage_multi_task_generation:
                    usage_multi_task_generation.extend(partial_usage)
                _commit_sequence_usage()
                if args.failure_mode in [1, 2]:
                    list_user_known, usage_multi_task_generation = [], []
                    logger.warning(e)
                else:
                    logger.error(e)
                    run_status_reason = f"{type(e).__name__}: {e}"
                    final_cost_summary = await persistence_manager.persist_generation_cost_state_async(
                        requested_task_sequences=requested_task_sequences,
                        task_counter=task_counter,
                        status="failed",
                        status_reason=run_status_reason,
                    )
                    raise e
            except KeyboardInterrupt:
                _commit_sequence_usage()
                run_status_reason = "KeyboardInterrupt"
                final_cost_summary = await persistence_manager.persist_generation_cost_state_async(
                    requested_task_sequences=requested_task_sequences,
                    task_counter=task_counter,
                    status="interrupted",
                    status_reason=run_status_reason,
                )
                raise
            except Exception as e:
                partial_usage = list(getattr(e, "partial_usage", []) or [])
                if partial_usage and not usage_multi_task_generation:
                    usage_multi_task_generation.extend(partial_usage)
                _commit_sequence_usage()
                logger.exception("Unexpected generation error while producing task sequence.")
                run_status_reason = f"{type(e).__name__}: {e}"
                final_cost_summary = await persistence_manager.persist_generation_cost_state_async(
                    requested_task_sequences=requested_task_sequences,
                    task_counter=task_counter,
                    status="failed",
                    status_reason=run_status_reason,
                )
                raise e
            _commit_sequence_usage()
            logger.info(get_title_str("Task Sequence Generation ended."))
            numtasks_in_thistasksequence = args.num_tasks_in_single_sequence\
                if not args.manual_task_input else len(actions)
            if len(list_user_known) < numtasks_in_thistasksequence:
                if args.failure_mode == 0: num_task_sequences -= 1
                elif args.failure_mode == 1:
                    progress_total += 1
                    progress_completed += 1
                    pbar.total += 1
                    pbar.update(1)
                    await emit_progress_update("update", progress_completed, progress_total)
                num_gen_failure += 1
                await persistence_manager.persist_generation_cost_state_async(
                    requested_task_sequences=requested_task_sequences,
                    task_counter=task_counter,
                    status="running",
                )
                continue
            # successfully generated the sequence, parse the result
            sequence_identity = build_sequence_identity(
                actions=actions,
                expanded_dependencies_by_action=action_dependencies_permutation_full,
                action_task_perms=action_task_perms,
                action_task_results=action_task_results,
            )
            if not admit_sequence_identity(sequence_identity, seen_sequence_keys):
                logger.info("Generated sequence has a duplicate structural sequence identity. Resampling.")
                num_gen_failure += 1
                await persistence_manager.persist_generation_cost_state_async(
                    requested_task_sequences=requested_task_sequences,
                    task_counter=task_counter,
                    status="running",
                )
                continue
            task_id = int_to_hex_counter(task_counter, num_task_sequences)
            store_generation_output_payloads(
                task_id=task_id,
                tasks=tasks,
                tasks_info=tasksinfo,
                actions=actions,
                seq_seed=seq_seed,
                list_user_known=list_user_known,
                action_task_results=action_task_results,
                constr_action_results=constr_action_results,
                action_dependencies_original_full=action_dependencies_original_full,
                action_dependencies_full=action_dependencies_full,
                initial_database=list_initial_db[0],
                dep_param=dep_param,
                list_post_generation_info=list_post_generation_info,
                list_veri_res_best=list_veri_res_best,
                sequence_identity=sequence_identity,
                list_user_known_redaction_plan_info=list_user_known_redaction_plan_info,
            )
            # record the result
            if write_output_bool:
                await persistence_manager.persist_generation_state_async(
                    task_counter=task_counter,
                    requested_task_sequences=requested_task_sequences,
                    seen_sequence_keys=seen_sequence_keys,
                    tasks=tasks,
                    tasks_info=tasksinfo,
                )
                task_written_msg = (
                    f"task {task_id} committed to generation files "
                    f"{persistence_manager.tasks_path_str} and {persistence_manager.tasks_info_path_str}"
                )
                logger.info(task_written_msg)
                if not option_checker.check_option(0) and option_checker.check_option(1): tqdm.write(task_written_msg)
            task_counter += 1
            progress_completed += 1
            await persistence_manager.persist_generation_cost_state_async(
                requested_task_sequences=requested_task_sequences,
                task_counter=task_counter,
                status="running",
            )
            pbar.update(1)
            await emit_progress_update("update", progress_completed, progress_total)
        generation_pipeline_print_output = {
            "Total number of requested task sequences:": requested_task_sequences,
            f"Total number of {GREEN}successfully{RESET} generated task sequences:": task_counter,
            f"Total number of {RED}unsuccessfully{RESET} generated task sequences:": num_gen_failure,
        }
        generation_pipeline_print_output_str = "Task Sequences Generation summary:\n" + get_dict_str(generation_pipeline_print_output)
        if not option_checker.check_option(0) and option_checker.check_option(1): tqdm.write(generation_pipeline_print_output_str)
        logger.info(generation_pipeline_print_output_str) # logs cannot handle ansi color codes directly
        logger.info(get_title_str("Generation ended."))
        run_status = "completed" if task_counter >= requested_task_sequences else "failed"
        if run_status == "failed" and run_status_reason is None:
            run_status_reason = (
                f"Generation ended after producing {task_counter} of {requested_task_sequences} requested sequence(s)."
            )
    except KeyboardInterrupt:
        run_status = "interrupted"
        run_status_reason = run_status_reason or "KeyboardInterrupt"
        raise
    except Exception as e:
        run_status = "failed"
        run_status_reason = run_status_reason or f"{type(e).__name__}: {e}"
        raise
    finally:
        pbar.close()
        if progress_started:
            await emit_progress_update("close", progress_completed, progress_total)
        generation_run_info["end_time"] = time.time()
        generation_run_info["status"] = run_status
        await persistence_manager.persist_generation_state_async(
            task_counter=task_counter,
            requested_task_sequences=requested_task_sequences,
            seen_sequence_keys=seen_sequence_keys,
            tasks=tasks,
            tasks_info=tasksinfo,
        )
        final_cost_summary = await persistence_manager.persist_generation_cost_state_async(
            requested_task_sequences=requested_task_sequences,
            task_counter=task_counter,
            status=run_status,
            status_reason=run_status_reason,
        )
        if hasattr(provider, "force_flush"):
            provider.force_flush()
        finalize_generation_cost_outputs(
            logger=logger,
            final_cost_summary=final_cost_summary,
            costs_gen_dir=costs_gen_dir,
            print_pipeline=print_pipeline,
            option_checker=option_checker,
        )
