"""Planned, future-aware task sequence generation.

Planned generation runs these phases:
- admitted sequence plan
- initial state generation
- suffix user-known generation
- per-step deterministic verification
- post-generation prompt redaction
"""

# Planned generation phases:
# 1. admitted sequence plan
# 2. initial state generation
# 3. suffix user-known generation
# 4. per-step deterministic verification
# 5. post-generation prompt redaction

import copy
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Literal, Optional


from env.helpers import dependency_mapping_user_param_name, orig_dep
from env.helpers.types import Dep
from env.variables import (
    gather_database_consistency_exception_rules,
    gather_sensitive_randomization_mapping,
)
from env.gen_helpers import (
    ActionReturnRecord,
    BlueprintAdmissibilityDecision,
    BlueprintExecutionState,
    DatabaseFilter,
    GenerationFailureException,
    InitialStateCritique,
    PlannerEvidencePacket,
    SequenceFilterVerifier,
    SequencePlanningResult,
    TaskSequenceFilter,
    action_return_log_to_records,
    advance_execution_state,
    apply_sensitive_randomization_state,
    dfsgather_params_task,
    get_generation_facing_task_perm,
    initialize_execution_state,
    register_protected_return_values,
    scan_and_randomize_database,
    summarize_final_seen,
    summarize_final_seen_delta,
    verify_correct_data_format,
    verify_generation_success,
)
from env.gen_helpers.generation_diagnostics import _format_step_span
from env.gen_helpers.generation_logging import (
    _json_ready_for_generation_log,
    _log_future_aware_generation_failure,
    log_transform_event,
)
from env.gen_helpers import generation_postprocess
from env.gen_helpers.generation_postprocess import (
    build_action_descriptions,
    build_user_known_parameter_descriptions,
)
from env.gen_helpers.planner.checkpoints import compute_user_known_generation_span_end
from env.gen_helpers.planner.dependency_schema import (
    dependency_parameter_key_errors,
    dependency_parameter_keys,
    render_dependency_parameter_key_retry_guidance,
)
from env.gen_helpers.planner.generation_prompts import (
    build_idgp_prompt,
    build_iugp_prompt,
    build_it_ugp_prompt,
)
from env.gen_helpers.planning import initial_state as _planning_initial_state
from env.gen_helpers.planning import user_known_suffix as _planning_user_known_suffix
from env.gen_helpers.planner import service as _planner_service
from env.gen_helpers.prompts.retry_guidance import _RetryGuidanceHistory
from env.gen_helpers.prompts.task_prompts import system_prompt
from env.gen_helpers.task_generation import async_call_llm, _provider_evidence_phase
from env.gen_helpers.repair import repair_initial_database
from env.gen_helpers.repair.base import RepairEvent, RepairTrigger
from env.gen_helpers.verification import (
    _future_aware_verification_mismatches,
    _normalize_user_known_to_exact_keys,
    build_progressive_suffix_check,
    future_step_verifier,
)
from env.misc_helpers.logs_and_metrics import get_logger, log_file_only_message


async def async_generate_initial_state_from_planning_result(
    *,
    planning_result: SequencePlanningResult,
    planner_evidence: PlannerEvidencePacket | None = None,
    actions: list[str],
    list_sequence_prompt: list[str],
    prompting_constructed_info: tuple,
    client: Any,
    chatgpt_kwargs: dict,
    generation_limit: int,
    indent_amount: int,
    generation_guidance_prompts: Optional[list[str]] = None,
) -> tuple[dict, dict, Optional[Any]]:
    _planning_initial_state.build_idgp_prompt = build_idgp_prompt
    async def _async_call_llm_bridge(*args, **kwargs):
        return await async_call_llm(*args, **kwargs)

    _planning_initial_state.async_call_llm = _async_call_llm_bridge
    _planning_initial_state.get_logger = get_logger
    _planning_initial_state.log_file_only_message = log_file_only_message
    _planning_initial_state.system_prompt = system_prompt
    with _provider_evidence_phase("initial_state_generator"):
        return await _planning_initial_state.async_generate_initial_state_from_planning_result(
            planning_result=planning_result,
            planner_evidence=planner_evidence,
            actions=actions,
            list_sequence_prompt=list_sequence_prompt,
            prompting_constructed_info=prompting_constructed_info,
            client=client,
            chatgpt_kwargs=chatgpt_kwargs,
            generation_limit=generation_limit,
            indent_amount=indent_amount,
            generation_guidance_prompts=generation_guidance_prompts,
        )



async def async_generate_user_known_suffix_from_planning_result(
    *,
    start_index: int,
    end_index_exclusive: int | None = None,
    actions: list[str],
    current_database: dict,
    dep_params: dict,
    accepted_user_known_prefix: list[dict],
    step_user_known_contracts: list[dict[str, Any]],
    planning_result: SequencePlanningResult,
    planner_evidence: PlannerEvidencePacket | None = None,
    client: Any,
    chatgpt_kwargs: dict,
    generation_limit: int,
    indent_amount: int,
    is_regeneration: bool = False,
    retry_requirement_prompts: Optional[list[str]] = None,
) -> tuple[list[dict], list[Any]]:
    _planning_user_known_suffix.build_iugp_prompt = build_iugp_prompt
    _planning_user_known_suffix.build_it_ugp_prompt = build_it_ugp_prompt
    async def _async_call_llm_bridge(*args, **kwargs):
        return await async_call_llm(*args, **kwargs)

    _planning_user_known_suffix.async_call_llm = _async_call_llm_bridge
    _planning_user_known_suffix.get_logger = get_logger
    _planning_user_known_suffix.log_file_only_message = log_file_only_message
    _planning_user_known_suffix.system_prompt = system_prompt
    with _provider_evidence_phase("user_known_suffix"):
        return await _planning_user_known_suffix.async_generate_user_known_suffix_from_planning_result(
            start_index=start_index,
            end_index_exclusive=end_index_exclusive,
            actions=actions,
            current_database=current_database,
            dep_params=dep_params,
            accepted_user_known_prefix=accepted_user_known_prefix,
            step_user_known_contracts=step_user_known_contracts,
            planning_result=planning_result,
            planner_evidence=planner_evidence,
            client=client,
            chatgpt_kwargs=chatgpt_kwargs,
            generation_limit=generation_limit,
            indent_amount=indent_amount,
            is_regeneration=is_regeneration,
            retry_requirement_prompts=retry_requirement_prompts,
        )

async def async_critique_initial_state(
    *,
    domain_str: str,
    planning_result: SequencePlanningResult,
    initial_database: dict[str, Any],
    dependency_parameters: dict[str, Any],
    allowed_dependency_parameter_keys: list[str] | None = None,
    deterministic_verifier_guidance: list[str] | None,
    client: Any,
    critic_chatgpt_kwargs: dict,
    generation_limit: int = _planner_service.CRITIC_LLM_GENERATION_LIMIT,
    status_callback: Callable[[str], None] | None = None,
    _usage_entries_out: list[Any] | None = None,
) -> InitialStateCritique:
    _planner_service.async_call_llm = async_call_llm
    _planner_service.get_logger = get_logger
    with _provider_evidence_phase("critic"):
        return await _planner_service.async_critique_initial_state(
            domain_str=domain_str,
            planning_result=planning_result,
            initial_database=initial_database,
            dependency_parameters=dependency_parameters,
            allowed_dependency_parameter_keys=allowed_dependency_parameter_keys,
            deterministic_verifier_guidance=deterministic_verifier_guidance,
            client=client,
            critic_chatgpt_kwargs=critic_chatgpt_kwargs,
            generation_limit=generation_limit,
            status_callback=status_callback,
            _usage_entries_out=_usage_entries_out,
        )


async def async_plan_sequence_admission(
    *,
    domain_str: str,
    actions: list[str],
    action_task_perms: list[dict[tuple, int]],
    action_task_results: list[int],
    constr_action_results: list[int],
    list_sequence_prompt: list[str],
    planner_evidence: PlannerEvidencePacket | None = None,
    client: Any,
    planner_chatgpt_kwargs: dict,
    critic_chatgpt_kwargs: dict,
    planner_max_retries: int = 3,
    status_callback: Callable[[str], None] | None = None,
) -> BlueprintAdmissibilityDecision:
    _planner_service.async_call_llm = async_call_llm
    _planner_service.get_logger = get_logger
    return await _planner_service.async_plan_sequence_admission(
        domain_str=domain_str,
        actions=actions,
        action_task_perms=action_task_perms,
        action_task_results=action_task_results,
        constr_action_results=constr_action_results,
        list_sequence_prompt=list_sequence_prompt,
        planner_evidence=planner_evidence,
        client=client,
        planner_chatgpt_kwargs=planner_chatgpt_kwargs,
        critic_chatgpt_kwargs=critic_chatgpt_kwargs,
        planner_max_retries=planner_max_retries,
        status_callback=status_callback,
    )


def _build_future_aware_step_user_known_contracts(
    *,
    start_index: int,
    actions: list[str],
    action_task_perms: list[dict[tuple, int]],
    action_dependency_trees: Mapping[str, Dep] | None = None,
    accepted_user_known_prefix: list[dict],
    prompting_static_info: tuple,
    prompting_constructed_info: tuple,
) -> list[dict[str, Any]]:
    _planning_user_known_suffix.get_generation_facing_task_perm = get_generation_facing_task_perm
    _planning_user_known_suffix.dfsgather_params_task = dfsgather_params_task
    return _planning_user_known_suffix._build_future_aware_step_user_known_contracts(
        start_index=start_index,
        actions=actions,
        action_task_perms=action_task_perms,
        action_dependency_trees=action_dependency_trees,
        accepted_user_known_prefix=accepted_user_known_prefix,
        prompting_static_info=prompting_static_info,
        prompting_constructed_info=prompting_constructed_info,
    )


"""LLM generation"""


@dataclass(frozen=True)
class OrdinaryActionReturnCheckpointRecord:
    action_index: int
    action_name: str
    raw_result: Any
    raw_result_is_tuple: bool
    source_user_known: Mapping[str, Any]


class _FrozenCheckpointList(tuple):
    pass


class _FrozenCheckpointTuple(tuple):
    pass


@dataclass(frozen=True)
class OrdinaryGenerationCheckpoint:
    initial_database: Mapping[str, Any]
    dependency_parameters: Mapping[str, Any]
    accepted_user_known_prefix: tuple[Mapping[str, Any], ...]
    database_history: tuple[Mapping[str, Any], ...]
    verification_results: tuple[Any, ...]
    initial_final_seen: Mapping[str, Any]
    final_seen_history: tuple[Mapping[str, Any], ...]
    execution_state: Mapping[str, Any]
    action_return_records: tuple[OrdinaryActionReturnCheckpointRecord, ...]
    action_return_history: tuple[
        tuple[OrdinaryActionReturnCheckpointRecord, ...], ...
    ]
    next_action_index: int

    def __post_init__(self) -> None:
        for field_name in (
            "initial_database",
            "dependency_parameters",
            "accepted_user_known_prefix",
            "database_history",
            "verification_results",
            "initial_final_seen",
            "final_seen_history",
            "execution_state",
        ):
            object.__setattr__(
                self,
                field_name,
                _freeze_checkpoint_value(getattr(self, field_name)),
            )
        if type(self.action_return_records) is not tuple:
            raise ValueError("ordinary checkpoint action returns are malformed")
        object.__setattr__(
            self,
            "action_return_records",
            tuple(
                _checkpoint_action_return_record(record)
                for record in self.action_return_records
            ),
        )
        if (
            type(self.action_return_history) is not tuple
            or any(type(records) is not tuple for records in self.action_return_history)
        ):
            raise ValueError("ordinary checkpoint action return history is malformed")
        object.__setattr__(
            self,
            "action_return_history",
            tuple(
                tuple(
                    _checkpoint_action_return_record(record)
                    for record in records
                )
                for records in self.action_return_history
            ),
        )
        if type(self.next_action_index) is not int or self.next_action_index < 0:
            raise ValueError("ordinary checkpoint next action index is malformed")
        if len(self.accepted_user_known_prefix) != self.next_action_index:
            raise ValueError("ordinary checkpoint user-known prefix is inconsistent")
        if len(self.database_history) != self.next_action_index + 1:
            raise ValueError("ordinary checkpoint database history is inconsistent")
        if len(self.verification_results) != self.next_action_index:
            raise ValueError("ordinary checkpoint verification history is inconsistent")
        if len(self.final_seen_history) != self.next_action_index:
            raise ValueError("ordinary checkpoint final-seen history is inconsistent")
        if self.database_history[0] != self.initial_database:
            raise ValueError("ordinary checkpoint initial database is inconsistent")


def _freeze_checkpoint_value(value: Any) -> Any:
    if value is None or type(value) in {str, int, float, bool}:
        return value
    if type(value) is dict or isinstance(value, MappingProxyType):
        frozen: dict[Any, Any] = {}
        for key, item in value.items():
            frozen[_freeze_checkpoint_key(key)] = _freeze_checkpoint_value(item)
        return MappingProxyType(frozen)
    if type(value) is list:
        return _FrozenCheckpointList(
            _freeze_checkpoint_value(item) for item in value
        )
    if type(value) is tuple:
        return _FrozenCheckpointTuple(
            _freeze_checkpoint_value(item) for item in value
        )
    if type(value) in {_FrozenCheckpointList, _FrozenCheckpointTuple}:
        return value
    raise ValueError("ordinary checkpoint contains a non-canonical value")


def _freeze_checkpoint_key(value: Any) -> Any:
    if value is None or type(value) in {str, int, float, bool}:
        return value
    if type(value) is tuple:
        return tuple(_freeze_checkpoint_key(item) for item in value)
    raise ValueError("ordinary checkpoint contains a non-canonical mapping key")


def _thaw_checkpoint_value(value: Any) -> Any:
    if value is None or type(value) in {str, int, float, bool}:
        return value
    if isinstance(value, Mapping):
        return {
            key: _thaw_checkpoint_value(item)
            for key, item in value.items()
        }
    if type(value) is _FrozenCheckpointList:
        return [_thaw_checkpoint_value(item) for item in value]
    if type(value) is _FrozenCheckpointTuple:
        return tuple(_thaw_checkpoint_value(item) for item in value)
    if type(value) is tuple:
        return tuple(_thaw_checkpoint_value(item) for item in value)
    raise ValueError("ordinary checkpoint contains a non-canonical value")


def _checkpoint_action_return_record(
    record: ActionReturnRecord | OrdinaryActionReturnCheckpointRecord,
) -> OrdinaryActionReturnCheckpointRecord:
    if type(record) is OrdinaryActionReturnCheckpointRecord:
        return OrdinaryActionReturnCheckpointRecord(
            action_index=record.action_index,
            action_name=record.action_name,
            raw_result=_freeze_checkpoint_value(record.raw_result),
            raw_result_is_tuple=record.raw_result_is_tuple,
            source_user_known=_freeze_checkpoint_value(
                record.source_user_known
            ),
        )
    if type(record) is not ActionReturnRecord:
        raise ValueError("ordinary checkpoint action return is malformed")
    return OrdinaryActionReturnCheckpointRecord(
        action_index=record.action_index,
        action_name=record.action_name,
        raw_result=_freeze_checkpoint_value(record.raw_result),
        raw_result_is_tuple=type(record.raw_result) is tuple,
        source_user_known=_freeze_checkpoint_value(record.source_user_known),
    )


def _restore_action_return_record(
    record: OrdinaryActionReturnCheckpointRecord,
) -> ActionReturnRecord:
    if type(record) is not OrdinaryActionReturnCheckpointRecord:
        raise ValueError("ordinary checkpoint action return is malformed")
    return ActionReturnRecord(
        action_index=record.action_index,
        action_name=record.action_name,
        raw_result=(
            tuple(_thaw_checkpoint_value(record.raw_result))
            if record.raw_result_is_tuple
            else _thaw_checkpoint_value(record.raw_result)
        ),
        source_user_known=_thaw_checkpoint_value(record.source_user_known),
    )


@dataclass(frozen=True)
class OrdinaryGenerationRetryDirective:
    stage: Literal["initial_state", "user_known_suffix"]
    guidance_prompts: tuple[str, ...]
    next_attempt_offset: int

    def __post_init__(self) -> None:
        if self.stage not in {"initial_state", "user_known_suffix"}:
            raise ValueError("ordinary retry stage is malformed")
        if (
            type(self.guidance_prompts) is not tuple
            or not self.guidance_prompts
            or any(
                type(prompt) is not str or not prompt
                for prompt in self.guidance_prompts
            )
        ):
            raise ValueError("ordinary retry guidance must be a nonempty string tuple")
        if type(self.next_attempt_offset) is not int or self.next_attempt_offset < 1:
            raise ValueError("ordinary retry attempt offset must be positive")


@dataclass(frozen=True)
class OrdinaryInitialStateEscalationEvidence:
    failure_category: Literal["state_only_constraint_mismatch"]
    action_index: int
    action: str
    reason: str

    def __post_init__(self) -> None:
        if self.failure_category != "state_only_constraint_mismatch":
            raise ValueError("initial-state escalation category is malformed")
        if type(self.action_index) is not int or self.action_index < 0:
            raise ValueError("initial-state escalation action index is malformed")
        if type(self.action) is not str or not self.action:
            raise ValueError("initial-state escalation action is malformed")
        if type(self.reason) is not str or not self.reason:
            raise ValueError("initial-state escalation reason is malformed")


@dataclass(frozen=True)
class OrdinaryGenerationRetryOutcome:
    directive: OrdinaryGenerationRetryDirective
    checkpoint: OrdinaryGenerationCheckpoint | None = None
    failed_index: int | None = None
    initial_state_escalation_evidence: (
        OrdinaryInitialStateEscalationEvidence | None
    ) = None

    def __post_init__(self) -> None:
        if type(self.directive) is not OrdinaryGenerationRetryDirective:
            raise ValueError("ordinary retry directive is malformed")
        if self.directive.stage == "user_known_suffix":
            if type(self.checkpoint) is not OrdinaryGenerationCheckpoint:
                raise ValueError("suffix retry requires a canonical checkpoint")
            if (
                type(self.failed_index) is not int
                or self.failed_index != self.checkpoint.next_action_index
            ):
                raise ValueError("suffix retry failed index is inconsistent")
            if self.initial_state_escalation_evidence is not None:
                raise ValueError("suffix retry cannot carry escalation evidence")
            return
        if self.checkpoint is None:
            if self.failed_index is not None:
                raise ValueError("initial-state retry cannot carry a failed index")
            if self.initial_state_escalation_evidence is not None:
                raise ValueError("initial-state retry cannot carry escalation evidence")
            return
        if type(self.checkpoint) is not OrdinaryGenerationCheckpoint:
            raise ValueError("initial-state escalation checkpoint is malformed")
        if (
            type(self.failed_index) is not int
            or self.failed_index != self.checkpoint.next_action_index
        ):
            raise ValueError("initial-state escalation failed index is inconsistent")
        evidence = self.initial_state_escalation_evidence
        if (
            type(evidence) is not OrdinaryInitialStateEscalationEvidence
            or evidence.action_index != self.failed_index
        ):
            raise ValueError("initial-state escalation evidence is malformed")


def _validated_initial_state_escalation_evidence(
    *,
    verification_result: Any,
    action_index: int,
    action: str,
) -> OrdinaryInitialStateEscalationEvidence | None:
    if not isinstance(verification_result, Mapping):
        return None
    verification = verification_result.get("verification")
    if not isinstance(verification, Mapping):
        return None
    ignored_constraints = set(
        verification_result.get("ignored_constraints") or []
    )
    state_only_mismatches: list[str] = []
    for constraint, result in verification.items():
        if constraint in ignored_constraints:
            continue
        try:
            expected, actual = result
            if expected <= -1 or expected == actual:
                continue
            dependency = orig_dep(constraint)
            if not dependency or dependency[0] != "single":
                continue
            parameter_mapping = dependency[2] or {}
            if any(
                type(value) is str
                and dependency_mapping_user_param_name(value) is not None
                for value in parameter_mapping.values()
            ):
                continue
            parameter_names = ",".join(str(key) for key in parameter_mapping)
            state_only_mismatches.append(
                f"{dependency[1]}({parameter_names})"
            )
        except (KeyError, TypeError, ValueError):
            continue
    if not state_only_mismatches:
        return None
    mismatch_label = (
        "mismatch" if len(state_only_mismatches) == 1 else "mismatches"
    )
    return OrdinaryInitialStateEscalationEvidence(
        failure_category="state_only_constraint_mismatch",
        action_index=action_index,
        action=action,
        reason=(
            f"Validated Step {action_index} `{action}` has a state-only constraint "
            f"{mismatch_label} that user-known suffix values cannot repair: "
            f"{', '.join(state_only_mismatches)}."
        ),
    )


def truncate_ordinary_generation_checkpoint(
    checkpoint: OrdinaryGenerationCheckpoint,
    *,
    next_action_index: int,
    admitted_planning_result: SequencePlanningResult,
) -> OrdinaryGenerationCheckpoint:
    if type(checkpoint) is not OrdinaryGenerationCheckpoint:
        raise ValueError("ordinary checkpoint is malformed")
    if (
        type(next_action_index) is not int
        or next_action_index < 0
        or next_action_index >= checkpoint.next_action_index
    ):
        raise ValueError("ordinary checkpoint retry index is malformed")
    execution_state = initialize_execution_state(admitted_planning_result)
    for accepted_index in range(next_action_index):
        execution_state = advance_execution_state(
            execution_state,
            admitted_planning_result,
            accepted_index,
        )
    return OrdinaryGenerationCheckpoint(
        initial_database=checkpoint.initial_database,
        dependency_parameters=checkpoint.dependency_parameters,
        accepted_user_known_prefix=(
            checkpoint.accepted_user_known_prefix[:next_action_index]
        ),
        database_history=checkpoint.database_history[: next_action_index + 1],
        verification_results=(
            checkpoint.verification_results[:next_action_index]
        ),
        initial_final_seen=checkpoint.initial_final_seen,
        final_seen_history=checkpoint.final_seen_history[:next_action_index],
        execution_state=execution_state.model_dump(mode="python"),
        action_return_records=tuple(
            record
            for record in checkpoint.action_return_records
            if record.action_index < next_action_index
        ),
        action_return_history=(
            checkpoint.action_return_history[:next_action_index]
        ),
        next_action_index=next_action_index,
    )


async def async_generate_task_sequence_planned(
    actions:list[str],
    action_task_perms:list[dict[tuple,int]],
    action_task_results:list[int],
    constr_action_results:list[int],
    sequence_filter:Optional[TaskSequenceFilter],
    list_sequence_prompt:list[str],
    sequence_filter_verifier:Optional[SequenceFilterVerifier],
    database_filter:Optional[DatabaseFilter],
    client: Any,
    chatgpt_kwargs:dict,
    critic_chatgpt_kwargs:dict,
    indent_amount:int,
    prompting_static_info:tuple,
    prompting_constructed_info:tuple,
    verification_static_info:tuple,
    verification_constructed_info:tuple,
    assist_name:str,
    generation_limit_task:int,
    generation_limit_taskseq:int,
    global_seed:int,
    admitted_planning_result:SequencePlanningResult,
    planner_evidence: PlannerEvidencePacket | None = None,
    status_callback: Optional[Callable[[str], None]] = None,
    compact_post_generation_writer: Optional[Callable[[str], None]] = None,
    usage_collector: Optional[list[Any]] = None,
    attempt_evidence_collector: Optional[list[dict[str, Any]]] = None,
    seq_seed: str | None = None,
    critic_client: Any | None = None,
    targeted_retry_guidance_prompts: tuple[str, ...] = (),
    retry_attempt_offset: int = 0,
    targeted_retry_outcome_out: Optional[list[OrdinaryGenerationRetryOutcome]] = None,
    targeted_complete_checkpoint_out: Optional[
        list[OrdinaryGenerationCheckpoint]
    ] = None,
    targeted_realization_checkpoint: OrdinaryGenerationCheckpoint | None = None,
) -> tuple[list[Any], dict, list[dict], list[dict], list[dict[tuple,tuple] | bool], list[Any], list[dict[str, Any]]]:
    logger = get_logger()
    targeted_detailed_logging = any(
        value is not None
        for value in (
            targeted_retry_outcome_out,
            targeted_complete_checkpoint_out,
            targeted_realization_checkpoint,
        )
    )
    usage_multi_task_generation: list[Any] = []
    def _record_usage(*entries: Any) -> None:
        for entry in entries:
            if entry is None:
                continue
            if isinstance(entry, list):
                usage_multi_task_generation.extend(entry)
                if usage_collector is not None:
                    usage_collector.extend(entry)
            else:
                usage_multi_task_generation.append(entry)
                if usage_collector is not None:
                    usage_collector.append(entry)
    def _record_attempt(**evidence: Any) -> None:
        if attempt_evidence_collector is not None:
            attempt_evidence_collector.append(copy.deepcopy(evidence))

    def _publish_retry_outcome(
        stage: Literal["initial_state", "user_known_suffix"],
        prompts: list[str],
        attempts_consumed: int,
        *,
        checkpoint: OrdinaryGenerationCheckpoint | None = None,
        failed_index: int | None = None,
        initial_state_escalation_evidence: (
            OrdinaryInitialStateEscalationEvidence | None
        ) = None,
    ) -> None:
        if targeted_retry_outcome_out is None:
            return
        guidance_prompts = tuple(_nonempty_prompts(prompts))
        if not guidance_prompts:
            fallback_guidance = (
                "Repair the initial database and dependency parameters before retrying."
                if stage == "initial_state"
                else "Regenerate the failed user-known suffix before retrying."
            )
            guidance_prompts = (fallback_guidance,)
        targeted_retry_outcome_out.append(
            OrdinaryGenerationRetryOutcome(
                directive=OrdinaryGenerationRetryDirective(
                    stage=stage,
                    guidance_prompts=guidance_prompts,
                    next_attempt_offset=(
                        retry_attempt_offset + attempts_consumed
                    ),
                ),
                checkpoint=checkpoint,
                failed_index=failed_index,
                initial_state_escalation_evidence=(
                    initial_state_escalation_evidence
                ),
            )
        )
    list_initial_db: list[dict] = []
    list_user_known: list[dict] = []
    list_veri_res_best: list[dict[tuple, tuple] | bool] = []
    list_post_generation_info: list[dict[str, Any]] = []
    list_user_known_redaction_plan_info: list[dict[str, Any]] = []
    list_action_return_records: list[ActionReturnRecord] = []
    list_action_return_record_history: list[list[ActionReturnRecord]] = []
    list_final_seen_history: list[dict[str, dict[str, dict[str, Any]]]] = []
    (_action_parameter_types_v, domain_str, _aid, _cl, _cd) = verification_static_info
    (action_dependencies_full, action_dependencies_permutation_full, _action_parameters_vc) = verification_constructed_info
    (
        _assist_name,
        _assist_instr,
        _action_descriptions,
        _action_returns,
        positive_constraint_descriptions,
        negative_constraint_descriptions,
        _action_params_user_not_needed,
        _generation_excluded_actions,
        _action_param_descriptions,
    ) = prompting_static_info
    (
        _action_parameters,
        _action_parameter_types,
        _example_database,
        _example_database_descriptions,
        example_dep_params,
        set_state_tracker_constr_str,
    ) = prompting_constructed_info
    allowed_dependency_parameter_keys = dependency_parameter_keys(example_dep_params)
    sensitive_randomization_mapping = gather_sensitive_randomization_mapping(domain_str)

    def _nonempty_prompts(prompts: list[str]) -> list[str]:
        return [prompt for prompt in prompts if prompt]

    def _log_main_json_sections(title: str, sections: list[tuple[str, Any]]) -> None:
        lines = [title]
        for label, payload in sections:
            lines.append(f"{label}:")
            if isinstance(payload, str):
                lines.append(payload)
            else:
                lines.append(
                    json.dumps(
                        _json_ready_for_generation_log(payload),
                        indent=indent_amount,
                        ensure_ascii=True,
                    )
                )
        logger.info("\n".join(lines))

    def _log_repair_events(
        title: str,
        events: Sequence[RepairEvent] | None,
        *,
        before: Any,
        after: Any,
        extra_sections: list[tuple[str, Any]] | None = None,
    ) -> None:
        repair_events: Sequence[RepairEvent] = events or ()
        if not repair_events:
            repair_events = (
                RepairEvent(
                    phase="deterministic_repair",
                    rule_id="repair.unspecified",
                    trigger={"kind": "deterministic_repair"},
                    reason="repair changed candidate data",
                ),
            )
        for event in repair_events:
            sections = list(event.to_log_sections())
            if extra_sections:
                sections.extend(extra_sections)
            sections.extend([("before", before), ("after", after)])
            _log_main_json_sections(title, sections)

    def _log_accepted_user_known_prefix(
        *,
        title: str,
        next_suffix_start: int,
    ) -> None:
        if not list_user_known:
            return
        accepted_end = len(list_user_known) - 1
        sections: list[tuple[str, Any]] = [
            ("accepted_range", f"steps 0-{accepted_end}"),
            ("next_suffix_start", next_suffix_start),
            ("accepted_user_knowns", list_user_known),
        ]
        if targeted_detailed_logging:
            sections.extend(
                [
                    ("accepted_database_history", list_initial_db),
                    ("accepted_verification_results", list_veri_res_best),
                ]
            )
        _log_main_json_sections(title, sections)

    initial_final_seen_seq: dict[str, dict[str, dict[str, Any]]] = {}
    initial_db: dict = {}
    dep_param: dict = {}
    initial_generation_guidance_prompts = list(
        targeted_retry_guidance_prompts
    )
    initial_attempts = 0
    initial_state_ready = targeted_realization_checkpoint is not None
    suffix_start = 0
    if targeted_realization_checkpoint is not None:
        checkpoint = targeted_realization_checkpoint
        if type(checkpoint) is not OrdinaryGenerationCheckpoint:
            raise ValueError("targeted realization checkpoint is malformed")
        initial_db = _thaw_checkpoint_value(checkpoint.initial_database)
        dep_param = _thaw_checkpoint_value(checkpoint.dependency_parameters)
        list_initial_db = list(
            _thaw_checkpoint_value(checkpoint.database_history)
        )
        list_user_known = list(
            _thaw_checkpoint_value(checkpoint.accepted_user_known_prefix)
        )
        list_veri_res_best = list(
            _thaw_checkpoint_value(checkpoint.verification_results)
        )
        initial_final_seen_seq = _thaw_checkpoint_value(
            checkpoint.initial_final_seen
        )
        list_final_seen_history = list(
            _thaw_checkpoint_value(checkpoint.final_seen_history)
        )
        list_action_return_records = [
            _restore_action_return_record(record)
            for record in checkpoint.action_return_records
        ]
        list_action_return_record_history = [
            [_restore_action_return_record(record) for record in records]
            for records in checkpoint.action_return_history
        ]
        suffix_start = checkpoint.next_action_index
    while not initial_state_ready and initial_attempts < generation_limit_taskseq:
        try:
            candidate_initial_db, candidate_dep_param, initial_usage = await async_generate_initial_state_from_planning_result(
                planning_result=admitted_planning_result,
                planner_evidence=planner_evidence,
                actions=actions,
                list_sequence_prompt=list_sequence_prompt,
                prompting_constructed_info=prompting_constructed_info,
                client=client,
                chatgpt_kwargs=chatgpt_kwargs,
                generation_limit=generation_limit_task,
                indent_amount=indent_amount,
                generation_guidance_prompts=initial_generation_guidance_prompts or None,
            )
        except GenerationFailureException as e:
            _record_attempt(
                phase="generator",
                stage="initial_state",
                attempt=initial_attempts + 1,
                disposition="generation_failure",
                rationale=str(e),
                retry_guidance=initial_generation_guidance_prompts,
            )
            _log_future_aware_generation_failure(
                logger,
                indent_amount=indent_amount,
                sections=[
                    ("phase", "initial_state"),
                    ("attempt", initial_attempts + 1),
                    ("failure_stage", "initial_state_generation"),
                    ("error_type", type(e).__name__),
                    ("error", str(e)),
                    ("retry_guidance_prompts", initial_generation_guidance_prompts),
                ],
            )
            initial_attempts += 1
            continue
        if initial_usage is not None:
            _record_usage(initial_usage)
        _record_attempt(
            phase="generator",
            stage="initial_state",
            attempt=initial_attempts + 1,
            disposition="response",
            retry_guidance=initial_generation_guidance_prompts,
        )
        dependency_key_errors = dependency_parameter_key_errors(
            candidate_dep_param,
            allowed_dependency_parameter_keys,
        )
        if dependency_key_errors:
            initial_generation_guidance_prompts = [
                render_dependency_parameter_key_retry_guidance(
                    dependency_key_errors,
                    allowed_dependency_parameter_keys,
                )
            ]
            _log_future_aware_generation_failure(
                logger,
                indent_amount=indent_amount,
                sections=[
                    ("phase", "initial_state"),
                    ("attempt", initial_attempts + 1),
                    ("failure_stage", "dependency_parameter_key_drift"),
                    ("dependency_parameter_key_errors", dependency_key_errors),
                    ("allowed_dependency_parameter_keys", sorted(allowed_dependency_parameter_keys)),
                    ("candidate_initial_database", candidate_initial_db),
                    ("candidate_dependency_parameters", candidate_dep_param),
                    ("retry_guidance_prompts", initial_generation_guidance_prompts),
                ],
            )
            initial_attempts += 1
            continue
        candidate_initial_final_seen_seq: dict[str, dict[str, dict[str, Any]]] = {}
        if sensitive_randomization_mapping:
            raw_initial_db = copy.deepcopy(candidate_initial_db)
            log_transform_event("raw_initial_database", raw_initial_db, 0, "initial_state", indent_amount)
            candidate_initial_db = apply_sensitive_randomization_state(
                copy.deepcopy(raw_initial_db),
                "database",
                sensitive_randomization_mapping,
                global_seed,
                candidate_initial_final_seen_seq,
                0,
            )
            if candidate_initial_db != raw_initial_db:
                log_transform_event(
                    "randomized_initial_database",
                    candidate_initial_db,
                    0,
                    "initial_state",
                    indent_amount,
                )
            initial_final_seen_delta = summarize_final_seen_delta({}, candidate_initial_final_seen_seq)
            if initial_final_seen_delta:
                log_transform_event(
                    "final_seen_new_entries",
                    initial_final_seen_delta,
                    0,
                    "initial_state",
                    indent_amount,
                )
                log_transform_event(
                    "final_seen_after_initial_database_randomization",
                    candidate_initial_final_seen_seq,
                    0,
                    "initial_state",
                    indent_amount,
                )
        if sensitive_randomization_mapping:
            post_repair_initial_db = copy.deepcopy(candidate_initial_db)
            post_repair_final_seen_before = copy.deepcopy(candidate_initial_final_seen_seq)
            candidate_initial_db = scan_and_randomize_database(
                candidate_initial_db,
                sensitive_randomization_mapping,
                global_seed,
                candidate_initial_final_seen_seq,
                0,
            )
            if candidate_initial_db != post_repair_initial_db:
                log_transform_event(
                    "randomized_repaired_initial_database",
                    candidate_initial_db,
                    0,
                    "initial_state",
                    indent_amount,
                )
                post_repair_final_seen_delta = summarize_final_seen_delta(
                    post_repair_final_seen_before,
                    candidate_initial_final_seen_seq,
                )
                if post_repair_final_seen_delta:
                    log_transform_event(
                        "final_seen_after_repaired_initial_database_randomization",
                        candidate_initial_final_seen_seq,
                        0,
                        "initial_state",
                        indent_amount,
                    )
        def _run_initial_deterministic_checks() -> tuple[list[str], list[tuple[str, Any]], list[RepairTrigger]]:
            retry: list[str] = []
            sections: list[tuple[str, Any]] = []
            triggers: list[RepairTrigger] = []
            if sequence_filter_verifier:
                sequence_valid = sequence_filter_verifier(database=candidate_initial_db, dep_params=candidate_dep_param)
                if not sequence_valid:
                    failed_sequence_prompts = list(getattr(sequence_filter_verifier, "last_failed_prompts", []))
                    failure_details = list(getattr(sequence_filter_verifier, "last_failure_details", []))
                    retry = (
                        _nonempty_prompts(failed_sequence_prompts)
                        or _nonempty_prompts(list_sequence_prompt)
                        or ["Review the initial database and dependency parameters so they satisfy the sequence requirements."]
                    )
                    for detail in failure_details:
                        if not isinstance(detail, Mapping):
                            continue
                        prompt = detail.get("prompt")
                        if not isinstance(prompt, str) or not prompt:
                            continue
                        triggers.append(
                            RepairTrigger.sequence_filter(
                                filter_name=str(detail.get("source_filter") or ""),
                                prompt=prompt,
                                details=dict(detail),
                            )
                        )
                    if not triggers:
                        for prompt in failed_sequence_prompts:
                            if prompt:
                                triggers.append(
                                    RepairTrigger.sequence_filter(
                                        filter_name=None,
                                        prompt=prompt,
                                        details={
                                            "failed_sequence_verifiers": list(
                                                getattr(sequence_filter_verifier, "last_failed_filters", [])
                                            )
                                        },
                                    )
                                )
                    sections = [
                        ("phase", "initial_state"),
                        ("attempt", initial_attempts + 1),
                        ("failure_stage", "initial_sequence_filter"),
                        ("failed_sequence_verifiers", list(getattr(sequence_filter_verifier, "last_failed_filters", []))),
                        ("sequence_failure_details", failure_details),
                        ("failed_sequence_prompts", failed_sequence_prompts),
                        ("candidate_initial_database", candidate_initial_db),
                        ("candidate_dependency_parameters", candidate_dep_param),
                        ("retry_guidance_prompts", retry),
                    ]
            if database_filter:
                passed_db_filter, list_db_prompt, list_failed_db_filter = database_filter.filter_state(candidate_initial_db, 0)
                passed_dp_filter, list_dp_prompt, list_failed_dp_filter = database_filter.filter_state(candidate_dep_param, 1)
                if not (passed_db_filter and passed_dp_filter):
                    state_retry = _nonempty_prompts([*list_db_prompt, *list_dp_prompt])
                    if not retry:
                        retry = state_retry
                    if not retry:
                        if not passed_db_filter and not passed_dp_filter:
                            retry = [
                                "Review the initial database and dependency parameters so they satisfy the required constraints."
                            ]
                        elif not passed_db_filter:
                            retry = ["Review the initial database so it satisfies the required constraints."]
                        else:
                            retry = ["Review the dependency parameters so they satisfy the required constraints."]
                    for index, filter_name in enumerate(list_failed_db_filter):
                        prompt = list_db_prompt[index] if index < len(list_db_prompt) else "\n".join(list_db_prompt)
                        if prompt:
                            triggers.append(RepairTrigger.database_filter(filter_name=filter_name, prompt=prompt))
                    if not sections:
                        sections = [
                            ("phase", "initial_state"),
                            ("attempt", initial_attempts + 1),
                            ("failure_stage", "initial_state_filter"),
                        ]
                    sections.extend(
                        [
                            ("failed_database_filters", list_failed_db_filter),
                            ("failed_dependency_parameter_filters", list_failed_dp_filter),
                            ("database_filter_prompts", list_db_prompt),
                            ("dependency_parameter_filter_prompts", list_dp_prompt),
                            ("candidate_initial_database", candidate_initial_db),
                            ("candidate_dependency_parameters", candidate_dep_param),
                            ("retry_guidance_prompts", retry),
                        ]
                    )
            return retry, sections, triggers

        retry_prompts, initial_failure_sections, initial_repair_triggers = _run_initial_deterministic_checks()
        if retry_prompts and initial_repair_triggers:
            repair_before = copy.deepcopy(candidate_initial_db)
            repair_result = repair_initial_database(
                domain_str=domain_str,
                candidate_initial_db=candidate_initial_db,
                repair_triggers=initial_repair_triggers,
                actions=actions,
                action_task_perms=action_task_perms,
                action_task_results=action_task_results,
                constr_action_results=constr_action_results,
                dep_params=candidate_dep_param,
            )
            repaired_initial_db = repair_result.database
            if repaired_initial_db != candidate_initial_db:
                _log_repair_events(
                    "DETERMINISTIC INITIAL DATABASE REPAIR",
                    repair_result.events,
                    before=repair_before,
                    after=repaired_initial_db,
                    extra_sections=[("attempt", initial_attempts + 1)],
                )
                candidate_initial_db = repaired_initial_db
                if sensitive_randomization_mapping:
                    post_repair_initial_db = copy.deepcopy(candidate_initial_db)
                    post_repair_final_seen_before = copy.deepcopy(candidate_initial_final_seen_seq)
                    candidate_initial_db = scan_and_randomize_database(
                        candidate_initial_db,
                        sensitive_randomization_mapping,
                        global_seed,
                        candidate_initial_final_seen_seq,
                        0,
                    )
                    if candidate_initial_db != post_repair_initial_db:
                        log_transform_event(
                            "randomized_repaired_initial_database",
                            candidate_initial_db,
                            0,
                            "initial_state",
                            indent_amount,
                        )
                        post_repair_final_seen_delta = summarize_final_seen_delta(
                            post_repair_final_seen_before,
                            candidate_initial_final_seen_seq,
                        )
                        if post_repair_final_seen_delta:
                            log_transform_event(
                                "final_seen_after_repaired_initial_database_randomization",
                                candidate_initial_final_seen_seq,
                                0,
                                "initial_state",
                                indent_amount,
                            )
                retry_prompts, initial_failure_sections, _ = _run_initial_deterministic_checks()
        _record_attempt(
            phase="validator",
            stage="initial_state",
            attempt=initial_attempts + 1,
            disposition="retry" if retry_prompts else "pass",
            retry_guidance=retry_prompts,
        )
        if retry_prompts:
            if initial_failure_sections:
                _log_future_aware_generation_failure(
                    logger,
                    indent_amount=indent_amount,
                    sections=initial_failure_sections,
                )
            initial_generation_guidance_prompts = retry_prompts
            initial_attempts += 1
            continue
        critic_usage_entries: list[Any] = []
        critic_review = await async_critique_initial_state(
            domain_str=domain_str,
            planning_result=admitted_planning_result,
            initial_database=candidate_initial_db,
            dependency_parameters=candidate_dep_param,
            allowed_dependency_parameter_keys=allowed_dependency_parameter_keys,
            deterministic_verifier_guidance=[
                *list_sequence_prompt,
                "Deterministic sequence verifier and database/dependency-parameter filters have passed.",
            ],
            client=critic_client or client,
            critic_chatgpt_kwargs=critic_chatgpt_kwargs,
            generation_limit=generation_limit_task,
            status_callback=status_callback,
            _usage_entries_out=critic_usage_entries,
        )
        _record_usage(critic_usage_entries)
        _record_attempt(
            phase="critic",
            stage="initial_state",
            attempt=initial_attempts + 1,
            decision=critic_review.decision,
            rationale=getattr(critic_review, "rationale", ""),
            failed_database_conditions=critic_review.failed_database_conditions,
            failed_dependency_parameter_conditions=(
                critic_review.failed_dependency_parameter_conditions
            ),
            retry_guidance=critic_review.retry_guidance,
        )
        if critic_review.decision == "retry":
            initial_generation_guidance_prompts = (
                _nonempty_prompts(critic_review.retry_guidance)
                or critic_review.failed_database_conditions
                or critic_review.failed_dependency_parameter_conditions
                or ["Review the initial database and dependency parameters so they satisfy planner conditions."]
            )
            _log_future_aware_generation_failure(
                logger,
                indent_amount=indent_amount,
                sections=[
                    ("phase", "initial_state"),
                    ("attempt", initial_attempts + 1),
                    ("failure_stage", "initial_state_critic"),
                    ("failed_database_conditions", critic_review.failed_database_conditions),
                    ("failed_dependency_parameter_conditions", critic_review.failed_dependency_parameter_conditions),
                    ("critic_retry_guidance", critic_review.retry_guidance),
                    ("candidate_initial_database", candidate_initial_db),
                    ("candidate_dependency_parameters", candidate_dep_param),
                    ("retry_guidance_prompts", initial_generation_guidance_prompts),
                ],
            )
            initial_attempts += 1
            continue
        initial_db = candidate_initial_db
        dep_param = candidate_dep_param
        initial_final_seen_seq = candidate_initial_final_seen_seq
        initial_state_sections: list[tuple[str, Any]] = [
            ("initial_database", initial_db),
            ("dependency_parameters", dep_param),
        ]
        initial_final_seen_summary = summarize_final_seen(initial_final_seen_seq)
        if initial_final_seen_summary:
            initial_state_sections.append(("final_seen_summary", initial_final_seen_summary))
        _log_main_json_sections("POST-RANDOMIZATION VERIFIED INITIAL STATE", initial_state_sections)
        initial_state_ready = True
        break
    if not initial_state_ready:
        _publish_retry_outcome(
            "initial_state",
            initial_generation_guidance_prompts,
            initial_attempts,
        )
        if status_callback:
            status_callback("[RETRY] Formal generation failed after exhausting suffix regeneration attempts.")
        return [], {}, [], [], [], usage_multi_task_generation, []
    if status_callback:
        status_callback("[GENERATION] Initial database has been generated and verified.")
    if targeted_realization_checkpoint is None:
        list_initial_db = [initial_db]
        current_db = initial_db
        final_seen_seq = copy.deepcopy(initial_final_seen_seq)
        suffix_start = 0
        execution_state = initialize_execution_state(admitted_planning_result)
    else:
        current_db = list_initial_db[-1]
        final_seen_seq = (
            copy.deepcopy(initial_final_seen_seq)
            if suffix_start == 0
            else copy.deepcopy(list_final_seen_history[-1])
        )
        execution_state = BlueprintExecutionState.model_validate(
            _thaw_checkpoint_value(
                targeted_realization_checkpoint.execution_state
            )
        )
    attempts = 0
    suffix_retry_requirement_prompts = list(
        targeted_retry_guidance_prompts
    )
    retry_guidance_history = _RetryGuidanceHistory()

    def _rebuild_execution_state(prefix_length: int) -> BlueprintExecutionState:
        state = initialize_execution_state(admitted_planning_result)
        for accepted_idx in range(prefix_length):
            state = advance_execution_state(state, admitted_planning_result, accepted_idx)
        return state

    def _canonical_checkpoint(next_action_index: int) -> OrdinaryGenerationCheckpoint:
        if next_action_index < 0 or next_action_index > len(actions):
            raise ValueError("ordinary checkpoint next action index is invalid")
        return OrdinaryGenerationCheckpoint(
            initial_database=_freeze_checkpoint_value(initial_db),
            dependency_parameters=_freeze_checkpoint_value(dep_param),
            accepted_user_known_prefix=_freeze_checkpoint_value(
                list_user_known[:next_action_index]
            ),
            database_history=_freeze_checkpoint_value(
                list_initial_db[: next_action_index + 1]
            ),
            verification_results=_freeze_checkpoint_value(
                list_veri_res_best[:next_action_index]
            ),
            initial_final_seen=_freeze_checkpoint_value(
                initial_final_seen_seq
            ),
            final_seen_history=_freeze_checkpoint_value(
                list_final_seen_history[:next_action_index]
            ),
            execution_state=_freeze_checkpoint_value(
                _rebuild_execution_state(next_action_index).model_dump(
                    mode="python"
                )
            ),
            action_return_records=tuple(
                _checkpoint_action_return_record(record)
                for record in list_action_return_records
                if record.action_index < next_action_index
            ),
            action_return_history=tuple(
                tuple(
                    _checkpoint_action_return_record(record)
                    for record in records
                )
                for records in list_action_return_record_history[
                    :next_action_index
                ]
            ),
            next_action_index=next_action_index,
        )

    pending_initial_state_escalation_evidence: (
        OrdinaryInitialStateEscalationEvidence | None
    ) = None
    while suffix_start < len(actions) and attempts < generation_limit_taskseq:
        pending_initial_state_escalation_evidence = None
        all_step_user_known_contracts = _build_future_aware_step_user_known_contracts(
            start_index=suffix_start,
            actions=actions,
            action_task_perms=action_task_perms,
            action_dependency_trees=action_dependencies_permutation_full,
            accepted_user_known_prefix=list_user_known,
            prompting_static_info=prompting_static_info,
            prompting_constructed_info=prompting_constructed_info,
        )
        span_end = compute_user_known_generation_span_end(
            domain_str=domain_str,
            actions=actions,
            start_index=suffix_start,
            sequence_length=len(actions),
            step_user_known_contracts=all_step_user_known_contracts,
            sensitive_randomization_mapping=sensitive_randomization_mapping,
        )
        span_end = max(suffix_start, min(span_end, len(actions)))
        step_user_known_contracts = all_step_user_known_contracts[: span_end - suffix_start]
        if status_callback:
            status_callback(f"[GENERATION] Generating user-knowns {_format_step_span(suffix_start, span_end - 1)}.")
        try:
            suffix_user_known, suffix_usage = await async_generate_user_known_suffix_from_planning_result(
                start_index=suffix_start,
                end_index_exclusive=span_end,
                actions=actions,
                current_database=current_db,
                dep_params=dep_param,
                accepted_user_known_prefix=list_user_known,
                step_user_known_contracts=step_user_known_contracts,
                planning_result=admitted_planning_result,
                planner_evidence=planner_evidence,
                client=client,
                chatgpt_kwargs=chatgpt_kwargs,
                generation_limit=generation_limit_task,
                indent_amount=indent_amount,
                is_regeneration=(retry_attempt_offset + attempts) > 0,
                retry_requirement_prompts=suffix_retry_requirement_prompts,
            )
        except GenerationFailureException as e:
            _record_attempt(
                phase="generator",
                stage="user_known_suffix",
                attempt=attempts + 1,
                disposition="generation_failure",
                rationale=str(e),
                retry_guidance=suffix_retry_requirement_prompts,
            )
            _log_future_aware_generation_failure(
                logger,
                indent_amount=indent_amount,
                sections=[
                    ("phase", "user_known_suffix"),
                    ("attempt", attempts + 1),
                    ("failure_stage", "user_known_suffix_generation"),
                    ("suffix_start", suffix_start),
                    ("span_end_exclusive", span_end),
                    ("error_type", type(e).__name__),
                    ("error", str(e)),
                    ("retry_guidance_prompts", suffix_retry_requirement_prompts),
                ],
            )
            attempts += 1
            continue
        _record_usage(suffix_usage)
        _record_attempt(
            phase="generator",
            stage="user_known_suffix",
            attempt=attempts + 1,
            disposition="response",
            retry_guidance=suffix_retry_requirement_prompts,
        )
        if status_callback:
            status_callback(f"[GENERATION] {len(suffix_user_known)} user-knowns has been generated. Verifying.")
        expected_count = span_end - suffix_start
        if len(suffix_user_known) != expected_count:
            _log_future_aware_generation_failure(
                logger,
                indent_amount=indent_amount,
                sections=[
                    ("phase", "user_known_suffix"),
                    ("attempt", attempts + 1),
                    ("failure_stage", "user_known_suffix_count_mismatch"),
                    ("suffix_start", suffix_start),
                    ("span_end_exclusive", span_end),
                    ("expected_count", expected_count),
                    ("actual_count", len(suffix_user_known)),
                    ("candidate_user_known_suffix", suffix_user_known),
                ],
            )
            attempts += 1
            continue
        failed_index: Optional[int] = None
        failure_evidence: dict[str, Any] = {}
        for offset, user_known in enumerate(suffix_user_known):
            action_index = suffix_start + offset
            has_exact_key_contract = offset < len(step_user_known_contracts) and "exact_keys" in step_user_known_contracts[offset]
            exact_keys = step_user_known_contracts[offset].get("exact_keys", []) if has_exact_key_contract else []
            if has_exact_key_contract:
                normalized_user_known = _normalize_user_known_to_exact_keys(user_known, exact_keys)
                if normalized_user_known != user_known:
                    log_file_only_message(
                        logger,
                        "DETERMINISTIC USER-KNOWN KEY NORMALIZATION\n"
                        f"action_index: {action_index}\n"
                        f"action: {actions[action_index]}\n"
                        f"exact_keys: {json.dumps(sorted(exact_keys), indent=indent_amount)}\n"
                        "before:\n"
                        + json.dumps(user_known, indent=indent_amount)
                        + "\nafter:\n"
                        + json.dumps(normalized_user_known, indent=indent_amount),
                        level=logging.INFO,
                    )
                    user_known = normalized_user_known
            if database_filter:
                passed_uk_filter, list_uk_prompt, _list_failed_uk_filter = database_filter.filter_state(
                    user_known,
                    2,
                    action=actions[action_index],
                )
                if not passed_uk_filter:
                    failed_index = action_index
                    failure_evidence = {
                        "failure_category": "user_known_filter",
                        "action_index": action_index,
                        "action": actions[action_index],
                    }
                    retry_guidance_history.clear()
                    suffix_retry_requirement_prompts = (
                        _nonempty_prompts(list_uk_prompt)
                        or ["Generate user-known values that satisfy the user-known constraints."]
                    )
                    _log_future_aware_generation_failure(
                        logger,
                        indent_amount=indent_amount,
                        sections=[
                            ("phase", "user_known_suffix"),
                            ("attempt", attempts + 1),
                            ("failure_stage", "user_known_filter"),
                            ("action_index", action_index),
                            ("action", actions[action_index]),
                            ("failed_user_known_filters", _list_failed_uk_filter),
                            ("user_known_filter_prompts", list_uk_prompt),
                            ("candidate_user_known", user_known),
                            ("current_database", current_db),
                            ("dependency_parameters", dep_param),
                            ("retry_guidance_prompts", suffix_retry_requirement_prompts),
                        ],
                    )
                    break
            pre_action_database = copy.deepcopy(current_db)
            ok, final_db, veri, randomized_user_known, final_seen_candidate, action_return_log = await future_step_verifier.async_verify_future_aware_step(
                action=actions[action_index],
                user_known=user_known,
                current_database=current_db,
                dep_params=dep_param,
                action_task_perm=action_task_perms[action_index],
                action_task_result=bool(action_task_results[action_index]),
                constr_action_result=bool(action_task_results[action_index] if constr_action_results[action_index] < 0 else constr_action_results[action_index]),
                prompting_constructed_info=prompting_constructed_info,
                verification_static_info=verification_static_info,
                verification_constructed_info=verification_constructed_info,
                global_seed=global_seed,
                final_seen=final_seen_seq,
                task_index=action_index,
                seq_seed=seq_seed,
                indent_amount=indent_amount,
            )
            if not ok or final_db is None or randomized_user_known is None or final_seen_candidate is None:
                failed_index = action_index
                verifier_error_code = (
                    veri.get("basic_verification_code")
                    if isinstance(veri, Mapping)
                    else None
                )
                verifier_reason = None
                if isinstance(veri, Mapping):
                    for reason_key in ("reason", "summary", "error"):
                        candidate_reason = veri.get(reason_key)
                        if type(candidate_reason) is str and candidate_reason:
                            verifier_reason = candidate_reason
                            break
                step_failure_sections: list[tuple[str, Any]] = [
                    ("phase", "user_known_suffix"),
                    ("attempt", attempts + 1),
                    ("failure_stage", "step_verifier"),
                    ("action_index", action_index),
                    ("action", actions[action_index]),
                    ("candidate_user_known", user_known),
                    ("current_database", current_db),
                    ("dependency_parameters", dep_param),
                    ("verification_result", veri),
                ]
                if isinstance(veri, Mapping) and "basic_verification_code" in veri:
                    step_failure_sections.append(("format_error_code", veri["basic_verification_code"]))
                mismatches = _future_aware_verification_mismatches(veri)
                if mismatches:
                    pending_initial_state_escalation_evidence = (
                        _validated_initial_state_escalation_evidence(
                            verification_result=veri,
                            action_index=action_index,
                            action=actions[action_index],
                        )
                    )
                    failure_evidence = {
                        "failure_category": "constraint_mismatch",
                        "action_index": action_index,
                        "action": actions[action_index],
                        "verifier_error_code": verifier_error_code,
                    }
                    step_failure_sections.append(("constraint_mismatches", mismatches))
                    retry_guidance_history.append_step_constraint_failures(
                        action_index=action_index,
                        action=actions[action_index],
                        candidate_user_known=user_known,
                        action_task_perm=action_task_perms[action_index],
                        mismatches=mismatches,
                        positive_constraint_descriptions=positive_constraint_descriptions,
                        negative_constraint_descriptions=negative_constraint_descriptions,
                        example_dep_params=example_dep_params,
                        set_state_tracker_constr_str=set_state_tracker_constr_str,
                    )
                    suffix_retry_requirement_prompts = _nonempty_prompts(
                        retry_guidance_history.render(retry_start_index=action_index)
                    )
                    if suffix_retry_requirement_prompts:
                        step_failure_sections.append(("retry_guidance_prompts", suffix_retry_requirement_prompts))
                else:
                    retry_guidance_history.clear()
                    if verifier_reason is not None:
                        suffix_retry_requirement_prompts = [
                            f"For Step {action_index} `{actions[action_index]}`, "
                            "repair the failed user-known suffix: "
                            f"{verifier_reason}"
                        ]
                        step_failure_sections.append(
                            (
                                "retry_guidance_prompts",
                                suffix_retry_requirement_prompts,
                            )
                        )
                    else:
                        suffix_retry_requirement_prompts = [
                            "Regenerate the failed user-known suffix before retrying."
                        ]
                        step_failure_sections.append(
                            ("specific_failure_evidence_available", False)
                        )
                        step_failure_sections.append(
                            (
                                "retry_guidance_prompts",
                                suffix_retry_requirement_prompts,
                            )
                        )
                    failure_evidence = {
                        "failure_category": "step_verifier_failure",
                        "action_index": action_index,
                        "action": actions[action_index],
                        "verifier_error_code": verifier_error_code,
                        "verifier_reason": verifier_reason,
                    }
                _log_future_aware_generation_failure(
                    logger,
                    indent_amount=indent_amount,
                    sections=step_failure_sections,
                )
                break
            if targeted_detailed_logging:
                _log_main_json_sections(
                    "FUTURE-AWARE STEP ACCEPTED",
                    [
                        ("action_index", action_index),
                        ("action", actions[action_index]),
                        ("generated_user_known", user_known),
                        ("accepted_user_known", randomized_user_known),
                        ("pre_action_database", pre_action_database),
                        ("post_action_database", final_db),
                        ("dependency_parameters", dep_param),
                        ("complete_verification_result", veri),
                        (
                            "ignored_constraints",
                            (
                                veri.get("ignored_constraints", [])
                                if isinstance(veri, Mapping)
                                else []
                            ),
                        ),
                    ],
                )
            veri_for_storage = (
                veri["verification"]
                if isinstance(veri, dict) and "verification" in veri
                else veri
            )
            if len(list_user_known) == action_index:
                list_user_known.append(randomized_user_known)
                list_veri_res_best.append(veri_for_storage)
                list_initial_db.append(final_db)
                list_final_seen_history.append(copy.deepcopy(final_seen_candidate))
            else:
                list_user_known[action_index] = randomized_user_known
                list_veri_res_best[action_index] = veri_for_storage
                list_initial_db[action_index + 1] = final_db
                if len(list_final_seen_history) == action_index:
                    list_final_seen_history.append(copy.deepcopy(final_seen_candidate))
                else:
                    list_final_seen_history[action_index] = copy.deepcopy(final_seen_candidate)
            list_action_return_records = [
                record for record in list_action_return_records if record.action_index != action_index
            ]
            list_action_return_records.extend(
                action_return_log_to_records(action_index, action_return_log, randomized_user_known)
            )
            if len(list_action_return_record_history) == action_index:
                list_action_return_record_history.append(copy.deepcopy(list_action_return_records))
            else:
                list_action_return_record_history[action_index] = copy.deepcopy(list_action_return_records)
            current_db = final_db
            final_seen_seq = final_seen_candidate
            execution_state = advance_execution_state(execution_state, admitted_planning_result, action_index)
            post_action_sequence_prompt, post_action_sequence_filter_verifier = build_progressive_suffix_check(
                sequence_filter,
                actions,
                action_task_perms,
                action_task_results,
                constr_action_results,
                action_index + 1,
            )
            if post_action_sequence_filter_verifier:
                suffix_valid = post_action_sequence_filter_verifier(database=final_db, dep_params=dep_param)
                if not suffix_valid:
                    failed_suffix_prompts = list(getattr(post_action_sequence_filter_verifier, "last_failed_prompts", []))
                    if suffix_valid:
                        continue
                    failed_index = action_index
                    failure_evidence = {
                        "failure_category": "progressive_suffix_filter",
                        "action_index": action_index,
                        "action": actions[action_index],
                    }
                    retry_guidance_history.append_progressive_suffix_failure(
                        action_index=action_index,
                        action=actions[action_index],
                        candidate_user_known=randomized_user_known or user_known,
                        failed_prompts=failed_suffix_prompts,
                        fallback_prompts=post_action_sequence_prompt or [],
                    )
                    suffix_retry_requirement_prompts = _nonempty_prompts(
                        retry_guidance_history.render(retry_start_index=action_index)
                    )
                    _log_future_aware_generation_failure(
                        logger,
                        indent_amount=indent_amount,
                        sections=[
                            ("phase", "post_action_suffix"),
                            ("attempt", attempts + 1),
                            ("failure_stage", "progressive_suffix_sequence_filter"),
                            ("action_index", action_index),
                            ("action", actions[action_index]),
                            ("next_action_index", action_index + 1),
                            ("remaining_actions", list(getattr(post_action_sequence_filter_verifier, "remaining_actions", actions[action_index + 1:]))),
                            ("failed_sequence_verifiers", list(getattr(post_action_sequence_filter_verifier, "last_failed_filters", []))),
                            ("sequence_failure_details", list(getattr(post_action_sequence_filter_verifier, "last_failure_details", []))),
                            ("failed_sequence_prompts", failed_suffix_prompts),
                            ("candidate_user_known", randomized_user_known or user_known),
                            ("retry_guidance_prompts", suffix_retry_requirement_prompts),
                            ("accepted_pre_action_database", pre_action_database),
                            ("rejected_post_action_database", final_db),
                            ("dependency_parameters", dep_param),
                        ],
                    )
                    break
        if failed_index is None:
            _record_attempt(
                phase="validator",
                stage="user_known_suffix",
                attempt=attempts + 1,
                disposition="pass",
                suffix_start=suffix_start,
                span_end_exclusive=span_end,
            )
            retry_guidance_history.clear()
            suffix_retry_requirement_prompts = []
            if span_end < len(actions):
                suffix_start = span_end
                _log_accepted_user_known_prefix(
                    title="POST-RANDOMIZATION ACCEPTED USER-KNOWN PREFIX",
                    next_suffix_start=suffix_start,
                )
                if status_callback:
                    status_callback(
                        f"[GENERATION] User-knowns {_format_step_span(0, span_end - 1)} passed through checkpoint. Continuing with {_format_step_span(suffix_start, len(actions) - 1)}."
                    )
                continue
            if status_callback:
                status_callback("[GENERATION] All user-knowns passed verification.")
            _log_accepted_user_known_prefix(
                title="POST-RANDOMIZATION ACCEPTED USER-KNOWN PREFIX",
                next_suffix_start=len(actions),
            )
            break
        _record_attempt(
            phase="validator",
            stage="user_known_suffix",
            attempt=attempts + 1,
            disposition="retry",
            failed_index=failed_index,
            retry_guidance=suffix_retry_requirement_prompts,
            **failure_evidence,
        )
        attempts += 1
        accepted_count = failed_index - suffix_start
        if status_callback:
            passed_count = failed_index - suffix_start
            failed_span = _format_step_span(failed_index, len(actions) - 1)
            if passed_count > 0:
                passed_span = _format_step_span(suffix_start, failed_index - 1)
                status_callback(
                    f"[RETRY] User-known {passed_span} passed but user-known {failed_span} failed. Regenerating user-knowns {failed_span}."
                    if passed_count == 1 and failed_index == len(actions) - 1
                    else f"[RETRY] User-known {passed_span} passed but user-knowns {failed_span} failed. Regenerating user-knowns {failed_span}."
                )
            else:
                status_callback(f"[RETRY] User-knowns {failed_span} failed. Regenerating user-knowns {failed_span}.")
        list_user_known = list_user_known[:failed_index]
        list_veri_res_best = list_veri_res_best[:failed_index]
        list_initial_db = list_initial_db[:failed_index + 1]
        list_final_seen_history = list_final_seen_history[:failed_index]
        list_action_return_records = [
            record for record in list_action_return_records if record.action_index < failed_index
        ]
        list_action_return_record_history = list_action_return_record_history[:failed_index]
        current_db = list_initial_db[-1]
        final_seen_seq = copy.deepcopy(initial_final_seen_seq) if failed_index == 0 else copy.deepcopy(list_final_seen_history[-1])
        suffix_start = failed_index
        if accepted_count > 0:
            _log_accepted_user_known_prefix(
                title="POST-RANDOMIZATION ACCEPTED USER-KNOWN PREFIX",
                next_suffix_start=suffix_start,
            )
        execution_state = _rebuild_execution_state(failed_index)
        if (
            pending_initial_state_escalation_evidence is not None
            and targeted_retry_outcome_out is not None
        ):
            break

    if len(list_user_known) < len(actions):
        checkpoint = _canonical_checkpoint(suffix_start)
        if pending_initial_state_escalation_evidence is None:
            _publish_retry_outcome(
                "user_known_suffix",
                suffix_retry_requirement_prompts,
                attempts,
                checkpoint=checkpoint,
                failed_index=suffix_start,
            )
        else:
            _publish_retry_outcome(
                "initial_state",
                [
                    pending_initial_state_escalation_evidence.reason,
                    *suffix_retry_requirement_prompts,
                ],
                attempts,
                checkpoint=checkpoint,
                failed_index=suffix_start,
                initial_state_escalation_evidence=(
                    pending_initial_state_escalation_evidence
                ),
            )
        if status_callback:
            status_callback("[RETRY] Formal generation failed after exhausting suffix regeneration attempts.")
        return list_initial_db, dep_param, list_user_known, [], list_veri_res_best, usage_multi_task_generation, []

    (
        _assist_name,
        _assist_instr,
        ad,
        ar,
        pcd,
        _ncd,
        apunn,
        _gea,
        apd,
    ) = prompting_static_info
    (
        action_parameters,
        _action_parameter_types,
        _example_database,
        _example_database_descriptions,
        _example_dep_params,
        _set_state_tracker_constr_str,
    ) = prompting_constructed_info
    list_action_desc = build_action_descriptions(
        actions=actions,
        action_task_results=action_task_results,
        constr_action_results=constr_action_results,
        action_descriptions=ad,
        action_return_descriptions=ar,
        positive_constraint_descriptions=pcd,
        strip_descriptions=True,
    )
    list_verb_user_known_param_descs = build_user_known_parameter_descriptions(
        actions=actions,
        action_task_perms=action_task_perms,
        action_parameters=action_parameters,
        action_parameter_descriptions=apd,
        action_dependencies_permutation_full=action_dependencies_permutation_full,
        action_parameter_user_known_names=apunn,
        strict_parameter_descriptions=False,
    )
    domain_str_for_redaction = (
        verification_static_info[1]
        if len(verification_static_info) > 1 and isinstance(verification_static_info[1], str)
        else ""
    )
    _log_main_json_sections(
        "POST-GENERATION USER-KNOWNS AFTER RANDOMIZATION",
        [("list_user_known", list_user_known)],
    )
    post_generation_checkpoint = (
        _canonical_checkpoint(len(actions))
        if (
            targeted_retry_outcome_out is not None
            or targeted_complete_checkpoint_out is not None
        )
        else None
    )
    try:
        with _provider_evidence_phase("post_generation"):
            (
                list_post_generation_info,
                post_generation_usage,
                list_user_known_redaction_plan_info,
            ) = await generation_postprocess.async_generate_and_emit_post_generation_info(
                actions=actions,
                list_action_desc=list_action_desc,
                list_verb_user_known_param_descs=list_verb_user_known_param_descs,
                list_user_known=list_user_known,
                assist_name=assist_name,
                client=client,
                chatgpt_kwargs=chatgpt_kwargs,
                generation_limit_task=generation_limit_task,
                logger=logger,
                compact_status_writer=compact_post_generation_writer,
                domain_str=domain_str_for_redaction,
                action_return_records=list_action_return_records,
            )
    except Exception:
        if post_generation_checkpoint is not None:
            _publish_retry_outcome(
                "user_known_suffix",
                [
                    "Retry post-generation prompt generation without regenerating "
                    "the accepted task state."
                ],
                attempts + 1,
                checkpoint=post_generation_checkpoint,
                failed_index=len(actions),
            )
        raise
    _record_usage(post_generation_usage)
    if targeted_complete_checkpoint_out is not None:
        assert post_generation_checkpoint is not None
        targeted_complete_checkpoint_out.append(post_generation_checkpoint)
    return (
        list_initial_db,
        dep_param,
        list_user_known,
        list_post_generation_info,
        list_veri_res_best,
        usage_multi_task_generation,
        list_user_known_redaction_plan_info,
    )
