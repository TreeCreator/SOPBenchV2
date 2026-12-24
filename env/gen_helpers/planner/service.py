from __future__ import annotations

from typing import Any, Callable

from env.gen_helpers.chat_types import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

from env.gen_helpers.planner.admission_prompts import (
    CRITIC_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    build_initial_state_critic_prompt,
    build_planner_prompt,
    build_planner_repair_prompt,
)
from env.gen_helpers.planner.guidance.abcd import (
    ABCD_PLANNER_CONFIG,
    ACTION_STATE_CHANGES as ABCD_ACTION_STATE_CHANGES,
)
from env.gen_helpers.planner.guidance.bank import (
    ACTION_STATE_CHANGES as BANK_ACTION_STATE_CHANGES,
    BANK_PLANNER_CONFIG,
)
from env.gen_helpers.planner.guidance.common import GENERIC_PLANNER_CONFIG
from env.gen_helpers.planner.guidance.dmv import (
    ACTION_STATE_CHANGES as DMV_ACTION_STATE_CHANGES,
    DMV_PLANNER_CONFIG,
)
from env.gen_helpers.planner.guidance.healthcare import (
    ACTION_STATE_CHANGES as HEALTHCARE_ACTION_STATE_CHANGES,
    HEALTHCARE_PLANNER_CONFIG,
)
from env.gen_helpers.planner.guidance.hotel import (
    ACTION_FAILURE_STATE_CHANGES as HOTEL_ACTION_FAILURE_STATE_CHANGES,
    ACTION_STATE_CHANGES as HOTEL_ACTION_STATE_CHANGES,
    HOTEL_PLANNER_CONFIG,
)
from env.gen_helpers.planner.guidance.library import (
    ACTION_STATE_CHANGES as LIBRARY_ACTION_STATE_CHANGES,
    LIBRARY_PLANNER_CONFIG,
)
from env.gen_helpers.planner.guidance.onlinemarket import (
    ACTION_STATE_CHANGES as ONLINEMARKET_ACTION_STATE_CHANGES,
    ONLINEMARKET_PLANNER_CONFIG,
)
from env.gen_helpers.planner.guidance.university import (
    ACTION_STATE_CHANGES as UNIVERSITY_ACTION_STATE_CHANGES,
    UNIVERSITY_PLANNER_CONFIG,
)
from env.gen_helpers.planner.types import (
    BlueprintAdmissibilityDecision,
    InitialStateCritique,
    PlannerEvidencePacket,
    PlannerRequirements,
    SequencePlanningResult,
)
from env.gen_helpers.planner.validator import validate_sequence_planning_result
from env.gen_helpers.task_generation import (
    GenerationLLMUsage,
    _capture_requested_model_context,
    _provider_evidence_phase,
    _require_trusted_generation_usage,
    async_call_llm,
)
from env.misc_helpers.logs_and_metrics import get_logger


DOMAIN_PLANNER_ADAPTERS = {
    "abcd": ABCD_PLANNER_CONFIG,
    "bank": BANK_PLANNER_CONFIG,
    "dmv": DMV_PLANNER_CONFIG,
    "healthcare": HEALTHCARE_PLANNER_CONFIG,
    "hotel": HOTEL_PLANNER_CONFIG,
    "library": LIBRARY_PLANNER_CONFIG,
    "onlinemarket": ONLINEMARKET_PLANNER_CONFIG,
    "university": UNIVERSITY_PLANNER_CONFIG,
}

DOMAIN_ACTION_STATE_CHANGES = {
    "abcd": ABCD_ACTION_STATE_CHANGES,
    "bank": BANK_ACTION_STATE_CHANGES,
    "dmv": DMV_ACTION_STATE_CHANGES,
    "healthcare": HEALTHCARE_ACTION_STATE_CHANGES,
    "hotel": HOTEL_ACTION_STATE_CHANGES,
    "library": LIBRARY_ACTION_STATE_CHANGES,
    "onlinemarket": ONLINEMARKET_ACTION_STATE_CHANGES,
    "university": UNIVERSITY_ACTION_STATE_CHANGES,
}

DOMAIN_ACTION_FAILURE_STATE_CHANGES = {
    "hotel": HOTEL_ACTION_FAILURE_STATE_CHANGES,
}

PLANNER_LLM_GENERATION_LIMIT = 3
CRITIC_LLM_GENERATION_LIMIT = 3


def _planner_log(level: str, message: str) -> None:
    try:
        logger = get_logger()
    except RuntimeError:
        return
    getattr(logger, level, logger.info)(message)


def _planner_log_prompt(label: str, prompt: str) -> None:
    _planner_log("debug", f"{label}:\n{prompt}")


def _build_usage_entry(model: str | None, usage: Any) -> GenerationLLMUsage:
    if model is not None and (type(model) is not str or not model):
        raise ValueError("planner usage model is malformed")
    try:
        canonical = _require_trusted_generation_usage(usage)
    except ValueError as error:
        raise ValueError(
            "planner usage is not a trusted canonical record"
        ) from error
    if model is not None and model != canonical.requested_model:
        raise ValueError(
            "planner usage requested model context is contradictory"
        )
    return canonical


def _coerce_hotel_placeholder_identity_reject(
    domain_str: str,
    planning_result: SequencePlanningResult,
) -> SequencePlanningResult:
    if domain_str != "hotel" or planning_result.decision != "reject":
        return planning_result

    rationale = planning_result.rationale.lower()
    placeholder_identity_markers = (
        "same guest",
        "same guest context",
        "same reservation",
        "same booking",
        "same room",
        "same order",
    )
    if not any(marker in rationale for marker in placeholder_identity_markers):
        return planning_result

    coerced = SequencePlanningResult(
        decision="pass",
        rationale=(
            "Planner reject treated as pass because the rationale relies on a hotel placeholder identity tie. "
            "Hotel schema placeholder reuse is not by itself a same-value tie; deterministic filters and "
            "per-step verifiers remain authoritative for actual feasibility."
        ),
    )
    _planner_log(
        "info",
        "Planner hotel placeholder-identity reject coerced to pass.\n"
        + "Original rationale:\n"
        + planning_result.rationale,
    )
    return coerced


async def async_generate_sequence_planning_result(
    *,
    domain_str: str,
    actions: list[str],
    action_task_results: list[int],
    constr_action_results: list[int],
    requirements: PlannerRequirements,
    evidence: PlannerEvidencePacket,
    client: Any,
    planner_chatgpt_kwargs: dict,
    generation_limit: int = PLANNER_LLM_GENERATION_LIMIT,
    planner_max_retries: int = 3,
    status_callback: Callable[[str], None] | None = None,
    _usage_entries_out: list[GenerationLLMUsage] | None = None,
    _attempt_evidence_out: list[dict[str, Any]] | None = None,
) -> SequencePlanningResult:
    del actions, action_task_results, constr_action_results
    planner_prompt = build_planner_prompt(domain_str, requirements, evidence)
    _planner_log_prompt("PLANNER PROMPT", planner_prompt)
    messages: list[ChatCompletionMessageParam] = [
        ChatCompletionSystemMessageParam(role="system", content=PLANNER_SYSTEM_PROMPT),
        ChatCompletionUserMessageParam(role="user", content=planner_prompt),
    ]
    repair_attempts = 0
    usage_entries = _usage_entries_out if _usage_entries_out is not None else []
    planner_model = _capture_requested_model_context(
        planner_chatgpt_kwargs,
        client,
    )
    while True:
        attempt_number = repair_attempts + 1
        with _provider_evidence_phase("planner"):
            result, usage = await async_call_llm(
                messages,
                SequencePlanningResult,
                client,
                planner_chatgpt_kwargs,
                generation_limit,
            )
        usage_entries.append(_build_usage_entry(planner_model, usage))
        validator_errors = validate_sequence_planning_result(result)
        if _attempt_evidence_out is not None:
            _attempt_evidence_out.append(
                {
                    "phase": "planner",
                    "attempt": attempt_number,
                    "decision": result.decision,
                    "rationale": result.rationale,
                    "validation_errors": list(validator_errors),
                }
            )
        _planner_log("info", f"Planner output (attempt {attempt_number}):\n" + result.model_dump_json(indent=2))
        if not validator_errors:
            return result
        if repair_attempts >= planner_max_retries:
            return result
        repair_prompt = build_planner_repair_prompt(validator_errors)
        _planner_log("info", "Planner structural validation failed:\n" + "\n".join(validator_errors))
        _planner_log_prompt(f"PLANNER REPAIR PROMPT (attempt {attempt_number + 1})", repair_prompt)
        if status_callback:
            status_callback("[SETUP] Planner output failed structural validation. Retrying planner with validator feedback.")
        messages.append(
            ChatCompletionAssistantMessageParam(
                role="assistant",
                content=result.model_dump_json(indent=2, exclude_none=True),
            )
        )
        messages.append(ChatCompletionUserMessageParam(role="user", content=repair_prompt))
        repair_attempts += 1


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
    generation_limit: int = CRITIC_LLM_GENERATION_LIMIT,
    status_callback: Callable[[str], None] | None = None,
    _usage_entries_out: list[GenerationLLMUsage] | None = None,
) -> InitialStateCritique:
    del status_callback
    if not planning_result.database_conditions and not planning_result.dependency_parameter_conditions:
        return InitialStateCritique(
            decision="pass",
            rationale="Planner emitted no initial database or dependency-parameter conditions.",
        )
    critic_prompt = build_initial_state_critic_prompt(
        domain_str=domain_str,
        planning_result=planning_result,
        initial_database=initial_database,
        dependency_parameters=dependency_parameters,
        allowed_dependency_parameter_keys=allowed_dependency_parameter_keys,
        deterministic_verifier_guidance=deterministic_verifier_guidance,
    )
    _planner_log_prompt("INITIAL STATE CRITIC PROMPT", critic_prompt)
    messages: list[ChatCompletionMessageParam] = [
        ChatCompletionSystemMessageParam(role="system", content=CRITIC_SYSTEM_PROMPT),
        ChatCompletionUserMessageParam(role="user", content=critic_prompt),
    ]
    critic_model = _capture_requested_model_context(
        critic_chatgpt_kwargs,
        client,
    )
    with _provider_evidence_phase("critic"):
        critique, usage = await async_call_llm(
            messages,
            InitialStateCritique,
            client,
            critic_chatgpt_kwargs,
            generation_limit,
        )
    if _usage_entries_out is not None:
        _usage_entries_out.append(_build_usage_entry(critic_model, usage))
    _planner_log("info", "Initial-state critic output:\n" + critique.model_dump_json(indent=2))
    return critique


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
    del critic_chatgpt_kwargs
    config = DOMAIN_PLANNER_ADAPTERS.get(domain_str, GENERIC_PLANNER_CONFIG)
    requirements = config.build_requirements(
        actions,
        action_task_perms,
        action_task_results,
        constr_action_results,
        list_sequence_prompt,
    )
    evidence = planner_evidence or PlannerEvidencePacket(domain=domain_str)
    if status_callback:
        status_callback("[SETUP] Waiting for planner.")
    planner_usage_entries: list[GenerationLLMUsage] = []
    planning_result = await async_generate_sequence_planning_result(
        domain_str=domain_str,
        actions=actions,
        action_task_results=action_task_results,
        constr_action_results=constr_action_results,
        requirements=requirements,
        evidence=evidence,
        client=client,
        planner_chatgpt_kwargs=planner_chatgpt_kwargs,
        planner_max_retries=planner_max_retries,
        status_callback=status_callback,
        _usage_entries_out=planner_usage_entries,
    )
    planning_result = _coerce_hotel_placeholder_identity_reject(domain_str, planning_result)
    validator_errors = validate_sequence_planning_result(planning_result)
    admitted = planning_result.decision != "reject" and not validator_errors
    if status_callback:
        if planning_result.decision == "reject":
            status_callback("[SETUP] Planner rejected the sequence.")
        elif validator_errors:
            status_callback("[SETUP] Planner exhausted structural retries.")
        else:
            status_callback("[SETUP] Planner admitted the sequence.")
    _planner_log(
        "info",
        "Planner admission decision:\n"
        + f"admitted={admitted}\n"
        + f"validator_errors={validator_errors}",
    )
    return BlueprintAdmissibilityDecision(
        admitted=admitted,
        planning_result=planning_result,
        validator_errors=validator_errors,
        usage_entries=planner_usage_entries,
    )
