from __future__ import annotations

import json
import logging
from textwrap import dedent
from typing import Any, Optional, cast

from env.gen_helpers.chat_types import (
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

from env.gen_helpers.generation_logging import _log_generation_prompt
from env.gen_helpers.planner.generation_prompts import build_idgp_prompt
from env.gen_helpers.planner.types import PlannerEvidencePacket, SequencePlanningResult
from env.gen_helpers.prompts.task_prompts import system_prompt
from env.gen_helpers.task_generation import BlueprintInitialState, async_call_llm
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
    logger = get_logger()
    (
        _action_parameters,
        _action_parameter_types,
        example_database,
        example_database_descriptions,
        example_dep_params,
        _set_state_tracker_constr_str,
    ) = prompting_constructed_info
    prompt = build_idgp_prompt(
        planning_result=planning_result,
        planner_evidence=planner_evidence,
        actions=actions,
        sequence_requirements=list_sequence_prompt,
        example_database=example_database,
        example_database_descriptions=example_database_descriptions,
        example_dep_params=example_dep_params,
        indent_amount=indent_amount,
        generation_guidance_prompts=generation_guidance_prompts,
    )
    _log_generation_prompt(logger, "INITIAL DATABASE GENERATION PROMPT", prompt)
    messages: list[ChatCompletionMessageParam] = [
        ChatCompletionSystemMessageParam(role="system", content=dedent(system_prompt)),
        ChatCompletionUserMessageParam(role="user", content=prompt),
    ]
    initial_state, usage = await async_call_llm(
        messages,
        BlueprintInitialState,
        client,
        chatgpt_kwargs,
        generation_limit,
    )
    initial_database = json.loads(initial_state.initial_database_str)
    dependency_parameters = json.loads(initial_state.dependency_parameters_str)
    log_file_only_message(
        logger,
        "Response:\n"
        + "initial_database:\n"
        + json.dumps(initial_database, indent=indent_amount)
        + "\n"
        + "dependency_parameters:\n"
        + json.dumps(dependency_parameters, indent=indent_amount),
        level=logging.INFO,
    )
    return (
        initial_database,
        dependency_parameters,
        usage,
    )
