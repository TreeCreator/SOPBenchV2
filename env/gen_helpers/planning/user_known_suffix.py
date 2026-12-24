from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from textwrap import dedent
from typing import Any, Optional

from env.gen_helpers.chat_types import (
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

from env.gen_helpers.generation_logging import _log_generation_prompt
from env.gen_helpers.planner.generation_prompts import build_iugp_prompt, build_it_ugp_prompt
from env.gen_helpers.planner.types import PlannerEvidencePacket, SequencePlanningResult
from env.gen_helpers.prompts.task_prompts import system_prompt
from env.gen_helpers.task_generation import UserKnownSequenceDraft, async_call_llm, dfsgather_params_task
from env.gen_helpers.task_permutation import get_generation_facing_task_perm
from env.helpers.types import Dep
from env.misc_helpers.logs_and_metrics import get_logger, log_file_only_message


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
    logger = get_logger()
    span_end = len(actions) if end_index_exclusive is None else min(end_index_exclusive, len(actions))
    if start_index >= span_end:
        return [], []
    retry_requirement_prompts = retry_requirement_prompts or []
    use_iterative_prompt = is_regeneration or bool(accepted_user_known_prefix)
    prompt = build_it_ugp_prompt(
        planning_result=planning_result,
        planner_evidence=planner_evidence,
        start_index=start_index,
        end_index_exclusive=span_end,
        actions=actions,
        current_database=current_database,
        dep_params=dep_params,
        accepted_user_known_prefix=accepted_user_known_prefix,
        step_user_known_contracts=step_user_known_contracts,
        retry_requirement_prompts=retry_requirement_prompts,
        indent_amount=indent_amount,
    ) if use_iterative_prompt else build_iugp_prompt(
        planning_result=planning_result,
        planner_evidence=planner_evidence,
        start_index=start_index,
        end_index_exclusive=span_end,
        actions=actions,
        current_database=current_database,
        dep_params=dep_params,
        step_user_known_contracts=step_user_known_contracts,
        indent_amount=indent_amount,
    )
    prompt_label = (
        "ITERATIVE USER-KNOWNS GENERATION PROMPT"
        if use_iterative_prompt
        else "INITIAL USER-KNOWNS GENERATION PROMPT"
    )
    _log_generation_prompt(logger, prompt_label, prompt)
    messages: list[ChatCompletionMessageParam] = [
        ChatCompletionSystemMessageParam(role="system", content=dedent(system_prompt)),
        ChatCompletionUserMessageParam(role="user", content=prompt),
    ]
    draft, usage = await async_call_llm(
        messages,
        UserKnownSequenceDraft,
        client,
        chatgpt_kwargs,
        generation_limit,
    )
    user_known_list = json.loads(draft.user_known_list_str)
    log_file_only_message(
        logger,
        "Response:\n"
        + "user_known_list:\n"
        + json.dumps(user_known_list, indent=indent_amount),
        level=logging.INFO,
    )
    return user_known_list, [usage]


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
    (
        _assist_name,
        _assist_instr,
        _ad,
        _ar,
        _pcd,
        _ncd,
        apunn,
        _gea,
        apd,
    ) = prompting_static_info
    (
        action_parameters,
        action_parameter_types,
        _example_database,
        _example_database_descriptions,
        _example_dep_params,
        _set_state_tracker_constr_str,
    ) = prompting_constructed_info

    contracts: list[dict[str, Any]] = []
    for action_index in range(start_index, len(actions)):
        action = actions[action_index]
        action_task_perm = action_task_perms[action_index]
        if action_dependency_trees is not None and action in action_dependency_trees:
            action_task_perm = get_generation_facing_task_perm(
                action_dependency_trees[action],
                action_task_perm,
            )
        action_params = set(action_parameters[action]) if action in action_parameters else set()
        if apunn and action in apunn:
            action_params -= set(apunn)
        user_params = action_params | dfsgather_params_task(action_task_perm)
        parameters: list[dict[str, Any]] = []
        for param in sorted(user_params):
            param_types = action_parameter_types.get(param, [])
            if isinstance(param_types, str):
                param_types = [param_types]
            param_desc = apd.get(param, "No description provided.")
            if not isinstance(param_desc, str):
                param_desc = f"[{'] or ['.join(param_desc)}]"
            accepted_prefix_values: list[Any] = []
            for accepted_user_known in accepted_user_known_prefix:
                if param not in accepted_user_known:
                    continue
                value = accepted_user_known[param]
                if value not in accepted_prefix_values:
                    accepted_prefix_values.append(value)
            parameters.append(
                {
                    "name": param,
                    "types": list(param_types),
                    "description": param_desc,
                    "accepted_prefix_values": accepted_prefix_values,
                }
            )
        contracts.append(
            {
                "action": action,
                "exact_keys": sorted(user_params),
                "parameters": parameters,
            }
        )
    return contracts
