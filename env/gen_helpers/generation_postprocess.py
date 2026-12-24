import inspect
import json
import logging
from typing import Any, Callable, Optional, cast

from env.gen_helpers.post_generation import (
    async_generate_prompt_simulated_user,
    async_generate_redacted_prompt_simulated_user,
    async_generate_redacted_prompt_simulated_user_oneround,
    async_generate_verbalized_user_goal_oneround,
)
from env.gen_helpers.task_permutation import get_generation_facing_task_perm
from env.gen_helpers.task_generation import dfsgather_params_task
from env.gen_helpers.user_known_redaction import (
    ISSUED_VALUE_SPECS,
    ActionRedactionPlan,
    ActionReturnRecord,
    build_user_known_redaction_plan_from_action_results,
)
from env.helpers import get_dict_str
from env.helpers.types import Dep


async def _maybe_await(value):
    if inspect.isawaitable(value):
        return await value
    return value


def build_action_descriptions(
    *,
    actions: list[str],
    action_task_results: list[int],
    constr_action_results: list[int],
    action_descriptions: dict[str, str],
    action_return_descriptions: dict[str, str],
    positive_constraint_descriptions: dict[str, str],
    strip_descriptions: bool = False,
) -> list[str]:
    list_action_desc: list[str] = []
    for i, action in enumerate(actions):
        action_task_result = bool(action_task_results[i])
        constr_action_result = bool(action_task_results[i] if constr_action_results[i] < 0 else constr_action_results[i])
        dep_action_result_match = action_task_result == constr_action_result
        action_head = action_descriptions[action] if action in action_descriptions else action
        action_tail = (
            action_return_descriptions[action]
            if dep_action_result_match and action in action_return_descriptions
            else positive_constraint_descriptions[action]
            if action in positive_constraint_descriptions
            else ""
        )
        action_desc = f"{action_head} {action_tail}"
        list_action_desc.append(action_desc.strip() if strip_descriptions else action_desc)
    return list_action_desc


def build_user_known_parameter_descriptions(
    *,
    actions: list[str],
    action_task_perms: list[dict[tuple, int]],
    action_parameters: dict[str, set[str]],
    action_parameter_descriptions: dict[str, str | list[str]],
    action_dependencies_permutation_full: dict[str, Dep],
    action_parameter_user_known_names: set[str] | None,
    strict_parameter_descriptions: bool = True,
) -> list[str]:
    list_verb_user_known_param_descs: list[str] = []
    for action, action_task_perm in zip(actions, action_task_perms):
        generation_action_task_perm = (
            get_generation_facing_task_perm(action_dependencies_permutation_full[action], action_task_perm)
            if action in action_dependencies_permutation_full
            else action_task_perm
        )
        action_params = set(action_parameters[action]) if action in action_parameters else set()
        if action_parameter_user_known_names and action in action_parameter_user_known_names:
            action_params -= set(action_parameter_user_known_names)
        user_params = action_params | dfsgather_params_task(generation_action_task_perm)
        user_param_descs = {}
        for param in user_params:
            if param not in action_parameter_descriptions:
                if strict_parameter_descriptions:
                    raise KeyError(param)
                continue
            param_desc = action_parameter_descriptions[param]
            user_param_descs[param] = param_desc if isinstance(param_desc, str) else f"[{'] or ['.join(param_desc)}]"
        verb_user_known_param_descs = (
            f"Here are the user known parameters and their descriptions: {str(user_param_descs)}"
            if user_param_descs else "There are no parameter descriptions"
        )
        list_verb_user_known_param_descs.append(verb_user_known_param_descs)
    return list_verb_user_known_param_descs


async def async_generate_and_emit_post_generation_info(
    *,
    actions: list[str],
    list_action_desc: list[str],
    list_verb_user_known_param_descs: list[str],
    list_user_known: list[dict],
    assist_name: str,
    client: Any,
    chatgpt_kwargs: dict,
    generation_limit_task: int,
    logger: logging.Logger,
    compact_status_writer: Optional[Callable[[str], None]] = None,
    domain_str: str,
    action_return_records: list[ActionReturnRecord] | None = None,
    prompt_simulated_user_generator: Callable[..., Any] | None = None,
    verbalized_user_goal_oneround_generator: Callable[..., Any] | None = None,
    redacted_prompt_simulated_user_generator: Callable[..., Any] | None = None,
    redacted_prompt_simulated_user_oneround_generator: Callable[..., Any] | None = None,
    redaction_plan_builder: Callable[..., Any] | None = None,
) -> tuple[list[dict[str, Any]], list[Any], list[dict[str, Any]]]:
    if prompt_simulated_user_generator is None:
        prompt_simulated_user_generator = async_generate_prompt_simulated_user
    if verbalized_user_goal_oneround_generator is None:
        verbalized_user_goal_oneround_generator = async_generate_verbalized_user_goal_oneround
    if redacted_prompt_simulated_user_generator is None:
        redacted_prompt_simulated_user_generator = async_generate_redacted_prompt_simulated_user
    if redacted_prompt_simulated_user_oneround_generator is None:
        redacted_prompt_simulated_user_oneround_generator = async_generate_redacted_prompt_simulated_user_oneround
    if redaction_plan_builder is None:
        redaction_plan_builder = build_user_known_redaction_plan_from_action_results

    usage_multi_task_generation: list[Any] = []
    list_post_generation_info: list[dict[str, Any]] = []
    list_redaction_plan_info: list[dict[str, Any]] = []
    issued_value_lookup: dict[tuple[int, str, str, str], Any] = {}
    redaction_plan = None
    has_issued_value_specs = any(spec_domain == domain_str for spec_domain, _action in ISSUED_VALUE_SPECS)
    if has_issued_value_specs:
        redaction_plan = redaction_plan_builder(
            domain_str=domain_str,
            actions=actions,
            list_user_known=list_user_known,
            action_return_records=action_return_records or [],
        )

    if redaction_plan is not None:
        for action_plan in redaction_plan.action_plans:
            for issued_value in action_plan.issued_values:
                issued_value_lookup[
                    (
                        issued_value.action_index,
                        issued_value.action_name,
                        issued_value.normalized_value,
                        issued_value.spec.object_label,
                    )
                ] = issued_value

    for i, action in enumerate(actions):
        user_known = list_user_known[i]
        action_redaction_plan = (
            redaction_plan.for_action(i)
            if redaction_plan is not None
            else ActionRedactionPlan(
                action_index=i,
                action_name=action,
                redacted_fields=[],
                issued_values=[],
            )
        ) or ActionRedactionPlan(
            action_index=i,
            action_name=action,
            redacted_fields=[],
            issued_values=[],
        )

        serialized_fields: list[dict[str, Any]] = []
        for redacted_field in action_redaction_plan.redacted_fields:
            ordinal_label = None
            object_label_with_ordinal = redacted_field.object_label_with_ordinal.strip()
            if (
                object_label_with_ordinal
                and object_label_with_ordinal != redacted_field.object_label
                and object_label_with_ordinal.endswith(redacted_field.object_label)
            ):
                ordinal_label = object_label_with_ordinal[: -len(redacted_field.object_label)].strip() or None
            source_issued_value = issued_value_lookup.get(
                (
                    redacted_field.issued_action_index,
                    redacted_field.issued_action_name,
                    redacted_field.normalized_value,
                    redacted_field.object_label,
                )
            )
            serialized_fields.append(
                {
                    "parameter": redacted_field.parameter_name,
                    "object_label": redacted_field.object_label,
                    "source_action": redacted_field.issued_action_name,
                    "source_action_index": redacted_field.issued_action_index,
                    "source_input_parameters": sorted(
                        list((source_issued_value.source_inputs if source_issued_value else {}).keys())
                    ),
                    "ordinal_label": ordinal_label,
                }
            )
        list_redaction_plan_info.append(
            {
                "action_index": i,
                "action": action,
                "fields": serialized_fields,
            }
        )

        if action_redaction_plan.redacted_fields:
            prompt_user_known, list_usage_psu = await _maybe_await(redacted_prompt_simulated_user_generator(
                assist_name,
                list_action_desc[i],
                list_verb_user_known_param_descs[i],
                user_known,
                action_redaction_plan.redacted_fields,
                client,
                chatgpt_kwargs,
                generation_limit_task,
                logger,
            ))
            usage_multi_task_generation.extend(cast(list[Any], list_usage_psu))
            verbalized_user_known_oneround, list_usage_vugo = await _maybe_await(redacted_prompt_simulated_user_oneround_generator(
                assist_name,
                list_action_desc[i],
                list_verb_user_known_param_descs[i],
                user_known,
                action_redaction_plan.redacted_fields,
                client,
                chatgpt_kwargs,
                generation_limit_task,
                logger,
            ))
            usage_multi_task_generation.extend(cast(list[Any], list_usage_vugo))
            post_generation_info = {
                "prompt_simulated_user": prompt_user_known,
                "prompt_simulated_user_oneround": verbalized_user_known_oneround,
            }
        else:
            prompt_user_goal, prompt_user_known, list_usage_psu = await _maybe_await(prompt_simulated_user_generator(
                assist_name,
                list_action_desc[i],
                list_verb_user_known_param_descs[i],
                user_known,
                client,
                chatgpt_kwargs,
                generation_limit_task,
                logger,
            ))
            usage_multi_task_generation.extend(cast(list[Any], list_usage_psu))
            _verbalized_user_goal_oneround, verbalized_user_known_oneround, list_usage_vugo = await _maybe_await(verbalized_user_goal_oneround_generator(
                assist_name,
                prompt_user_goal,
                user_known,
                client,
                chatgpt_kwargs,
                generation_limit_task,
                logger,
            ))
            usage_multi_task_generation.extend(cast(list[Any], list_usage_vugo))
            post_generation_info = {
                "prompt_simulated_user": prompt_user_known,
                "prompt_simulated_user_oneround": verbalized_user_known_oneround,
            }
        list_post_generation_info.append(post_generation_info)
        logger.info("Post-generation information:\n" + get_dict_str(post_generation_info))
        if compact_status_writer is not None:
            compact_status_writer(action)

    return list_post_generation_info, usage_multi_task_generation, list_redaction_plan_info
