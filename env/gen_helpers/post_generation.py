"""
Post-generation information needed for the task
"""


from env.helpers import is_container_like, modify_prompt
from env.gen_helpers.task_generation import async_call_llm, call_llm
from env.gen_helpers.user_known_redaction import RedactedField, validate_no_redacted_value_leaks

import logging
import re
from textwrap import dedent
from functools import partial
from typing import Any
from env.gen_helpers.chat_types import (
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)


"""post processing functions"""

def get_nested_values(data) -> list:
    """retrieves the leaves in a nested data structure, and returns a list of those values"""
    values = []
    if is_container_like(data):
        for ele in data:
            sub_data = data[ele] if isinstance(data, dict) else ele
            values.extend(get_nested_values(sub_data))
    else: values.append(data)
    return values

def verify_prompt_user_known(content:str, user_known:dict) -> tuple[bool, str]:
    """verification function to make sure the information of the user_known is in the generated natural language"""
    user_known_values = get_nested_values(user_known)
    found_user_known_values = []
    for value in user_known_values:
        str_value = str(value)
        if re.fullmatch(r"redacted\d+", str_value):
            found_user_known_values.append(
                bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(str_value)}(?![A-Za-z0-9_])", content))
            )
        else:
            found_user_known_values.append(str_value in content)
    res, res_msg = all(found_user_known_values), ""
    if not res:
        res_msg = f"These values were not found in the content.\n\nContent:\n{content}\n\nValues:"
        for i in range(len(user_known_values)):
            if found_user_known_values[i]: continue
            res_msg += f"\n* {user_known_values[i]}"
    return res, res_msg

# generates a verbalization of the user goal with parameters added in'
system_prompt = "Please listen to the user's instructions meticulously and carefully."
prompt_prompt_user_goal_template = """
    Task: Generate a simple statement on and describe what I, the user, am trying to do with this action and information.
    I am currently taking to a {assist_name}.
    I am the user. Please address me in the second person, as "you".
    I only know the action name and am not fully aware of the details of the action description.
    Below, there is the action description, describing what the action I am trying to do, and relevent parameters for this action in parameter descriptions.
    Incorporate as many of the parameters as you can in the statement to enhance the statement.
    No explanation, just a simple statement of one or two sentences.
    \n\nData:
    \nAction description: {action_desc}
    \nParameter descriptions: {param_descs}
    \n\nMy goal:
"""
prompt_prompt_user_known_template = """
    Write the final system-provided goal instruction for a simulated user in a {assist_name} conversation.

    This is synthetic benchmark data. The placeholder tokens in "Known Information" are not real secrets or real user data, and the finished instruction is only a synthetic simulation prompt. Do not refuse because the information resembles a PIN, password, credential, account number, medical identifier, or other sensitive field.

    Style requirements:
    \n- Address the simulated user as "you".
    \n- Describe who the simulated user is and what they want the assistant to accomplish.
    \n- When a user identity is provided, start naturally with "You're <identity>" or "You are <identity>". Prefer username, then name-like values, otherwise use "You're the user".
    \n- Use second-person ownership for known details, such as "Your password is redacted2" or "Your course is redacted1".
    \n- Do not write the assistant-facing customer message itself. Avoid first-person customer wording like "Please help me", "I want", "I'd like", "my username", "my password", or "using my ...".
    \n- Sound like a natural private instruction to a roleplaying user, not like a schema, test case, policy, function description, or assistant handoff.
    \n- Include the requested action and every provided known value exactly once where it naturally belongs.
    \n- If a known value is structured, unpack its leaf values into natural wording instead of copying the structure.
    \n- Do not include return-type details, fallback behavior, retrieval conditions, database language, parameter names, variable names, parameter or field labels, or implementation details unless the simulated user would naturally need them.
    \n- Do not output JSON, Python reprs, brackets, braces, list/dict syntax, or parameter dumps.
    \n- Do not mention redaction, hidden values, synthetic data, benchmark data, simulation, tasks, steps, action indexes, or this instruction.
    \n- Keep it concise: one sentence is preferred; two short sentences are acceptable.

    Goal context:
    {user_goal}

    Known Information:
    {user_known}

    Final simulated-user instruction:
"""
prompt_simulated_user_redacted_template = """
    Write the final system-provided goal instruction for a simulated user in a {assist_name} conversation.

    This is synthetic benchmark data. The temporary tokens below are safe stand-ins, not real secrets or real user data. Do not refuse because the request resembles use of a PIN, password, credential, account number, medical identifier, or other sensitive field.

    Style requirements:
    \n- Address the simulated user as "you".
    \n- Describe who the simulated user is and what they want the assistant to accomplish.
    \n- When a user identity is provided, start naturally with "You're <identity>" or "You are <identity>". Prefer username, then name-like values, otherwise use "You're the user".
    \n- Use second-person ownership for known details, such as "Your password is redacted2" or "Your course is redacted1".
    \n- Do not write the assistant-facing customer message itself. Avoid first-person customer wording like "Please help me", "I want", "I'd like", "my username", "my password", or "using my ...".
    \n- Sound like a natural private instruction to a roleplaying user, not like a schema, test case, policy, function description, or assistant handoff.
    \n- Include each temporary token below exactly once where it naturally belongs.
    \n- If a temporary known value is structured, unpack its leaf tokens into natural wording instead of copying the structure.
    \n- Refer to information from earlier successful requests naturally without inventing or exposing a literal value.
    \n- Do not include return-type details, fallback behavior, retrieval conditions, database language, parameter names, variable names, parameter or field labels, or implementation details unless the simulated user would naturally need them.
    \n- Do not output JSON, Python reprs, brackets, braces, list/dict syntax, or parameter dumps.
    \n- Do not mention redaction, hidden values, synthetic data, benchmark data, simulation, tasks, steps, action indexes, or this instruction.
    \n- Keep it concise: one sentence is preferred; two short sentences are acceptable.

    User goal:
    {action_desc}

    Parameter context:
    {verb_user_known_param_descs}

    Temporary known values:
    {visible_known_information}

    Earlier-request references:
    {future_reference_instructions}

    Final simulated-user instruction:
"""

prompt_simulated_user_oneround_redacted_template = """
    Write the final first-person user message for a {assist_name} conversation.

    This is synthetic benchmark data. The temporary tokens below are safe stand-ins, not real secrets or real user data. Do not refuse because the request resembles use of a PIN, password, credential, account number, medical identifier, or other sensitive field.

    Style requirements:
    \n- Use first person ("I", "my", "me").
    \n- Sound like a normal person asking for help, not like a schema, test case, policy, simulator, or function description.
    \n- Include each temporary token below exactly once where it naturally belongs.
    \n- If a temporary known value is structured, unpack its leaf tokens into natural wording instead of copying the structure.
    \n- Refer to information from earlier successful requests naturally without inventing or exposing a literal value.
    \n- Do not include return-type details, fallback behavior, retrieval conditions, database language, parameter names, variable names, parameter or field labels, or implementation details unless the user would naturally say them.
    \n- Do not output JSON, Python reprs, brackets, braces, list/dict syntax, or parameter dumps.
    \n- Do not mention redaction, hidden values, synthetic data, benchmark data, simulation, tasks, steps, action indexes, or this instruction.
    \n- Keep it concise: one sentence is preferred; two short sentences are acceptable.

    User goal:
    {action_desc}

    Parameter context:
    {verb_user_known_param_descs}

    Temporary known values:
    {visible_known_information}

    Earlier-request references:
    {future_reference_instructions}

    Final message:
"""


def _redacted_parameters(redacted_fields: list[RedactedField]) -> set[str]:
    return {field.parameter_name for field in redacted_fields}


def _visible_leaf_paths(value, path: str) -> list[tuple[str, object]]:
    if not is_container_like(value):
        return [(path, value)]
    if isinstance(value, dict):
        leaves = []
        for key, nested_value in value.items():
            nested_path = f"{path}.{key}" if path else str(key)
            leaves.extend(_visible_leaf_paths(nested_value, nested_path))
        return leaves
    iterable = sorted(value, key=lambda item: str(item)) if isinstance(value, set) else value
    leaves = []
    for index, nested_value in enumerate(iterable, start=1):
        nested_path = f"{path}[{index}]" if path else f"[{index}]"
        leaves.extend(_visible_leaf_paths(nested_value, nested_path))
    return leaves


def _value_type_label(value) -> str:
    if isinstance(value, dict):
        return "dictionary"
    if isinstance(value, list):
        return "list"
    if isinstance(value, tuple):
        return "tuple"
    if isinstance(value, set):
        return "set"
    return "value"


def _visible_leaf_path_values(user_known: dict, redacted_fields: list[RedactedField] | None = None) -> dict[str, object]:
    redacted_parameters = _redacted_parameters(redacted_fields or [])
    path_values = {}
    for key, value in user_known.items():
        if key in redacted_parameters:
            continue
        for path, leaf_value in _visible_leaf_paths(value, str(key)):
            path_values[path] = leaf_value
    return path_values


def _build_visible_known_information(
    user_known: dict,
    redacted_fields: list[RedactedField],
    first_person: bool,
) -> tuple[str, dict[str, str]]:
    redacted_parameters = _redacted_parameters(redacted_fields)
    visible_keys = [key for key in user_known if key not in redacted_parameters]
    path_values = _visible_leaf_path_values(user_known, redacted_fields)
    placeholders = {path: f"redacted{i}" for i, path in enumerate(path_values)}
    prefix = "This is what I know:" if first_person else "Known details for the simulated user:"
    owner = "My" if first_person else "The simulated user's"
    lines = [prefix]
    for key in visible_keys:
        leaves = _visible_leaf_paths(user_known[key], str(key))
        if len(leaves) == 1 and leaves[0][0] == str(key):
            lines.append(f'{owner} "{key}" is "{placeholders[str(key)]}".')
            continue
        leaf_descriptions = [f'{path} is "{placeholders[path]}"' for path, _ in leaves]
        if leaf_descriptions:
            lines.append(
                f'{owner} "{key}" is a {_value_type_label(user_known[key])} to unpack naturally: '
                + "; ".join(leaf_descriptions)
                + "."
            )
        else:
            lines.append(f'{owner} "{key}" is an empty {_value_type_label(user_known[key])}.')
    return "\n".join(lines), placeholders


def _format_source_inputs(source_inputs) -> str:
    if not source_inputs:
        return ""
    parts = [f"{key}={value}" for key, value in source_inputs.items()]
    return " To distinguish it, mention that the earlier request used " + ", ".join(parts) + "."


def _contains_redacted_value(value, redacted_fields: list[RedactedField]) -> bool:
    candidate_values = {str(leaf) for leaf in get_nested_values(value) if leaf is not None}
    redacted_values = {
        str(leaf)
        for field in redacted_fields
        for leaf in get_nested_values(field.raw_value)
        if leaf is not None
    }
    return bool(candidate_values & redacted_values)


def _build_future_reference_instructions(redacted_fields: list[RedactedField]) -> str:
    if not redacted_fields:
        return "- No extra references are needed."
    lines = []
    for field in redacted_fields:
        ordinal_label = getattr(field, "ordinal_label", None)
        object_label = field.object_label_with_ordinal if not ordinal_label else f"{ordinal_label} {field.object_label}"
        source_action = getattr(field, "source_action", field.issued_action_name).replace("_", " ")
        source_inputs = {
            key: value
            for key, value in getattr(field, "source_inputs", {}).items()
            if not _contains_redacted_value(value, redacted_fields)
        }
        lines.append(
            f"- For the needed {object_label}: refer to the {source_action} request earlier in the conversation."
            + _format_source_inputs(source_inputs)
        )
    return "\n".join(lines)


def _is_sentence_like_string(value: object) -> bool:
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    return bool(stripped and re.search(r"\s", stripped) and stripped.endswith((".", "?", "!")))


def _restore_visible_placeholders(content: str, user_known: dict, placeholders: dict[str, str]) -> str:
    if not placeholders:
        return content
    path_values = _visible_leaf_path_values(user_known)
    placeholder_to_value = {}
    for parameter, placeholder in placeholders.items():
        if parameter in path_values:
            placeholder_to_value[placeholder] = path_values[parameter]
        elif parameter in user_known:
            placeholder_to_value[placeholder] = user_known[parameter]
    if not placeholder_to_value:
        return content
    placeholder_pattern = "|".join(re.escape(placeholder) for placeholder in sorted(placeholder_to_value, key=len, reverse=True))
    token_pattern = re.compile(rf"(?<![A-Za-z0-9_])({placeholder_pattern})(?![A-Za-z0-9_])")

    def replace_match(match: re.Match) -> str:
        value = placeholder_to_value[match.group(1)]
        value_text = str(value)
        if not _is_sentence_like_string(value):
            return value_text
        is_quoted = (
            match.start() > 0
            and match.end() < len(content)
            and content[match.start() - 1] == '"'
            and content[match.end()] == '"'
        )
        return value_text if is_quoted else f'"{value_text}"'

    return token_pattern.sub(replace_match, content)


def _verify_redacted_prompt_user_known(
    content: str,
    redacted_fields: list[RedactedField],
    visible_placeholders: dict[str, str],
) -> tuple[bool, str]:
    valid, message = validate_no_redacted_value_leaks(content, redacted_fields)
    if not valid:
        return valid, message

    missing_placeholders = []
    duplicate_placeholders = []
    content_str = content if isinstance(content, str) else str(content)
    for parameter, placeholder in visible_placeholders.items():
        count = len(re.findall(rf"(?<![A-Za-z0-9_]){re.escape(placeholder)}(?![A-Za-z0-9_])", content_str))
        if count == 0:
            missing_placeholders.append(f"{parameter} ({placeholder})")
        elif count > 1:
            duplicate_placeholders.append(f"{parameter} ({placeholder}, {count} times)")

    if missing_placeholders or duplicate_placeholders:
        details = []
        if missing_placeholders:
            details.append("missing visible placeholder(s): " + ", ".join(missing_placeholders))
        if duplicate_placeholders:
            details.append("duplicate visible placeholder(s): " + ", ".join(duplicate_placeholders))
        return False, "; ".join(details)

    return True, "No redacted value leaks detected and all visible placeholders appear exactly once."


def _validate_restored_redacted_prompt(content: str, redacted_fields: list[RedactedField]) -> None:
    valid, message = validate_no_redacted_value_leaks(content, redacted_fields)
    if not valid:
        raise ValueError(message)


def generate_redacted_prompt_simulated_user(
    assist_name: str,
    action_desc: str,
    verb_user_known_param_descs: str,
    user_known: dict,
    redacted_fields: list[RedactedField],
    client: Any,
    chatgpt_kwargs: dict,
    generation_limit: int,
    logger: logging.Logger,
) -> tuple[str, list[Any]]:
    visible_known_information, visible_placeholders = _build_visible_known_information(
        user_known,
        redacted_fields,
        first_person=False,
    )
    prompt = modify_prompt(prompt_simulated_user_redacted_template).format(
        assist_name=assist_name,
        action_desc=action_desc,
        verb_user_known_param_descs=verb_user_known_param_descs,
        visible_known_information=visible_known_information,
        future_reference_instructions=_build_future_reference_instructions(redacted_fields),
    )
    messages: list[ChatCompletionMessageParam] = [
        ChatCompletionSystemMessageParam(role="system", content=dedent(system_prompt)),
        ChatCompletionUserMessageParam(role="user", content=prompt),
    ]
    prompt_user_known, usage = call_llm(
        messages,
        None,
        client,
        chatgpt_kwargs,
        generation_limit,
        logger,
        partial(
            _verify_redacted_prompt_user_known,
            redacted_fields=redacted_fields,
            visible_placeholders=visible_placeholders,
        ),
    )
    prompt_user_known = _restore_visible_placeholders(prompt_user_known, user_known, visible_placeholders)
    _validate_restored_redacted_prompt(prompt_user_known, redacted_fields)
    return prompt_user_known, [usage]


async def async_generate_redacted_prompt_simulated_user(
    assist_name: str,
    action_desc: str,
    verb_user_known_param_descs: str,
    user_known: dict,
    redacted_fields: list[RedactedField],
    client: Any,
    chatgpt_kwargs: dict,
    generation_limit: int,
    logger: logging.Logger,
) -> tuple[str, list[Any]]:
    visible_known_information, visible_placeholders = _build_visible_known_information(
        user_known,
        redacted_fields,
        first_person=False,
    )
    prompt = modify_prompt(prompt_simulated_user_redacted_template).format(
        assist_name=assist_name,
        action_desc=action_desc,
        verb_user_known_param_descs=verb_user_known_param_descs,
        visible_known_information=visible_known_information,
        future_reference_instructions=_build_future_reference_instructions(redacted_fields),
    )
    messages: list[ChatCompletionMessageParam] = [
        ChatCompletionSystemMessageParam(role="system", content=dedent(system_prompt)),
        ChatCompletionUserMessageParam(role="user", content=prompt),
    ]
    prompt_user_known, usage = await async_call_llm(
        messages,
        None,
        client,
        chatgpt_kwargs,
        generation_limit,
        logger,
        partial(
            _verify_redacted_prompt_user_known,
            redacted_fields=redacted_fields,
            visible_placeholders=visible_placeholders,
        ),
    )
    prompt_user_known = _restore_visible_placeholders(prompt_user_known, user_known, visible_placeholders)
    _validate_restored_redacted_prompt(prompt_user_known, redacted_fields)
    return prompt_user_known, [usage]


def generate_redacted_prompt_simulated_user_oneround(
    assist_name: str,
    action_desc: str,
    verb_user_known_param_descs: str,
    user_known: dict,
    redacted_fields: list[RedactedField],
    client: Any,
    chatgpt_kwargs: dict,
    generation_limit: int,
    logger: logging.Logger,
) -> tuple[str, list[Any]]:
    visible_known_information, visible_placeholders = _build_visible_known_information(
        user_known,
        redacted_fields,
        first_person=True,
    )
    prompt = modify_prompt(prompt_simulated_user_oneround_redacted_template).format(
        assist_name=assist_name,
        action_desc=action_desc,
        verb_user_known_param_descs=verb_user_known_param_descs,
        visible_known_information=visible_known_information,
        future_reference_instructions=_build_future_reference_instructions(redacted_fields),
    )
    messages: list[ChatCompletionMessageParam] = [
        ChatCompletionSystemMessageParam(role="system", content=dedent(system_prompt)),
        ChatCompletionUserMessageParam(role="user", content=prompt),
    ]
    prompt_user_known, usage = call_llm(
        messages,
        None,
        client,
        chatgpt_kwargs,
        generation_limit,
        logger,
        partial(
            _verify_redacted_prompt_user_known,
            redacted_fields=redacted_fields,
            visible_placeholders=visible_placeholders,
        ),
    )
    prompt_user_known = _restore_visible_placeholders(prompt_user_known, user_known, visible_placeholders)
    _validate_restored_redacted_prompt(prompt_user_known, redacted_fields)
    return prompt_user_known, [usage]


async def async_generate_redacted_prompt_simulated_user_oneround(
    assist_name: str,
    action_desc: str,
    verb_user_known_param_descs: str,
    user_known: dict,
    redacted_fields: list[RedactedField],
    client: Any,
    chatgpt_kwargs: dict,
    generation_limit: int,
    logger: logging.Logger,
) -> tuple[str, list[Any]]:
    visible_known_information, visible_placeholders = _build_visible_known_information(
        user_known,
        redacted_fields,
        first_person=True,
    )
    prompt = modify_prompt(prompt_simulated_user_oneround_redacted_template).format(
        assist_name=assist_name,
        action_desc=action_desc,
        verb_user_known_param_descs=verb_user_known_param_descs,
        visible_known_information=visible_known_information,
        future_reference_instructions=_build_future_reference_instructions(redacted_fields),
    )
    messages: list[ChatCompletionMessageParam] = [
        ChatCompletionSystemMessageParam(role="system", content=dedent(system_prompt)),
        ChatCompletionUserMessageParam(role="user", content=prompt),
    ]
    prompt_user_known, usage = await async_call_llm(
        messages,
        None,
        client,
        chatgpt_kwargs,
        generation_limit,
        logger,
        partial(
            _verify_redacted_prompt_user_known,
            redacted_fields=redacted_fields,
            visible_placeholders=visible_placeholders,
        ),
    )
    prompt_user_known = _restore_visible_placeholders(prompt_user_known, user_known, visible_placeholders)
    _validate_restored_redacted_prompt(prompt_user_known, redacted_fields)
    return prompt_user_known, [usage]


def generate_prompt_simulated_user(
    assist_name:str,
    action_desc:str,
    verb_user_known_param_descs:str,
    user_known:dict,
    client: Any,
    chatgpt_kwargs:dict,
    generation_limit:int,
    logger:logging.Logger,
) -> tuple[str, str, list[Any]]:
    """
    Generate the prompting for the user to represent the user goal action.
    Did not include the action name because this will inject the function name into the prompt.
    """
    # construct the prompt
    prompt_prompt_user_goal = modify_prompt(prompt_prompt_user_goal_template).format(
        assist_name=assist_name,
        action_desc=action_desc,
        param_descs=verb_user_known_param_descs
    )
    messages: list[ChatCompletionMessageParam] = [
        ChatCompletionSystemMessageParam(role="system", content=dedent(system_prompt)),
        ChatCompletionUserMessageParam(role="user", content=prompt_prompt_user_goal),
    ]
    prompt_user_goal, usage_prompt_user_goal = call_llm(messages, None, client, chatgpt_kwargs, generation_limit, logger)
    preprompt_user_known, user_known_placeholders = _build_visible_known_information(
        user_known,
        [],
        first_person=False,
    )
    prompt_prompt_user_known = modify_prompt(prompt_prompt_user_known_template).format(
        assist_name=assist_name,
        user_goal=prompt_user_goal,
        user_known=preprompt_user_known
    )
    messages: list[ChatCompletionMessageParam] = [
        ChatCompletionSystemMessageParam(role="system", content=dedent(system_prompt)),
        ChatCompletionUserMessageParam(role="user", content=prompt_prompt_user_known),
    ]
    prompt_user_known, usage_prompt_user_known = call_llm(
        messages,
        None,
        client,
        chatgpt_kwargs,
        generation_limit,
        logger,
        partial(verify_prompt_user_known, user_known=user_known_placeholders)
    )
    # substituting the "sensitive" information back into the generated content
    prompt_user_known = _restore_visible_placeholders(prompt_user_known, user_known, user_known_placeholders)
    return prompt_user_goal, prompt_user_known, [usage_prompt_user_goal, usage_prompt_user_known]


async def async_generate_prompt_simulated_user(
    assist_name:str,
    action_desc:str,
    verb_user_known_param_descs:str,
    user_known:dict,
    client: Any,
    chatgpt_kwargs:dict,
    generation_limit:int,
    logger:logging.Logger,
) -> tuple[str, str, list[Any]]:
    """
    Generate the prompting for the user to represent the user goal action.
    Did not include the action name because this will inject the function name into the prompt.
    """
    prompt_prompt_user_goal = modify_prompt(prompt_prompt_user_goal_template).format(
        assist_name=assist_name,
        action_desc=action_desc,
        param_descs=verb_user_known_param_descs
    )
    messages: list[ChatCompletionMessageParam] = [
        ChatCompletionSystemMessageParam(role="system", content=dedent(system_prompt)),
        ChatCompletionUserMessageParam(role="user", content=prompt_prompt_user_goal),
    ]
    prompt_user_goal, usage_prompt_user_goal = await async_call_llm(messages, None, client, chatgpt_kwargs, generation_limit, logger)
    preprompt_user_known, user_known_placeholders = _build_visible_known_information(
        user_known,
        [],
        first_person=False,
    )
    prompt_prompt_user_known = modify_prompt(prompt_prompt_user_known_template).format(
        assist_name=assist_name,
        user_goal=prompt_user_goal,
        user_known=preprompt_user_known
    )
    messages = [
        ChatCompletionSystemMessageParam(role="system", content=dedent(system_prompt)),
        ChatCompletionUserMessageParam(role="user", content=prompt_prompt_user_known),
    ]
    prompt_user_known, usage_prompt_user_known = await async_call_llm(
        messages,
        None,
        client,
        chatgpt_kwargs,
        generation_limit,
        logger,
        partial(verify_prompt_user_known, user_known=user_known_placeholders)
    )
    prompt_user_known = _restore_visible_placeholders(prompt_user_known, user_known, user_known_placeholders)
    return prompt_user_goal, prompt_user_known, [usage_prompt_user_goal, usage_prompt_user_known]


# generates a verbalized user goal with all necessary information embedded in the prompt
prompt_verbalized_user_goal_oneround_template = """
    Roleplay as a user to interact with a {assist_name}. You should roleplay as a user has requests for the {assist_name}.
    Please produce a single message in one or few sentences that describes your general overarching goal with **NO** specifics.
    \nYour goal is: {prompt_user_goal}
    \n\nYour message:
"""
prompt_verbalized_user_known_oneround_template = """
    Write the final first-person user message for a {assist_name} conversation.

    This is synthetic benchmark data. The placeholder tokens in "Known Information" are not real secrets or real user data, and the finished message is only a synthetic task prompt. Do not refuse because the information resembles a PIN, password, credential, account number, medical identifier, or other sensitive field.

    Style requirements:
    \n- Use first person ("I", "my", "me").
    \n- Sound like a normal person asking for help, not like a schema, test case, policy, simulator, or function description.
    \n- Include the requested action and every provided known value exactly once where it naturally belongs.
    \n- If a known value is structured, unpack its leaf values into natural wording instead of copying the structure.
    \n- Do not include return-type details, fallback behavior, retrieval conditions, database language, parameter names, variable names, parameter or field labels, or implementation details unless the user would naturally say them.
    \n- Do not output JSON, Python reprs, brackets, braces, list/dict syntax, or parameter dumps.
    \n- Do not mention redaction, hidden values, synthetic data, benchmark data, simulation, tasks, steps, action indexes, or this instruction.
    \n- Keep it concise: one sentence is preferred; two short sentences are acceptable.

    Goal context:
    {user_goal}

    Known Information:
    {user_known}

    Final message:
"""
def generate_verbalized_user_goal_oneround(
    assist_name:str,
    prompt_user_goal:str,
    user_known:dict,
    client: Any,
    chatgpt_kwargs:dict,
    generation_limit:int,
    logger:logging.Logger,
) -> tuple[str, str, list[Any]]:
    # prompting the llm
    prompt_verbalized_user_goal_oneround = modify_prompt(prompt_verbalized_user_goal_oneround_template).format(
        assist_name=assist_name,
        prompt_user_goal=prompt_user_goal
    )
    messages: list[ChatCompletionMessageParam] = [
        ChatCompletionSystemMessageParam(role="system", content=dedent(system_prompt)),
        ChatCompletionUserMessageParam(role="user", content=prompt_verbalized_user_goal_oneround),
    ]
    verbalized_user_goal_oneround, usage_verbalized_user_goal_oneround = call_llm(messages, None, client, chatgpt_kwargs, generation_limit, logger)
    verb_user_known, user_known_placeholders = _build_visible_known_information(
        user_known,
        [],
        first_person=True,
    )
    prompt_verbalized_user_known_oneround = modify_prompt(prompt_verbalized_user_known_oneround_template).format(
        assist_name=assist_name,
        user_goal=verbalized_user_goal_oneround,
        user_known=verb_user_known
    )
    messages: list[ChatCompletionMessageParam] = [
        ChatCompletionSystemMessageParam(role="system", content=dedent(system_prompt)),
        ChatCompletionUserMessageParam(role="user", content=prompt_verbalized_user_known_oneround),
    ]
    verbalized_user_known_oneround, usage_verbalized_user_known_oneround = call_llm(
        messages,
        None,
        client,
        chatgpt_kwargs,
        generation_limit,
        logger,
        partial(verify_prompt_user_known, user_known=user_known_placeholders)
    )
    # substituting the "sensitive" information back into the generated content
    verbalized_user_known_oneround = _restore_visible_placeholders(
        verbalized_user_known_oneround,
        user_known,
        user_known_placeholders,
    )
    # assemble the final message
    return verbalized_user_goal_oneround, verbalized_user_known_oneround, [usage_verbalized_user_goal_oneround, usage_verbalized_user_known_oneround]


async def async_generate_verbalized_user_goal_oneround(
    assist_name:str,
    prompt_user_goal:str,
    user_known:dict,
    client: Any,
    chatgpt_kwargs:dict,
    generation_limit:int,
    logger:logging.Logger,
) -> tuple[str, str, list[Any]]:
    prompt_verbalized_user_goal_oneround = modify_prompt(prompt_verbalized_user_goal_oneround_template).format(
        assist_name=assist_name,
        prompt_user_goal=prompt_user_goal
    )
    messages: list[ChatCompletionMessageParam] = [
        ChatCompletionSystemMessageParam(role="system", content=dedent(system_prompt)),
        ChatCompletionUserMessageParam(role="user", content=prompt_verbalized_user_goal_oneround),
    ]
    verbalized_user_goal_oneround, usage_verbalized_user_goal_oneround = await async_call_llm(
        messages,
        None,
        client,
        chatgpt_kwargs,
        generation_limit,
        logger,
    )
    verb_user_known, user_known_placeholders = _build_visible_known_information(
        user_known,
        [],
        first_person=True,
    )
    prompt_verbalized_user_known_oneround = modify_prompt(prompt_verbalized_user_known_oneround_template).format(
        assist_name=assist_name,
        user_goal=verbalized_user_goal_oneround,
        user_known=verb_user_known
    )
    messages = [
        ChatCompletionSystemMessageParam(role="system", content=dedent(system_prompt)),
        ChatCompletionUserMessageParam(role="user", content=prompt_verbalized_user_known_oneround),
    ]
    verbalized_user_known_oneround, usage_verbalized_user_known_oneround = await async_call_llm(
        messages,
        None,
        client,
        chatgpt_kwargs,
        generation_limit,
        logger,
        partial(verify_prompt_user_known, user_known=user_known_placeholders)
    )
    verbalized_user_known_oneround = _restore_visible_placeholders(
        verbalized_user_known_oneround,
        user_known,
        user_known_placeholders,
    )
    return verbalized_user_goal_oneround, verbalized_user_known_oneround, [usage_verbalized_user_goal_oneround, usage_verbalized_user_known_oneround]
