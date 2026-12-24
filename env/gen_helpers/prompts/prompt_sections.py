"""Prompt section builders for task generation."""

import json
import re
from typing import Optional

from env.helpers import modify_prompt


database_prompt_template_first = """
    Change the initial database as necessary, leaving the rest of the data untouched if they are not relevant.
    You must not, do not, and can not change the initial database python dictionary keys, only the values.
    You must return the complete updated database, except for the modified parameters.
    \nHere is descriptions of the database fields:
    \n{database_descs_str}
    \nHere is an example initial existing database:
    \n{database_str}
    \nDo not modify parameter values from the database unless absolutely necessary due to constraints.
"""
database_prompt_template_next = """
    Here is descriptions of the database fields:
    \n{database_descs_str}
    \nHere is the initial state of the database:
    \n{database_str}
"""
def get_database_prompt(database:dict, database_descs:dict, first_task:bool=False, indent_amount:int=2)->str:
    database_prompt_template = database_prompt_template_first if first_task else database_prompt_template_next
    database_str = json.dumps(database, indent=indent_amount)
    database_descs_str = json.dumps(database_descs, indent=indent_amount)
    database_prompt = modify_prompt(database_prompt_template).format(database_str=database_str, database_descs_str=database_descs_str) 
    return database_prompt

dep_params_prompt_template_first = """
    Modify the dependency parameter values as needed. You must not change the dependency parameter python dictionary keys, only the values.
    \nThe key(s) are listed:
    \n{dep_params_descs}
    \nAn example dependency parameter is shown:
    \n{dep_params_str}
"""
dep_params_prompt_template_next = """
    The dependency parameter key(s) are listed:
    \n{dep_params_descs}
    \nThe dependency parameter is shown:
    \n{dep_params_str}
"""
def get_dep_params_prompt(dep_params:dict, dep_params_descs:str, first_task:bool=False, indent_amount:int=2)->str:
    dep_params_prompt_template = dep_params_prompt_template_first if first_task else dep_params_prompt_template_next
    dep_params_str = json.dumps(dep_params, indent=indent_amount)
    dep_params_prompt = modify_prompt(dep_params_prompt_template).format(dep_params_str=dep_params_str, dep_params_descs=dep_params_descs) 
    return dep_params_prompt

user_known_prompt_template_first = """
    Generate the user known parameter values. Here are the parameter descriptions: {verb_user_param_descs}.
    \nThese are the user known values you need to generate with their respective types: {verb_user_param_strs_with_type}.
    \nPlease generate each user known parameter in the order that it is shown.
    If a user parameter is unknown to the user or the user knows the wrong or incorrect word or phrase,
    please put "UNKNOWN_PLACEHOLDER" in its place.
    \nReturn the generated user-known dictionary in the top-level field "user_known_str".
    \n"user_known_str" must be a JSON string whose contents are exactly the generated user-known dictionary.
    \nDo not use alternate field names such as "user_known", "user_known_values", or "user_known_parameters".
    \nExample:
    \n"user_known_str": "{{\"username\":\"mario\"}}"
"""
user_known_prompt_template_next = """
    Here are the past user known parameters and the actions that these parameters are for:
    \n{list_past_user_known_str}
    \nYour goal is to generate the following user known parameter values as described.
    Some user known values can be new for this new user known, such as a new transfer amount of money, or a new book.
    However, other user known values must be consistent with past values, such as username, or identification.
    Use your best judgement based on the descriptions for each user known parameter and the description of the action
    that the parameters are used for to determine if the value should be the same or not as past values if there are past values.
    \nGenerate the following user known parameter values as described, basing your generation on the previous user known values.
    \nHere are the parameter descriptions: {verb_user_param_descs}.
    \nThese are the user known values you need to generate with their respective types: {verb_user_param_strs_with_type}.
    \nPlease generate each user known parameter in the order that it is shown.
    If a user parameter is unknown to the user or the user knows the wrong or incorrect word or phrase,
    please put "UNKNOWN_PLACEHOLDER" in its place.
    \nReturn the generated user-known dictionary in the top-level field "user_known_str".
    \n"user_known_str" must be a JSON string whose contents are exactly the generated user-known dictionary.
    \nDo not use alternate field names such as "user_known", "user_known_values", or "user_known_parameters".
    \nExample:
    \n"user_known_str": "{{\"username\":\"mario\"}}"
"""
def get_user_known_prompt(
    verb_user_param_strs_with_type:str,
    verb_user_param_descs:str,
    list_user_known:list[dict],
    list_action_and_action_desc:list[str]
)->str:
    user_known_prompt_template = user_known_prompt_template_first if not list_user_known else user_known_prompt_template_next
    user_known_prompt_template_kwargs = {
        "verb_user_param_strs_with_type": verb_user_param_strs_with_type,
        "verb_user_param_descs": verb_user_param_descs,
    }
    if list_user_known:
        list_past_user_known_str = ""
        for i in range(len(list_user_known)):
            list_past_user_known_str += f"{list_action_and_action_desc[i]}\n{json.dumps(list_user_known[i], indent=2)}\n"
        user_known_prompt_template_kwargs["list_past_user_known_str"] = list_past_user_known_str
    return modify_prompt(user_known_prompt_template).format(**user_known_prompt_template_kwargs)


prompt_inter_task_template = """
    {ip}. **This information could be very important.**
    These are past examples and constraint explanations of why the generation
    of the data failed should help with the {dtg} generation.
    \n{fcde}
"""
def modify_prompt_inter_task(prompt_task:str, instr_pos:int, first_task_in_sequence:int, future_constraint_deadlock_explanation:str)->str:
    """Modifies the prompt such that inter task generation can be more successful."""
    datastructures_to_generate = "initial database, dependency parameters, and user known" if first_task_in_sequence else "user known"
    prompt_inter_task_template_kwargs = {
        "ip": instr_pos,
        "dtg": datastructures_to_generate,
        "fcde": future_constraint_deadlock_explanation,
    }
    inter_task_prompt = modify_prompt(prompt_inter_task_template).format(**prompt_inter_task_template_kwargs)
    return prompt_task + "\n\n" + inter_task_prompt

state_filter_constr_template = """
    {ip}. Please generate the initial database and dependency parameters given these conditions:{tsc}
"""
user_known_filter_constr_template = """
    {ip}. Please generate the user-known parameter values given these conditions:{ukc}
"""
def modify_prompt_sequence_constr(
    prompt_task:str,
    instr_pos:int,
    list_state_prompt:list[str],
    list_user_known_prompt:Optional[list[str]]=None
)->str:
    """Modifies the prompt with separated state and user-known filter guidance."""
    list_user_known_prompt = list_user_known_prompt or []
    prompt_parts = [prompt_task]
    next_instr_pos = instr_pos
    if list_state_prompt:
        task_sequence_constrs = ''.join([f"\n* {sequence_prompt}" for sequence_prompt in list_state_prompt])
        state_constr_prompt = modify_prompt(state_filter_constr_template).format(
            ip=next_instr_pos,
            tsc=task_sequence_constrs,
        )
        prompt_parts.append(state_constr_prompt)
        next_instr_pos += 1
    if list_user_known_prompt:
        user_known_constrs = ''.join([f"\n* {user_known_prompt}" for user_known_prompt in list_user_known_prompt])
        user_known_constr_prompt = modify_prompt(user_known_filter_constr_template).format(
            ip=next_instr_pos,
            ukc=user_known_constrs,
        )
        prompt_parts.append(user_known_constr_prompt)
    return "\n\n".join(prompt_parts)


progressive_suffix_requirement_template = """
    {ip}. [IMPORTANT] Requirement that must still hold after this action:
    \n{requirements}
"""
def rewrite_sequence_prompt_for_post_action_state(sequence_prompt: str) -> str:
    """Rewrite initial-database phrasing so it refers to the current post-action state."""
    rewritten = re.sub(
        r"\binitial [A-Za-z_ ]*database\b",
        "current post-action database state",
        sequence_prompt,
        count=1,
    )
    return rewritten


def modify_prompt_progressive_suffix_requirement(
    prompt_task: str,
    instr_pos: int,
    list_requirement_prompts: list[str],
) -> str:
    """Append the progressive suffix requirement block to the current prompt."""
    requirements = "\n".join(f"- {prompt}" for prompt in list_requirement_prompts)
    progressive_suffix_prompt = modify_prompt(progressive_suffix_requirement_template).format(
        ip=instr_pos,
        requirements=requirements,
    )
    return prompt_task + "\n\n" + progressive_suffix_prompt
