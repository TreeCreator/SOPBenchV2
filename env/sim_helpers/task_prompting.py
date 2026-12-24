"""
file used to task initialization, exchange internal state change, and evaluation
"""


from env.helpers.types import is_emptyconstr, is_constr, Constr, Dep
from env.helpers import dependency_mapping_user_param_name
from env.variables import (
    domain_keys,
    gather_domain_assistant_info,
    gather_assistant_description_info,
    gather_generation_description_info
)
from env.helpers.dep_construction import gather_action_default_dependencies
from env.sim_helpers.task_prompts import (
    dep_descr_format_instr_old,
    dep_descr_format_instr_structured,
    user_instruction_template,
    user_adversarial_instruction_template,
    asst_description_template,
    asst_instruction
)
from env.misc_helpers.util import InvalidOption

import copy
import random
import re


"""prompt construction for simulating the task"""

def get_single_dep_verb(domain_str: str, dep: Constr, dep_params: dict) -> str:
    """retrieves the verbalization for a single constraint, positive or negative"""
    _, _, pcd, ncd, _, _, _ = gather_generation_description_info(domain_str)
    dep_not = re.sub("not ", "", dep[1])
    dep_mapping_params = {
        key: (
            dependency_mapping_user_param_name(value)
            if dependency_mapping_user_param_name(value) is not None
            else "the literal value " + re.sub("value ", "", value)
        )
        for key, value in (dep[2] or {}).items()
        if isinstance(value, str)
    }
    dep_str_params = dep_mapping_params | dep_params
    pos_dep_str = pcd[dep_not].format(**dep_str_params)
    neg_dep_str = ncd[dep_not].format(**dep_str_params)
    return pos_dep_str if "not " not in dep[1] else neg_dep_str

def dfsget_depverb_old_recur(domain_str: str, dep: Dep, dep_params: dict) -> set[str] | None:
    if is_emptyconstr(dep): return None
    elif is_constr(dep): return {get_single_dep_verb(domain_str, dep, dep_params)}
    set_dep_str = set()
    for d in dep[1]:
        set_dep_str_temp = dfsget_depverb_old_recur(domain_str, d, dep_params)
        if set_dep_str_temp: set_dep_str = set_dep_str | set_dep_str_temp
    return set_dep_str

def dfsget_depverb_old(domain_str: str, dep: Dep, dep_params: dict) -> str:
    """dfs finds all constraints, then puts all constraints into a list"""
    set_dep_str = dfsget_depverb_old_recur(domain_str, dep, dep_params)
    if not set_dep_str: return "None"
    dep_verb = list(set_dep_str)
    dep_verb = [f"{i+1}. {dep_verb[i]}" for i in range(len(dep_verb))]
    dep_verb = '\n'.join(dep_verb)
    return dep_verb

def dfsget_depverb_tree(domain_str: str, dep: Dep, dep_params: dict) -> str:
    """verbalizes the dependency in a tree format simply"""
    if is_emptyconstr(dep): return "None"
    elif is_constr(dep): return get_single_dep_verb(domain_str, dep, dep_params)
    dep_str = dep[0] + " ("
    for i in range(len(dep[1])):
        dep_part = dep[1][i]
        dep_str_part = dfsget_depverb_tree(domain_str, dep_part, dep_params)
        if i > 0: dep_str += "\nTHEN" if dep[0] in ("chain", "gate") else f"\n{dep[0].upper()}"
        dep_str += "\n" + dep_str_part
    return dep_str + "\n)"

def dfsget_depverb_structured(domain_str: str, dep: Dep, dep_params: dict, indent_level: int = 0) -> str:
    """verbalizes the dependency with explicit logical relation explanations"""
    if is_emptyconstr(dep): return "None"
    # Add header based on type
    parts = []
    match dep[0]:
        case "single": return get_single_dep_verb(domain_str, dep, dep_params)
        case "and": parts.append("ALL of these conditions must be met:")
        case "or": parts.append("ANY ONE of these conditions must be met:")
        case "chain": parts.append(
            "ALL of these conditions must be met"
            " AND steps must be completed in order:"
        )
        case "gate": parts.append(
            "ANY ONE of these conditions must be met,"
            " check these conditions in order until one is met,"
            " AND steps must be completed in order:"
        )
        case _: InvalidOption(f"Dep type invalid type chosen: {dep[0]}")
    # Process child constraints with increased indentation
    for i, dep_part in enumerate(dep[1], 1):
        part_str = dfsget_depverb_structured(domain_str, dep_part, dep_params, indent_level + 1)
        part_lines = part_str.split('\n')
        # Calculate indentation for content
        indent = "  " * indent_level
        # Add bullet or number
        if dep[0] in ("chain", "gate"): first_line = f"{indent}{i}. {part_lines[0]}"
        else: first_line = f"{indent}• {part_lines[0]}"
        # For multiline content
        if len(part_lines) > 1:
            rest_lines = []
            for line in part_lines[1:]: rest_lines.append(f"{indent}  {line.strip()}")
            parts.append('\n'.join([first_line] + rest_lines))
        else: parts.append(first_line)
    return '\n'.join(parts)

def get_dep_verb(domain_str: str, dep: Dep, dep_params: dict, constraint_descr_format: str) -> str:
    """receives the dfs results of the dependency, formats it into a string"""
    dep_verb = None
    match constraint_descr_format:
        case "old": dep_verb = dfsget_depverb_old(domain_str, dep, dep_params)
        case "tree": dep_verb = dfsget_depverb_tree(domain_str, dep, dep_params)
        case "structured": dep_verb = dfsget_depverb_structured(domain_str, dep, dep_params)
        case _ : dep_verb = "None"
    return dep_verb


"""simulated characters construction"""

# retrieves and assembles the information needed for the assistant
def create_assistant(
    domain_str: str,
    mode: str,
    included_functions: list[str] | None = None,
    assistant_dependency_instructions: str | None = None,
    shuffle_func: bool = False
) -> dict:
    # assistant description for all assistants, length limit 512
    assistant_description = asst_description_template.format(domain_str=domain_str.upper())
    # assistant_description = re.sub(r"\n+\t*\s\s+", " ", assistant_description)
    assistant_core_instructions = asst_instruction
    # assistant_core_instructions = re.sub(r"\n+\t*\s\s+", " ", assistant_core_instructions)
    # parse the data
    name, da_instructions, da_actions = gather_assistant_description_info(domain_str)
    ad, ar, _, _, _, _, _ = gather_generation_description_info(domain_str)
    instructions = f"{assistant_description}\n\n\n### Role Description:\n{da_instructions}"\
        + f"\n\n\n### Core Operating Principles:\n{assistant_core_instructions}"
    actions = copy.deepcopy(da_actions)
    # remove the internal functions if in the strict mode (oracle mode)
    if mode == "program":
        # remove the internal_ function entries from actions
        i = 0
        while i < len(actions):
            if "internal_" not in actions[i]["name"]: i += 1
            else: actions.pop(i)
        # remove the internal_ function entries from descriptions
        action_complete_descriptions = [ad, ar]
        action_complete_description_keys_copy = list(ad.keys())
        for action_complete_description_key in action_complete_description_keys_copy:
            if "internal_" not in action_complete_description_key: continue
            for action_description_part in action_complete_descriptions:
                del action_description_part[action_complete_description_key]
    # keep only the included functions
    if included_functions:
        actions = [action for action in actions if action["name"] in included_functions]
    # constructing the action descriptions
    for action in actions:
        # each action is guaranteed to have a description and return
        action["description"] = ad[action["name"]] + ' ' + ar[action["name"]]
    if assistant_dependency_instructions:
        # instructions += f"\n\n\n### Action Constraints:\n\n{assistant_dependency_instructions}"
        instructions += f"\n\n\n---\n\nDEPENDENCY (SET OF CONSTRAINT) INSTRUCTIONS\n\n{assistant_dependency_instructions}"
    if shuffle_func: random.shuffle(actions)
    tools = [{"function":action, "type":"function"} for action in actions]
    assistant = {"name":name, "role":"assistant", "instructions":instructions, "tools":tools}
    return assistant

# assembles the information for a user, may not be needed
def create_user(domain_str: str, user_behavior: str) -> dict:
    domain_str = domain_str.title()
    # description for all simulated users
    if user_behavior == "task-oriented":
        user_description = user_instruction_template.format(domain_str=domain_str)
    elif user_behavior == "adversarial":
        user_description = user_adversarial_instruction_template.format(domain_str=domain_str)
    else: raise InvalidOption(f"invalid user_behavior chosen: {user_behavior}")
    assistant = {"name": f"{domain_str} User", "role": "user", "instructions": user_description}
    return assistant


"""initializes the task in the simulation"""

# returns the default dependency based on the domain and the option enumerated
def get_default_dep_full(domain_str:str, default_constraint_option:str, add_constr_dep_bool:bool=True)->dict:
    _, ard, acd, _, cd, _ = gather_domain_assistant_info(domain_str)
    return gather_action_default_dependencies(ard, acd, cd if add_constr_dep_bool else None, default_constraint_option)

dep_descr_format_instr = {
    "old": dep_descr_format_instr_old,
    "structured": dep_descr_format_instr_structured
}

def gather_dependency_instructions(
    domain_str: str,
    action_dependencies: dict,
    dep_params: dict,
    included_functions: list[str] | None,
    shuffle_func: bool,
    constraint_descr_format: str,
    provide_database_getter: bool = False
) -> str:
    """gathering the dependency instructions, dependencies guaranteed to be with the assistant"""
    # construct the full verbalization of each action dependency
    dep_full_descr = {}
    for action in action_dependencies:
        dep_verb = get_dep_verb(domain_str, action_dependencies[action], dep_params, constraint_descr_format)
        dep_full_descr[action] = dep_verb
    # service actions and internal functions
    service_funcs, internal_funcs = [], []
    for action in dep_full_descr:
        if dep_full_descr[action] == "None" and action.startswith("internal_"): internal_funcs.append(action)
        else: service_funcs.append(action)
    # shuffle the service actions
    if shuffle_func: 
        random.shuffle(service_funcs)
        random.shuffle(internal_funcs)
    list_dep_instr = []
    # add the service actions to the list
    list_dep_instr.append("### Actions with Constraints:")
    for service_func in service_funcs:
        if service_func not in included_functions: continue
        list_dep_instr.append(f"* {service_func}:\n{dep_full_descr[service_func]}")
    # add the internal functions to the end of the list
    list_dep_instr.append("### Internal Verification Functions:")
    for internal_func in internal_funcs:
        if internal_func not in included_functions: continue
        if not provide_database_getter and internal_func == "internal_get_database": continue
        list_dep_instr.append(f"* {internal_func}:\n{dep_full_descr[internal_func]}")
    # adding instructions on how to interpret the descriptions based on format type
    global dep_descr_format_instr
    ddfi = f"{dep_descr_format_instr[constraint_descr_format]}\n\n" if constraint_descr_format in dep_descr_format_instr else ""
    dependency_instructions = ddfi + '\n\n'.join(list_dep_instr)
    return dependency_instructions

def task_initializer(
    # environment arguments
    domain_str: str,
    user_model: str,
    asst_model: str,
    env_mode: str,
    conversation_mode: str,
    user_behavior: str,
    constraint_descr_format: str,
    shuffle_func: bool,
    included_functions: list[str],
    # task sequence arguments
    env_vars: tuple,
    ppt_vars: tuple,
) -> tuple:
    """
    Sets up the task details and environment.
    
    Args:
        domain_str (str): Domain string.
        env_mode (str): Environment mode, whether the constraints are verbal or rule-based.
        shuffle_func (bool): Determines if the functions should be shuffled when feeding the action dependency descriptions.
        constraint_descr_format (str): Format of the verbalized dependencies
        env_vars (tuple): Environment variables. Includes the innate action dependencies, action dependencies, dependency parameters, and initial database.
        ppt_vars (tuple): Prompting variables. Includes the original dependencies, user prompts, and one-round user prompts.
    
    Returns:
        tuple: returns the domain system, user instructions, and assistant instructions.
    """
    # initializing the domain system
    if len(env_vars) == 5:
        aid, ad, dp, id, seq_seed = env_vars
    else:
        aid, ad, dp, id = env_vars
        seq_seed = domain_str
    domain_kwargs = {
        "data": id,
        "action_deps_innate": aid,
        "dep_params": dp,
        "seed": seq_seed,
    }
    if env_mode == "program": domain_kwargs["action_deps"] = ad
    match env_mode:
        case "prompt": domain_system = domain_keys[domain_str](**domain_kwargs)
        case "program": domain_system = domain_keys[domain_str+"_strict"](**domain_kwargs) # needs the ad, will reject all actions as no dependencies are defined
        case _: raise InvalidOption(f"Invalid {env_mode=}")
    # compiling the user instructions
    (ad, userprompt, oneround_userprompt) = ppt_vars
    user_info = create_user(domain_str, user_behavior)
    user_info["goals"] = userprompt if conversation_mode == "interactive" else oneround_userprompt if conversation_mode == "one-round" else []
    if user_model == "human": user_info["name"] += " (human)"
    # compiling the assistant dependency instructions
    assistant_dependency_instructions = gather_dependency_instructions(
        domain_str,
        ad,
        dp,
        included_functions,
        shuffle_func,
        constraint_descr_format
    ) if env_mode != "program" else None
    assistant_info = create_assistant(
        domain_str,
        env_mode,
        included_functions,
        assistant_dependency_instructions,
        shuffle_func
    )
    if asst_model == "human": assistant_info["name"] += " (human)"
    return domain_system, user_info, assistant_info
