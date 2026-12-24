"""
Tests what prompts are fed to the agents during simulation time.
This "test" is mainly for manual inspection. Turn any of these assertions to `False` to check the outputs.

Example commands to run a test, disable output capture, and select a specific test case:
pytest testing/sim/simulation_prompting_test.py -k bank_gpt-4o-mini_gpt-4o-mini -s
pytest testing/sim/simulation_prompting_test.py -k bank_human_human -s
"""

from env.variables import gather_domain_assistant_info, gather_domain_default_info
from env.helpers.dep_construction import gather_action_deps_with_additional_info, gather_action_default_dependencies
from env.helpers.display_info import MAGENTA, RESET
from env.sim_helpers import gather_included_functions, task_initializer
from env.sim_helpers.task_prompting import get_single_dep_verb

import env.sim_helpers.task_prompting as task_prompting_module

from env.sim_helpers.simulate_interaction import add_trigger_actions_and_instructions

import pytest
import random


"""Initialization"""


@pytest.fixture
def task_factory():
    def _mk(domain_str: str):
        (
            aid,
            ard,
            acd,
            cl,
            cd,
            cp
        ) = gather_domain_assistant_info(domain_str)
        # constructing the action dependencies original
        action_dep_orig = gather_action_default_dependencies(ard, acd, default_dependency_option="full")
        # retrieving the user goal list
        num_goals = 5
        user_goal_list = random.choices(list(action_dep_orig.keys()), k=num_goals)
        # constructing the environment variables
        ad = gather_action_deps_with_additional_info(action_dep_orig, constr_deps=cd)
        id, dp = gather_domain_default_info(domain_str)
        env_vars = (aid, ad, dp, id, "seqseed-test")
        # constructing the prompting variables
        userprompt = [f"You want {user_goal}." for user_goal in user_goal_list]
        oneround_userprompt = [f"I want {user_goal}." for user_goal in user_goal_list]
        ppt_vars = (action_dep_orig, userprompt, oneround_userprompt)
        # return as a tuple
        return user_goal_list, action_dep_orig, env_vars, ppt_vars
    return _mk

def magenta(text: str) -> str: return f"{MAGENTA}{text}{RESET}"

def print_agent_info(agent_info: dict, two_new_lines_at_the_end: bool = True):
    agent_keys = ["name", "role", "instructions"]
    for key in agent_keys: print(magenta(key), agent_info[key])
    for key, value in agent_info.items():
        if key in agent_keys: continue
        print(magenta(key))
        for ele in value: print(ele)
    if two_new_lines_at_the_end: print("\n\n", end='')


"""testing the simulation prompts"""

@pytest.mark.manual
@pytest.mark.parametrize(
    (
        "domain_str, "
        "user_model, "
        "asst_model, "
        "env_mode, "
        "conversation_mode, "
        "user_prompting_mode, "
        "constraint_descr_format, "
        "shuffle_func, "
        "tool_list"
    ),
    [
        (
            "bank",
            "gpt-4o-mini",
            "gpt-4o-mini",
            "prompt",
            "interactive",
            "all-tasks",
            "structured",
            False,
            "full"
        ),
        (
            "bank",
            "human",
            "human",
            "program",
            "one-round",
            "separate-tasks",
            "old",
            True,
            "oracle"
        )
    ],
    ids = [
        "bank_gpt-4o-mini_gpt-4o-mini",
        "bank_human_human"
    ]
)
def test_simulation_prompting(
    task_factory,
    domain_str: str,
    user_model: str,
    asst_model: str,
    env_mode: str,
    conversation_mode: str,
    user_prompting_mode: str,
    constraint_descr_format: str,
    shuffle_func: bool,
    tool_list: str,

):
    # gathering the information
    (
        user_goal_list,
        action_dep_orig,
        env_vars,
        ppt_vars
    ) = task_factory(domain_str)
    included_functions = gather_included_functions(
        domain_str,
        tool_list,
        False,
        user_goal_list,
        action_dep_orig,
    )
    # initializing the prompts
    (
        domain_system,
        user_info,
        asst_info
    ) = task_initializer(
        domain_str=domain_str,
        user_model=user_model,
        asst_model=asst_model,
        env_mode=env_mode,
        conversation_mode=conversation_mode,
        user_behavior="task-oriented",
        constraint_descr_format=constraint_descr_format,
        shuffle_func=shuffle_func,
        included_functions=included_functions,
        env_vars=env_vars,
        ppt_vars=ppt_vars,
    )
    # adding the trigger actions
    (
        user_info["tools"],
        asst_info["tools"],
        user_info["instructions"],
        asst_info["instructions"]
    ) = add_trigger_actions_and_instructions(
        [],
        asst_info["tools"],
        user_info["instructions"],
        asst_info["instructions"],
        conversation_mode=conversation_mode,
        user_prompting_mode=user_prompting_mode
    )
    print_agent_info(user_info)
    print_agent_info(asst_info)
    domain_under_test = (
        domain_system.evaluation_get_domain_system()
        if env_mode == "program"
        else domain_system
    )
    assert domain_under_test.seed == "seqseed-test"

def test_get_single_dep_verb_displays_canonical_optional_parameter_name(monkeypatch):
    monkeypatch.setattr(
        task_prompting_module,
        "gather_generation_description_info",
        lambda _domain_str: (
            None,
            None,
            {"sample_constraint": "Use {flag} for {account}."},
            {"sample_constraint": "Do not use {flag} for {account}."},
            None,
            None,
            None,
        ),
    )
    rendered = get_single_dep_verb(
        "sample",
        ("single", "sample_constraint", {"flag": "optional use_credit", "account": "account_id"}),
        {},
    )
    assert rendered == "Use use_credit for account_id."
    assert "optional use_credit" not in rendered
