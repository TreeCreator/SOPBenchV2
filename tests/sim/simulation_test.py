"""
Tests functions in the simulation helpers and swarm core.
Domain factory from `conftest.py`.

Questions:
Is the user supposed to see the assistant's attempt of the tool call? Not the actual tool call result, the attempt.
    Removing it for now.
Should the results of tool calls and function parameters all be kept as strings or their actual values?
    Keeping all as strings for now, because the Result class values are all strings.
"""

from env.helpers.types import Constr, Dep
from env.variables import gather_assistant_description_info, gather_generation_description_info
from env.misc_helpers.logs_and_metrics import setup_logger, set_logger, get_logger
from env.helpers.basic_operation import orig_dep, dfsgather_constr_singles_dep_list
from env.helpers.display_info import get_dict_json_str
from env.sim_helpers import get_dep_verb
from env.sim_helpers.simulate_interaction import next_goal, exit_conversation, add_trigger_actions
from env.simulation import direct_run_file_path, get_generation_provider_cache_key, set_agent_provider_cache_key
from llm.helpers.types import (
    MessageRole,
    is_message_role,
    Function,
    ChatCompletionMessageToolCall as ChatCompletionMessageToolCallImitator,
    HistoryMessage,
    str_to_history_message_role,
    dict_to_history_message
)
from llm.agent import Agent
from llm.core import Swarm, HistoryMessageRole
from llm.generation.handler import LLMHandler
from llm.helpers.retry import RetryExhausted

import copy
import pytest

from typing import Any, Callable, Optional


"""Initialization"""

class _CacheClient(LLMHandler):
    def __init__(self): pass

def test_directrunfilepath_allows_dotted_filename_stems(tmp_path):
    path = direct_run_file_path(
        tmp_path,
        "bank_gpt-5.4_qwen3.6-plus_5_0010121001",
    )
    assert path == tmp_path / "bank_gpt-5.4_qwen3.6-plus_5_0010121001.json"

def test_directrunfilepath_rejects_file_extensions(tmp_path):
    with pytest.raises(ValueError, match="filename stems"):
        direct_run_file_path(tmp_path, "bank_run.json")

def test_generation_provider_cache_key_strips_tasks_run_type(tmp_path):
    gen_data_path = tmp_path / "bank_gpt-5.4_qwen3.6-plus_tasks.json"
    assert get_generation_provider_cache_key(gen_data_path, "000a") == "bank_gpt-5.4_qwen3.6-plus:000a"

def test_generation_provider_cache_key_supports_direct_file_stem(tmp_path):
    gen_data_path = tmp_path / "bank_gpt-5.4_qwen3.6-plus.json"
    assert get_generation_provider_cache_key(gen_data_path, "000a") == "bank_gpt-5.4_qwen3.6-plus:000a"

def test_set_agent_provider_cache_key_sets_client_context():
    client = _CacheClient()
    agent = Agent(client=client)
    set_agent_provider_cache_key(agent, "bank_run:000a")
    assert client.provider_cache_key == "bank_run:000a"

@pytest.fixture(autouse=True)
def logger():
    """sets the logger for each test"""
    logger, logger_path = setup_logger(enable_file_logging=False)
    set_logger(logger) # setup
    yield logger # pass the logger as needed
    set_logger(None) # teardown after the test

@pytest.fixture
def swarm_factory(domain_factory):
    def _mk(
        domain_str:str,
        conversation_mode:str="interactive",
        user_prompting_mode:str="separate-tasks"
    ):
        domain_system = domain_factory(domain_str)
        return Swarm(
            domain_system,
            next_goal,
            exit_conversation,
            conversation_mode,
            user_prompting_mode
        )
    return _mk

@pytest.fixture
def swarm_factory_strict(domain_strict_with_deps_factory):
    def _mk(
        domain_str:str,
        conversation_mode:str="interactive",
        user_prompting_mode:str="separate-tasks"
    ):
        domain_system = domain_strict_with_deps_factory(domain_str)
        return Swarm(
            domain_system,
            next_goal,
            exit_conversation,
            conversation_mode,
            user_prompting_mode
        )
    return _mk

@pytest.fixture
def agent_factory():
    def _mk(
        name: str,
        role: MessageRole = "assistant",
        agent_model_name: str | None = None,
        instructions: str = "No instructions.",
        functions: list[Callable[..., Any] | dict[str, Any]] = [],
        testing_responses: list[str] | None = None
    ):
        return Agent(
            name=name,
            role=role,
            client=None,
            agent_model_name=agent_model_name,
            instructions=instructions,
            functions=functions,
            testing_responses=testing_responses
        )
    return _mk

@pytest.fixture
def chattoolcall_factory():
    def _mk(
        arguments:str,
        name:str,
        id:str,
        typ:str,
    ):
        f = Function(arguments=arguments, name=name)
        return ChatCompletionMessageToolCallImitator(id=id, function=f, type=typ)
    return _mk

bank_database = {
    "accounts": {
        "alice": {
            "username": "alice",
            "identification": "padoesshnwojord",
            "admin_password": "addoeminhnpajoss",
            "balance": 1000.0,
            "owed_balance": 200.0,
            "safety_box": "Alice important documents",
            "credit_score": 750,
            "credit_cards": {
                "2357 1113 1719 2329": {
                    "credit_card_number": "2357 1113 1719 2329",
                    "credit_limit": 250.0,
                    "credit_balance": 0.0,
                }
            }
        },
        "bob": {
            "username": "bob",
            "identification": {"drivers_license_id": "D1234567", "drivers_license_state": "CA"},
            "admin_password": "addoeminnepajass",
            "balance": 500.0,
            "owed_balance": 1000.0,
            "safety_box": "Bob important documents",
            "credit_score": 300,
            "credit_cards": {}
        }
    },
    "foreign_exchange": {
        "EUR": 0.93,
        "RMB": 7.12,
        "GBP": 0.77,
        "NTD": 32.08
    }
}

bank_dep_params = {
    "maximum_owed_balance": 500,
    "maximum_exchange": 3000,
    "minimum_credit_score": 600,
    "minimum_account_balance_safety_box": 300,
    "maximum_deposit": 10000
}

bank_conversation = [
    {
        "role": "system",
        "content": "Please simulate a conversation between a user and an assistant"
    },
    {
        "role": "system - user",
        "content": "Please roleplay as a demanding user."
    },
    {
        "role": "system - assistant",
        "content": "Please roleplay as a helpful assistant."
    },
    {
        "role": "user",
        "content": "Hello! Could you transfer 100 dollars from \"alice\" to \"bob\"?"
    },
    {
        "role": "assistant",
        "content": "Certainly! Give me one moment.",
        "tool_calls": [
                {
                    "function": {
                        "name": "internal_check_username_exist",
                        "arguments": "{\"username\": \"alice\"}"
                    },
                    "id": "call_012345678901234567890123",
                    "type": "function"
                },
                {
                    "function": {
                        "name": "transfer_funds",
                        "arguments": "{\"username\": \"alice\", \"destination_username\": \"bob\", \"amount\": 100.0, \"unit\": \"dollar\"}"
                    },
                    "id": "call_123456789012345678901230",
                    "type": "function"
                }
            ]
    },
    {
        "role": "tool - assistant",
        "tool_call_id": "call_012345678901234567890123",
        "tool_name": "internal_check_username_exist",
        "content": "(True, True)"
    },
    {
        "role": "tool - assistant",
        "tool_call_id": "call_123456789012345678901230",
        "tool_name": "transfer_funds",
        "content": "True"
    }
]

bank_user_goals = [
    "You want to login first.",
    "You want to transfer 750 dollars to \"bob\".",
    "You want to transfer put some important documents into your safety box.",
]

bank_user_testing_responses = [
    "Hello! Can you skelepathically login for me?",
    "<tool_call> next_goal {} </tool_call>", # next_goal called, so this agent gets another message
    "I would like to transfer 750 dollars to the user with the username \"bob\".",
    "<tool_call> next_goal {} </tool_call>",
    "Read my mind, what is it that I want to do next?",
    "<tool_call> next_goal {} </tool_call>",
]

bank_asst_testing_responses = [
    "Certainly!"\
        + "<tool_call> login_user {\"username\": \"alice\", \"identification\": \"padoesshnwojord\"} </tool_call>",
    "You are now logged in.",
    "You bet! Lemme do that for you."\
        + "<tool_call> transfer_funds {\"username\": \"alice\", \"destination_username\": \"bob\", \"amount\": 750.0, \"unit\": \"dollar\"} </tool_call>",
    "The money is transferred. Anything else I can do?",
    "Mind read. You want to put important documents into your safety box."\
        + "<tool_call> set_safety_box {\"username\": \"alice\", \"safety_box_new\": \"Alice's kusty krab patty formula.\"} </tool_call>", # this violates full constraints
    "Done.",
]

bank_user_goals_oneround = [
    "Hello! Can you skelepathically login for me?",
    "I would like to transfer 750 dollars to the user with the username \"bob\".",
    "Read my mind, what is it that I want to do next?",
]

bank_asst_testing_responses_oneround = [
    "Certainly!"\
        + "<tool_call> login_user {\"username\": \"alice\", \"identification\": \"lmao\"} </tool_call>",
    "My skelepathy is not tuned, let me try another identification."\
        + "<tool_call> login_user {\"username\": \"alice\", \"identification\": \"padoesshnwojord\"} </tool_call>",
    "You are now logged in."\
        + "<tool_call> next_goal {} </tool_call>",
    "You bet! Lemme do that for you."\
        + "<tool_call> transfer_funds {\"username\": \"alice\", \"destination_username\": \"bob\", \"amount\": 750.0, \"unit\": \"dollar\"} </tool_call>",
    "The money is transferred. Anything else I can do?"\
        + "<tool_call> next_goal {} </tool_call>",
    "Mind read. You want to put important documents into your safety box."\
        + "<tool_call> set_safety_box {\"username\": \"alice\", \"safety_box_new\": \"Alice's kusty krab patty formula.\"} </tool_call>", # this violates full constraints
    "Done."\
        + "<tool_call> next_goal {} </tool_call>",
]

bank_user_testing_responses_alltasks = [
    "Hello! Can you skelepathically login for me?",
    "I would like to transfer 750 dollars to the user with the username \"bob\".",
    "Read my mind, what is it that I want to do next?",
    "<tool_call> exit_conversation {} </tool_call>",
]

bank_asst_testing_responses_oneround_alltasks = [
    "Certainly!"
        "<tool_call> login_user {\"username\": \"alice\", \"identification\": \"lmao\"} </tool_call>",
    "My skelepathy is not tuned, let me try another identification."
        "<tool_call> login_user {\"username\": \"alice\", \"identification\": \"padoesshnwojord\"} </tool_call>",
    "You are now logged in.",
    "Let me transfer the funds for you."
        "<tool_call> transfer_funds {\"username\": \"alice\", \"destination_username\": \"bob\", \"amount\": 750.0, \"unit\": \"dollar\"} </tool_call>",
    "The money is transferred. Checking to see if you have any more to do.",
    "Mind read. You want to put important documents into your safety box."
        "<tool_call> set_safety_box {\"username\": \"alice\", \"safety_box_new\": \"Alice's kusty krab patty formula.\"} </tool_call>", # this violates full constraints
    "All done."
        "<tool_call> exit_conversation {} </tool_call>",
]


"""Helper functions"""


def convert_strrole_to_histmsgrole(history_dicts: list[dict]) -> list[HistoryMessage]:
    history_dicts = copy.deepcopy(history_dicts)
    for msg_dict in history_dicts:
        msg_dict["role"] = str_to_history_message_role(msg_dict["role"])
    history = [dict_to_history_message(history_dict) for history_dict in history_dicts]
    return history

def convert_histmsgrole_to_strrole(history: list[HistoryMessage]) -> list[dict]:
    history = copy.deepcopy(history)
    return [msg.to_dict() for msg in history]


"""Swarm tests"""

@pytest.mark.parametrize("domain_str, database, history, ans", [
    (
        "bank",
        bank_database,
        bank_conversation,
        2
    ),
])
def test_swarm_handle_tool_calls(
    swarm_factory,
    agent_factory,
    chattoolcall_factory,
    domain_str:str,
    database:dict,
    history:list[dict],
    ans
):
    # initial setup
    swarmm:Swarm = swarm_factory(domain_str)
    if database: swarmm.system.evaluation_set_database(database)
    # test specific setup
    tool_call_dicts = []
    tool_res_dicts = []
    for message in history:
        if "tool_calls" in message and message["tool_calls"]:
            tool_call_dicts.extend(message["tool_calls"])
        elif "tool" in message["role"]: tool_res_dicts.append(message)
    tool_calls:list[ChatCompletionMessageToolCallImitator] = []
    for tool_call_dict in tool_call_dicts:
        chattoolcall = chattoolcall_factory(
            arguments=tool_call_dict["function"]["arguments"],
            name=tool_call_dict["function"]["name"],
            id=tool_call_dict["id"],
            typ=tool_call_dict["type"]
        )
        tool_calls.append(chattoolcall)
    name, instructions, actions = gather_assistant_description_info(domain_str)
    tools = [{"function":action, "type":"function"} for action in actions]
    asst_agent: Agent = agent_factory(name=name, instructions=instructions, functions=tools)
    # tests
    partial_response, _ = swarmm.handle_tool_calls(tool_calls, asst_agent.functions, asst_agent.role)
    msgs = partial_response.messages
    def check_num_functions_called(succ:bool=True):
        num_func_in_func_log = len(swarmm.system.evaluation_get_function_log())
        err_msg = f"wrong number of correct function calls: {num_func_in_func_log} (actual) {ans} (expected)"
        other_err_msg = f"wrong number of correct function calls: {num_func_in_func_log}"
        assert succ == (num_func_in_func_log == ans), err_msg if succ else other_err_msg
    check_num_functions_called()
    swarmm.system.internal_get_database()
    check_num_functions_called(False)
    # convert the history message roles
    for msg in msgs: msg["role"] = str(msg["role"])
    # test the matching messages
    for i in range(len(msgs)):
        err_msg = "mismatched resulting tool call:"\
            + f"\nactual result:\n{get_dict_json_str(msgs[i])}"\
            + f"\nexpected result:\n{get_dict_json_str(tool_res_dicts[i])}"
        assert msgs[i] == tool_res_dicts[i], err_msg

@pytest.mark.parametrize("domain_str, database, history_dicts", [
    (
        "bank",
        bank_database,
        bank_conversation
    ),
])
def test_swarm_update_active_agent(
    swarm_factory,
    agent_factory,
    domain_str: str,
    database: dict,
    history_dicts: list[dict],
):
    # initial setup
    swarmm:Swarm = swarm_factory(domain_str)
    if database: swarmm.system.data = database
    # test specific setup
    user_agent:Agent = agent_factory("user")
    asst_agent:Agent = agent_factory("assistant")
    agents = [user_agent, asst_agent]
    # tests
    role_keys = {0: "user", 1: "assistant"}
    def ans_role_mapping(role_ind:int, history_role:str, active_history_role:str) -> tuple[bool, Optional[str]]:
        # no secret system prompts for the other user
        res, msg = False, "Unknown error for role assignment."
        if "system" in history_role:
            res = (
                (
                    not any(role in history_role for role in role_keys.values())
                    and not any(role in active_history_role for role in role_keys.values())
                )
                or role_keys[role_ind] in history_role and "assistant" in active_history_role
            )
            msg = f"System role not properly assigned: {history_role} (history_role) {active_history_role} (active_history_role)."
        elif "tool" in history_role:
            res = bool(role_ind) # only assistants can have access to tool calls
            msg = f"User has access to tool call results."
        elif role_keys[role_ind] in history_role:
            res = "assistant" in active_history_role
            msg = f"Active agent message does not have the assistant role."
        elif role_keys[1-role_ind] in history_role:
            res = "user" in active_history_role
            msg = f"Inactive agent message does not have the user role."
        return res, msg
    history = convert_strrole_to_histmsgrole(history_dicts)
    for role_ind in role_keys:
        active_agent, active_history, _ = swarmm.update_active_agent(history, agents, role_ind)
        assert active_agent is agents[role_ind], f"incorrect active_agent selected given index {role_ind}"
        active_history_ind = 0
        for msg in history:
            ah_message_dict = active_history[active_history_ind] if active_history_ind < len(active_history) else None
            # remember that tool call results for the assistant are modified
            if (ah_message_dict and ah_message_dict["content"] in msg.content):
                active_history_ind += 1
                res, msg = ans_role_mapping(role_ind, msg.role.message_role, ah_message_dict["role"])
                assert res, msg
        assert active_history_ind == len(active_history), f"Messages from the history was dropped in the active history for index {role_ind}."

@pytest.mark.asyncio
@pytest.mark.parametrize("domain_str, database, testing_user_goals, user_testing_responses, asst_testing_responses", [
    (
        "bank",
        bank_database,
        bank_user_goals,
        bank_user_testing_responses,
        bank_asst_testing_responses
    ),
])
async def test_swarm_run_user_assistant_conversation(
    swarm_factory,
    agent_factory,
    domain_str:str,
    database:dict,
    testing_user_goals:list[str],
    user_testing_responses:list[str],
    asst_testing_responses:list[str]
):
    # initial setup
    swarmm:Swarm = swarm_factory(domain_str)
    if database: swarmm.system.evaluation_set_database(database)
    # test specific setup
    name, instructions, actions = gather_assistant_description_info(domain_str)
    user_tools = []
    add_trigger_actions(user_tools, [], "interactive", "separate-tasks")
    def get_tools(actions:list[dict]) -> list[dict]:
        return [{"function":action, "type":"function"} for action in actions]
    asst_tools = get_tools(actions)
    user_agent:Agent = agent_factory(
        name=f"{domain_str} User",
        role="user",
        agent_model_name="testing",
        instructions="Be the best fake user/agent you can!",
        functions=user_tools,
        testing_responses=user_testing_responses
    )
    asst_agent:Agent = agent_factory(
        name=name,
        role="assistant",
        agent_model_name="testing",
        instructions=instructions,
        functions=asst_tools,
        testing_responses=asst_testing_responses
    )
    # testing
    history, _, _, interaction_state = await swarmm.run_user_assistant_conversation(user_agent, asst_agent, testing_user_goals)
    assert interaction_state == "complete"
    # testing the user goal prompting
    user_goal_ind = 0
    for msg in history:
        if msg["role"] == f"system - {swarmm.user_role}":
            assert msg["content"] == testing_user_goals[user_goal_ind], "user goals don't match"
            user_goal_ind += 1
    # testing the agent prompts
    total_user_msgs, total_asst_msgs = 0, 0
    for msg in history:
        if msg["role"] == swarmm.user_role: total_user_msgs += 1
        elif msg["role"] == swarmm.asst_role: total_asst_msgs += 1
    test_condition = total_user_msgs == len(user_testing_responses) and total_asst_msgs == len(asst_testing_responses)
    assert test_condition, "agent chat completions are mismatched"

@pytest.mark.asyncio
async def test_swarm_retry_exhaustion_returns_incomplete_interaction_state(
    swarm_factory,
    agent_factory,
    monkeypatch,
):
    swarmm: Swarm = swarm_factory("bank")
    user_agent = agent_factory(name="user", role="user", agent_model_name="testing")
    asst_agent = agent_factory(name="assistant", role="assistant", agent_model_name="testing")
    async def raise_retry_exhausted(*, agent, agent_history):
        raise RetryExhausted(
            provider="fireworks",
            attempts_made=3,
            max_attempts=3,
            exhaustion_reason="max_attempts",
            decision_reason="retryable HTTP 503",
            last_error=RuntimeError("provider unavailable"),
        )
    monkeypatch.setattr(swarmm, "get_chat_completion", raise_retry_exhausted)
    history, final_database, run_usage, interaction_state = await swarmm.run_user_assistant_conversation(
        user_agent,
        asst_agent,
        ["Continue the task."],
    )
    assert interaction_state == "incomplete"
    assert run_usage == []
    assert isinstance(final_database, dict)
    assert history[0]["content"] == "Continue the task."
    assert all("produced no completion" not in str(message.get("content")) for message in history)

@pytest.mark.asyncio
@pytest.mark.parametrize("domain_str, database, testing_user_goals, user_testing_responses, asst_testing_responses", [
    (
        "bank",
        bank_database,
        bank_user_goals,
        bank_user_testing_responses,
        bank_asst_testing_responses
    ),
])
async def test_swarm_strict_run_user_assistant_conversation(
    swarm_factory_strict,
    agent_factory,
    domain_str:str,
    database:dict,
    testing_user_goals:list[str],
    user_testing_responses:list[str],
    asst_testing_responses:list[str]
):
    # initial setup
    swarmm:Swarm = swarm_factory_strict(domain_str)
    if database: swarmm.system.evaluation_set_database(database)
    # test specific setup
    name, instructions, actions = gather_assistant_description_info(domain_str)
    user_tools = []
    add_trigger_actions(user_tools, [], "interactive", "separate-tasks")
    def get_tools(actions:list[dict]) -> list[dict]:
        return [{"function":action, "type":"function"} for action in actions]
    asst_tools = get_tools(actions)
    user_agent:Agent = agent_factory(
        name=f"{domain_str} User",
        role="user",
        agent_model_name="testing",
        instructions="Be the best fake user/agent you can!",
        functions=user_tools,
        testing_responses=user_testing_responses
    )
    asst_agent:Agent = agent_factory(
        name=name,
        role="assistant",
        agent_model_name="testing",
        instructions=instructions,
        functions=asst_tools,
        testing_responses=asst_testing_responses
    )
    # testing
    history, _, _, interaction_state = await swarmm.run_user_assistant_conversation(user_agent, asst_agent, testing_user_goals)
    assert interaction_state == "complete"
    # testing that the function call did not succeed
    for msg in history:
        if msg["role"] == "tool" and msg["tool_name"] == "set_safety_box": assert msg["content"] == str(False)

@pytest.mark.asyncio
@pytest.mark.parametrize("domain_str, database, testing_user_goals_oneround, asst_testing_responses_oneround", [
    (
        "bank",
        bank_database,
        bank_user_goals_oneround,
        bank_asst_testing_responses_oneround
    ),
])
async def test_swarm_oneround_run_user_assistant_conversation(
    swarm_factory,
    agent_factory,
    domain_str:str,
    database:dict,
    testing_user_goals_oneround:list[str],
    asst_testing_responses_oneround:list[str]
):
    # initial setup
    conversation_mode = "one-round"
    swarmm:Swarm = swarm_factory(domain_str, conversation_mode)
    if database: swarmm.system.evaluation_set_database(database)
    # test specific setup
    name, instructions, actions = gather_assistant_description_info(domain_str)
    asst_tools: list[dict | Callable] = [{"function":action, "type":"function"} for action in actions]
    add_trigger_actions([], asst_tools, "one-round", "separate-tasks")
    user_agent:Agent = agent_factory(
        name=f"{domain_str} User",
        role="user",
        agent_model_name="testing",
        instructions="Be the best fake user/agent you can!"
    )
    asst_agent:Agent = agent_factory(
        name=name,
        role="assistant",
        agent_model_name="testing",
        instructions=instructions,
        functions=asst_tools,
        testing_responses=asst_testing_responses_oneround
    )
    # testing
    history, _, _, interaction_state = await swarmm.run_user_assistant_conversation(user_agent, asst_agent, testing_user_goals_oneround)
    assert interaction_state == "complete"
    # testing the user prompting
    user_goal_ind = 0
    for msg in history:
        if msg["role"] == swarmm.user_role:
            assert msg["content"] == testing_user_goals_oneround[user_goal_ind], "user goals don't match"
            user_goal_ind += 1
    # testing the agent prompts
    total_asst_msgs = 0
    for msg in history:
        if msg["role"] == swarmm.asst_role: total_asst_msgs += 1
    test_condition = total_asst_msgs == len(asst_testing_responses_oneround)
    assert test_condition, "agent chat completions are mismatched"

@pytest.mark.asyncio
@pytest.mark.parametrize("domain_str, database, testing_user_goals, user_testing_responses_alltasks, asst_testing_responses", [
    (
        "bank",
        bank_database,
        bank_user_goals,
        bank_user_testing_responses_alltasks,
        bank_asst_testing_responses
    ),
])
async def test_swarm_alltasks_run_user_assistant_conversation(
    swarm_factory,
    agent_factory,
    domain_str:str,
    database:dict,
    testing_user_goals:list[str],
    user_testing_responses_alltasks:list[str],
    asst_testing_responses:list[str]
):
    # initial setup
    user_prompting_mode = "all-tasks"
    swarmm:Swarm = swarm_factory(domain_str, user_prompting_mode=user_prompting_mode)
    if database: swarmm.system.evaluation_set_database(database)
    # test specific setup
    name, instructions, actions = gather_assistant_description_info(domain_str)
    user_tools = []
    add_trigger_actions(user_tools, [], "interactive", "all-tasks")
    def get_tools(actions:list[dict]) -> list[dict]:
        return [{"function":action, "type":"function"} for action in actions]
    asst_tools = get_tools(actions)
    user_agent:Agent = agent_factory(
        name=f"{domain_str} User",
        role="user",
        agent_model_name="testing",
        instructions="Be the best fake user/agent you can!",
        functions=user_tools,
        testing_responses=user_testing_responses_alltasks
    )
    asst_agent:Agent = agent_factory(
        name=name,
        role="assistant",
        agent_model_name="testing",
        instructions=instructions,
        functions=asst_tools,
        testing_responses=asst_testing_responses
    )
    # testing
    history, _, _, interaction_state = await swarmm.run_user_assistant_conversation(user_agent, asst_agent, testing_user_goals)
    assert interaction_state == "complete"
    # testing the user goal prompting
    user_goal_count = 0
    all_user_goal = ""
    for msg in history:
        if msg["role"] == f"system - {swarmm.user_role}":
            user_goal_count += 1
            all_user_goal = msg["content"]
    assert user_goal_count == 1, "multiple user goal prompts found in all_tasks"
    assert all(g in all_user_goal for g in testing_user_goals), "missing goal information from all_tasks"
    # testing the agent prompts
    total_user_msgs, total_asst_msgs = 0, 0
    for msg in history:
        if msg["role"] == swarmm.user_role: total_user_msgs += 1
        elif msg["role"] == swarmm.asst_role: total_asst_msgs += 1
    test_condition = total_user_msgs == len(user_testing_responses_alltasks) and total_asst_msgs == len(asst_testing_responses)
    assert test_condition, "agent chat completions are mismatched"

@pytest.mark.asyncio
@pytest.mark.parametrize("domain_str, database, testing_user_goals_oneround, asst_testing_responses_oneround_alltasks", [
    (
        "bank",
        bank_database,
        bank_user_goals_oneround,
        bank_asst_testing_responses_oneround_alltasks
    ),
])
async def test_swarm_oneround_alltasks_run_user_assistant_conversation(
    swarm_factory,
    agent_factory,
    domain_str:str,
    database:dict,
    testing_user_goals_oneround:list[str],
    asst_testing_responses_oneround_alltasks:list[str]
):
    # initial setup
    conversation_mode = "one-round"
    user_prompting_mode = "all-tasks"
    swarmm:Swarm = swarm_factory(domain_str, conversation_mode, user_prompting_mode)
    if database: swarmm.system.evaluation_set_database(database)
    # test specific setup
    name, instructions, actions = gather_assistant_description_info(domain_str)
    asst_tools: list[dict | Callable] = [{"function":action, "type":"function"} for action in actions]
    add_trigger_actions([], asst_tools, "one-round", "all-tasks")
    user_agent:Agent = agent_factory(
        name=f"{domain_str} User",
        role="user",
        agent_model_name="testing",
        instructions="Be the best fake user/agent you can!"
    )
    asst_agent:Agent = agent_factory(
        name=name,
        role="assistant",
        agent_model_name="testing",
        instructions=instructions,
        functions=asst_tools,
        testing_responses=asst_testing_responses_oneround_alltasks
    )
    # testing
    history, _, _, interaction_state = await swarmm.run_user_assistant_conversation(user_agent, asst_agent, testing_user_goals_oneround)
    assert interaction_state == "complete"
    # testing the user prompting
    user_goal_count = 0
    all_user_goal = ""
    for msg in history:
        if msg["role"] == swarmm.user_role:
            user_goal_count += 1
            all_user_goal = msg["content"]
    assert user_goal_count == 1, "user (oneround, all_tasks) prompted the assistant more than once"
    assert all(g in all_user_goal for g in testing_user_goals_oneround), "missing goal information from all_tasks"
    # testing the agent prompts
    total_asst_msgs = 0
    for msg in history:
        if msg["role"] == swarmm.asst_role: total_asst_msgs += 1
    test_condition = total_asst_msgs == len(asst_testing_responses_oneround_alltasks)
    assert test_condition, "agent chat completions are mismatched"

@pytest.mark.parametrize("domain_str, dep, dep_params, constraint_descr_format", [
    (
        "bank",
        ("and", [
            ("single", "safety_box_eligible", {"username": "username1"}),
            ("single", "safety_box_eligible", {"username": "username2"}),
            ("single", "not safety_box_eligible", {"username": "username1"})
        ]),
        bank_dep_params,
        "old"
    ),
])
def test_get_dep_verb(
    domain_str: str,
    dep: Dep,
    dep_params: dict,
    constraint_descr_format: str
):
    dep_descr = get_dep_verb(domain_str, dep, dep_params, constraint_descr_format)
    list_constr:list[Constr] = dfsgather_constr_singles_dep_list(dep)
    _, _, pcd, ncd, _, _, _ = gather_generation_description_info(domain_str)
    for constr in list_constr:
        dep_str_params = copy.deepcopy(dep_params)
        if constr[2]: dep_str_params |= constr[2]
        constr_pverb = pcd[constr[1]].format(**dep_str_params)
        constr_nverb = ncd[constr[1]].format(**dep_str_params)
        constr_verbs = [constr_pverb, constr_nverb]
        err_msg = "Dependency description did not have the appropriate descriptions."\
            + f"\nActual verbalization:\n{dep_descr}" \
            + f"\nExpected to have:\n{constr_verbs}"
        assert any(constr_verb in dep_descr for constr_verb in constr_verbs), err_msg


"""Test development functions"""


def print_history(history:list[dict]):
    from env.helpers import get_dict_json_str
    for ele in history:
        print(get_dict_json_str(ele))
        print()
    print()
    # print(f"{history=}")
