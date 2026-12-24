# Local imports
from .helpers.schema_keys import SWARM_KEYS
from .helpers.types import (
    AgentFunction,
    MessageRole,
    HistoryMessageRole,
    Function as FunctionImitator,
    ChatCompletionMessageToolCall as ChatCompletionMessageToolCallImitator,
    model_dump_json,
    ChatCompletion as ChatCompletionImitator,
    HistorySimpleMessage,
    HistoryCompletionMessage,
    HistoryToolMessage,
    HistoryMessage,
    LLMRequest,
    LLMUsage,
    ProviderResponseError,
    chat_completion_message_to_history_completion_message,
    dict_to_history_tool_message
)
from .helpers.memory_cache import LocalCache, ProviderRuntimeCache, use_local_cache, use_provider_runtime_cache
from .helpers.retry import RetryExhausted
from .helpers.util import (
    function_to_json,
    construct_chatcompletion,
    _generate_random_id
)
from .agent import (
    Agent,
    Response,
    Result
)
from .external_references import (
    check_options,
    copy_doc_from,
    get_json_str,
    get_logger,
    NULL_LOGGER,
    store_options,
)

# Standard library imports
import asyncio
import copy
import json
import re
from collections.abc import Callable
from colorama import Fore, Style
from logging import Logger
from tqdm import tqdm
from typing import Any, Literal, Sequence
from typing_extensions import TypeIs

# Non-standard library imports
from openai.types.chat.chat_completion import ChatCompletion
from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall

__CTX_VARS_NAME__ = "context_variables"


"""Functions that need to be used in evaluation"""

def store_trigger_action(
    *,
    tool_call: ChatCompletionMessageToolCall | ChatCompletionMessageToolCallImitator,
    prev_trig_acts: int,
    next_goal: Callable,
    exit_conversation: Callable,
) -> int:
    """
    Stores if the trigger actions are called in the bitwise integer.
    Basically a native implementation of `OptionChecker`.
    Two bits (counting from the right): first bit for next goal, second bit for exit conversation.
    """
    res = prev_trig_acts
    if tool_call.function.name == next_goal.__name__ and not check_options(prev_trig_acts, 0):
        res = store_options(res, 0, 1)
    elif tool_call.function.name == exit_conversation.__name__ and not check_options(prev_trig_acts, 1):
        res = store_options(res, 1, 1)
    return res

def handle_function_result(*, result, logger: Logger = NULL_LOGGER) -> Result:
    match result:
        case Result() as result: return result
        case Agent() as agent: return Result(value=json.dumps({"assistant": agent.name}), agent=agent)
        case _:
            try: return Result(value=str(result))
            except Exception as e:
                error_message = f"Failed to cast response to string: {result}. Make sure agent functions return a string or Result object. Error: {str(e)}"
                logger.error(error_message)
                raise TypeError(error_message)

def handle_tool_calls_core(
    *,
    tool_calls: Sequence[ChatCompletionMessageToolCall | ChatCompletionMessageToolCallImitator],
    functions: Sequence[AgentFunction],
    agent_role: MessageRole,
    system: Any,
    trigger_action_names: set[str],
    next_goal: Callable,
    exit_conversation: Callable,
    tool_role: MessageRole = "tool",
    context_variables: dict | None = None,
    logger: Logger = NULL_LOGGER,
) -> tuple[Response, int]:
    """
    Handles the tool calls made by the agent, user or assistant.
    The message dictionary roles are `HistoryMessageRole`.
    Args:
        tool_calls: the list of tool calls that the agent has made
        functions: the list of available functions to the agent
        context_variables (dict): context variables needed for the tool calls
    Returns:
        partial_response, trigger_actions_called (tuple[Response, int]): Response object and trigger actions called.
            `partial_response`: Response object with an "messages" attribute, the results of each function call.
            `trigger_actions_called`: Integer representing the bit encoding of next goal (first bit) and exit conversation (second bit), counting from the right.
    """
    if context_variables is None: context_variables = {}
    # Build mapping of function names to their implementations. Callable functions are directly used. Json functions are pulled from the system.
    function_map = {}
    for f in functions:
        if callable(f): function_map[f.__name__] = f
        elif isinstance(f, dict):
            fn_name = f["function"]["name"]
            # For JSON schema functions, get callable from system
            if hasattr(system, fn_name):
                function_map[fn_name] = getattr(system, fn_name)
            elif fn_name in trigger_action_names:
                function_map[fn_name] = next_goal if fn_name == next_goal.__name__ else exit_conversation
    # calling the actual functions
    partial_response = Response(messages=[], agent=None, context_variables={})
    trigger_actions_called = 0
    for tool_call in tool_calls:
        name = tool_call.function.name
        msg_dict = {
            SWARM_KEYS.ROLE: HistoryMessageRole(message_role=tool_role, permissions={agent_role}),
            "tool_call_id": tool_call.id,
            "tool_name": name,
            SWARM_KEYS.CONTENT: "", # filled in later
        }
        # handle missing tool case, skip to next tool
        if name in trigger_action_names or name not in function_map:
            if name not in function_map:
                logger.info(f"Tool {name} not found in function map for agent role {agent_role}.")
                msg_dict[SWARM_KEYS.CONTENT] = f"Error: Tool {name} not found."
            elif name in trigger_action_names:
                if name not in function_map: logger.info(f"{name} not found in function map.")
                else:
                    trigger_actions_called = store_trigger_action(
                        tool_call=tool_call,
                        prev_trig_acts=trigger_actions_called,
                        next_goal=next_goal,
                        exit_conversation=exit_conversation
                    )
                msg_dict[SWARM_KEYS.CONTENT] = "System will prompt."
            partial_response.messages.append(msg_dict)
            continue
        # load the function arguments
        try: args = json.loads(tool_call.function.arguments)
        except Exception as e:
            logger.error(f"Error parsing tool call arguments: {tool_call.function.arguments}, skipping for now")
            continue
        # run the function call
        logger.info(f"Processing tool call: {name} with arguments {args}")
        func = function_map[name]
        try: raw_result = func(**args) # the first element indicates the success of the function call, and the second element is the result
        except Exception as e: raw_result = f"{e.__class__.__name__}: {str(e)}" # Contain the error type and error message
        logger.info(f"Raw result of tool call {name}: {raw_result}")
        try: result: Result = handle_function_result(result=raw_result, logger=logger)
        except Exception as e: continue
        msg_dict[SWARM_KEYS.CONTENT] = result.value
        partial_response.messages.append(msg_dict)
        partial_response.context_variables.update(result.context_variables)
        if result.agent: partial_response.agent = result.agent
    return partial_response, trigger_actions_called


"""Swarm"""

InteractionStateCode = Literal["incomplete", "complete"]
INTERACTION_STATE_COMPLETE: InteractionStateCode = "complete"
INTERACTION_STATE_INCOMPLETE: InteractionStateCode = "incomplete"
INTERACTION_STATES = frozenset({
    INTERACTION_STATE_COMPLETE,
    INTERACTION_STATE_INCOMPLETE,
})
def is_interaction_state(obj: Any) -> TypeIs[InteractionStateCode]:
    return isinstance(obj, str) and obj in INTERACTION_STATES

class Swarm:
    """
    Handles the conversation simulation.
    Each conversation history will have a:
    * user - User in the conversation.
    * assistant - Assistant in the conversation. Can call domain tools.
    * tool - Domain system responses.
    * system - System prompts visible to the current assistant.
    Either the user or the assistant can be human.
    Currently does not support more than one user and one assistant, heavily relying on role names for operations.
    """
    
    def __init__(
        self,
        system: Any,
        next_goal: Callable,
        exit_conversation: Callable,
        conversation_mode: str,
        user_prompting_mode: str,
        max_turns_per_goal: int = 20,
        max_actions_per_goal: int = 10,
        max_turns_per_conversation: int = 200,
        execute_tools: bool = True,
        *,
        max_retries: int = 3,
        pbar: tqdm | None = None,
        display_conversation_bool: bool = False,
    ):
        # systems
        self.system = system
        self.next_goal = next_goal
        self.exit_conversation = exit_conversation
        self.trigger_action_names = {self.next_goal.__name__, self.exit_conversation.__name__}
        self.logger = get_logger()
        # experiment variables
        self.conversation_mode = conversation_mode
        self.user_prompting_mode = user_prompting_mode
        self.max_turns_per_goal = max_turns_per_goal
        self.max_actions_per_goal = max_actions_per_goal
        self.max_turns_per_conversation = max_turns_per_conversation
        self.execute_tools = execute_tools
        # runtime variables
        self.tool_role: Literal["tool"] = "tool"
        self.max_retries = max_retries
        self.pbar = pbar # mostly for display purposes
        self.display_conversation_bool = display_conversation_bool
        # agent information, defaults are shown, reset with new agents
        self.agents: list[Agent] = [] # keyed by role + name
        self.local_cache = LocalCache()
        self.provider_runtime_cache = ProviderRuntimeCache()
        self.user_role: Literal['user'] = "user"
        self.asst_role: Literal['assistant'] = "assistant"
        self.system_role: Literal['system'] = "system"
        self.role_keys = [self.user_role, self.asst_role]
        self.set_agent_role_information(self.role_keys)
    
    def set_agent_role_information(self, role_keys: list[MessageRole]):
        """Sets up the agent role information, used for efficiency in switching the active agent and displaying appropriately."""
        self.role_keys_inv: dict[MessageRole, int] = {role_keys[i]: i for i in range(len(role_keys))}
        self.has_displayed_instructions = {agent_id: False for agent_id in self.role_keys_inv}
    
    def set_agent_information(self, user_agent: Agent, asst_agent: Agent) -> list[Agent]:
        """Sets up the agent information across the swarm simulation."""
        # set the roles and list of agents
        self.agents = [user_agent, asst_agent]
        # check the agent identifiers
        agent_ids = set()
        for agent in self.agents:
            if agent.id in agent_ids:
                raise ValueError(f"{agent.id} already seen in the list of agent identifiers")
            agent_ids.add(agent.id)
        # set the agent information
        self.role_keys: list[MessageRole] = [agent.role for agent in self.agents]
        self.set_agent_role_information(self.role_keys)
        return self.agents
    
    
    """operation helper functions"""
    
    def get_next_user_goal(self, user_goals: list[str], user_goal_ind: int) -> tuple[str | None, int]:
        next_user_goal = None
        next_user_goal_ind = user_goal_ind
        # prompt the user goals
        if self.user_prompting_mode == "all-tasks":
            if self.conversation_mode == "interactive":
                next_user_goal = (
                    "These are your pending requests."
                    " Ask the assistant for them one at a time."
                    " Do not ask for a later request until the current request is completed or clearly blocked."
                )
            else:
                next_user_goal = (
                    "Please help me with the following requests in order."
                    " Complete or clearly block each request before starting the next one."
                )
            for i in range(len(user_goals)): next_user_goal += f"\n{i+1}. {user_goals[i]}"
            next_user_goal_ind = len(user_goals)
        else:
            if user_goal_ind < len(user_goals): next_user_goal = user_goals[user_goal_ind]
            next_user_goal_ind = user_goal_ind + 1
        # no more user goals
        if user_goal_ind >= len(user_goals):
            if not next_user_goal: next_user_goal = ""
            else: next_user_goal += '\n'
            next_user_goal += "You have no other goals."
        return next_user_goal, next_user_goal_ind
    
    def update_active_agent_idx(self, active_agent_idx:int, tool_use:bool=False) -> int:
        if self.conversation_mode == "one-round": return active_agent_idx
        return (1 - active_agent_idx) if not tool_use else active_agent_idx
    
    def histmsg_to_activeagtmsg(self, hist_msg: HistoryMessage, active_agent_idx: int) -> dict | None:
        """
        Converst the history message to an active agent message.
        Notes:
        * checks the visibility of the history messages to make sure the active agent has the proper messages visible
        * rejects empty messages for the other role
        """
        # check permissions first
        hist_msg_role: HistoryMessageRole = hist_msg.role
        if hist_msg_role.permissions and self.role_keys[active_agent_idx] not in hist_msg_role.permissions: return None
        # filter for each message type
        msg = hist_msg.to_dict()
        msg_role = msg[SWARM_KEYS.ROLE] = hist_msg_role.message_role # covers the "tool" and "system" case
        if "tool" == msg_role:
            # filter the domain results so tuples turn into actual results
            try: msg_content = eval(msg[SWARM_KEYS.CONTENT])
            except: return msg # tool call error, leave as is
            content = msg_content[1] if isinstance(msg_content, tuple) else msg_content
            msg[SWARM_KEYS.CONTENT] = str(content)
        elif "system" == msg_role: pass
        elif msg_role in self.role_keys_inv:
            if self.role_keys_inv[msg[SWARM_KEYS.ROLE]] != active_agent_idx and (SWARM_KEYS.CONTENT not in msg or not msg[SWARM_KEYS.CONTENT]):
                return None # reject empty messages for the other role
            msg[SWARM_KEYS.ROLE] = self.role_keys[1 - abs(active_agent_idx - self.role_keys_inv[msg[SWARM_KEYS.ROLE]])] # the active user is always the "assistant"
            if hist_msg_role.check_permissions(self.role_keys[active_agent_idx]):
                msg[SWARM_KEYS.TOOL_CALLS] = None # hiding the tool calls of the other agent
        else:
            self.logger.warning(f"unrecognized role: {msg_role}, skipping for now")
            return None
        return msg
    
    def tqdm_input(self, prompt: str) -> str:
        if self.pbar:
            with self.pbar.external_write_mode():
                answer = input(prompt)
            self.pbar.refresh()
            self.pbar.display()
        else: answer = input(prompt)
        return answer
    
    def cyan_text(self, text: str) -> str: return f"{Fore.CYAN}{text}{Style.RESET_ALL}"
    
    def magenta_text(self, text: str) -> str: return f"{Fore.MAGENTA}{text}{Style.RESET_ALL}"
    
    def hist_msg_to_log_msg(self, msg: HistoryMessage, active_agent: Agent | None = None) -> str:
        msg_dict = copy.deepcopy(msg.to_dict())
        msg_dict[SWARM_KEYS.ROLE] = str(msg.role)
        display_name = msg_dict['role']
        model = active_agent.client.model_name_huggingface if active_agent is not None and active_agent.client is not None else None
        return (
            f"{display_name}" if model is None else f"{display_name} ({model})"
            f"\n{get_json_str(msg_dict)}"
        )
    
    def needs_one_round_next_goal_repair(
        self,
        *,
        active_agent: Agent,
        agent_function_names: set[str],
        msg: HistoryCompletionMessage,
    ) -> bool:
        return (
            self.next_goal.__name__ in agent_function_names
            and active_agent.role == self.asst_role
            and not msg.tool_calls
            and not (msg.content or "").strip()
        )
    
    
    """operations"""
    
    def add_user_goal(
        self,
        history: list[HistoryMessage],
        user_goal: str,
    ):
        # adding the user goals, system prompt only for <role> "system - <role>", system prompt for both "system" or "system - user assistant"
        if self.conversation_mode not in ["interactive", "one-round"]: return
        match self.conversation_mode:
            case "interactive":
                new_message = HistorySimpleMessage(
                    role = HistoryMessageRole(message_role="system", permissions={self.user_role}),
                    content = user_goal
                )
            case "one-round":
                new_message = HistorySimpleMessage(
                    role = HistoryMessageRole(message_role=self.user_role),
                    content = user_goal
                )
        history.append(new_message)
    
    def update_active_agent(
        self,
        history: list[HistoryMessage],
        agents: list[Agent],
        active_agent_idx: int
    ) -> tuple[Agent, list[dict], list[bool]]:
        """
        Both simulated user and assistant think they are both assistants.
        Note that the list of messages inputted to the completion must be a list of dicts.
        Returns:
            tuple[Agent, list[dict], list[bool]]:
                `active_agent` (Agent): current active agent.
                `active_agent_history` (list[dict]): the history that is visible to the active agent.
                `history_mask` (list[bool]): the boolean mask put over the history to make the agent_history.
        """
        # switch the active agent
        active_agent: Agent = agents[active_agent_idx]
        # switch the history roles
        active_agent_history: list[dict] = []
        history_mask: list[bool] = []
        for message in history:
            new_message = self.histmsg_to_activeagtmsg(message, active_agent_idx)
            if new_message is not None: active_agent_history.append(new_message)
            history_mask.append(new_message is not None)
        # return the active agent and the agent history
        return active_agent, active_agent_history, history_mask
    
    async def get_chat_completion(
        self,
        agent: Agent,
        agent_history: list[dict],
    ) -> ChatCompletionImitator:
        """
        Requests a response from the agent, human or LLM.
        Take note that the return type is not guaranteed to be `ChatCompletion`. In the example of ChatGPT, it is `ChatCompletionMessage`, imported from their library.
        Humans can submit a list of tool calls:
        <tool_call> login_user {"username": "john_doe", "identification": "padoesshnwojord"} </tool_call>
        <tool_call> transfer_funds {"username": "alice", "destination_username": "bob", "amount": 100.0, "unit": "dollar"} </tool_call>
        <tool_call> next_goal {} </tool_call>
        <tool_call> exit_conversation {} </tool_call>
        """
        def extract_human_tool_call(human_input:str) -> tuple[str, list[ChatCompletionMessageToolCallImitator] | None]:
            """returns the tool calls and the new string without the tool calls."""
            tool_call_pattern = r"<tool_call>([\s\S]*?)</tool_call>"
            # remove the tool calls from the text
            human_input_notoolcalls = re.sub(tool_call_pattern, '', human_input)
            # process the tool calls
            tool_call_strings:list[str] = re.findall(tool_call_pattern, human_input, flags=re.DOTALL)
            tool_calls: list[ChatCompletionMessageToolCallImitator] = []
            if tool_call_strings:
                for tcs in tool_call_strings:
                    tcs = tcs.strip()
                    sep = tcs.find(' ') # first space should separate the function name from the arguments
                    function_imitator = FunctionImitator(name=tcs[:sep], arguments=tcs[sep+1:])
                    chatcompletion_imitator = ChatCompletionMessageToolCallImitator(function=function_imitator, id=f"call_{_generate_random_id()}", type="function")
                    tool_calls.append(chatcompletion_imitator)
            return human_input_notoolcalls.strip() if human_input_notoolcalls else "", tool_calls if tool_calls else None
        # testing, reusing human input methods
        if agent.agent_model_name and "testing" == agent.agent_model_name:
            testing_responses = agent.testing_responses
            testing_response = ""
            if testing_responses:
                testing_response_ind = 0
                for msg in agent_history:
                    if msg[SWARM_KEYS.ROLE] == self.asst_role: testing_response_ind += 1
                if testing_response_ind < len(testing_responses): testing_response = testing_responses[testing_response_ind]
            testing_input_parsed, testing_tool_calls = extract_human_tool_call(testing_response)
            return construct_chatcompletion(role=agent.role, content=testing_input_parsed, tool_calls=testing_tool_calls)
        # human inputs
        if agent.agent_model_name and "human" == agent.agent_model_name:
            # add color printing for input()
            human_input = self.tqdm_input(self.cyan_text(f"[{agent.role}] "))
            human_input_parsed, human_tool_calls = extract_human_tool_call(human_input)
            return construct_chatcompletion(role=agent.role, content=human_input_parsed, tool_calls=human_tool_calls)
        # use default response if there is one provided and no client is provided
        if agent.client is None:
            if agent.default_response:
                if agent.response_repeat:
                    return construct_chatcompletion(role=agent.role, content=agent.default_response)
                else:
                    # check if the default response is already in the history, if so, do not repeat it
                    default_response_found = False
                    msg_ind = 0
                    while not default_response_found and msg_ind < len(agent_history):
                        msg = agent_history[msg_ind]
                        if msg[SWARM_KEYS.CONTENT] == agent.default_response: default_response_found = True
                        msg_ind += 1
                    # only repeat the default response if it is not already in the history
                    if not default_response_found:
                        return construct_chatcompletion(role=agent.role, content=agent.default_response)
            return construct_chatcompletion(role=agent.role, content="No response.")
        # construct the list of tools
        tools = []
        for f in agent.functions:
            if callable(f): tools.append(function_to_json(f))
            elif isinstance(f, dict): tools.append(f)
            else: raise ValueError(f"Invalid function type: {type(f)}")
        messages = [{SWARM_KEYS.ROLE: "system", SWARM_KEYS.CONTENT: agent.instructions}] + agent_history # add the agent instructions temporarily
        self.logger.info(f"Getting chat completion for existing messages ({len(messages)=})")
        create_params = {
            "temperature": agent.temperature,
            "top_p": agent.top_p,
            "max_tokens": agent.max_tokens,
        }
        if tools:
            create_params["parallel_tool_calls"] = agent.parallel_tool_calls
        client = agent.client
        if client is None:
            raise RuntimeError("agent client unexpectedly missing after default-response handling.")
        mode = client.default_inference_mode()
        request = LLMRequest(
            messages=messages,
            tools=tools,
            mode=mode,
            tool_call_mode=agent.tool_call_mode,
            include_debugging_log=self.logger == NULL_LOGGER,
            params=create_params,
        )
        async def complete_with_run_cache():
            with use_local_cache(self.local_cache), use_provider_runtime_cache(self.provider_runtime_cache):
                return await client.complete_request(request)
        task = asyncio.create_task(complete_with_run_cache())
        try: completion = await task
        except (asyncio.CancelledError, KeyboardInterrupt):
            abort = getattr(client, "kill_process", None) or getattr(client, "abort", None)
            if abort:
                try: abort()
                except Exception: pass
            task.cancel()
            raise
        if completion is None:
            raise ProviderResponseError(f"{agent.name} returned no completion.")
        return completion
    
    def handle_function_result(self, result) -> Result:
        return handle_function_result(result=result, logger=self.logger)
    
    @copy_doc_from(handle_tool_calls_core)
    def handle_tool_calls(
        self,
        tool_calls: Sequence[ChatCompletionMessageToolCall | ChatCompletionMessageToolCallImitator],
        functions: Sequence[AgentFunction],
        agent_role: MessageRole,
        context_variables: dict | None = None,
    ) -> tuple[Response, int]:
        return handle_tool_calls_core(
            tool_calls=tool_calls,
            functions=functions,
            agent_role=agent_role,
            system=self.system,
            trigger_action_names=self.trigger_action_names,
            next_goal=self.next_goal,
            exit_conversation=self.exit_conversation,
            context_variables=context_variables,
            logger=self.logger
        )
    
    
    """displaying the conversation"""
    
    def activeagtmsg_to_histmsg(self, active_msg: dict, active_agent_idx: int) -> dict:
        """
        Best-effort inverse of `histmsg_to_activeagtmsg`.
        This reverses the role transformations that are recoverable, but it cannot
        reconstruct information that was discarded by the forward transform.
        """
        msg = copy.deepcopy(active_msg)
        active_msg_role = msg[SWARM_KEYS.ROLE]
        msg[SWARM_KEYS.ROLE] = hist_msg_role = HistoryMessageRole(message_role=active_msg_role)
        if active_msg_role in {"tool", "system"}: return msg
        elif active_msg_role in self.role_keys_inv:
            hist_msg_role.message_role = self.role_keys[1 - abs(active_agent_idx - self.role_keys_inv[active_msg_role])]
        else: self.logger.warning(f"unrecognized role: {active_msg_role}, skipping for now")
        return msg
    
    def display_conversation(
        self,
        agent: Agent,
        agent_history: list[dict],
        display_history: list[bool],
        history_mask: list[bool]
    ):
        prev_display_instr = self.has_displayed_instructions.get(agent.role)
        if prev_display_instr is None or agent.role not in self.has_displayed_instructions:
            raise ValueError(f"{agent.role} not one of the roles for Swarm: {self.has_displayed_instructions.keys()}")
        # derive what has been displayed from the agent_history
        display_history.extend([False] * max(0, len(history_mask) - len(display_history)))
        agent_history_indicies = [i for i in range(len(history_mask)) if history_mask[i]]
        # display instructions if first message
        if not prev_display_instr:
            tqdm.write(self.magenta_text(f"{agent.name} instructions:"))
            tqdm.write(agent.instructions)
            self.has_displayed_instructions[agent.role] = True
        # display up to the current message from the previous display
        displayed_conversation_list = dcl = []
        for i in range(len(agent_history)):
            if display_history[agent_history_indicies[i]]: continue
            else: display_history[agent_history_indicies[i]] = True
            msg = agent_history[i]
            hist_msg = self.activeagtmsg_to_histmsg(msg, self.role_keys_inv[agent.role] if agent.role in self.role_keys_inv else -1)
            content = msg[SWARM_KEYS.CONTENT] if hist_msg[SWARM_KEYS.ROLE].message_role != self.tool_role else (f"{msg['tool_name']} {msg['content']}")
            displayed_conversation_list.append((hist_msg[SWARM_KEYS.ROLE].message_role, content))
        if "human" == agent.agent_model_name:
            # if human, the input does not need to be printed for any of the histories
            # this works because the completion will be seen by all chat histories
            display_history.append(True)
        if not displayed_conversation_list: return
        # display the roles as the same length
        def encase_str_sbrack(s: str) -> str: return f"[{s}]"
        max_role_length = max([len(encase_str_sbrack(role)) for role, _ in dcl])
        def role_length_adjusted(role: str): return role + ' ' * (max_role_length - len(role))
        list_displayed_message = [self.cyan_text(f"{role_length_adjusted(encase_str_sbrack(role))}") + ' ' + content for role, content in dcl]
        displayed_conversation = '\n'.join(list_displayed_message)
        # print out the conversation
        tqdm.write(displayed_conversation)
    
    
    """run the conversation"""
    
    async def run_user_assistant_conversation(
        self,
        user_agent: Agent,
        asst_agent: Agent,
        user_goals: list[str],
        context_variables: dict | None = None,
        *,
        display_conversation_bool: bool = False
    ) -> tuple[list[dict], dict, list[LLMUsage], InteractionStateCode]:
        """
        Simulates the user assistant conversation across the task sequence.
        Keep in mind that while the `history` keeps the full tool call result, when passed to the agent as the `agent_history`,
        the tool calls only keep the result, and not if the function was successfully called.
        Args:
            user_agent (Agent): the user agent
            asst_agent (Agent): the assistant agent
            user_goals (list[str]): a list of user instructions (if interactive) or responses (if one round)
            context_variables (dict): context variables to use throughout the conversation
        Returns:
            list: list of the history of messages in the conversation
        """
        agents = self.set_agent_information(user_agent, asst_agent) # each agent has its own history (both playing assistant), user is 0, assistant is 1
        self.local_cache = LocalCache()
        self.provider_runtime_cache = ProviderRuntimeCache()
        def gather_function_names(agent: Agent) -> set[str]:
            agent_function_names = set()
            for f in agent.functions:
                if callable(f): agent_function_names.add(f.__name__)
                elif isinstance(f, dict): agent_function_names.add(f["function"]["name"])
            return agent_function_names
        agent_function_names = [gather_function_names(agent) for agent in agents]
        if context_variables is None: context_variables = {}
        self.display_conversation_bool = display_conversation_bool
        # loading the conversation variables
        max_turns = self.max_turns_per_goal * len(user_goals)
        max_actions = self.max_actions_per_goal * len(user_goals)
        max_turns_conversation = self.max_turns_per_conversation
        num_turns, num_actions = 0, 0
        next_goal_repair_attempts = 0
        max_next_goal_repair_attempts = len(user_goals) + 2
        execute_tools = self.execute_tools
        empty_message_repair_attempts = 0
        max_empty_message_repair_attempts = 2 * len(user_goals) + 4
        actions: list[ChatCompletionMessageToolCallImitator] = []
        # starts the conversation
        history: list[HistoryMessage] = [] # the whole history of the conversation, a list of ChatCompletionMessage dictionaries
        display_history: list[bool] = [] # whether the history has been displayed or not
        active_agent_idx = 0 if self.conversation_mode != "one-round" else 1
        user_goal, user_goal_ind = self.get_next_user_goal(user_goals, 0)
        if user_goal: self.add_user_goal(history, user_goal)
        active_agent, active_agent_history, history_mask = self.update_active_agent(history, agents, active_agent_idx)
        # run the conversation until max_turns or until the active agent is None
        run_usage: list[LLMUsage] = []
        interaction_state: InteractionStateCode = "complete"
        while (
            len(history) < max_turns_conversation
            and num_turns < max_turns
            and num_actions < max_actions
            and active_agent
        ):
            # display the conversation
            if self.display_conversation_bool or "human" == active_agent.agent_model_name:
                self.display_conversation(active_agent, active_agent_history, display_history, history_mask)
            # get completion with current history, preserving progress if provider retries are exhausted
            try:
                completion = await self.get_chat_completion(
                    agent=active_agent,
                    agent_history=active_agent_history,
                )
            except RetryExhausted:
                interaction_state = "incomplete"
                break
            chat_msg = completion.choices[0].message
            requested_model = active_agent.client.model_name if active_agent.client else active_agent.agent_model_name
            run_usage.append(LLMUsage(
                model=completion.model,
                provider=active_agent.client.provider if active_agent.client else None,
                usage=completion.usage,
                requested_model=requested_model,
            ))
            # convert the chat message to a history message, chat_msg is not always ChatCompletionImitator
            try:
                msg = chat_completion_message_to_history_completion_message(
                    chat_msg,
                    active_agent_role=active_agent.role,
                )
                empty_message_repair_attempts = 0
            except ValueError as e:
                self.logger.error(
                    "Invalid empty message from %s (%s): %s",
                    active_agent.name,
                    active_agent.client.model_name if active_agent.client else active_agent.agent_model_name,
                    chat_msg,
                )
                empty_message_repair_attempts += 1
                if empty_message_repair_attempts > max_empty_message_repair_attempts: raise
                repair_msg = HistorySimpleMessage(
                    role=HistoryMessageRole(message_role=self.system_role, permissions={active_agent.role}),
                    content=(
                        "Your previous response was empty. "
                        "You must either provide a text response or call one of your available tools. "
                        "Do not return an empty message."
                    ),
                )
                history.append(repair_msg)
                self.logger.warning(self.hist_msg_to_log_msg(repair_msg, active_agent))
                active_agent, active_agent_history, history_mask = self.update_active_agent(
                    history,
                    agents,
                    active_agent_idx,
                )
                continue
            if msg.content is None: msg.content = "" # OpenAI handler cannot handle null content
            history.append(msg)
            num_turns += 1
            self.logger.info(self.hist_msg_to_log_msg(msg, active_agent))
            # check if there is valid tool call, filtering for only the functions they have access to (except for human)
            if msg.tool_calls:
                for tool_call in msg.tool_calls:
                    if tool_call.function.name.lower() in ["none", "n/a"]:
                        msg.tool_calls = None
                        break
            if not msg.tool_calls or not execute_tools:
                if self.needs_one_round_next_goal_repair(
                    active_agent=active_agent,
                    agent_function_names=agent_function_names[active_agent_idx],
                    msg=msg
                ):
                    if next_goal_repair_attempts >= max_next_goal_repair_attempts:
                        msg = HistorySimpleMessage(
                            role=HistoryMessageRole(message_role="system"),
                            content=(
                                "Assistant repeatedly produced stable-outcome text without calling next_goal. "
                                "Ending conversation as a protocol failure."
                            ),
                        )
                        history.append(msg)
                        self.logger.error(self.hist_msg_to_log_msg(msg, active_agent))
                        break
                    repair_msg = HistorySimpleMessage(
                        role=HistoryMessageRole(message_role=self.system_role, permissions={self.asst_role}),
                        content=(
                            "The current request has reached a stable outcome. "
                            "Do not repeat the result. Call the `next_goal` tool now with empty arguments `{}`. "
                            "Do not include a new request or task details."
                        ),
                    )
                    history.append(repair_msg)
                    self.logger.warning(self.hist_msg_to_log_msg(repair_msg, active_agent))
                    next_goal_repair_attempts += 1
                active_agent_idx = self.update_active_agent_idx(active_agent_idx)
                self.logger.info(f"Ending turn... Switching to {agents[active_agent_idx].name}")
                active_agent, active_agent_history, history_mask = self.update_active_agent(history, agents, active_agent_idx)
                continue
            actions.extend(msg.tool_calls) # add the tool calls to the actions
            # handle the tool calls
            try: partial_response, trigger_actions_called = self.handle_tool_calls(msg.tool_calls, active_agent.functions, active_agent.role, context_variables)
            except:
                partial_response_messages = [
                    {
                        SWARM_KEYS.ROLE: HistoryMessageRole(message_role='tool', permissions={active_agent.role}),
                        "tool_call_id": mtc.id,
                        "tool_name": mtc.function,
                        SWARM_KEYS.CONTENT: "error"
                    }
                    for mtc in msg.tool_calls
                ]
                partial_response = Response(messages=partial_response_messages)
                trigger_actions_called = 0
            history_tool_messages = [dict_to_history_tool_message(resp_msg) for resp_msg in partial_response.messages]
            history.extend(history_tool_messages) # add the tool call response to the history, and the active agent's history
            num_actions += len(history_tool_messages)
            self.logger.info(f"Tool call response: {partial_response} {trigger_actions_called}")
            # check for the next action or exit conversation
            user_goal = None
            if trigger_actions_called:
                if check_options(trigger_actions_called, 0):
                    user_goal, user_goal_ind = self.get_next_user_goal(user_goals, user_goal_ind)
                    if user_goal_ind > len(user_goals) and not check_options(trigger_actions_called, 1):
                        trigger_actions_called = store_options(trigger_actions_called, 1, 1)
                    next_goal_repair_attempts = 0
                if check_options(trigger_actions_called, 1):
                    active_agent = None
                    history.append(HistorySimpleMessage(role=HistoryMessageRole(message_role="system"), content=f"{self.exit_conversation.__name__} was triggered."))
                    break
            # iterate to the next interaction
            active_agent_idx = self.update_active_agent_idx(active_agent_idx, user_goal is not None or len(msg.tool_calls) > 0)
            if user_goal:
                self.add_user_goal(history, user_goal)
                self.logger.info(self.hist_msg_to_log_msg(history[-1]))
            active_agent, active_agent_history, history_mask = self.update_active_agent(history, agents, active_agent_idx) # update the active agent's history
            if partial_response.agent: active_agent = partial_response.agent # update the environment, change active agent (usually when there are multiple assistant agents)
        # convert into a list of dictionaries and convert the history roles into proper strings
        history_dicts = [msg.to_dict() for msg in history]
        for i in range(len(history)):
            msg_dict = history_dicts[i]
            msg_dict[SWARM_KEYS.ROLE] = str(history[i].role)
        return history_dicts, self.system.helper_get_database(), run_usage, interaction_state
