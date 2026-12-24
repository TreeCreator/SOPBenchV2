"""Anthropic interface for Claude models."""

from llm.helpers.schema_keys import SWARM_KEYS
from llm.helpers.types import (
    is_empty,
    Function,
    Choice,
    ChatCompletionMessageToolCall,
    ChatCompletionMessage,
    CompletionTokensDetails, 
    PromptTokensDetails,
    CompletionUsage,
    ChatCompletion,
    ProviderCredentialError,
    ProviderRequestError,
)
from llm.helpers.util import _generate_random_id
from llm.providers.constants import ANTHROPIC_TO_BEDROCK_MODELS
from llm.helpers.retry import async_retry_call
from llm.providers.provider_base import ANTHROPIC_RUNTIME, DEFAULT_RETRY_POLICIES

import base64
import copy
import httpx
import json
import time
from dataclasses import dataclass
from logging import Logger
from typing import Any, ClassVar

from anthropic import AsyncAnthropic
from anthropic.lib.bedrock import AsyncAnthropicBedrock
from anthropic.types import TextBlock, ToolUseBlock, ThinkingBlock


"""Anthropic token usage details"""

@dataclass
class AnthropicPromptTokensDetails(PromptTokensDetails):
    additional_token_fields: ClassVar[tuple[str, ...]] = (
        "cached_tokens",
        "cache_creation_tokens",
    )
    cache_creation_tokens: int | None = None
    cache_creation_5m_tokens: int | None = None
    cache_creation_1h_tokens: int | None = None


"""Converting Anthropic messages to the OpenAI format"""

def convert_anthropic_to_openai_format(anthropic_response) -> ChatCompletion:
    """Convert Claude API response format to OpenAI ChatCompletion object."""
    choices = []
    # Handle both direct Claude response and OpenAI format
    if hasattr(anthropic_response, 'content'):
        # Direct Claude response
        content_blocks = anthropic_response.content
    else:
        # OpenAI format response
        content_blocks = anthropic_response.choices[0].message.content
    # Process each content block
    tool_calls = []
    text_content = None
    thinking_content = None
    thinking_signature = None
    if isinstance(content_blocks, list):
        # Handle list of content blocks
        for block in content_blocks:
            if block.type == 'text':
                text_content = block.text
            elif block.type == 'thinking':
                thinking_signature = block.signature
                thinking_content = block.thinking
            elif block.type == 'tool_use':
                tool_calls.append(
                    ChatCompletionMessageToolCall(
                        id=block.id,
                        type='function',
                        function=Function(
                            name=block.name,
                            arguments=json.dumps(block.input)
                        )
                    )
                )
    else:
        # Handle string content
        text_content = content_blocks
    if not tool_calls and not (text_content or "").strip():
        text_content = "No response." # no empty responses
    # Create the message
    message = ChatCompletionMessage(
        role='assistant',
        content=text_content,
        thinking=thinking_content,
        thinking_signature=thinking_signature,
        tool_calls=tool_calls if tool_calls else None
    )
    # Create the choice
    choice = Choice(
        finish_reason='stop' if hasattr(anthropic_response, 'stop_reason') and anthropic_response.stop_reason == 'end_turn' 
                     else getattr(anthropic_response, 'stop_reason', 'stop'),
        index=0,
        logprobs=None,
        message=message
    )
    choices.append(choice)
    # Create usage details
    if hasattr(anthropic_response, 'usage'):
        # Handle both OpenAI and Claude usage formats
        usage_obj = anthropic_response.usage
        completion_tokens = getattr(usage_obj, 'output_tokens', 
                                  getattr(usage_obj, 'completion_tokens', 0))
        prompt_tokens = getattr(usage_obj, 'input_tokens',
                              getattr(usage_obj, 'prompt_tokens', 0))
        cached_tokens = getattr(usage_obj, 'cache_read_input_tokens', None)
        cache_creation_tokens = getattr(usage_obj, 'cache_creation_input_tokens', None)
        cache_creation = getattr(usage_obj, 'cache_creation', None)
        cache_creation_5m_tokens = getattr(cache_creation, 'ephemeral_5m_input_tokens', None)
        cache_creation_1h_tokens = getattr(cache_creation, 'ephemeral_1h_input_tokens', None)
        if cache_creation_tokens is None and cache_creation is not None:
            cache_creation_tokens = (cache_creation_5m_tokens or 0) + (cache_creation_1h_tokens or 0)
        output_tokens_details = getattr(usage_obj, 'output_tokens_details', None)
        reasoning_tokens = getattr(output_tokens_details, 'thinking_tokens', None)
        completion_tokens_details = CompletionTokensDetails(reasoning_tokens=reasoning_tokens)
        prompt_tokens_details = AnthropicPromptTokensDetails(
            cached_tokens=cached_tokens,
            cache_creation_tokens=cache_creation_tokens,
            cache_creation_5m_tokens=cache_creation_5m_tokens,
            cache_creation_1h_tokens=cache_creation_1h_tokens,
        )
        completion_tokens = completion_tokens_details.get_total_tokens(completion_tokens)
        prompt_tokens = prompt_tokens_details.get_total_tokens(prompt_tokens)
        usage = CompletionUsage(
            completion_tokens=completion_tokens,
            prompt_tokens=prompt_tokens,
            total_tokens=completion_tokens + prompt_tokens,
            completion_tokens_details=completion_tokens_details,
            prompt_tokens_details=prompt_tokens_details,
        )
    else:
        # Default usage if not available
        usage = CompletionUsage(
            completion_tokens=0,
            prompt_tokens=0,
            total_tokens=0,
            completion_tokens_details=CompletionTokensDetails(),
            prompt_tokens_details=AnthropicPromptTokensDetails()
        )
    # Create the complete ChatCompletion object
    return ChatCompletion(
        id=f'chatcmpl-{_generate_random_id()}',
        choices=choices,
        created=int(time.time()),
        model=getattr(anthropic_response, 'model', 'claude-3'),
        object='chat.completion',
        system_fingerprint=f'fp_{_generate_random_id(8)}',
        usage=usage
    )

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

def format_tool_input(tools):
    formatted_tools = []
    for tool in tools:
        function = tool["function"] if "function" in tool else tool
        formatted_tool = {
            "name": function["name"],
            "description": function["description"],
            "input_schema": function["parameters"],
        }
        formatted_tools.append(formatted_tool)
    return formatted_tools

def _is_empty_bedrock_api_key(bedrock_api_key: dict[str, Any]) -> bool:
    return any(is_empty(value) for value in bedrock_api_key.values())

def _build_async_anthropic_client(
    api_key: str | None,
    bedrock_api_key: dict[str, Any] | None,
    timeout: float | httpx.Timeout | None,
) -> AsyncAnthropic | AsyncAnthropicBedrock:
    if bedrock_api_key and not _is_empty_bedrock_api_key(bedrock_api_key): return AsyncAnthropicBedrock(**bedrock_api_key, timeout=timeout, max_retries=0)
    if api_key and not is_empty(api_key): return AsyncAnthropic(api_key=api_key, timeout=timeout, max_retries=0)
    raise ProviderCredentialError("no anthropic api key found")

def _apply_anthropic_cache_control(
    system_message: list[dict[str, Any]] | None,
    formatted_tools: list[dict[str, Any]],
    cache_control: dict[str, Any],
) -> None:
    if system_message:
        system_message[-1]["cache_control"] = copy.deepcopy(cache_control)
    elif formatted_tools:
        formatted_tools[-1]["cache_control"] = copy.deepcopy(cache_control)

def _build_anthropic_create_params(
    model,
    messages,
    tools = None,
    max_tokens = 1024,
    temperature = 0.7,
    bedrock_api_key: dict[str, Any] | None = None, # needs the keys "aws_access_key", "aws_secret_key", and "aws_region"
    cache_control: dict[str, Any] | None = None,
    reasoning_budget_tokens: int | None = None,
) -> dict[str, Any]:
    message_list = []
    system_message = None
    # Format the messages in Claude's format
    for _message in messages:
        # avoid modifying the original message
        message = copy.deepcopy(_message)
        if isinstance(message, dict):
            if message[SWARM_KEYS.ROLE] == "system":
                system_message = [{"type": "text", "text": message[SWARM_KEYS.CONTENT]}]
                continue
            elif message[SWARM_KEYS.ROLE] == "user":
                # only keep the role and content for user messages
                # avoid the additional field from assistant role
                message_list.append(
                    {
                        SWARM_KEYS.ROLE: "user",
                        SWARM_KEYS.CONTENT: message[SWARM_KEYS.CONTENT]
                    }
                ) 
            elif message[SWARM_KEYS.ROLE] == "assistant":
                if message.get(SWARM_KEYS.TOOL_CALLS, None):
                    assistant_messages = []
                    if "thinking" in message and "thinking_signature" in message:
                        if message.get("thinking_signature", None) and message.get("thinking_signature", None):
                            thinking_block = ThinkingBlock(thinking=message["thinking"], 
                                                           signature=message["thinking_signature"], 
                                                           type="thinking")
                            assistant_messages.append(thinking_block)
                    if message[SWARM_KEYS.CONTENT]:
                        assistant_messages.append(TextBlock(text=message[SWARM_KEYS.CONTENT], type="text"))
                    for tool_call in message[SWARM_KEYS.TOOL_CALLS]:
                        assistant_messages.append(ToolUseBlock(
                            id=tool_call["id"], 
                            name=tool_call["function"]["name"], 
                            input=json.loads(tool_call["function"]["arguments"]),
                            type="tool_use"
                        ))
                    message_list.append({
                        SWARM_KEYS.ROLE: "assistant",
                        SWARM_KEYS.CONTENT: assistant_messages
                    })
                elif message.get(SWARM_KEYS.CONTENT, None):
                    message_list.append({
                        SWARM_KEYS.ROLE: "assistant",
                        SWARM_KEYS.CONTENT: message[SWARM_KEYS.CONTENT]
                    })
                else:
                    pass
            elif message[SWARM_KEYS.ROLE] == "tool":
                message_list.append({
                    SWARM_KEYS.ROLE: "user",
                    SWARM_KEYS.CONTENT: [{
                        "type": "tool_result",
                        "tool_use_id": message["tool_call_id"],
                        SWARM_KEYS.CONTENT: str(message[SWARM_KEYS.CONTENT]),
                    }]
                })
        # only the assistant message is not dict but ChatCompletionMessage
        elif isinstance(message, ChatCompletionMessage):
            assert message.role == "assistant"
            if message.tool_calls:
                assistant_messages = []
                if message.content:
                    assistant_messages.append(TextBlock(text=message.content, type="text"))
                for tool_call in message.tool_calls:
                    assistant_messages.append(ToolUseBlock(
                        id=tool_call.id, 
                        name=tool_call.function.name, 
                        input=json.loads(tool_call.function.arguments),
                        type="tool_use"
                    ))
                message_list.append({
                    SWARM_KEYS.ROLE: "assistant",
                    SWARM_KEYS.CONTENT: assistant_messages
                })
            elif message.content:
                message_list.append({
                    SWARM_KEYS.ROLE: "assistant",
                    SWARM_KEYS.CONTENT: message.content
                })
            else:
                raise ProviderRequestError(f"Invalid assistant message: {message}")
        else:
            raise ProviderRequestError(f"Invalid message type: {type(message)}")
    # Format tools for Claude
    formatted_tools = format_tool_input(tools) if tools else []
    if cache_control and (not bedrock_api_key or _is_empty_bedrock_api_key(bedrock_api_key)):
        _apply_anthropic_cache_control(system_message, formatted_tools, cache_control)
    # Change the model name to the Bedrock model name as needed
    model_used = ANTHROPIC_TO_BEDROCK_MODELS[model] if bedrock_api_key and not _is_empty_bedrock_api_key(bedrock_api_key) else model
    create_params = {
        "model": model_used,
        "max_tokens": max_tokens,
        "system": system_message,
        "messages": message_list,
        "tools": formatted_tools,
        "temperature": temperature,
    }
    if reasoning_budget_tokens is not None:
        create_params["max_tokens"] = reasoning_budget_tokens + max_tokens
        create_params["thinking"] = {"type": "enabled", "budget_tokens": reasoning_budget_tokens}
    return create_params

def _build_anthropic_retry_policy(max_retries: int | None):
    policy = copy.deepcopy(DEFAULT_RETRY_POLICIES["anthropic"])
    policy.max_attempts = max_retries or ANTHROPIC_RUNTIME.retry_max_attempts
    return policy


"""Claude chat completion in the OpenAI format"""

async def async_anthropic_chat_completion_openai_format(
    model,
    messages,
    tools = None,
    n = 1,
    max_tokens = 1024,
    temperature = 0.7,
    top_p = 1.0,
    max_retries: int | None = None,
    api_key: str | None = None,
    bedrock_api_key: dict[str, Any] | None = None, # needs the keys "aws_access_key", "aws_secret_key", and "aws_region"
    stop=None,
    logprobs=False,
    timeout: float | httpx.Timeout | None = None,
    logger: Logger | None = None,
    cache_control: dict[str, Any] | None = None,
    reasoning_budget_tokens: int | None = None,
) -> ChatCompletion | None:
    assert n == 1
    client = _build_async_anthropic_client(api_key, bedrock_api_key, timeout)
    create_params = _build_anthropic_create_params(
        model=model,
        messages=messages,
        tools=tools,
        max_tokens=max_tokens,
        temperature=temperature,
        bedrock_api_key=bedrock_api_key,
        cache_control=cache_control,
        reasoning_budget_tokens=reasoning_budget_tokens,
    )
    policy = _build_anthropic_retry_policy(max_retries)
    completion = await async_retry_call(
        lambda: client.messages.create(**create_params),
        policy=policy,
        logger=logger,
    )
    if completion is None: return None
    return convert_anthropic_to_openai_format(completion)
