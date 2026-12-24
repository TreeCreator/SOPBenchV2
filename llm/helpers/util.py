"""Utility functions used in swarm"""

from llm.helpers.schema_keys import SWARM_KEYS
from llm.helpers.types import (
    MessageRole,
    ChatCompletionMessageToolCall,
    ChatCompletionMessage,
    Choice,
    CompletionTokensDetails,
    PromptTokensDetails,
    CompletionUsage,
    ChatCompletion
)

import inspect
import json
import random
import time
from datetime import datetime
from typing import Any


def _generate_random_id(length: int = 24) -> str:
    """Generate a random ID string."""
    characters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
    return ''.join(random.choice(characters) for _ in range(length))

def ChatCompletionMessage_to_dict(msg) -> dict[str, Any]:
    """Convert ChatCompletionMessage to a dict."""
    try:
        msg_dict = msg.to_dict()
        return msg_dict
    except Exception as e:
        # Convert ChatCompletionMessage to dict and print
        msg_dict = {
            SWARM_KEYS.ROLE: msg.role,
            SWARM_KEYS.CONTENT: msg.content,
        }
        # Add tool_calls if present
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            tool_calls = []
            for tool_call in msg.tool_calls:
                tool_call_dict = {
                    "id": tool_call.id,
                    "type": tool_call.type,
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments
                    }
                }
                tool_calls.append(tool_call_dict)
            msg_dict[SWARM_KEYS.TOOL_CALLS] = tool_calls
        return msg_dict

def construct_chatcompletion(
    role: MessageRole,
    content: str,
    tool_calls: list[ChatCompletionMessageToolCall] | None = None
) -> ChatCompletion:
    choices = [Choice(
        finish_reason="stop",
        index=0,
        logprobs=None,
        message=ChatCompletionMessage(
            content=content,
            role=role,
            tool_calls=tool_calls,
            function_call=None,
            refusal=None,
            audio=None
        )
    )]
    return ChatCompletion(
        id=f'chatcmpl-{_generate_random_id()}',
        choices=choices,
        created=int(time.time()),
        model="None",
        object='chat.completion',
        system_fingerprint=f'fp_{_generate_random_id(8)}',
        usage=CompletionUsage(
            completion_tokens=0,
            prompt_tokens=0,
            total_tokens=0,
            completion_tokens_details=CompletionTokensDetails(),
            prompt_tokens_details=PromptTokensDetails()
        )
    )

def debug_print(debug: bool, *args: str) -> None:
    if not debug: return
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    message = " ".join(map(str, args))
    print(f"\033[97m[\033[90m{timestamp}\033[97m]\033[90m {message}\033[0m")
    _ = input("Press Enter to continue...")

def merge_fields(target, source):
    for key, value in source.items():
        if isinstance(value, str):
            target[key] += value
        elif value is not None and isinstance(value, dict):
            merge_fields(target[key], value)

def merge_chunk(final_response: dict, delta: dict) -> None:
    delta.pop(SWARM_KEYS.ROLE, None)
    merge_fields(final_response, delta)
    tool_calls = delta.get(SWARM_KEYS.TOOL_CALLS)
    if tool_calls and len(tool_calls) > 0:
        index = tool_calls[0].pop("index")
        merge_fields(final_response[SWARM_KEYS.TOOL_CALLS][index], tool_calls[0])

def function_to_json(func) -> dict:
    """
    Converts a Python function into a JSON-serializable dictionary
    that describes the function's signature, including its name,
    description, and parameters.
    Args:
        func: The function to be converted.
    Returns:
        A dictionary representing the function's signature in JSON format.
    """
    type_map = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
        type(None): "null",
    }
    try: signature = inspect.signature(func)
    except ValueError as e:
        raise ValueError(f"Failed to get signature for function {func.__name__}: {str(e)}")
    parameters = {}
    for param in signature.parameters.values():
        try: param_type = type_map.get(param.annotation, "string")
        except KeyError as e:
            raise KeyError(f"Unknown type annotation {param.annotation} for parameter {param.name}: {str(e)}")
        parameters[param.name] = {"type": param_type}
    required = [
        param.name
        for param in signature.parameters.values()
        if param.default == inspect._empty
    ]
    return {
        "type": "function",
        "function": {
            "name": func.__name__,
            "description": func.__doc__ or "",
            "parameters": {
                "type": "object",
                "properties": parameters,
                "required": required,
            },
        },
    }

def display_messages(messages: list[dict[str, Any] | ChatCompletionMessage]) -> None:
    """Display messages in a formatted way.
    Args:
        messages: List of messages, each can be either a dict or ChatCompletionMessage
    """
    for msg in messages:
        if isinstance(msg, dict): print(json.dumps(msg, indent=4))
        else:
            # Convert ChatCompletionMessage to dict and print
            msg_dict = {
                SWARM_KEYS.ROLE: msg.role,
                SWARM_KEYS.CONTENT: msg.content,
            }
            # Add tool_calls if present
            if hasattr(msg, 'tool_calls') and msg.tool_calls:
                tool_calls = []
                for tool_call in msg.tool_calls:
                    tool_call_dict = {
                        "id": tool_call.id,
                        "type": tool_call.type,
                        "function": {
                            "name": tool_call.function.name,
                            "arguments": tool_call.function.arguments
                        }
                    }
                    tool_calls.append(tool_call_dict)
                msg_dict[SWARM_KEYS.TOOL_CALLS] = tool_calls
            print(json.dumps(msg_dict, indent=4))
        print("---")  # Add separator between messages
