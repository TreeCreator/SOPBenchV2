"""Tool-call and message serialization helpers for interactive generation."""

from __future__ import annotations

from typing import Any

from env.gen_helpers.chat_types import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageToolCallParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)


def get_expected_verifier_tool_name(first_task_in_sequence: bool) -> str:
    return "verify_candidate_initial_step" if first_task_in_sequence else "verify_candidate_iterative_step"

def _serialize_tool_call(tool_call: Any) -> ChatCompletionMessageToolCallParam:
    return {
        "id": getattr(tool_call, "id", ""),
        "type": getattr(tool_call, "type", "function"),
        "function": {
            "name": getattr(getattr(tool_call, "function", None), "name", ""),
            "arguments": getattr(getattr(tool_call, "function", None), "arguments", ""),
        },
    }


def _assistant_message_param(message: Any) -> ChatCompletionAssistantMessageParam:
    content = getattr(message, "content", None)
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        assistant_message: ChatCompletionAssistantMessageParam = {
            "role": "assistant",
            "tool_calls": [_serialize_tool_call(tc) for tc in tool_calls],
        }
        if content is not None:
            assistant_message["content"] = content
        return assistant_message
    assistant_content = content if isinstance(content, str) else ""
    return {"role": "assistant", "content": assistant_content}


def _system_message(content: str) -> ChatCompletionSystemMessageParam:
    return {"role": "system", "content": content}


def _user_message(content: str) -> ChatCompletionUserMessageParam:
    return {"role": "user", "content": content}


def _tool_message(tool_call_id: str, content: str) -> ChatCompletionToolMessageParam:
    return {"role": "tool", "tool_call_id": tool_call_id, "content": content}

__all__ = [
    "get_expected_verifier_tool_name",
    "_serialize_tool_call",
    "_assistant_message_param",
    "_system_message",
    "_user_message",
    "_tool_message",
]
