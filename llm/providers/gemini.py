from llm.helpers.schema_keys import SWARM_KEYS
from llm.helpers.types import (
    Function, 
    ChatCompletionMessageToolCall, 
    CompletionUsage, 
    ChatCompletion,
    CompletionTokensDetails, 
    PromptTokensDetails,
    Choice,
    ChatCompletionMessage,
    GeminiChatCompletionMessageToolCall,
    ProviderResponseError
)
from llm.helpers.util import _generate_random_id
from llm.helpers.retry import ProviderHTTPError, async_retry_call
from llm.providers.provider_base import GEMINI_RUNTIME, DEFAULT_RETRY_POLICIES

import asyncio
import time
import re
import json
import copy
import httpx
import threading
import traceback
from dataclasses import dataclass
from logging import Logger
from typing import Any, ClassVar, NotRequired, Literal, Optional, TypedDict
from typing_extensions import TypeIs


"""Gemini force stopping"""

_gemini_abort_generation = 0
_gemini_abort_lock = threading.Lock()

class GeminiAbortRequested(RuntimeError):
    """Raised when an in-flight Gemini request is aborted during shutdown."""

def request_abort() -> None:
    """Signal all currently in-flight Gemini calls to abort at the next poll point."""
    global _gemini_abort_generation
    with _gemini_abort_lock:
        _gemini_abort_generation += 1

def _current_abort_generation() -> int:
    with _gemini_abort_lock:
        return _gemini_abort_generation

def _raise_if_aborted(start_generation: int) -> None:
    if _current_abort_generation() != start_generation:
        raise GeminiAbortRequested("Gemini request aborted during shutdown.")

async def _async_interruptible_sleep(seconds: float, start_generation: int, *, step: float = 0.1) -> None:
    deadline = time.monotonic() + max(0.0, seconds)
    while True:
        _raise_if_aborted(start_generation)
        remaining = deadline - time.monotonic()
        if remaining <= 0: return
        await asyncio.sleep(min(step, remaining))


"""Gemini token usage details"""

@dataclass
class GeminiPromptTokensDetails(PromptTokensDetails):
    additional_token_fields: ClassVar[tuple[str, ...]] = ("tool_input_tokens",)
    tool_input_tokens: int | None = None

@dataclass
class GeminiCompletionTokensDetails(CompletionTokensDetails):
    additional_token_fields: ClassVar[tuple[str, ...]] = ("reasoning_tokens",)
    content_tokens: int | None = None


"""Extracting the Gemini LLM call in the OpenAI format"""

def _extract_function_calls_and_text(candidate: dict) -> tuple[list[ChatCompletionMessageToolCall] | None, str | None]:
    parts = candidate.get(SWARM_KEYS.CONTENT, {}).get("parts", [])
    if not parts: return None, None
    tool_calls: list[ChatCompletionMessageToolCall] = []
    text_parts: list[str] = []
    for part in parts:
        if not isinstance(part, dict): continue
        if "functionCall" in part:
            fc = part["functionCall"]
            tool_calls.append(
                GeminiChatCompletionMessageToolCall(
                    id=fc.get("id") or f"call_{_generate_random_id()}",
                    type="function",
                    function=Function(
                        name=fc["name"],
                        arguments=json.dumps(fc.get("args", {})),
                    ),
                    thoughtSignature=part.get("thoughtSignature"),
                )
            )
        elif "text" in part and part["text"]:
            text_parts.append(part["text"])
    return (tool_calls or None), ("\n".join(text_parts) if text_parts else None)

def _create_message(
    tool_calls: Optional[list[ChatCompletionMessageToolCall]],
    text_content: Optional[str],
) -> ChatCompletionMessage:
    if not tool_calls and not (text_content or "").strip():
        text_content = "No response." # no empty responses
    return ChatCompletionMessage(
        content=None if tool_calls else text_content,
        role="assistant",
        tool_calls=tool_calls,
        function_call=None,
        refusal=None,
        audio=None,
    )

def _create_usage(gemini_metadata: dict) -> CompletionUsage:
    """Create CompletionUsage from Gemini metadata."""
    completion_tokens_details = GeminiCompletionTokensDetails(
        content_tokens=gemini_metadata.get('candidatesTokenCount'),
        reasoning_tokens=gemini_metadata.get('thoughtsTokenCount'),
    )
    prompt_tokens_details = GeminiPromptTokensDetails(
        cached_tokens=gemini_metadata.get('cachedContentTokenCount'),
        tool_input_tokens=gemini_metadata.get('toolUsePromptTokenCount'),
    )
    completion_tokens = completion_tokens_details.get_total_tokens(
        gemini_metadata.get('candidatesTokenCount')
    )
    prompt_tokens = prompt_tokens_details.get_total_tokens(
        gemini_metadata.get('promptTokenCount')
    )
    return CompletionUsage(
        completion_tokens=completion_tokens,
        prompt_tokens=prompt_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        completion_tokens_details=completion_tokens_details,
        prompt_tokens_details=prompt_tokens_details,
    )

def normalize_gemini_schema(schema: dict | list):
    """Normalize OpenAI/JSON-Schema-style schemas into Gemini-compatible schemas."""
    if isinstance(schema, list):
        for item in schema: normalize_gemini_schema(item)
        return schema
    if not isinstance(schema, dict): return schema
    # Gemini does not accept {"type": ["string", "null"]}.
    # Convert it to {"type": "string", "nullable": True}.
    if isinstance(schema.get("type"), list):
        types = schema["type"]
        non_null_types = [t for t in types if t != "null"]
        schema["type"] = non_null_types[0] if non_null_types else "string"
        if "null" in types: schema["nullable"] = True
    # Remove unsupported strict JSON Schema fields.
    if "additionalProperties" in schema:
        del schema["additionalProperties"]
    # Your existing code expands anyOf at the top level, but nested anyOf can still survive.
    # For nullable anyOf, collapse it.
    if "anyOf" in schema:
        variants = schema["anyOf"]
        non_null_variants = [
            variant for variant in variants
            if not (isinstance(variant, dict) and variant.get("type") == "null")
        ]
        if len(non_null_variants) == 1:
            schema.pop("anyOf")
            schema.update(non_null_variants[0])
            if len(non_null_variants) != len(variants): schema["nullable"] = True
    if "properties" in schema and isinstance(schema["properties"], dict):
        for prop in schema["properties"].values():
            normalize_gemini_schema(prop)
    if "items" in schema:
        normalize_gemini_schema(schema["items"])
    return schema

def format_function_input(function: dict) -> dict:
    """Clean a function to remove unsupported properties in Gemini."""
    function = copy.deepcopy(function)
    if "parameters" not in function: return function
    normalize_gemini_schema(function["parameters"])
    properties = function["parameters"].get("properties", {})
    if not properties:
        del function["parameters"]
        return function
    # Transform anyOf parameters to multiple properties.
    new_properties = {}
    for key, property in properties.items():
        if "anyOf" in property:
            for any_of_idx, any_of in enumerate(property["anyOf"]):
                new_any_of = copy.deepcopy(any_of)
                normalize_gemini_schema(new_any_of)
                new_key = f"{key}_{any_of_idx}"
                new_properties[new_key] = new_any_of
            if key in function["parameters"].get("required", []):
                function["parameters"]["required"].remove(key)
        else:
            new_property = copy.deepcopy(property)
            normalize_gemini_schema(new_property)
            new_properties[key] = new_property
    function["parameters"]["properties"] = new_properties
    normalize_gemini_schema(function["parameters"])
    return function

def format_function_output(completion: ChatCompletion) -> ChatCompletion:
    """Clean the output of a function call to deal with **anyOf** parameters."""
    for choice in completion.choices:
        if choice.message.tool_calls:
            for tool_call in choice.message.tool_calls:
                # identification_1 -> identification (identification is a anyOf parameter)
                new_arguments = {}
                for key, value in json.loads(tool_call.function.arguments).items():
                    new_arguments[re.sub(r'_\d+$', '', key)] = value
                tool_call.function.arguments = json.dumps(new_arguments)
    return completion

def convert_gemini_to_openai_format(gemini_response: dict) -> ChatCompletion:
    """
    Convert Gemini API response format to OpenAI ChatCompletion object.
    Args:
        gemini_response: Dictionary containing Gemini API response
    Returns:
        ChatCompletion object in OpenAI format
    """
    # Process all candidates
    choices = []
    for idx, candidate in enumerate(gemini_response["candidates"]):
        # Create tool calls if present
        tool_calls, text_content = _extract_function_calls_and_text(candidate)
        # Create the message
        message = _create_message(tool_calls, text_content)
        # Create the choice
        choice = Choice(
            finish_reason=SWARM_KEYS.TOOL_CALLS if tool_calls else candidate["finishReason"].lower(),
            index=idx,
            logprobs=None,
            message=message,
        )
        choices.append(choice)
    # Create usage details
    usage = _create_usage(gemini_response["usageMetadata"])
    # Create the complete ChatCompletion object
    return ChatCompletion(
        id=f"chatcmpl-{_generate_random_id()}",
        choices=choices,
        created=int(time.time()),
        model=gemini_response["modelVersion"],
        object="chat.completion",
        system_fingerprint=f"fp_{_generate_random_id(8)}",
        usage=usage,
    )

class FunctionData(TypedDict):
    name: str
    arguments: str

class ToolCall(TypedDict):
    id: str
    function: FunctionData
    type: str
    thoughtSignature: NotRequired[str]

class Message(TypedDict):
    role: Literal["system", "user", "assistant", "model"]
    content: str
    tool_calls: NotRequired[list[ToolCall]]

class ToolMessage(TypedDict):
    role: Literal["tool"]
    content: str
    tool_name: str
    tool_call_id: str

def is_tool_message(message: Message | ToolMessage) -> TypeIs[ToolMessage]:
    return message[SWARM_KEYS.ROLE] == "tool"

def _build_gemini_request(
    model: str,
    messages: list[Message | ToolMessage],
    tools: list[dict[str, Any]] | None = None,
    n = 1,
    max_tokens = 1024,
    temperature = 0.7,
    top_p = 1.0,
    api_key: str | None = None,
    cached_content: str | None = None,
    api_version: str = "v1beta",
) -> tuple[int, str, dict[str, str], dict[str, Any]]:
    assert api_key is not None, "gemini api key is missing"
    start_generation = _current_abort_generation()
    gemini_safety_settings = [
        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
    ]
    gemini_generation_config = {
        "maxOutputTokens": max_tokens,
        "temperature": temperature,
        "topP": top_p,
        "candidateCount": int(n),
    }
    gemini_messages = []
    used_tools = {}
    sys_prompt = ""
    for message in messages:
        if message[SWARM_KEYS.ROLE] == "system":
            sys_prompt = message[SWARM_KEYS.CONTENT]
        elif message[SWARM_KEYS.ROLE] == "user":
            gemini_messages.append({SWARM_KEYS.ROLE: "user", "parts": [{"text": message[SWARM_KEYS.CONTENT]}]})
        elif message[SWARM_KEYS.ROLE] in ("assistant", "model"):
            tool_calls = message.get(SWARM_KEYS.TOOL_CALLS)
            if tool_calls:
                function_calls = []
                for tool_call in tool_calls:
                    part: dict[str, dict[str, str] | str] = {
                        "functionCall": {
                            "name": tool_call["function"]["name"],
                            "args": json.loads(tool_call["function"]["arguments"]),
                            "id": tool_call["id"],
                        }
                    }
                    if "thoughtSignature" in tool_call:
                        part["thoughtSignature"] = tool_call["thoughtSignature"]
                    function_calls.append(part)
                    used_tools[tool_call["id"]] = tool_call["function"]["name"]
                gemini_messages.append({SWARM_KEYS.ROLE: "model", "parts": function_calls})
            else:
                gemini_messages.append(
                    {SWARM_KEYS.ROLE: "model", "parts": [{"text": message[SWARM_KEYS.CONTENT]}]}
                )
        elif is_tool_message(message):
            gemini_messages.append({
                SWARM_KEYS.ROLE: "user",
                "parts": [{
                    "functionResponse": {
                        "id": message["tool_call_id"],
                        "name": used_tools[message["tool_call_id"]],
                        "response": {
                            "result": message[SWARM_KEYS.CONTENT]
                        }
                    }
                }]
            })
    gemini_system_instruction = (
        {"parts": [{"text": sys_prompt}]}
        if sys_prompt else None
    )
    if tools:
        func_declarations = []
        for tool in tools:
            function = format_function_input(tool["function"])
            function_declaration = {
                "name": function["name"],
                "description": function["description"],
            }
            if "parameters" in function:
                function_declaration["parameters"] = function["parameters"]
            func_declarations.append(function_declaration)
        gemini_tools = [{"function_declarations": func_declarations}]
    else:
        gemini_tools = None
    payload = {
        "contents": gemini_messages,
        "safetySettings": gemini_safety_settings,
        "generationConfig": gemini_generation_config,
    }
    if gemini_system_instruction:
        payload["system_instruction"] = gemini_system_instruction
    if gemini_tools:
        payload["tools"] = gemini_tools
    if cached_content:
        payload["cachedContent"] = cached_content
    headers = {"Content-Type": "application/json"}
    url = f"https://generativelanguage.googleapis.com/{api_version}/models/{model}:generateContent?key={api_key}"
    return start_generation, url, headers, payload

def _build_gemini_retry_policy(max_retries: int | None):
    policy = copy.deepcopy(DEFAULT_RETRY_POLICIES["gemini"])
    policy.max_attempts = max_retries or GEMINI_RUNTIME.retry_max_attempts
    return policy

def _gemini_httpx_timeout(timeout) -> httpx.Timeout | float | None:
    if isinstance(timeout, tuple): return httpx.Timeout(timeout[1], connect=timeout[0])
    return timeout

def _response_is_success(response) -> bool:
    ok = getattr(response, "ok", None)
    if ok is not None: return bool(ok)
    return bool(response.is_success)

def _parse_gemini_response(response, messages, tools, logger: Logger | None = None) -> ChatCompletion:
    try: completion_json = response.json()
    except ValueError as e:
        raise ProviderResponseError(
            f"Gemini returned non-JSON response "
            f"(status={response.status_code}): {response.text[:1000]}"
        ) from e
    if not _response_is_success(response):
        err = completion_json.get("error", {})
        http_err = ProviderHTTPError(
            provider="gemini",
            status_code=response.status_code,
            error_type=err.get("status", ""),
            message=err.get("message", response.text[:1000]),
            headers=response.headers,
        )
        if logger:
            logger.error({
                "error": str(http_err),
                "messages": messages,
                "tools": tools,
                "traceback": traceback.format_exc(),
            })
        raise http_err
    completion = convert_gemini_to_openai_format(completion_json)
    return format_function_output(completion)

async def async_gemini_chat_completion_openai_format(
    model: str,
    messages: list[Message | ToolMessage],
    tools: list[dict[str, Any]] | None = None,
    n = 1,
    max_tokens = 1024,
    temperature = 0.7,
    top_p = 1.0,
    max_retries: int | None = None,
    api_key: str | None = None,
    stop = None,
    logprobs = False,
    logger: Logger | None = None,
    cached_content: str | None = None,
    api_version: str = "v1beta",
) -> ChatCompletion | None:
    start_generation, url, headers, payload = _build_gemini_request(
        model,
        messages,
        tools,
        n,
        max_tokens,
        temperature,
        top_p,
        api_key,
        cached_content,
        api_version,
    )
    request_timeout = _gemini_httpx_timeout(GEMINI_RUNTIME.timeout)
    async with httpx.AsyncClient(timeout=request_timeout) as client:
        async def _do_request():
            _raise_if_aborted(start_generation)
            response = await client.post(url, headers=headers, json=payload)
            _raise_if_aborted(start_generation)
            return _parse_gemini_response(response, messages, tools, logger)
        return await async_retry_call(
            _do_request,
            policy=_build_gemini_retry_policy(max_retries),
            logger=logger,
            sleep_fn=lambda seconds: _async_interruptible_sleep(seconds, start_generation),
            abort_check=lambda: _raise_if_aborted(start_generation),
            abort_exceptions=(GeminiAbortRequested, KeyboardInterrupt, SystemExit),
        )


