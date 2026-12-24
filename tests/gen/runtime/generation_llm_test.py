"""
Tests the LLM mechanisms in the generation stage.

Supports both:
pytest testing/gen/runtime/generation_llm_test.py
"""

from env.generation import _build_model_completion_params
from env.gen_helpers.interactive.runtime import (
    InteractiveEventLogger,
    InteractiveRuntime,
    set_interactive_runtime,
)
from env.gen_helpers.interactive.task import async_generate_task_interactive

import copy
import json
import logging
from types import SimpleNamespace
from typing import Any, cast
from pydantic import BaseModel

import pytest

import env.generation_baseline as generation_module
import env.gen_helpers.task_generation as task_generation
import env.gen_helpers.generation_postprocess as generation_postprocess_module
import env.gen_helpers.interactive.task as tgi
from llm.helpers.types import ProviderCapabilityError, ProviderRequestError
from tests.gen.helpers.progressive_suffix_test_helpers import (
    build_cancel_reservation_scenario,
    build_cancel_reservation_sequence_filter,
    build_iterative_task_payload,
    deep_copy_db,
    expected_retry_prompt,
)


"""tests"""

@pytest.mark.parametrize("model_name", ["gpt-5.6-terra", "gpt-50", "claude-sonnet-4-6"])
def test_model_completion_params_defer_policy_to_handler(model_name):
    params = _build_model_completion_params(
        model_name,
        temperature=0.2,
        top_p=0.8,
        max_completion_tokens=128,
    )
    assert params == {
        "model": model_name,
        "temperature": 0.2,
        "top_p": 0.8,
        "max_completion_tokens": 128,
    }

def test_generation_handler_builder_preserves_sampling_params_for_each_model(monkeypatch):
    constructed = []
    def build_handler(**kwargs):
        constructed.append(kwargs)
        return SimpleNamespace()
    monkeypatch.setattr(task_generation, "LLMHandler", build_handler)
    args = SimpleNamespace(
        generation_model="gpt-5.6-terra",
        temperature=0.2,
        top_p=0.8,
        max_completion_tokens=128,
        num_gpus=1,
        gpu_memory_utilization=0.95,
        api_keys={},
    )
    models = ["gpt-5.6-terra", "claude-sonnet-4-6", "gpt-50"]
    for model_name in models: task_generation.build_generation_llm_handler(args, model_name)
    assert [kwargs["model_name"] for kwargs in constructed] == models
    assert [kwargs["temperature"] for kwargs in constructed] == [0.2, 0.2, 0.2]
    assert [kwargs["top_p"] for kwargs in constructed] == [0.8, 0.8, 0.8]


class _DummyMetric:
    def add(self, _value):
        return None

    def record(self, _value):
        return None


class _DummyLogger:
    def info(self, *_args, **_kwargs):
        return None

    def debug(self, *_args, **_kwargs):
        return None

    def warning(self, *_args, **_kwargs):
        return None

    def error(self, *_args, **_kwargs):
        return None


def _dummy_logger() -> logging.Logger:
    return cast(logging.Logger, _DummyLogger())


class _StructuredPayload(BaseModel):
    value: int


class _FakeProviderNeutralHandler:
    def __init__(self, responses: list[Any], *, model_name: str = "claude-sonnet-4-6", provider: str = "anthropic"):
        self.responses = list(responses)
        self.model_name = model_name
        self.provider = provider
        self.calls: list[dict[str, Any]] = []

    async def complete_result(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        text = response.get("text") if isinstance(response, dict) else str(response)
        usage = response.get("usage") if isinstance(response, dict) else None
        model = response.get("model", self.model_name) if isinstance(response, dict) else self.model_name
        provider = response.get("provider", self.provider) if isinstance(response, dict) else self.provider
        return SimpleNamespace(
            text=text,
            usage=usage,
            model=model,
            provider=provider,
            prompt_tokens=getattr(usage, "prompt_tokens", None) if usage is not None else None,
            completion_tokens=getattr(usage, "completion_tokens", None) if usage is not None else None,
            total_tokens=getattr(usage, "total_tokens", None) if usage is not None else None,
            finish_reason="stop",
        )


def test_reason_previous_valid_state_returns_generation_llm_usage():
    handler = _FakeProviderNeutralHandler(
        [
            {
                "text": json.dumps(
                    {
                        "future_constraint_satisfaction_explanation_str": "The current state is valid.",
                        "future_constraint_satisfaction_decision_int": 0,
                        "future_constraint_satisfaction_action_str": "Keep the current action.",
                    }
                ),
                "usage": {
                    "prompt_tokens": 7,
                    "completion_tokens": 5,
                    "total_tokens": 12,
                },
            }
        ]
    )

    problem_index, problem_action, usage_entries = task_generation.reason_previous_valid_state(
        list_initial_db=[
            {"accounts": ["john"]},
            {"accounts": ["john", "jane"]},
        ],
        dep_param={"forbidden_letter": "j"},
        list_action=["add_user", "add_user"],
        list_user_known=[{"username": "jane"}],
        action_descriptions={"add_user": "adds a user to the database"},
        action_parameters={"add_user": ["username"]},
        verb_constrs="",
        future_constraint_deadlock_confidence=1.0,
        indent_amount=2,
        client=handler,
        chatgpt_kwargs={"model": "claude-sonnet-4-6"},
        generation_limit=1,
    )

    assert problem_index == 1
    assert problem_action == "Keep the current action."
    assert len(usage_entries) == 1
    usage = usage_entries[0]
    assert type(usage) is task_generation.GenerationLLMUsage
    assert usage.prompt_tokens == 7
    assert usage.completion_tokens == 5
    assert usage.total_tokens == 12
    assert usage.requested_model == "claude-sonnet-4-6"


@pytest.mark.asyncio
async def test_async_call_llm_plain_text_uses_provider_neutral_handler():
    handler = _FakeProviderNeutralHandler(
        [{"text": "hello", "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}}]
    )

    content, usage = await task_generation.async_call_llm(
        [{"role": "user", "content": "Say hello"}],
        None,
        handler,
        {"model": "ignored-openai-shaped-alias", "max_completion_tokens": 50},
        1,
        _dummy_logger(),
    )

    assert content == "hello"
    assert usage.provider == "anthropic"
    assert usage.model == "claude-sonnet-4-6"
    assert usage.prompt_tokens == 2
    assert usage.completion_tokens == 1
    assert usage.total_tokens == 3
    assert handler.calls[0]["options"].max_tokens == 50
    assert not hasattr(handler, "beta")


@pytest.mark.asyncio
async def test_async_call_llm_parses_pydantic_json_from_provider_text():
    handler = _FakeProviderNeutralHandler(
        [{"text": '```json\n{"value": 7}\n```', "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}}]
    )

    content, usage = await task_generation.async_call_llm(
        [{"role": "user", "content": "Return JSON"}],
        _StructuredPayload,
        handler,
        {},
        1,
        _dummy_logger(),
    )

    assert content == _StructuredPayload(value=7)
    assert usage.total_tokens == 6
    assert "Return only valid JSON" in handler.calls[0]["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_async_call_llm_accepts_json_schema_array_response():
    handler = _FakeProviderNeutralHandler(
        [{"text": '[{"value": 1}, {"value": 2}]', "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}}]
    )
    schema = {
        "type": "array",
        "items": {
            "type": "object",
            "required": ["value"],
            "properties": {"value": {"type": "integer"}},
        },
    }

    content, _usage = await task_generation.async_call_llm(
        [{"role": "user", "content": "Return JSON array"}],
        schema,
        handler,
        {},
        1,
        _dummy_logger(),
    )

    assert content == [{"value": 1}, {"value": 2}]


@pytest.mark.asyncio
async def test_async_call_llm_retries_invalid_json_and_verifier_failures():
    handler = _FakeProviderNeutralHandler(
        [
            {"text": "not json", "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
            {"text": '{"value": 1}', "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
            {"text": '{"value": 3}', "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
        ]
    )

    def verifier(payload):
        return payload.value == 3, "value must be 3"

    content, _usage = await task_generation.async_call_llm(
        [{"role": "user", "content": "Return JSON"}],
        _StructuredPayload,
        handler,
        {},
        3,
        _dummy_logger(),
        verifier=verifier,
    )

    assert content.value == 3
    assert len(handler.calls) == 3


@pytest.mark.asyncio
async def test_async_call_llm_rejects_empty_and_ambiguous_json_without_openai_fallback():
    empty_handler = _FakeProviderNeutralHandler([{"text": "", "usage": {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1}}])

    with pytest.raises(task_generation.GenerationFailureException, match="parse"):
        await task_generation.async_call_llm(
            [{"role": "user", "content": "Return JSON"}],
            _StructuredPayload,
            empty_handler,
            {},
            1,
            _dummy_logger(),
        )

    ambiguous_handler = _FakeProviderNeutralHandler(
        [{"text": '{"value": 1}\n{"value": 2}', "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}]
    )

    with pytest.raises(task_generation.GenerationFailureException, match="parse"):
        await task_generation.async_call_llm(
            [{"role": "user", "content": "Return JSON"}],
            _StructuredPayload,
            ambiguous_handler,
            {},
            1,
            _dummy_logger(),
        )


@pytest.mark.asyncio
async def test_async_call_llm_raises_provider_capability_error_without_fallback():
    handler = _FakeProviderNeutralHandler([ProviderCapabilityError("structured output unsupported")])

    with pytest.raises(ProviderCapabilityError, match="unsupported"):
        await task_generation.async_call_llm(
            [{"role": "user", "content": "Return JSON"}],
            _StructuredPayload,
            handler,
            {},
            3,
            _dummy_logger(),
        )

    assert len(handler.calls) == 1


@pytest.mark.asyncio
async def test_async_call_llm_retries_transient_provider_request_error():
    handler = _FakeProviderNeutralHandler(
        [
            ProviderRequestError("temporary outage"),
            {"text": '{"value": 3}', "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
        ]
    )

    content, _usage = await task_generation.async_call_llm(
        [{"role": "user", "content": "Return JSON"}],
        _StructuredPayload,
        handler,
        {},
        2,
        _dummy_logger(),
    )

    assert content.value == 3
    assert len(handler.calls) == 2


@pytest.mark.asyncio
async def test_async_call_llm_retries_nested_json_schema_violation():
    handler = _FakeProviderNeutralHandler(
        [
            {"text": '{"entry": {"kind": "wrong", "count": "three", "extra": true}}', "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}},
            {"text": '{"entry": {"kind": "allowed", "count": 3}}', "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}},
        ]
    )
    schema = {
        "type": "object",
        "required": ["entry"],
        "additionalProperties": False,
        "properties": {
            "entry": {
                "type": "object",
                "required": ["kind", "count"],
                "additionalProperties": False,
                "properties": {
                    "kind": {"type": "string", "enum": ["allowed"]},
                    "count": {"type": "integer"},
                },
            }
        },
    }

    content, _usage = await task_generation.async_call_llm(
        [{"role": "user", "content": "Return JSON"}],
        schema,
        handler,
        {},
        2,
        _dummy_logger(),
    )

    assert content == {"entry": {"kind": "allowed", "count": 3}}
    assert len(handler.calls) == 2


class _FakeParseMessage:
    def __init__(self, parsed):
        self.parsed = parsed


class _FakeParseChoice:
    def __init__(self, message):
        self.message = message


class _FakeParseCompletion:
    def __init__(self, parsed):
        self.choices = [_FakeParseChoice(_FakeParseMessage(parsed))]
        self.usage = SimpleNamespace(prompt_tokens=1, completion_tokens=1)
