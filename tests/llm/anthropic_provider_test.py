import copy
import pickle
from types import SimpleNamespace

import pytest

import llm.providers.anthropic as anthropic
from llm.helpers.types import EMPTY
from llm.providers.model_specs import get_model_spec


def _bedrock_api_key() -> dict[str, object]:
    return {
        "aws_access_key": "access-key",
        "aws_secret_key": "secret-key",
        "aws_region": "us-west-2",
    }


"""Anthropic thinking policy"""

@pytest.mark.parametrize(("model_name", "api_model_name"), [
    ("claude-opus-4-5-20251101-thinking", "claude-opus-4-5-20251101"),
    ("claude-sonnet-4-5-20250929-thinking", "claude-sonnet-4-5-20250929"),
    ("claude-haiku-4-5-20251001-thinking", "claude-haiku-4-5-20251001"),
])
def test_anthropic_thinking_policy_configures_registered_aliases(model_name, api_model_name):
    spec = get_model_spec(model_name)
    request = {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 256, "temperature": 0.2}
    source = copy.deepcopy(request)
    configured = spec.prepare_request(request, mode="chat")
    assert spec.provider == "anthropic"
    assert spec.resolved_api_model_name == api_model_name
    assert request == source
    assert configured["temperature"] == 1.0
    assert configured["reasoning_budget_tokens"] == 10000
    assert configured["max_tokens"] == 256
    assert spec.prepare_request(configured, mode="chat") == configured

def test_anthropic_thinking_serializer_adds_budget_once_without_mutating_params():
    spec = get_model_spec("claude-sonnet-4-5-20250929-thinking")
    logical_params = spec.prepare_request({
        "model": spec.resolved_api_model_name,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 256,
        "temperature": 0.2,
        "top_p": 0.4,
    }, mode="chat")
    source = copy.deepcopy(logical_params)
    first = anthropic._build_anthropic_create_params(**logical_params)
    second = anthropic._build_anthropic_create_params(**logical_params)
    assert logical_params == source
    assert first == second
    assert first["model"] == "claude-sonnet-4-5-20250929"
    assert first["temperature"] == 1.0
    assert first["max_tokens"] == 10256
    assert first["thinking"] == {"type": "enabled", "budget_tokens": 10000}
    assert "reasoning_budget_tokens" not in first

@pytest.mark.asyncio
async def test_anthropic_async_wrapper_forwards_reasoning_budget(monkeypatch):
    captured = {}
    async def create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(content="Done", stop_reason="end_turn", model=kwargs["model"])
    async def call_once(call, **_kwargs):
        return await call()
    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setattr(anthropic, "_build_async_anthropic_client", lambda *_args: client)
    monkeypatch.setattr(anthropic, "async_retry_call", call_once)
    spec = get_model_spec("claude-sonnet-4-5-20250929-thinking")
    logical_params = spec.prepare_request({
        "model": spec.resolved_api_model_name,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 256,
        "temperature": 0.2,
    }, mode="chat")
    completion = await anthropic.async_anthropic_chat_completion_openai_format(**logical_params, api_key="test-key")
    assert completion.model == "claude-sonnet-4-5-20250929"
    assert captured["temperature"] == 1.0
    assert captured["max_tokens"] == 10256
    assert captured["thinking"] == {"type": "enabled", "budget_tokens": 10000}
    assert "top_p" not in captured
    assert "reasoning_budget_tokens" not in captured

def test_anthropic_standard_model_omits_top_p_without_mutating_request():
    spec = get_model_spec("claude-sonnet-4-6")
    request = {
        "model": spec.resolved_api_model_name,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 256,
        "temperature": 0.2,
        "top_p": 0.4,
    }
    source = copy.deepcopy(request)
    logical_params = spec.prepare_request(request, mode="chat")
    params = anthropic._build_anthropic_create_params(**logical_params)
    assert request == source
    assert "top_p" not in logical_params
    assert logical_params["temperature"] == 0.2
    assert "reasoning_budget_tokens" not in logical_params
    assert params["model"] == "claude-sonnet-4-6"
    assert params["temperature"] == 0.2
    assert params["max_tokens"] == 256
    assert "top_p" not in params
    assert "thinking" not in params

@pytest.mark.parametrize("terminal_message", [
    {"role": "user", "content": "Question"},
    {"role": "tool", "content": "Result", "tool_call_id": "call_1"},
])
def test_anthropic_trailing_system_does_not_add_synthetic_user_turn(terminal_message):
    spec = get_model_spec("claude-sonnet-4-6")
    request = {
        "model": spec.resolved_api_model_name,
        "messages": [terminal_message, {"role": "system", "content": "Policy"}],
    }
    source = copy.deepcopy(request)
    logical_params = spec.prepare_request(request, mode="chat")
    params = anthropic._build_anthropic_create_params(**logical_params)
    assert request == source
    assert logical_params["messages"] == source["messages"]
    assert len(params["messages"]) == 1
    assert params["system"] == [{"type": "text", "text": "Policy"}]

def test_anthropic_thinking_policy_uses_base_model_for_bedrock():
    spec = get_model_spec("claude-sonnet-4-5-20250929-thinking")
    logical_params = spec.prepare_request({
        "model": spec.resolved_api_model_name,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 256,
        "temperature": 0.2,
        "bedrock_api_key": _bedrock_api_key(),
    }, mode="chat")
    params = anthropic._build_anthropic_create_params(**logical_params)
    assert params["model"] == "anthropic.claude-sonnet-4-5-20250929-v1:0"
    assert params["temperature"] == 1.0
    assert params["max_tokens"] == 10256
    assert params["thinking"] == {"type": "enabled", "budget_tokens": 10000}


"""Anthropic credentials and caching"""

@pytest.mark.parametrize(
    "empty_field",
    ["aws_access_key", "aws_secret_key", "aws_region"],
)
def test_bedrock_api_key_is_empty_when_any_value_is_empty(empty_field):
    bedrock_api_key = _bedrock_api_key()
    bedrock_api_key[empty_field] = EMPTY

    assert anthropic._is_empty_bedrock_api_key(bedrock_api_key) is True


def test_incomplete_bedrock_api_key_uses_direct_anthropic(monkeypatch):
    bedrock_api_key = _bedrock_api_key()
    bedrock_api_key["aws_secret_key"] = EMPTY
    direct_client = object()
    monkeypatch.setattr(
        anthropic,
        "AsyncAnthropic",
        lambda **_kwargs: direct_client,
    )
    monkeypatch.setattr(
        anthropic,
        "AsyncAnthropicBedrock",
        lambda **_kwargs: pytest.fail("incomplete Bedrock credentials were selected"),
    )

    client = anthropic._build_async_anthropic_client(
        "anthropic-key",
        bedrock_api_key,
        None,
    )
    params = anthropic._build_anthropic_create_params(
        "claude-opus-4-7",
        [
            {"role": "system", "content": "Follow the instructions."},
            {"role": "user", "content": "Hello"},
        ],
        bedrock_api_key=bedrock_api_key,
        cache_control={"type": "ephemeral"},
    )

    assert client is direct_client
    assert params["model"] == "claude-opus-4-7"
    assert "cache_control" not in params
    assert params["system"][-1]["cache_control"] == {"type": "ephemeral"}


def test_spawn_serialized_empty_bedrock_api_key_uses_direct_anthropic(monkeypatch):
    bedrock_api_key = _bedrock_api_key()
    bedrock_api_key["aws_access_key"] = pickle.loads(pickle.dumps(EMPTY))
    direct_client = object()
    monkeypatch.setattr(
        anthropic,
        "AsyncAnthropic",
        lambda **_kwargs: direct_client,
    )
    monkeypatch.setattr(
        anthropic,
        "AsyncAnthropicBedrock",
        lambda **_kwargs: pytest.fail("spawn-serialized empty credentials selected Bedrock"),
    )

    client = anthropic._build_async_anthropic_client(
        "anthropic-key",
        bedrock_api_key,
        None,
    )
    params = anthropic._build_anthropic_create_params(
        "claude-opus-4-7",
        [{"role": "user", "content": "Hello"}],
        bedrock_api_key=bedrock_api_key,
    )

    assert client is direct_client
    assert params["model"] == "claude-opus-4-7"


def test_direct_anthropic_cache_control_uses_last_tool_without_system_message():
    params = anthropic._build_anthropic_create_params(
        "claude-opus-4-7",
        [{"role": "user", "content": "Hello"}],
        tools=[{
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up a value.",
                "parameters": {"type": "object", "properties": {}},
            },
        }],
        cache_control={"type": "ephemeral", "ttl": "1h"},
    )

    assert "cache_control" not in params
    assert params["tools"][-1]["cache_control"] == {
        "type": "ephemeral",
        "ttl": "1h",
    }


def test_complete_bedrock_api_key_uses_bedrock(monkeypatch):
    bedrock_api_key = _bedrock_api_key()
    bedrock_client = object()
    monkeypatch.setattr(
        anthropic,
        "AsyncAnthropic",
        lambda **_kwargs: pytest.fail("direct Anthropic credentials were selected"),
    )
    monkeypatch.setattr(
        anthropic,
        "AsyncAnthropicBedrock",
        lambda **_kwargs: bedrock_client,
    )

    client = anthropic._build_async_anthropic_client(
        "anthropic-key",
        bedrock_api_key,
        None,
    )
    params = anthropic._build_anthropic_create_params(
        "claude-sonnet-4-6",
        [{"role": "user", "content": "Hello"}],
        bedrock_api_key=bedrock_api_key,
        cache_control={"type": "ephemeral"},
    )

    assert client is bedrock_client
    assert params["model"] == "anthropic.claude-sonnet-4-6"
    assert "cache_control" not in params

def test_usage_includes_anthropic_cache_tokens():
    completion = anthropic.convert_anthropic_to_openai_format(SimpleNamespace(
        content="Hello",
        stop_reason="end_turn",
        model="claude-test",
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=4,
            cache_read_input_tokens=20,
            cache_creation_input_tokens=30,
            cache_creation=SimpleNamespace(
                ephemeral_5m_input_tokens=12,
                ephemeral_1h_input_tokens=18,
            ),
            output_tokens_details=SimpleNamespace(thinking_tokens=2),
        ),
    ))
    assert completion.usage.prompt_tokens == 60
    assert completion.usage.completion_tokens == 4
    assert completion.usage.total_tokens == 64
    assert completion.usage.prompt_tokens_details.cached_tokens == 20
    assert completion.usage.prompt_tokens_details.cache_creation_tokens == 30
    assert completion.usage.prompt_tokens_details.cache_creation_5m_tokens == 12
    assert completion.usage.prompt_tokens_details.cache_creation_1h_tokens == 18
    assert completion.usage.completion_tokens_details.reasoning_tokens == 2
