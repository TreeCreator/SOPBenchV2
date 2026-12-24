import copy

import pytest

from llm.providers.model_specs import (
    MODEL_REQUEST_POLICIES_BY_EXACT_MODEL,
    ModelRequestPolicy,
    get_model_response_policy,
    get_model_request_policy,
    get_model_spec,
    token_param_name_for_model,
    uses_responses_api,
)


def test_gpt5_policy_forces_temperature_and_omits_top_p_without_mutating_request():
    request = {"temperature": 0.2, "top_p": 0.4, "max_tokens": 128}
    source = copy.deepcopy(request)
    configured = get_model_spec("gpt-5.4").prepare_request(request, mode="chat")
    assert request == source
    assert configured == {"temperature": 1.0, "max_tokens": 128}
    assert get_model_spec("gpt-5.4").prepare_request(configured, mode="chat") == configured

def test_provider_family_and_exact_model_policies_compose_in_precedence_order(monkeypatch):
    monkeypatch.setitem(
        MODEL_REQUEST_POLICIES_BY_EXACT_MODEL,
        "qwen3.7-plus",
        ModelRequestPolicy(forced_params={"temperature": 0.5}, system_messages="preserve"),
    )
    request = {
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": "First"},
            {"role": "system", "content": "Second"},
        ],
        "tools": [{"type": "function", "function": {"name": "lookup", "strict": True}}],
    }
    configured = get_model_request_policy("qwen3.7-plus", "fireworks").prepare_request(request, mode="chat")
    assert configured["temperature"] == 0.5
    assert configured["messages"][-1] == {"role": "user", "content": "Please do as the system instructs."}
    assert configured["tools"] == [{"type": "function", "function": {"name": "lookup"}}]

@pytest.mark.parametrize("model_name", [
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-opus-4-5-20251101",
    "claude-sonnet-4-5-20250929",
    "claude-haiku-4-5-20251001",
    "claude-opus-4-5-20251101-thinking",
    "claude-sonnet-4-5-20250929-thinking",
    "claude-haiku-4-5-20251001-thinking",
    "claude-opus-4-1-20250805",
    "qwen3.7-plus",
    "qwen3.6-plus",
    "qwen2.5-72b-instruct",
    "qwen2.5-32b-instruct",
    "qwen2.5-14b-instruct",
    "qwen2.5-7b-instruct",
    "qwen2.5-3b-instruct",
])
def test_models_with_terminal_role_policy(model_name):
    assert get_model_spec(model_name).request_policy.allowed_terminal_roles == frozenset({"user", "tool"})

@pytest.mark.parametrize("model_name", [
    "future-openai-compatible-model",
    "gpt-5.4",
    "gemini-3.1-flash-lite",
    "kimi-k2.6",
    "deepseek-v4-pro",
])
def test_models_without_terminal_role_policy(model_name):
    assert get_model_spec(model_name).request_policy.allowed_terminal_roles is None

@pytest.mark.parametrize("terminal_role", ["user", "tool"])
def test_anthropic_policy_preserves_valid_terminal_roles(terminal_role):
    messages = [{"role": terminal_role, "content": "Continue"}]
    configured = get_model_request_policy("claude-sonnet-4-6", "anthropic").apply_messages(messages)
    assert configured == messages

def test_anthropic_policy_repairs_terminal_assistant_without_mutating_messages():
    messages = [
        {"role": "user", "content": "Begin"},
        {"role": "assistant", "content": "Partial answer"},
    ]
    source = copy.deepcopy(messages)
    configured = get_model_spec("claude-sonnet-4-6").prepare_request({"messages": messages}, mode="chat")
    assert messages == source
    assert configured["messages"][:-1] == source
    assert configured["messages"][-1]["role"] == "user"
    assert get_model_spec("claude-sonnet-4-6").prepare_request(configured, mode="chat") == configured

@pytest.mark.parametrize("terminal_role", ["user", "tool"])
def test_anthropic_policy_ignores_trailing_system_when_selecting_terminal_role(terminal_role):
    messages = [
        {"role": terminal_role, "content": "Continue"},
        {"role": "system", "content": "Apply this policy."},
    ]
    source = copy.deepcopy(messages)
    configured = get_model_spec("claude-sonnet-4-6").prepare_request({"messages": messages}, mode="chat")
    assert messages == source
    assert configured["messages"] == source

def test_qwen_policy_uses_logical_model_name_with_opaque_deployment_address():
    spec = get_model_spec("qwen3.6-plus")
    api_model_name = spec.resolve_api_model_name(
        "deployment",
        model_values={"account": "rlvr", "deployment_id": "jgp5sqs5"},
    )
    messages = [
        {"role": "system", "content": "First"},
        {"role": "user", "content": "Work"},
        {"role": "assistant", "content": "Done"},
        {"role": "system", "content": "Next"},
    ]
    configured = spec.prepare_request({"messages": messages}, mode="chat")
    assert api_model_name == "accounts/rlvr/deployments/jgp5sqs5"
    assert configured["messages"][-1] == {"role": "user", "content": "Next"}

def test_non_gpt5_family_preserves_sampling_parameters():
    request = {"temperature": 0.2, "top_p": 0.4}
    configured = get_model_spec("gpt-50").prepare_request(request, mode="chat")
    assert configured == request

@pytest.mark.parametrize(("model_name", "expected"), [
    ("o1", True),
    ("o3-mini-low", True),
    ("o4-high", True),
    ("o1foo", False),
    ("o365", False),
    ("o4ever", False),
])
def test_responses_api_matching_requires_a_model_family_boundary(model_name, expected):
    assert uses_responses_api(model_name) is expected

@pytest.mark.parametrize(("model_name", "expected"), [
    ("gpt-5", "max_completion_tokens"),
    ("gpt-5.4", "max_completion_tokens"),
    ("gpt-5-future", "max_completion_tokens"),
    ("gpt-50", "max_tokens"),
    ("gpt-5ive", "max_tokens"),
])
def test_gpt5_token_parameter_matching_requires_a_model_family_boundary(model_name, expected):
    assert token_param_name_for_model(model_name) == expected

def test_o365_uses_the_default_chat_model_spec():
    spec = get_model_spec("o365")
    assert spec.resolved_api_model_name == "o365"
    assert spec.default_mode == "chat"
    assert spec.supports_responses_api is False

@pytest.mark.parametrize("model_name", ["qwen3.7-plus", "qwen3.6-plus", "deepseek-r1"])
def test_tagged_reasoning_models_declare_think_tag_response_parser(model_name):
    spec = get_model_spec(model_name)
    assert spec.response_policy.thinking_content_parser == "think_tags"
    assert get_model_response_policy(model_name) is spec.response_policy

@pytest.mark.parametrize("model_name", [
    "qwen2.5-14b-instruct",
    "qwen30",
    "deepseek-v3.2",
    "gpt-5.4",
    "claude-sonnet-4-5-20250929-thinking",
    "gemini-2.5-pro",
])
def test_other_models_preserve_completion_content(model_name):
    assert get_model_spec(model_name).response_policy.thinking_content_parser is None
