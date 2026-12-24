import copy
from dataclasses import replace

import pytest
from types import SimpleNamespace
from typing import Any, cast

from llm.agent import Agent
from llm.core import Swarm
import llm.generation.handler as handler_module
from llm.tool_calling.react import async_ReAct_tool_calling
from llm.helpers.schema_keys import SWARM_KEYS
from llm.generation.handler import LLMHandler, ToolCallMode, _create_openai_response_usage
from llm.generation.adapters import LLMCredentials, LLMProviderAdapter, build_provider_adapter, register_provider_adapter
from llm.providers.gemini import Message, _build_gemini_request
from llm.providers.model_specs import CompletionMode, InferenceMode, ModelRequestPolicy, ModelResponsePolicy, RequestParamPolicy, get_model_spec
from llm.providers.provider_base import LLMProviderClients, ProviderCredentials, build_llm_provider_clients, provider_api_key, register_llm_provider_client
from llm.helpers.memory_cache import ProviderCache
from llm.helpers.types import LLMHookEvent, LLMRequest, LLMResult, LLMStreamChunk, LLMStreamEvent, LLMStructuredResult, ProviderCapabilityError, ProviderRequestError, ProviderRequestOptions, ProviderResponseError

class _SpecHandler(LLMHandler):
    def __init__(self, model_name: str):
        self.model_spec = get_model_spec(model_name)
        self.backend = self.model_spec.provider
        self.model_name_huggingface = self.model_spec.api_model_name or self.model_spec.api_model_name_deployment or model_name
        self.temperature = 0.7
        self.max_tokens = 512
        self.top_p = 0.9

class _ResponsePolicyHandler(_SpecHandler):
    def __init__(self, model_name: str, completion):
        super().__init__(model_name)
        self.model_name = model_name
        self.provider = self.backend
        self.completion = completion
        self.captured: dict[str, Any] = {}
        self.middleware_hooks = []
        self.cache_enabled = False
        self.cache = ProviderCache()
        self.cache_salt = None
        self.calls = 0
    def supports(self, feature: str) -> bool:
        return True
    async def client_completion(self, **params):
        self.calls += 1
        self.captured = params
        return self.completion

class _ImmediateRetryRunner:
    async def async_call(self, _backend, callback, retry_max_attempts=None):
        return await callback()

class _TextPolicyHandler(_SpecHandler):
    def __init__(self, model_name: str, completion):
        super().__init__(model_name)
        self.model_name = model_name
        self.provider = self.backend
        self.completion = completion
        self.captured: dict[str, Any] = {}
        async def create(**params):
            self.captured = params
            return self.completion
        self.async_client = SimpleNamespace(completions=SimpleNamespace(create=create))
        self.retry_runner = _ImmediateRetryRunner()
    def supports(self, feature: str) -> bool:
        return True

class _RequestPolicySpy:
    def __init__(self, policy):
        self.policy = policy
        self.prepare_request_calls = 0
        self.apply_params_calls = 0
    def prepare_request(self, request, *, mode):
        self.prepare_request_calls += 1
        return self.policy.prepare_request(request, mode=mode)
    def apply_params(self, params, *, mode=None):
        self.apply_params_calls += 1
        return self.policy.apply_params(params, mode=mode)
    def parameter_names(self, *, mode=None):
        return self.policy.parameter_names(mode=mode)

def _attach_request_policy_spy(handler: LLMHandler) -> _RequestPolicySpy:
    spy = _RequestPolicySpy(handler.model_spec.request_policy)
    handler.model_spec = replace(handler.model_spec, request_policy=cast(Any, spy))
    return spy

class _CompleteHandler(LLMHandler):
    def __init__(self, completion, default_mode: InferenceMode = "chat", model_name: str = "gpt-test"):
        self.completion = completion
        self.default_mode: InferenceMode = default_mode
        self.model_spec = get_model_spec(model_name)
        self.backend = self.model_spec.provider
        self.provider = self.backend
        self.model_name = model_name
        self.model_name_huggingface = self.model_spec.api_model_name or self.model_spec.api_model_name_deployment or model_name
        self.captured: dict[str, Any] = {}
        self.middleware_hooks = []
    def default_inference_mode(self) -> InferenceMode:
        return self.default_mode
    def supports_responses_api(self) -> bool:
        return False
    def supports_native_tool_calling(self) -> bool:
        return True
    def supports_parallel_tool_calls(self) -> bool:
        return False
    async def inference(
        self,
        test_entry: dict,
        include_debugging_log: bool,
        mode: CompletionMode = "auto",
        tool_call_mode: ToolCallMode = "fc",
    ) -> dict[str, Any]:
        self.captured.update(
            test_entry=test_entry,
            include_debugging_log=include_debugging_log,
            mode=mode,
            tool_call_mode=tool_call_mode,
        )
        return {"completion": self.completion}

class _CloseAsyncClient:
    def __init__(self):
        self.closed = False
    async def close(self):
        self.closed = True

class _CloseHandler(LLMHandler):
    async_client: _CloseAsyncClient | None
    def __init__(self):
        self.async_client = _CloseAsyncClient()
        self.process = None
        self.middleware_hooks = []

class _StreamAdapter(LLMProviderAdapter):
    def __init__(self, chunks):
        self.chunks = chunks
        self.params: dict[str, Any] = {}
    def supports(self, feature: str) -> bool:
        return feature in ("streaming", "tools")
    async def async_stream_no_retry(self, **chat_completion_params):
        self.params = dict(chat_completion_params)
        self.params["stream"] = True
        for chunk in self.chunks:
            yield chunk

class _ErrorStreamAdapter(LLMProviderAdapter):
    def __init__(self): pass
    def supports(self, feature: str) -> bool:
        return feature == "streaming"
    async def async_stream_no_retry(self, **chat_completion_params):
        raise ProviderRequestError("stream failed")
        yield

class _StreamHandler(LLMHandler):
    def __init__(self, chunks, model_name: str = "gpt-test"):
        self.model_spec = get_model_spec(model_name)
        self.backend = self.model_spec.provider
        self.model_name = model_name
        self.model_name_huggingface = self.model_spec.api_model_name or self.model_spec.api_model_name_deployment or model_name
        self.temperature = 0.7
        self.top_p = 1.0
        self.max_tokens = 100
        self.adapter = _StreamAdapter(chunks)
    def default_inference_mode(self) -> InferenceMode:
        return "chat"
    def supports_native_tool_calling(self) -> bool:
        return True
    def supports_parallel_tool_calls(self) -> bool:
        return False

class _ErrorStreamHandler(_StreamHandler):
    def __init__(self):
        super().__init__([])
        self.adapter = _ErrorStreamAdapter()

class _InferencePolicyHandler(LLMHandler):
    def __init__(self, model_name: str):
        self.model_spec = get_model_spec(model_name)
        self.backend = self.model_spec.provider
        self.model_name = model_name
        self.model_name_huggingface = self.model_spec.api_model_name or self.model_spec.api_model_name_deployment or model_name
        self.captured: dict[str, Any] = {}
    async def chat_completion(self, test_entry: dict, include_debugging_log: bool, tool_call_mode: ToolCallMode = "fc"):
        self.captured = test_entry
        return {"completion": "completion"}

class _ResponsesPolicyHandler(LLMHandler):
    def __init__(self, model_name: str, max_tokens: int):
        self.model_spec = get_model_spec(model_name)
        self.backend = self.model_spec.provider
        self.model_name = model_name
        self.model_name_huggingface = self.model_spec.resolved_api_model_name
        self.max_tokens = max_tokens
        self.logger = SimpleNamespace(warning=lambda *_args, **_kwargs: None)
        self.captured: dict[str, Any] = {}
    async def responses_create(self, **kwargs):
        self.captured = kwargs
        raise RuntimeError("captured response request")

class _CachedResponsesPolicyHandler(_ResponsesPolicyHandler):
    def __init__(self, model_name: str, max_tokens: int, cache: ProviderCache, completion: Any):
        super().__init__(model_name, max_tokens)
        self.provider = self.backend
        self.cache_enabled = True
        self.cache = cache
        self.middleware_hooks = []
        self.completion = completion
        self.calls = 0
    async def response_completion(self, test_entry: dict, include_debugging_log: bool, tool_call_mode: ToolCallMode = "fc"):
        self.calls += 1
        return {"completion": self.completion}

class _CoreClient(LLMHandler):
    def __init__(self, completion):
        self.completion = completion
        self.model_name = "gpt-test"
        self.model_name_huggingface = "gpt-test"
        self.captured_request = None
    def default_inference_mode(self) -> InferenceMode:
        return "chat"
    async def complete_request(self, request: LLMRequest):
        self.captured_request = request
        return self.completion

class _CoreSystem:
    def helper_get_database(self):
        return {}

class _BatchHandler(LLMHandler):
    def __init__(self):
        pass
    async def complete_request(self, request: LLMRequest):
        return request.params["value"]

class _BatchInferenceHandler(LLMHandler):
    def __init__(self):
        pass
    async def inference(
        self,
        test_entry: dict,
        include_debugging_log: bool,
        mode: CompletionMode = "auto",
        tool_call_mode: ToolCallMode = "fc",
    ):
        return {"idx": test_entry["idx"], "completion": test_entry["value"]}

class _CachedCompleteHandler(_CompleteHandler):
    def __init__(self, completion, cache_enabled: bool = True, model_name: str = "gpt-test"):
        super().__init__(completion, model_name=model_name)
        self.cache_enabled = cache_enabled
        self.cache = ProviderCache()
        self.calls = 0
    async def inference(
        self,
        test_entry: dict,
        include_debugging_log: bool,
        mode: CompletionMode = "auto",
        tool_call_mode: ToolCallMode = "fc",
    ) -> dict[str, Any]:
        self.calls += 1
        return await super().inference(test_entry, include_debugging_log, mode, tool_call_mode)

class _AdapterHandler:
    def __init__(
        self,
        backend: str,
        model_name_huggingface: str = "gpt-test",
        async_client: Any = None,
        async_emul_client: Any = None,
    ):
        self._backend = backend
        self.model_name_huggingface = model_name_huggingface
        self.async_client = async_client
        self.async_emul_client = async_emul_client
    @property
    def backend(self) -> str:
        return self._backend
    def supports_responses_api(self) -> bool:
        return False
    def supports_native_tool_calling(self) -> bool:
        return True
    def supports_parallel_tool_calls(self) -> bool:
        return True

def test_openai_response_usage_recomputes_total_and_preserves_details():
    usage = _create_openai_response_usage(SimpleNamespace(
        input_tokens=10,
        output_tokens=7,
        total_tokens=12,
        input_tokens_details=SimpleNamespace(cached_tokens=4),
        output_tokens_details=SimpleNamespace(reasoning_tokens=3),
    ))

    assert usage.prompt_tokens == 10
    assert usage.completion_tokens == 7
    assert usage.total_tokens == 17
    assert usage.prompt_tokens_details.cached_tokens == 4
    assert usage.completion_tokens_details.reasoning_tokens == 3

def test_openai_response_usage_preserves_unreported_details_as_none():
    usage = _create_openai_response_usage(SimpleNamespace(
        input_tokens=2,
        output_tokens=3,
    ))

    assert usage.total_tokens == 5
    assert usage.prompt_tokens_details.cached_tokens is None
    assert usage.completion_tokens_details.reasoning_tokens is None

def test_unlisted_model_uses_openai_compatible_default_spec():
    spec = get_model_spec("future-openai-compatible-model")
    assert spec.provider == "openai"
    assert spec.resolved_api_model_name == "future-openai-compatible-model"
    assert spec.default_mode == "chat"
    assert spec.supports_native_tool_calling is None
    assert spec.token_param_name == "max_tokens"

@pytest.mark.parametrize("model_name", ["claude-opus-4-7", "claude-sonnet-4-6"])
def test_anthropic_missing_user_message_is_appended_without_mutating_source(model_name):
    handler = _SpecHandler(model_name)
    messages = [
        {"role": "system", "content": "Act as the simulated user."},
        {"role": "system", "content": "Complete the current goal."},
    ]
    normalized = handler._prepare_test_entry({"messages": messages}, mode="chat")["messages"]
    assert messages == [
        {"role": "system", "content": "Act as the simulated user."},
        {"role": "system", "content": "Complete the current goal."},
    ]
    assert normalized == [
        *messages,
        {"role": "user", "content": "Please do as the system instructs."},
    ]

def test_terminal_role_policy_preserves_existing_user_message():
    handler = _SpecHandler("qwen3.6-plus")
    messages = [
        {"role": "system", "content": "Act as the simulated user."},
        {"role": "user", "content": "Complete the current goal."},
    ]
    assert handler._prepare_test_entry({"messages": messages}, mode="chat")["messages"] == messages

def test_qwen3p7_late_system_message_becomes_user_without_mutating_source():
    handler = _SpecHandler("qwen3.7-plus")
    messages = [
        {"role": "system", "content": "Act as the simulated user."},
        {"role": "user", "content": "Complete the current goal."},
        {"role": "assistant", "content": "The goal is complete."},
        {"role": "system", "content": "Complete the next goal."},
    ]
    normalized = handler._prepare_test_entry({"messages": messages}, mode="chat")["messages"]
    assert messages[-1]["role"] == "system"
    assert normalized[:-1] == messages[:-1]
    assert normalized[-1] == {"role": "user", "content": "Complete the next goal."}

@pytest.mark.parametrize("model_name", ["gpt-5", "gpt-5.4", "gpt-5.5", "gpt-5.6-sol", "gpt-5-future"])
def test_gpt5_request_policy_overrides_temperature(model_name):
    params = get_model_spec(model_name).prepare_request({"temperature": 0.2}, mode="chat")
    assert params["temperature"] == 1.0

@pytest.mark.parametrize("model_name", ["gpt-4.1", "gpt-50"])
def test_default_request_policy_preserves_temperature(model_name):
    params = get_model_spec(model_name).prepare_request({"temperature": 0.2}, mode="chat")
    assert params["temperature"] == 0.2

def test_unlisted_reasoning_model_uses_reasoning_defaults():
    spec = get_model_spec("o3-high")
    request = {"max_tokens": 100}
    configured = spec.prepare_request(request, mode="reasoning")
    assert spec.provider == "openai"
    assert spec.resolved_api_model_name == "o3"
    assert spec.default_mode == "reasoning"
    assert spec.supports_responses_api is True
    assert spec.supports_parallel_tool_calls is False
    assert request == {"max_tokens": 100}
    assert configured == {"max_tokens": 2048, "reasoning_effort": "high"}
    assert spec.prepare_request(configured, mode="reasoning") == configured
    assert spec.prepare_request(request, mode="chat") == request

def test_gemini_api_version_is_prepared_and_forwarded_without_mutating_request():
    handler = _SpecHandler("gemini-2.5-pro")
    request = {
        "messages": [{"role": "user", "content": "Hello"}],
        "api_version": "v1alpha",
    }
    source = copy.deepcopy(request)
    prepared = handler._prepare_test_entry(request, mode="chat")
    params = handler._chat_completion_params(prepared)
    assert request == source
    assert prepared["api_version"] == "v1beta"
    assert params["api_version"] == "v1beta"

def test_gemini_request_uses_explicit_api_version_instead_of_model_name():
    messages: list[Message] = [{"role": "user", "content": "Hello"}]
    _, beta_url, _, _ = _build_gemini_request(
        "gemini-thinking-alias",
        messages,
        api_key="test-key",
        api_version="v1beta",
    )
    _, alpha_url, _, _ = _build_gemini_request(
        "gemini-standard-alias",
        messages,
        api_key="test-key",
        api_version="v1alpha",
    )
    assert "/v1beta/models/gemini-thinking-alias:" in beta_url
    assert "/v1alpha/models/gemini-standard-alias:" in alpha_url

@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["inference", "response_completion"])
@pytest.mark.parametrize((
    "model_name",
    "api_model_name",
    "reasoning_effort",
    "requested_max_tokens",
    "handler_max_tokens",
    "expected_max_tokens",
), [
    ("o3", "o3", "medium", 100, 512, 2048),
    ("o3-high", "o3", "high", 100, 512, 2048),
    ("o3-mini-low", "o3-mini", "low", None, 4096, 4096),
])
async def test_responses_request_uses_prepared_model_policy(
    entrypoint,
    model_name,
    api_model_name,
    reasoning_effort,
    requested_max_tokens,
    handler_max_tokens,
    expected_max_tokens,
):
    handler = _ResponsesPolicyHandler(model_name, handler_max_tokens)
    spy = _attach_request_policy_spy(handler)
    test_entry = {"messages": [{"role": "user", "content": "Solve this."}]}
    if requested_max_tokens is not None: test_entry["max_tokens"] = requested_max_tokens
    source = copy.deepcopy(test_entry)
    with pytest.raises(RuntimeError, match="captured response request"):
        if entrypoint == "inference": await handler.inference(test_entry, include_debugging_log=False, mode="reasoning")
        else: await handler.response_completion(test_entry, include_debugging_log=False)
    assert test_entry == source
    assert spy.prepare_request_calls == 1
    assert spy.apply_params_calls == 0
    assert handler.captured["model"] == api_model_name
    assert handler.captured["reasoning"] == {"effort": reasoning_effort}
    assert handler.captured["max_output_tokens"] == expected_max_tokens

@pytest.mark.asyncio
async def test_responses_policy_values_distinguish_shared_cache_keys():
    cache = ProviderCache()
    low = _CachedResponsesPolicyHandler("o3-low", 512, cache, SimpleNamespace(value="low-2048"))
    high = _CachedResponsesPolicyHandler("o3-high", 512, cache, SimpleNamespace(value="high-2048"))
    large = _CachedResponsesPolicyHandler("o3-low", 4096, cache, SimpleNamespace(value="low-4096"))
    request = LLMRequest(messages=[{"role": "user", "content": "Solve this."}])
    first_low = await low.complete_request(request)
    first_high = await high.complete_request(request)
    first_large = await large.complete_request(request)
    cached_low = await low.complete_request(request)
    assert low.model_name_huggingface == high.model_name_huggingface == large.model_name_huggingface == "o3"
    assert (first_low.value, first_high.value, first_large.value, cached_low.value) == ("low-2048", "high-2048", "low-4096", "low-2048")
    assert (low.calls, high.calls, large.calls) == (1, 1, 1)

@pytest.mark.asyncio
async def test_logical_model_identity_distinguishes_equivalent_cache_keys():
    cache = ProviderCache()
    base = _CachedResponsesPolicyHandler("o3", 512, cache, SimpleNamespace(value="base"))
    explicit = _CachedResponsesPolicyHandler("o3-medium", 512, cache, SimpleNamespace(value="explicit"))
    request = LLMRequest(messages=[{"role": "user", "content": "Solve this."}])
    base_entry = base._prepare_test_entry(request.to_test_entry(), mode="reasoning")
    explicit_entry = explicit._prepare_test_entry(request.to_test_entry(), mode="reasoning")
    assert base.model_name_huggingface == explicit.model_name_huggingface == "o3"
    assert base.model_spec.response_policy == explicit.model_spec.response_policy
    assert base_entry == explicit_entry
    first_base = await base.complete_request(request)
    first_explicit = await explicit.complete_request(request)
    cached_base = await base.complete_request(request)
    cached_explicit = await explicit.complete_request(request)
    assert (first_base.value, first_explicit.value, cached_base.value, cached_explicit.value) == (
        "base", "explicit", "base", "explicit",
    )
    assert (base.calls, explicit.calls) == (1, 1)

@pytest.mark.parametrize(("model_name", "api_model_name", "max_model_len"), [
    ("qwen2.5-14b-instruct", "Qwen/Qwen2.5-14B-Instruct", None),
    ("gemma-2-9b-it", "google/gemma-2-9b-it", 8192),
    ("mistral-7b-instruct-v0.3", "mistralai/Mistral-7B-Instruct-v0.3", 32768),
])
def test_known_oss_model_uses_vllm_spec(model_name, api_model_name, max_model_len):
    spec = get_model_spec(model_name)
    assert spec.provider == "vllm"
    assert spec.resolved_api_model_name == api_model_name
    assert spec.default_mode == "chat"
    assert spec.vllm_max_model_len == max_model_len

def _capture_vllm_command(monkeypatch, model_name: str) -> list[str]:
    spec = get_model_spec(model_name)
    handler = object.__new__(LLMHandler)
    handler.model_spec = spec
    handler.model_name = spec.model_name
    handler.model_name_huggingface = spec.resolved_api_model_name
    handler.dtype = "bfloat16"
    handler.lora_path = None
    handler._wait_for_server = lambda: None
    handler.logger = SimpleNamespace(info=lambda *_args, **_kwargs: None)
    captured = {}
    def popen(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return SimpleNamespace(terminate=lambda: None, wait=lambda timeout=None: None)
    monkeypatch.setattr(handler_module, "AsyncOpenAI", lambda **_kwargs: SimpleNamespace())
    monkeypatch.setattr(handler_module.subprocess, "Popen", popen)
    handler._init_vllm(num_gpus=2, gpu_memory_utilization=0.8)
    return captured["command"]

def test_vllm_init_uses_model_spec_max_model_len(monkeypatch):
    command = _capture_vllm_command(monkeypatch, "gemma-2-9b-it")
    max_model_len_index = command.index("--max-model-len")
    assert command[max_model_len_index + 1] == "8192"

def test_vllm_init_omits_unconfigured_max_model_len(monkeypatch):
    command = _capture_vllm_command(monkeypatch, "qwen2.5-14b-instruct")
    assert "--max-model-len" not in command

def test_handler_assumes_native_tools_for_unlisted_default_models():
    handler = _SpecHandler("future-openai-compatible-model")
    assert handler.supports_native_tool_calling() is True

@pytest.mark.asyncio
async def test_handler_close_closes_async_client():
    handler = _CloseHandler()
    async_client = handler.async_client
    assert isinstance(async_client, _CloseAsyncClient)
    await handler.close()
    assert async_client.closed is True
    assert handler.async_client is None

@pytest.mark.asyncio
async def test_handler_async_context_manager_closes_on_exit():
    handler = _CloseHandler()
    async_client = handler.async_client
    assert isinstance(async_client, _CloseAsyncClient)
    async with handler as entered:
        assert entered is handler
    assert async_client.closed is True
    assert handler.async_client is None

def test_chat_completion_params_use_spec_token_parameter():
    handler = _SpecHandler("gpt-5-future")
    test_entry = handler._prepare_test_entry({
        "messages": [],
        "temperature": 0.2,
        "max_tokens": 123,
        "top_p": 0.1,
    }, mode="chat")
    params = handler._chat_completion_params(test_entry)
    assert params["temperature"] == 1.0
    assert params["max_completion_tokens"] == 123
    assert "max_tokens" not in params
    assert "top_p" not in params

def test_chat_completion_params_do_not_treat_gpt50_as_gpt5():
    handler = _SpecHandler("gpt-50")
    test_entry = handler._prepare_test_entry({
        "messages": [],
        "temperature": 0.2,
        "max_tokens": 123,
        "top_p": 0.1,
    }, mode="chat")
    params = handler._chat_completion_params(test_entry)
    assert params["temperature"] == 0.2
    assert params["max_tokens"] == 123
    assert params["top_p"] == 0.1
    assert "max_completion_tokens" not in params

def test_translate_request_params_routes_flat_and_nested_values_without_mutation():
    params = {
        "max_tokens": 128,
        "reasoning_effort": "high",
        "reasoning": {"summary": "auto"},
        "seed": 7,
    }
    source = copy.deepcopy(params)
    translated = LLMHandler._translate_request_params(params, {
        "max_tokens": ("max_output_tokens",),
        "reasoning_effort": ("reasoning", "effort"),
        "absent": ("ignored",),
    })
    assert params == source
    assert translated == {
        "max_output_tokens": 128,
        "reasoning": {"summary": "auto", "effort": "high"},
        "seed": 7,
    }
    assert translated["reasoning"] is not params["reasoning"]

def test_chat_completion_params_honor_generic_policy_presence_and_token_alias():
    handler = _SpecHandler("gpt-5-future")
    handler.model_spec = replace(
        handler.model_spec,
        request_policy=handler.model_spec.request_policy.merge(ModelRequestPolicy(
            forced_params={"seed": 7, "top_p": 0.3},
            omitted_params=frozenset({"temperature", "n", "logprobs", "stop"}),
            minimum_params={"max_tokens": 128},
        )),
    )
    request = {
        "messages": [],
        "temperature": 0.2,
        "top_p": 0.1,
        "max_tokens": 32,
    }
    source = copy.deepcopy(request)
    params = handler._chat_completion_params(handler._prepare_test_entry(request, mode="chat"))
    assert request == source
    assert params["seed"] == 7
    assert params["top_p"] == 0.3
    assert params["max_completion_tokens"] == 128
    assert "max_tokens" not in params
    for omitted_param in ("temperature", "n", "logprobs", "stop"): assert omitted_param not in params

@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["complete_request", "inference", "chat_completion"])
async def test_request_policy_is_applied_once_per_chat_entrypoint(entrypoint):
    completion = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="answer", thinking=None),
    )])
    handler = _ResponsePolicyHandler("gpt-5.4", completion)
    spy = _attach_request_policy_spy(handler)
    messages = [{"role": "user", "content": "question"}]
    source = copy.deepcopy(messages)
    if entrypoint == "complete_request":
        await handler.complete_request(LLMRequest(messages=messages))
    elif entrypoint == "inference":
        await handler.inference({"messages": messages}, include_debugging_log=False, mode="chat")
    else:
        await handler.chat_completion({"messages": messages}, include_debugging_log=False)
    assert messages == source
    assert spy.prepare_request_calls == 1
    assert spy.apply_params_calls == 0
    assert handler.captured["temperature"] == 1.0
    assert handler.captured["max_completion_tokens"] == 512
    assert "top_p" not in handler.captured

def test_chat_completion_forwards_policy_created_anthropic_params():
    handler = _SpecHandler("claude-sonnet-4-5-20250929-thinking")
    test_entry = handler._prepare_test_entry({
        "messages": [{"role": "user", "content": "question"}],
    }, mode="chat")
    params = handler._chat_completion_params(test_entry)
    assert params["temperature"] == 1.0
    assert params["reasoning_budget_tokens"] == 10000
    assert "top_p" not in params

@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["inference", "text_completion"])
async def test_request_policy_is_applied_once_per_text_entrypoint(entrypoint):
    completion = SimpleNamespace(choices=[SimpleNamespace(text="answer")])
    handler = _TextPolicyHandler("gpt-5.4", completion)
    spy = _attach_request_policy_spy(handler)
    request = {"prompt": "question"}
    source = copy.deepcopy(request)
    if entrypoint == "inference": await handler.inference(request, include_debugging_log=False, mode="text")
    else: await handler.text_completion(request, include_debugging_log=False)
    assert request == source
    assert spy.prepare_request_calls == 1
    assert spy.apply_params_calls == 0
    assert handler.captured["temperature"] == 1.0
    assert handler.captured["max_tokens"] == 512
    assert "top_p" not in handler.captured

@pytest.mark.asyncio
async def test_text_completion_params_honor_generic_policy_presence_and_minimums():
    completion = SimpleNamespace(choices=[SimpleNamespace(text="answer")])
    handler = _TextPolicyHandler("gpt-50", completion)
    handler.model_spec = replace(handler.model_spec, request_policy=ModelRequestPolicy(
        forced_params={"seed": 7},
        omitted_params=frozenset({"temperature", "top_p", "n", "logprobs"}),
        minimum_params={"max_tokens": 64},
    ))
    request = {
        "prompt": "question",
        "temperature": 0.2,
        "top_p": 0.8,
        "max_tokens": 32,
    }
    source = copy.deepcopy(request)
    await handler.inference(request, include_debugging_log=False, mode="text")
    assert request == source
    assert handler.captured == {
        "model": "gpt-50",
        "prompt": "question",
        "echo": False,
        "max_tokens": 64,
        "seed": 7,
    }

@pytest.mark.asyncio
@pytest.mark.parametrize("previous_response_id", [None, "response_1"])
async def test_responses_params_honor_generic_mode_policy_presence_and_additions(previous_response_id):
    handler = _ResponsesPolicyHandler("o3", 512)
    handler.model_spec = replace(handler.model_spec, request_policy=ModelRequestPolicy(
        omitted_params=frozenset({"max_tokens"}),
        params_by_mode={
            "reasoning": RequestParamPolicy(
                forced_params={"reasoning_effort": "low", "service_tier": "priority"},
                minimum_params={"max_tool_calls": 2},
            ),
        },
    ))
    messages = [{"role": "user", "content": "Solve this."}]
    if previous_response_id is not None:
        messages = [
            {"role": "user", "content": "Start."},
            {"role": "assistant", "content": "Working.", "response_id": previous_response_id},
            {"role": "user", "content": "Continue."},
        ]
    request = {
        "messages": messages,
        "max_tokens": 100,
        "max_tool_calls": 1,
    }
    source = copy.deepcopy(request)
    with pytest.raises(RuntimeError, match="captured response request"):
        await handler.inference(request, include_debugging_log=False, mode="reasoning")
    assert request == source
    assert handler.captured["reasoning"] == {"effort": "low"}
    assert handler.captured["service_tier"] == "priority"
    assert handler.captured["max_tool_calls"] == 2
    assert "max_output_tokens" not in handler.captured
    assert "max_tokens" not in handler.captured
    assert "reasoning_effort" not in handler.captured
    if previous_response_id is None: assert "previous_response_id" not in handler.captured
    else: assert handler.captured["previous_response_id"] == previous_response_id

@pytest.mark.asyncio
@pytest.mark.parametrize(("model_name", "content", "expected_thinking", "expected_content"), [
    ("qwen3.7-plus", "<think>first</think><think>second</think>answer", "first\nsecond", "answer"),
    ("qwen3.6-plus", "hidden reasoning</think>answer", "hidden reasoning", "answer"),
    ("deepseek-r1", "<think>reasoning</think>answer", "reasoning", "answer"),
])
async def test_chat_completion_applies_declared_thinking_content_parser(
    model_name,
    content,
    expected_thinking,
    expected_content,
):
    source_completion = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content, thinking=None),
    )])
    handler = _ResponsePolicyHandler(model_name, source_completion)
    test_entry = handler._prepare_test_entry({"messages": [{"role": "user", "content": "question"}]}, mode="chat")
    result = await handler.chat_completion(test_entry, False)
    completion = result["completion"]
    assert completion is not source_completion
    assert completion.choices[0].message.thinking == expected_thinking
    assert completion.choices[0].message.content == expected_content
    assert source_completion.choices[0].message.thinking is None
    assert source_completion.choices[0].message.content == content

@pytest.mark.asyncio
@pytest.mark.parametrize(("content_parts", "expected_thinking", "expected_content"), [
    (["<think>reason</think>answer"], "reason", "answer"),
    (["hidden ", "reasoning</th", "ink> answer "], "hidden reasoning", "answer"),
    (["  before <think>first</think> middle ", "<think>second</think> after  "], "first\nsecond", "before  middle  after"),
    (["  answer  "], None, "  answer  "),
    (["literal <thi"], None, "literal <thi"),
    (["before <think>private"], None, "before <think>private"),
    (["<think></think>answer"], "", "answer"),
])
async def test_full_and_stream_response_policy_share_tag_semantics(
    content_parts,
    expected_thinking,
    expected_content,
):
    content = "".join(content_parts)
    source_completion = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content, thinking=None),
    )])
    full_handler = _ResponsePolicyHandler("qwen3.7-plus", source_completion)
    test_entry = full_handler._prepare_test_entry({"messages": [{"role": "user", "content": "question"}]}, mode="chat")
    full_result = await full_handler.chat_completion(test_entry, False)
    full_message = full_result["completion"].choices[0].message
    raw_chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=part, tool_calls=None), finish_reason=None)])
        for part in content_parts
    ]
    raw_chunks.append(SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=None), finish_reason="stop")]
    ))
    stream_handler = _StreamHandler(raw_chunks, model_name="qwen3.7-plus")
    stream_chunks = [chunk async for chunk in stream_handler.stream(messages=[{"role": "user", "content": "question"}])]
    thinking_parts = [chunk.thinking for chunk in stream_chunks if chunk.thinking is not None]
    stream_thinking = "".join(thinking_parts) if thinking_parts else None
    stream_content = "".join(chunk.text or "" for chunk in stream_chunks)
    assert (full_message.thinking, full_message.content) == (expected_thinking, expected_content)
    assert (stream_thinking, stream_content) == (expected_thinking, expected_content)

@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["qwen2.5-14b-instruct", "deepseek-v3.2", "gpt-5.4"])
async def test_chat_completion_preserves_think_tags_without_declared_parser(model_name):
    content = "<think>literal text</think>answer"
    source_completion = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content, thinking=None),
    )])
    handler = _ResponsePolicyHandler(model_name, source_completion)
    test_entry = handler._prepare_test_entry({"messages": [{"role": "user", "content": "question"}]}, mode="chat")
    result = await handler.chat_completion(test_entry, False)
    assert result["completion"] is source_completion
    assert source_completion.choices[0].message.thinking is None
    assert source_completion.choices[0].message.content == content

@pytest.mark.asyncio
async def test_chat_completion_applies_response_policy_after_native_tool_calling():
    tools = [{"type": "function", "function": {"name": "lookup", "description": "look up", "parameters": {"type": "object"}}}]
    source_completion = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="<think>private</think>answer", thinking=None),
        finish_reason="stop",
    )])
    handler = _ResponsePolicyHandler("qwen3.7-plus", source_completion)
    test_entry = handler._prepare_test_entry({
        "messages": [{"role": "user", "content": "question"}],
        "tools": tools,
    }, mode="chat")
    result = await handler.chat_completion(test_entry, False, tool_call_mode="fc")
    completion = result["completion"]
    assert completion is not source_completion
    assert completion.choices[0].message.thinking == "private"
    assert completion.choices[0].message.content == "answer"
    assert source_completion.choices[0].message.thinking is None
    assert source_completion.choices[0].message.content == "<think>private</think>answer"
    assert handler.captured["tools"] == tools

@pytest.mark.asyncio
async def test_chat_completion_applies_response_policy_after_react_parsing():
    tools = [{"type": "function", "function": {"name": "lookup", "description": "look up", "parameters": {"type": "object"}}}]
    source_content = 'Thought: <think>private</think>visible\nAction: lookup\nAction Input: {"query": "x"}\n<End Action>'
    source_completion = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=source_content, thinking=None),
        finish_reason="stop",
    )])
    handler = _ResponsePolicyHandler("qwen3.7-plus", source_completion)
    test_entry = handler._prepare_test_entry({
        "messages": [{"role": "user", "content": "question"}],
        "tools": tools,
    }, mode="chat")
    result = await handler.chat_completion(test_entry, False, tool_call_mode="react")
    completion = result["completion"]
    assert completion is not source_completion
    assert completion.choices[0].message.thinking == "private"
    assert completion.choices[0].message.content == "visible"
    assert completion.choices[0].finish_reason == SWARM_KEYS.TOOL_CALLS
    assert completion.choices[0].message.tool_calls[0].function.name == "lookup"
    assert completion.choices[0].message.tool_calls[0].function.arguments == '{"query": "x"}'
    assert source_completion.choices[0].message.content == source_content
    assert source_completion.choices[0].message.thinking is None

@pytest.mark.asyncio
@pytest.mark.parametrize("tool_call_mode", ["fc", "react"])
async def test_chat_completion_preserves_undeclared_think_tags_with_tools(tool_call_mode):
    tools = [{"type": "function", "function": {"name": "lookup", "description": "look up", "parameters": {"type": "object"}}}]
    literal_content = "<think>literal</think>answer"
    source_content = literal_content
    if tool_call_mode == "react": source_content = f'Thought: {literal_content}\nAction: lookup\nAction Input: {{"query": "x"}}\n<End Action>'
    source_completion = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=source_content, thinking=None),
        finish_reason="stop",
    )])
    handler = _ResponsePolicyHandler("gpt-test", source_completion)
    test_entry = handler._prepare_test_entry({
        "messages": [{"role": "user", "content": "question"}],
        "tools": tools,
    }, mode="chat")
    result = await handler.chat_completion(test_entry, False, tool_call_mode=tool_call_mode)
    completion = result["completion"]
    assert completion.choices[0].message.content == literal_content
    assert completion.choices[0].message.thinking is None

@pytest.mark.asyncio
@pytest.mark.parametrize(("tool_call_mode", "tools"), [
    ("fc", None),
    ("fc", [{"type": "function", "function": {"name": "lookup", "description": "look up", "parameters": {"type": "object"}}}]),
    ("react", [{"type": "function", "function": {"name": "lookup", "description": "look up", "parameters": {"type": "object"}}}]),
])
async def test_chat_completion_preserves_none_completion(tool_call_mode, tools):
    handler = _ResponsePolicyHandler("qwen3.7-plus", None)
    request = {"messages": [{"role": "user", "content": "question"}]}
    if tools is not None: request["tools"] = tools
    test_entry = handler._prepare_test_entry(request, mode="chat")
    result = await handler.chat_completion(test_entry, False, tool_call_mode=tool_call_mode)
    assert result["completion"] is None

@pytest.mark.asyncio
async def test_reasoning_completion_validates_response_policy_before_provider_call():
    handler = _ResponsesPolicyHandler("o3", 512)
    handler.model_spec = replace(
        handler.model_spec,
        response_policy=cast(Any, ModelResponsePolicy(thinking_content_parser=cast(Any, "unknown"))),
    )
    with pytest.raises(ProviderResponseError, match="Unknown thinking content parser unknown"):
        await handler.response_completion(
            {"messages": [{"role": "user", "content": "Solve this."}]},
            include_debugging_log=False,
        )
    assert handler.captured == {}

@pytest.mark.asyncio
async def test_text_completion_validates_response_policy_before_provider_call():
    completion = SimpleNamespace(choices=[SimpleNamespace(text="answer")])
    handler = _TextPolicyHandler("gpt-50", completion)
    handler.model_spec = replace(
        handler.model_spec,
        response_policy=cast(Any, ModelResponsePolicy(thinking_content_parser=cast(Any, "unknown"))),
    )
    with pytest.raises(ProviderResponseError, match="Unknown thinking content parser unknown"):
        await handler.text_completion({"prompt": "question"}, include_debugging_log=False)
    assert handler.captured == {}

@pytest.mark.asyncio
async def test_chat_completion_validates_response_policy_before_provider_call():
    completion = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="answer", thinking=None),
    )])
    handler = _ResponsePolicyHandler("gpt-test", completion)
    handler.model_spec = replace(
        handler.model_spec,
        response_policy=cast(Any, ModelResponsePolicy(thinking_content_parser=cast(Any, "unknown"))),
    )
    test_entry = handler._prepare_test_entry({"messages": [{"role": "user", "content": "question"}]}, mode="chat")
    with pytest.raises(ProviderResponseError, match="Unknown thinking content parser unknown"):
        await handler.chat_completion(test_entry, False)
    assert handler.calls == 0

@pytest.mark.asyncio
async def test_complete_returns_full_completion_object_and_preserves_metadata():
    completion = SimpleNamespace(
        usage=SimpleNamespace(total_tokens=42),
        choices=[SimpleNamespace(finish_reason="stop")],
    )
    handler = _CompleteHandler(completion)
    result = await handler.complete(
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "noop"}}],
        temperature=0.2,
        include_debugging_log=True,
    )
    assert result is completion
    assert result.usage.total_tokens == 42
    assert handler.captured["mode"] == "chat"
    assert handler.captured["tool_call_mode"] == "fc"
    assert handler.captured["include_debugging_log"] is True
    assert handler.captured["test_entry"]["temperature"] == 0.2
    assert handler.captured["test_entry"]["messages"] == [{"role": "user", "content": "hi"}]
    assert handler.captured["test_entry"]["tools"] == [{"type": "function", "function": {"name": "noop"}}]

@pytest.mark.asyncio
async def test_complete_prompt_auto_mode_uses_text_completion():
    completion = SimpleNamespace(usage=SimpleNamespace(total_tokens=3))
    handler = _CompleteHandler(completion)
    result = await handler.complete(prompt="hello", max_tokens=10)
    assert result is completion
    assert handler.captured["mode"] == "text"
    assert handler.captured["tool_call_mode"] == "fc"
    assert handler.captured["test_entry"] == {
        "temperature": 1.0,
        "top_p": 1.0,
        "max_tokens": 10,
        "n": 1,
        "logprobs": False,
        "prompt": "hello",
    }

def test_llm_request_builds_test_entry_without_mutating_inputs():
    messages = [{"role": "user", "content": "hi"}]
    tools = [{"type": "function", "function": {"name": "noop"}}]
    request = LLMRequest(
        messages=messages,
        tools=tools,
        options=ProviderRequestOptions(max_tokens=20, timeout=5.0, params={"n": 2}),
        params={"temperature": 0.1},
    )
    test_entry = request.to_test_entry()
    test_entry["messages"][0]["content"] = "changed"
    test_entry["tools"][0]["function"]["name"] = "changed"
    assert test_entry["temperature"] == 0.1
    assert test_entry["max_tokens"] == 20
    assert test_entry["timeout"] == 5.0
    assert test_entry["n"] == 2
    assert messages == [{"role": "user", "content": "hi"}]
    assert tools == [{"type": "function", "function": {"name": "noop"}}]

def test_llm_result_extracts_completion_metadata():
    tool_calls = [SimpleNamespace(id="call_1")]
    usage = SimpleNamespace(total_tokens=9)
    message = SimpleNamespace(content="answer", tool_calls=tool_calls)
    completion = SimpleNamespace(
        id="cmpl_1",
        model="gpt-test",
        created=123,
        usage=usage,
        choices=[SimpleNamespace(finish_reason="stop", message=message)],
    )
    result = LLMResult.from_completion(completion, provider="openai")
    assert result.completion is completion
    assert result.raw_completion is completion
    assert result.text == "answer"
    assert result.message is message
    assert result.usage is usage
    assert result.id == "cmpl_1"
    assert result.model == "gpt-test"
    assert result.provider == "openai"
    assert result.created == 123
    assert result.total_tokens == 9
    assert result.finish_reason == "stop"
    assert result.tool_calls == tool_calls

def test_llm_result_extracts_text_completion_text():
    completion = SimpleNamespace(
        usage=SimpleNamespace(total_tokens=5),
        choices=[SimpleNamespace(finish_reason="length", text="plain text")],
    )
    result = LLMResult.from_completion(completion)
    assert result.text == "plain text"
    assert result.finish_reason == "length"

@pytest.mark.asyncio
async def test_complete_request_uses_generic_request_object():
    completion = SimpleNamespace(choices=[SimpleNamespace(text="hello")])
    handler = _CompleteHandler(completion)
    request = LLMRequest(
        prompt="hello",
        mode="auto",
        tool_call_mode="fc",
        include_debugging_log=True,
        params={"max_tokens": 5},
    )
    result = await handler.complete_request(request)
    assert result is completion
    assert handler.captured["mode"] == "text"
    assert handler.captured["include_debugging_log"] is True
    assert handler.captured["test_entry"] == {
        "temperature": 1.0,
        "top_p": 1.0,
        "max_tokens": 5,
        "n": 1,
        "logprobs": False,
        "prompt": "hello",
    }

@pytest.mark.asyncio
async def test_complete_request_applies_message_and_tool_policy_without_mutating_request():
    completion = SimpleNamespace(choices=[SimpleNamespace(text="hello")])
    handler = _CompleteHandler(completion, model_name="qwen3.7-plus")
    request = LLMRequest(
        messages=[
            {"role": "system", "content": "First"},
            {"role": "assistant", "content": "Done"},
            {"role": "system", "content": "Next"},
        ],
        tools=[{"type": "function", "function": {"name": "lookup", "strict": True}}],
    )
    source = copy.deepcopy(request)
    result = await handler.complete_request(request)
    assert result is completion
    assert request == source
    assert handler.captured["test_entry"]["messages"][-1] == {"role": "user", "content": "Next"}
    assert handler.captured["test_entry"]["tools"] == [{"type": "function", "function": {"name": "lookup"}}]

@pytest.mark.asyncio
async def test_direct_inference_applies_request_policy():
    handler = _InferencePolicyHandler("qwen3.7-plus")
    await handler.inference(
        {
            "messages": [
                {"role": "system", "content": "First"},
                {"role": "assistant", "content": "Done"},
                {"role": "system", "content": "Next"},
            ],
        },
        include_debugging_log=False,
        mode="chat",
    )
    assert handler.captured["messages"][-1] == {"role": "user", "content": "Next"}

@pytest.mark.asyncio
async def test_batch_complete_returns_ordered_completions():
    handler = _BatchHandler()
    requests = [
        LLMRequest(prompt="first", params={"value": "a"}),
        LLMRequest(prompt="second", params={"value": "b"}),
        LLMRequest(prompt="third", params={"value": "c"}),
    ]
    assert await handler.batch_complete(requests, num_workers=2) == ["a", "b", "c"]

@pytest.mark.asyncio
async def test_batch_inference_preserves_source_entries_and_returns_ordered_completions():
    handler = _BatchInferenceHandler()
    test_entries = [{"value": "a"}, {"value": "b"}, {"value": "c"}]
    source = copy.deepcopy(test_entries)
    results = await handler.batch_inference(test_entries, include_debugging_log=False, num_workers=2)
    assert results == ["a", "b", "c"]
    assert test_entries == source

@pytest.mark.asyncio
async def test_complete_request_uses_cache_by_default_when_enabled():
    completion = SimpleNamespace(choices=[SimpleNamespace(text="hello")])
    handler = _CachedCompleteHandler(completion)
    request = LLMRequest(prompt="hello")
    first = await handler.complete_request(request)
    second = await handler.complete_request(request)
    assert first is not second
    assert first.choices[0].text == "hello"
    assert second.choices[0].text == "hello"
    assert handler.calls == 1

@pytest.mark.asyncio
async def test_complete_request_rejects_live_none_without_caching():
    handler = _CachedCompleteHandler(None)
    events: list[LLMHookEvent] = []
    handler.add_middleware_hook(lambda event: events.append(event))
    request = LLMRequest(prompt="hello")
    with pytest.raises(ProviderResponseError, match="returned no completion") as exc_info:
        await handler.complete_request(request)
    assert handler.calls == 1
    assert len(handler.cache) == 0
    assert [event.name for event in events] == ["request_start", "request_error"]
    assert events[-1].error is exc_info.value
    assert events[-1].metadata == {"mode": "text", "tool_call_mode": "fc", "cache_hit": False}

@pytest.mark.asyncio
async def test_complete_request_rejects_cached_none_without_dispatch(monkeypatch):
    handler = _CachedCompleteHandler(SimpleNamespace(choices=[]))
    monkeypatch.setattr(handler.cache, "get", lambda _key: None)
    events: list[LLMHookEvent] = []
    handler.add_middleware_hook(lambda event: events.append(event))
    request = LLMRequest(prompt="hello")
    with pytest.raises(ProviderResponseError, match="returned no completion") as exc_info:
        await handler.complete_request(request)
    assert handler.calls == 0
    assert [event.name for event in events] == ["request_start", "request_error"]
    assert events[-1].error is exc_info.value
    assert events[-1].metadata == {"mode": "text", "tool_call_mode": "fc", "cache_hit": True}

@pytest.mark.asyncio
async def test_complete_request_cache_uses_policy_prepared_request():
    completion = SimpleNamespace(choices=[SimpleNamespace(text="hello")])
    handler = _CachedCompleteHandler(completion, model_name="qwen3.7-plus")
    await handler.complete_request(LLMRequest(messages=[
        {"role": "system", "content": "First"},
        {"role": "assistant", "content": "Done"},
        {"role": "system", "content": "Next"},
    ]))
    await handler.complete_request(LLMRequest(messages=[
        {"role": "system", "content": "First"},
        {"role": "assistant", "content": "Done"},
        {"role": "user", "content": "Next"},
    ]))
    assert handler.calls == 1

@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["chat", "text"])
async def test_complete_request_cache_canonicalizes_effective_defaults(mode):
    completion = SimpleNamespace(value=mode)
    handler = _CachedCompleteHandler(completion, model_name="gpt-50")
    handler.temperature = 0.2
    handler.top_p = 0.8
    handler.max_tokens = 64
    explicit_defaults = {
        "temperature": 0.2,
        "top_p": 0.8,
        "max_tokens": 64,
        "n": 1,
        "logprobs": False,
    }
    if mode == "chat":
        implicit_request = LLMRequest(messages=[{"role": "user", "content": "question"}])
        explicit_request = LLMRequest(
            messages=[{"role": "user", "content": "question"}],
            params={**explicit_defaults, "stop": None},
        )
    else:
        implicit_request = LLMRequest(prompt="question")
        explicit_request = LLMRequest(prompt="question", params=explicit_defaults)
    await handler.complete_request(implicit_request)
    await handler.complete_request(explicit_request)
    assert handler.calls == 1

@pytest.mark.asyncio
async def test_complete_request_cache_distinguishes_handler_defaults():
    cache = ProviderCache()
    low = _CachedCompleteHandler(SimpleNamespace(value="low"), model_name="gpt-50")
    high = _CachedCompleteHandler(SimpleNamespace(value="high"), model_name="gpt-50")
    low.cache = high.cache = cache
    low.temperature = 0.2
    high.temperature = 0.8
    request = LLMRequest(messages=[{"role": "user", "content": "question"}])
    low_result = await low.complete_request(request)
    high_result = await high.complete_request(request)
    assert (low_result.value, high_result.value) == ("low", "high")
    assert (low.calls, high.calls) == (1, 1)

@pytest.mark.asyncio
async def test_complete_request_cache_distinguishes_response_policies():
    cache = ProviderCache()
    plain = _CachedCompleteHandler(SimpleNamespace(value="plain"), model_name="gpt-test")
    tagged = _CachedCompleteHandler(SimpleNamespace(value="tagged"), model_name="gpt-test")
    plain.cache = tagged.cache = cache
    tagged.model_spec = replace(tagged.model_spec, response_policy=ModelResponsePolicy(thinking_content_parser="think_tags"))
    request = LLMRequest(messages=[{"role": "user", "content": "question"}])
    plain_result = await plain.complete_request(request)
    tagged_result = await tagged.complete_request(request)
    assert (plain_result.value, tagged_result.value) == ("plain", "tagged")
    assert (plain.calls, tagged.calls) == (1, 1)

@pytest.mark.asyncio
async def test_complete_request_can_disable_cache():
    completion = SimpleNamespace(choices=[SimpleNamespace(text="hello")])
    handler = _CachedCompleteHandler(completion, cache_enabled=False)
    request = LLMRequest(prompt="hello")
    await handler.complete_request(request)
    await handler.complete_request(request)
    assert handler.calls == 2

@pytest.mark.asyncio
async def test_complete_request_emits_middleware_hooks():
    completion = SimpleNamespace(choices=[SimpleNamespace(text="hello")])
    handler = _CompleteHandler(completion)
    events: list[LLMHookEvent] = []
    async def hook(event: LLMHookEvent):
        events.append(event)
    handler.add_middleware_hook(hook)
    result = await handler.complete_request(LLMRequest(prompt="hello"))
    assert result is completion
    assert [event.name for event in events] == ["request_start", "request_end"]
    assert events[0].request is events[1].request
    assert events[1].completion is completion
    assert events[1].metadata == {"mode": "text", "tool_call_mode": "fc", "cache_hit": False}

@pytest.mark.asyncio
async def test_complete_request_hooks_can_mutate_request():
    completion = SimpleNamespace(choices=[SimpleNamespace(text="hello")])
    handler = _CompleteHandler(completion)
    def hook(event: LLMHookEvent):
        if event.name == "request_start" and event.request is not None:
            event.request.params["max_tokens"] = 7
    handler.add_middleware_hook(hook)
    await handler.complete_request(LLMRequest(prompt="hello"))
    assert handler.captured["test_entry"]["max_tokens"] == 7

@pytest.mark.asyncio
async def test_complete_request_emits_error_hook():
    handler = _CompleteHandler(SimpleNamespace())
    events: list[LLMHookEvent] = []
    handler.add_middleware_hook(lambda event: events.append(event))
    try:
        await handler.complete_request(LLMRequest(messages=[{"role": "user", "content": "hi"}], mode="unknown"))
    except ProviderRequestError:
        pass
    else:
        raise AssertionError("Expected ProviderRequestError for unknown completion mode")
    assert [event.name for event in events] == ["request_start", "request_error"]
    assert isinstance(events[-1].error, ProviderRequestError)

@pytest.mark.asyncio
async def test_complete_result_returns_generic_result_object():
    completion = SimpleNamespace(
        id="cmpl_2",
        model="gpt-test",
        created=456,
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=3, total_tokens=4),
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="answer"))],
    )
    handler = _CompleteHandler(completion)
    result = await handler.complete_result(messages=[{"role": "user", "content": "hi"}])
    assert isinstance(result, LLMResult)
    assert result.completion is completion
    assert result.text == "answer"
    usage = result.usage
    assert usage is not None
    assert usage.total_tokens == 4
    assert result.id == "cmpl_2"
    assert result.model == "gpt-test"
    assert result.provider == "openai"
    assert result.prompt_tokens == 1
    assert result.completion_tokens == 3
    assert result.total_tokens == 4

@pytest.mark.asyncio
async def test_complete_structured_returns_data_and_result_metadata():
    completion = SimpleNamespace(
        id="cmpl_3",
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content='{"answer": "yes"}'))],
        usage=SimpleNamespace(total_tokens=5),
    )
    handler = _CompleteHandler(completion)
    result = await handler.complete_structured(messages=[{"role": "user", "content": "question"}])
    assert isinstance(result, LLMStructuredResult)
    assert result.data == {"answer": "yes"}
    assert result.completion is completion
    usage = result.usage
    assert usage is not None
    assert usage.total_tokens == 5

@pytest.mark.asyncio
async def test_complete_structured_uses_custom_parser():
    completion = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="alpha,beta"))],
    )
    handler = _CompleteHandler(completion)
    result = await handler.complete_structured(messages=[{"role": "user", "content": "question"}], parser=lambda text: text.split(","))
    assert result.data == ["alpha", "beta"]

@pytest.mark.asyncio
async def test_complete_text_returns_extracted_text():
    completion = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="answer"))],
    )
    handler = _CompleteHandler(completion)
    assert await handler.complete_text(messages=[{"role": "user", "content": "hi"}]) == "answer"

@pytest.mark.asyncio
async def test_complete_request_rejects_unknown_modes():
    handler = _CompleteHandler(SimpleNamespace())
    try:
        await handler.complete_request(LLMRequest(messages=[{"role": "user", "content": "hi"}], mode="unknown"))
    except ProviderRequestError as e:
        assert "Mode unknown is not supported." in str(e)
    else:
        raise AssertionError("Expected ProviderRequestError for unknown completion mode")

@pytest.mark.asyncio
async def test_complete_request_rejects_unknown_tool_call_modes():
    handler = _CompleteHandler(SimpleNamespace())
    try:
        await handler.complete_request(
            LLMRequest(
                messages=[{"role": "user", "content": "hi"}],
                tool_call_mode="unknown",
            )
        )
    except ProviderRequestError as e:
        assert "Tool call mode unknown is not supported." in str(e)
    else:
        raise AssertionError("Expected ProviderRequestError for unknown tool call mode")

@pytest.mark.asyncio
async def test_complete_request_rejects_unsupported_provider_capability():
    handler = _CompleteHandler(SimpleNamespace())
    handler.backend = "gemini"
    try:
        await handler.complete_request(LLMRequest(prompt="hello"))
    except ProviderCapabilityError as e:
        assert "text completion requires provider support for text" in str(e)
    else:
        raise AssertionError("Expected ProviderCapabilityError for unsupported text completion")

def test_credentials_resolve_explicit_and_env_values():
    credentials = LLMCredentials.from_sources(
        keys={provider_api_key("openai"): "explicit"},
        env={provider_api_key("openai"): "env-openai", provider_api_key("gemini"): "env-gemini"},
    )
    assert credentials.get(provider_api_key("openai")) == "explicit"
    assert credentials.get(provider_api_key("gemini")) == "env-gemini"
    assert credentials.has(provider_api_key("openai")) is True

@pytest.mark.asyncio
async def test_openai_compatible_adapter_calls_async_sdk_chat_completion():
    calls: dict[str, Any] = {}
    async def create(**params):
        calls.update(params)
        return "completion"
    async_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    handler = _AdapterHandler(
        backend="openai",
        async_client=async_client,
    )
    adapter = build_provider_adapter(handler)
    assert await adapter.async_completion_no_retry(messages=[], model="gpt-test") == "completion"
    assert calls == {"messages": [], "model": "gpt-test"}
    assert adapter.supports("chat") is True
    assert adapter.supports("streaming") is True
    assert adapter.supports("json_schema") is True

def test_provider_adapter_registry_supports_dynamic_provider_registration():
    class CustomAdapter(LLMProviderAdapter):
        pass
    handler = _AdapterHandler("custom", model_name_huggingface="custom-model")
    register_provider_adapter({"custom"}, CustomAdapter)
    assert isinstance(build_provider_adapter(handler), CustomAdapter)

@pytest.mark.asyncio
async def test_provider_client_registry_supports_dynamic_provider_registration():
    async def custom_client(**params):
        return "custom-value"
    def build_custom_clients(credentials: ProviderCredentials, logger=None):
        return LLMProviderClients(async_emul_client=custom_client)
    register_llm_provider_client("custom", build_custom_clients)
    clients = build_llm_provider_clients("custom", ProviderCredentials({"CUSTOM_KEY": "custom-value"}))
    assert clients.async_client is None
    assert clients.async_emul_client is not None
    assert await clients.async_emul_client() == "custom-value"

def test_openai_provider_client_factory_builds_async_client_only():
    clients = build_llm_provider_clients("openai", ProviderCredentials({provider_api_key("openai"): "key"}))
    assert clients.async_client is not None
    assert not hasattr(clients, "client")

def test_emulated_provider_client_factories_build_async_clients():
    anthropic_clients = build_llm_provider_clients("anthropic", ProviderCredentials({provider_api_key("anthropic"): "key"}))
    gemini_clients = build_llm_provider_clients("gemini", ProviderCredentials({provider_api_key("gemini"): "key"}))
    assert anthropic_clients.async_emul_client is not None
    assert gemini_clients.async_emul_client is not None

@pytest.mark.asyncio
async def test_emulated_adapter_calls_async_emulated_client():
    calls: dict[str, Any] = {}
    async def async_emul_client(**params):
        calls.update(params)
        return "completion"
    handler = _AdapterHandler(
        backend="gemini",
        model_name_huggingface="gemini-test",
        async_emul_client=async_emul_client,
    )
    adapter = build_provider_adapter(handler)
    assert await adapter.async_completion_no_retry(messages=[], model="gemini-test") == "completion"
    assert calls == {"messages": [], "model": "gemini-test"}
    assert adapter.supports("streaming") is False

@pytest.mark.asyncio
async def test_async_react_tool_calling_uses_shared_message_conversion():
    captured: dict[str, Any] = {}
    completion = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='Thought: I should look this up.\nAction: lookup\nAction Input: {"query": "x"}\n<End Action>'
                ),
                finish_reason="stop",
            )
        ]
    )
    async def chat_completion_func(**params):
        captured.update(params)
        return completion
    result = await async_ReAct_tool_calling(
        chat_completion_func,
        {"model": "gpt-test"},
        [{"role": "system", "content": "You help."}, {"role": "user", "content": "Find x."}],
        [{"type": "function", "function": {"name": "lookup", "description": "look up", "parameters": {"type": "object"}}}],
    )
    assert "Thought:" in captured["messages"][0]["content"]
    assert result.choices[0].finish_reason == SWARM_KEYS.TOOL_CALLS
    tool_calls = result.choices[0].message.tool_calls
    assert tool_calls is not None
    assert tool_calls[0].function.name == "lookup"
    assert tool_calls[0].function.arguments == '{"query": "x"}'

@pytest.mark.asyncio
async def test_core_get_chat_completion_uses_generic_complete_request():
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="answer", tool_calls=None))],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )
    client = _CoreClient(completion)
    agent = Agent(name="assistant", role="assistant", client=client, instructions="Answer briefly.", temperature=0.2, top_p=0.8, max_tokens=12)
    swarm = Swarm(_CoreSystem(), lambda: None, lambda: None, "one-round", "all-tasks")
    result = await swarm.get_chat_completion(agent, [{"role": "user", "content": "hello"}])
    assert result is completion
    captured_request = client.captured_request
    assert captured_request is not None
    assert captured_request.messages == [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "hello"}]
    assert captured_request.params == {"temperature": 0.2, "top_p": 0.8, "max_tokens": 12}
    assert captured_request.mode == "chat"

@pytest.mark.asyncio
async def test_stream_request_yields_normalized_chunks():
    raw_chunk = SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content="hello"), finish_reason=None)]
    )
    handler = _StreamHandler([raw_chunk])
    chunks = [chunk async for chunk in handler.stream(messages=[{"role": "user", "content": "hi"}])]
    assert len(chunks) == 1
    assert isinstance(chunks[0], LLMStreamChunk)
    assert chunks[0].text == "hello"
    assert chunks[0].raw_chunk is raw_chunk
    adapter = handler.adapter
    assert isinstance(adapter, _StreamAdapter)
    assert adapter.params["stream"] is True

@pytest.mark.asyncio
async def test_stream_request_applies_message_policy_without_mutating_source():
    raw_chunk = SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content="hello"), finish_reason=None)]
    )
    handler = _StreamHandler([raw_chunk], model_name="qwen3.7-plus")
    spy = _attach_request_policy_spy(handler)
    messages = [
        {"role": "system", "content": "First"},
        {"role": "assistant", "content": "Done"},
        {"role": "system", "content": "Next"},
    ]
    source = copy.deepcopy(messages)
    chunks = [chunk async for chunk in handler.stream(messages=messages)]
    assert len(chunks) == 1
    assert messages == source
    assert handler.adapter.params["messages"][-1] == {"role": "user", "content": "Next"}
    assert spy.prepare_request_calls == 1
    assert spy.apply_params_calls == 0

@pytest.mark.asyncio
async def test_stream_response_policy_parses_tags_split_across_chunks():
    contents = ["<thi", "nk>pri", "vate</th", "ink>ans", "wer"]
    raw_chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content, tool_calls=None), finish_reason=None)])
        for content in contents
    ]
    raw_chunks.append(SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=None), finish_reason="stop")]
    ))
    handler = _StreamHandler(raw_chunks, model_name="qwen3.7-plus")
    chunks = [chunk async for chunk in handler.stream(messages=[{"role": "user", "content": "hi"}])]
    assert "".join(chunk.thinking or "" for chunk in chunks) == "private"
    assert "".join(chunk.text or "" for chunk in chunks) == "answer"
    assert [chunk.finish_reason for chunk in chunks if chunk.finish_reason] == ["stop"]
    assert [chunk.choices[0].delta.content for chunk in raw_chunks] == [*contents, None]

@pytest.mark.asyncio
async def test_stream_response_policy_parses_close_only_form():
    contents = ["pri", "vate</th", "ink>ans", "wer"]
    raw_chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content, tool_calls=None), finish_reason=None)])
        for content in contents
    ]
    handler = _StreamHandler(raw_chunks, model_name="qwen3.7-plus")
    chunks = [chunk async for chunk in handler.stream(messages=[{"role": "user", "content": "hi"}])]
    assert "".join(chunk.thinking or "" for chunk in chunks) == "private"
    assert "".join(chunk.text or "" for chunk in chunks) == "answer"

@pytest.mark.asyncio
async def test_stream_without_response_policy_is_exact_passthrough():
    contents = ["<thi", "nk>literal</th", "ink>answer"]
    raw_chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content, tool_calls=None), finish_reason=None)])
        for content in contents
    ]
    raw_chunks.append(SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=None), finish_reason="stop")]
    ))
    handler = _StreamHandler(raw_chunks)
    chunks = [chunk async for chunk in handler.stream(messages=[{"role": "user", "content": "hi"}])]
    assert len(chunks) == len(raw_chunks)
    assert [chunk.text for chunk in chunks] == [*contents, None]
    assert all(chunk.thinking is None for chunk in chunks)
    assert all(chunk.delta is raw_chunk.choices[0].delta for chunk, raw_chunk in zip(chunks, raw_chunks))
    assert all(chunk.raw_chunk is raw_chunk for chunk, raw_chunk in zip(chunks, raw_chunks))
    assert chunks[-1].finish_reason == "stop"

@pytest.mark.asyncio
@pytest.mark.parametrize("include_finish", [False, True])
async def test_stream_response_policy_flushes_incomplete_tag_at_end(include_finish):
    raw_chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="literal ", tool_calls=None), finish_reason=None)]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="<thi", tool_calls=None), finish_reason=None)]),
    ]
    if include_finish:
        raw_chunks.append(SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=None), finish_reason="stop")]
        ))
    handler = _StreamHandler(raw_chunks, model_name="qwen3.7-plus")
    chunks = [chunk async for chunk in handler.stream(messages=[{"role": "user", "content": "hi"}])]
    assert "".join(chunk.text or "" for chunk in chunks) == "literal <thi"
    assert "".join(chunk.thinking or "" for chunk in chunks) == ""
    expected_finish_reasons = ["stop"] if include_finish else []
    assert [chunk.finish_reason for chunk in chunks if chunk.finish_reason] == expected_finish_reasons

@pytest.mark.asyncio
async def test_stream_response_policy_preserves_tool_call_delta_once():
    tool_call = SimpleNamespace(index=0)
    raw_chunks = [
        SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content="<think>private</think>answer", tool_calls=[tool_call]),
            finish_reason=None,
        )]),
        SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content=None, tool_calls=None),
            finish_reason="tool_calls",
        )]),
    ]
    tools = [{"type": "function", "function": {"name": "lookup", "description": "look up", "parameters": {"type": "object"}}}]
    handler = _StreamHandler(raw_chunks, model_name="qwen3.7-plus")
    events = [event async for event in handler.stream_events(
        messages=[{"role": "user", "content": "hi"}],
        tools=tools,
    )]
    assert [event.type for event in events] == ["thinking_delta", "text_delta", "tool_call_delta", "finish"]
    assert events[0].thinking == "private"
    assert events[1].text == "answer"
    assert events[2].tool_calls == [tool_call]
    assert events[2].tool_calls[0] is tool_call
    assert events[3].finish_reason == "tool_calls"

@pytest.mark.asyncio
async def test_stream_validates_response_policy_before_provider_call():
    handler = _StreamHandler([])
    handler.model_spec = replace(
        handler.model_spec,
        response_policy=cast(Any, ModelResponsePolicy(thinking_content_parser=cast(Any, "unknown"))),
    )
    with pytest.raises(ProviderResponseError, match="Unknown thinking content parser unknown"):
        [chunk async for chunk in handler.stream(messages=[{"role": "user", "content": "hi"}])]
    assert handler.adapter.params == {}

@pytest.mark.asyncio
async def test_stream_events_yield_semantic_event_types():
    raw_text_chunk = SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content="hello", tool_calls=None), finish_reason=None)]
    )
    raw_tool_chunk = SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=[SimpleNamespace(index=0)]), finish_reason=None)]
    )
    raw_finish_chunk = SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=None), finish_reason="stop")]
    )
    handler = _StreamHandler([raw_text_chunk, raw_tool_chunk, raw_finish_chunk])
    events = [event async for event in handler.stream_events(messages=[{"role": "user", "content": "hi"}])]
    assert [event.type for event in events] == ["text_delta", "tool_call_delta", "finish"]
    assert isinstance(events[0], LLMStreamEvent)
    assert events[0].text == "hello"
    tool_calls = events[1].tool_calls
    assert tool_calls is not None
    assert tool_calls[0].index == 0
    assert events[2].finish_reason == "stop"

@pytest.mark.asyncio
async def test_stream_events_can_emit_error_event_without_raising():
    handler = _ErrorStreamHandler()
    events = [
        event async for event in handler.stream_events(
            messages=[{"role": "user", "content": "hi"}],
            raise_errors=False,
        )
    ]
    assert len(events) == 1
    assert events[0].type == "error"
    assert isinstance(events[0].error, ProviderRequestError)

@pytest.mark.asyncio
async def test_stream_request_rejects_non_chat_modes():
    handler = _StreamHandler([])
    try:
        [chunk async for chunk in handler.stream(messages=[{"role": "user", "content": "hi"}], mode="text")]
    except ProviderRequestError as e:
        assert "stream currently supports chat mode only." in str(e)
    else:
        raise AssertionError("Expected ProviderRequestError for non-chat streaming mode")

@pytest.mark.asyncio
async def test_complete_json_parses_json_response_and_adds_instruction():
    completion = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content='{"answer": "yes"}'))],
    )
    handler = _CompleteHandler(completion)
    result = await handler.complete_json(
        messages=[{"role": "user", "content": "question"}],
        schema={"type": "object"},
    )
    assert result == {"answer": "yes"}
    assert handler.captured["test_entry"]["messages"][0]["role"] == "system"
    assert "Return only valid JSON" in handler.captured["test_entry"]["messages"][0]["content"]

@pytest.mark.asyncio
async def test_complete_json_strips_markdown_fence():
    completion = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content='```json\n{"answer": "yes"}\n```'))],
    )
    handler = _CompleteHandler(completion)
    assert await handler.complete_json(messages=[{"role": "user", "content": "question"}]) == {"answer": "yes"}
