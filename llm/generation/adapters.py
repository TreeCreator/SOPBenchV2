"""Provider adapter and credential helpers for the LLM handler."""

from llm.providers.model_specs import EMULATED_BACKENDS, OPENAI_COMPATIBLE_BACKENDS
from llm.providers.provider_base import ProviderCredentials, build_capabilities
from llm.helpers.types import ChatCompletion, ProviderCapabilityError, ProviderRequestError

from typing import Any, AsyncIterable, Protocol, TypeAlias

LLMCredentials = ProviderCredentials
LLMAdapterClass: TypeAlias = type["LLMProviderAdapter"]
LLM_FEATURES = (
    "chat",
    "text",
    "reasoning",
    "responses_api",
    "tools",
    "parallel_tool_calls",
    "streaming",
    "json_schema",
)
LLM_ADAPTER_REGISTRY: list[tuple[set[str], LLMAdapterClass]] = []


class SupportsLLMProvider(Protocol):
    model_name_huggingface: str
    async_client: Any
    async_emul_client: Any

    @property
    def backend(self) -> str: ...

    def supports_responses_api(self) -> bool: ...

    def supports_native_tool_calling(self) -> bool: ...

    def supports_parallel_tool_calls(self) -> bool: ...


class LLMProviderAdapter:
    def __init__(self, handler: SupportsLLMProvider):
        self.handler = handler
        self.provider = handler.backend

    async def async_completion_no_retry(self, **chat_completion_params) -> ChatCompletion | None:
        raise ProviderCapabilityError(f"{self.provider} backend does not support async chat completions through this adapter.")

    async def async_stream_no_retry(self, **chat_completion_params) -> AsyncIterable[Any]:
        raise ProviderCapabilityError(f"{self.provider} backend does not support async streaming through this handler yet.")

    def supports(self, feature: str) -> bool:
        if feature == "chat": return True
        if feature == "text": return self.provider in OPENAI_COMPATIBLE_BACKENDS
        if feature in ("reasoning", "responses_api"): return self.handler.supports_responses_api()
        if feature == "tools": return self.handler.supports_native_tool_calling()
        if feature == "parallel_tool_calls": return self.handler.supports_parallel_tool_calls()
        if feature == "streaming": return self.provider in OPENAI_COMPATIBLE_BACKENDS
        if feature == "json_schema": return True
        return False

    def capabilities(self) -> dict[str, bool]:
        return build_capabilities(LLM_FEATURES, self.supports)


class OpenAICompatibleAdapter(LLMProviderAdapter):
    async def async_completion_no_retry(self, **chat_completion_params) -> ChatCompletion | None:
        async_client = self.handler.async_client
        if async_client is None:
            raise ProviderRequestError(f"{self.provider} backend was not initialized with an async SDK client.")
        return await async_client.chat.completions.create(**chat_completion_params)

    async def async_stream_no_retry(self, **chat_completion_params) -> AsyncIterable[Any]:
        async_client = self.handler.async_client
        if async_client is None:
            raise ProviderRequestError(f"{self.provider} backend was not initialized with an async SDK client.")
        stream_params = dict(chat_completion_params)
        stream_params["stream"] = True
        return await async_client.chat.completions.create(**stream_params)


class EmulatedChatAdapter(LLMProviderAdapter):
    async def async_completion_no_retry(self, **chat_completion_params) -> ChatCompletion | None:
        async_emul_client = self.handler.async_emul_client
        if async_emul_client is None:
            raise ProviderRequestError(f"{self.provider} backend was not initialized with an async emulated client.")
        return await async_emul_client(**chat_completion_params)

    async def async_stream_no_retry(self, **chat_completion_params) -> AsyncIterable[Any]:
        raise ProviderCapabilityError(f"{self.provider} backend does not support async streaming through this handler yet.")


def register_provider_adapter(providers: set[str], adapter_cls: LLMAdapterClass) -> None:
    LLM_ADAPTER_REGISTRY.append((providers, adapter_cls))

def build_provider_adapter(handler: SupportsLLMProvider) -> LLMProviderAdapter:
    for providers, adapter_cls in LLM_ADAPTER_REGISTRY:
        if handler.backend in providers: return adapter_cls(handler)
    raise ProviderCapabilityError(f"Model {handler.model_name_huggingface} is not supported.")


register_provider_adapter(set(OPENAI_COMPATIBLE_BACKENDS), OpenAICompatibleAdapter)
register_provider_adapter(set(EMULATED_BACKENDS), EmulatedChatAdapter)
