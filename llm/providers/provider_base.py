"""Shared provider setup for model-backed handlers."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from logging import Logger
from typing import Any, Awaitable, Callable, Iterable, TypeAlias

from llm.providers.model_specs import ModelSpec, ProviderName, base_model_name, get_model_spec
from llm.helpers.retry import RetryPolicy, LLMCallRunner
from llm.helpers.types import ProviderCapabilityError, ProviderRequestError, is_empty
from llm.helpers.memory_cache import ProviderPromptCacheConfig

import httpx
from openai import AsyncOpenAI

SupportsFeature = Callable[[str], bool]


"""Provider keys"""

PROVIDERS = ("openai", "anthropic", "gemini", "fireworks")

def provider_info_key(provider: str, suffix: str) -> str:
    return f"{provider.upper()}_{suffix.upper()}"

def provider_api_key(provider: str) -> str:
    return provider_info_key(provider, "api_key")

BEDROCK_API_KEY = provider_api_key("bedrock")

def provider_login_key(provider: str) -> str:
    return provider_info_key(provider, "login")

CREDENTIAL_KEYS = tuple(provider_api_key(provider) for provider in PROVIDERS) + (BEDROCK_API_KEY,)


"""Provider runtime configurations"""

SDKTimeout: TypeAlias = float | httpx.Timeout | None
RequestsTimeout: TypeAlias = float | tuple[float, float] | None
ProviderRuntimeConfig: TypeAlias = "SDKProviderRuntimeConfig | RequestsProviderRuntimeConfig"

@dataclass(frozen=True)
class SDKProviderRuntimeConfig:
    retry_max_attempts: int
    timeout: SDKTimeout
    concurrency_limit: int

@dataclass(frozen=True)
class RequestsProviderRuntimeConfig:
    retry_max_attempts: int
    timeout: RequestsTimeout
    concurrency_limit: int

OPENAI_RUNTIME = SDKProviderRuntimeConfig(
    retry_max_attempts=6,
    timeout=httpx.Timeout(120.0, connect=10.0),
    concurrency_limit=32,
)
FIREWORKS_RUNTIME = SDKProviderRuntimeConfig(
    retry_max_attempts=6,
    timeout=httpx.Timeout(120.0, connect=10.0),
    concurrency_limit=64,
)
ANTHROPIC_RUNTIME = SDKProviderRuntimeConfig(
    retry_max_attempts=6,
    timeout=httpx.Timeout(600.0, connect=10.0),
    concurrency_limit=32,
)
VLLM_RUNTIME = SDKProviderRuntimeConfig(
    retry_max_attempts=3,
    timeout=httpx.Timeout(120.0, connect=5.0),
    concurrency_limit=16,
)
GEMINI_RUNTIME = RequestsProviderRuntimeConfig(
    retry_max_attempts=5,
    timeout=(3.05, 120.0),
    concurrency_limit=32,
)
PROVIDER_RUNTIME_CONFIGS: dict[str, ProviderRuntimeConfig] = {
    "gemini": GEMINI_RUNTIME,
    "anthropic": ANTHROPIC_RUNTIME,
    "openai": OPENAI_RUNTIME,
    "fireworks": FIREWORKS_RUNTIME,
    "vllm": VLLM_RUNTIME,
}
DEFAULT_RETRY_MAX_ATTEMPTS = {
    provider: runtime_config.retry_max_attempts
    for provider, runtime_config in PROVIDER_RUNTIME_CONFIGS.items()
}
DEFAULT_CONCURRENCY_LIMITS = {
    provider: runtime_config.concurrency_limit
    for provider, runtime_config in PROVIDER_RUNTIME_CONFIGS.items()
}
DEFAULT_RETRY_POLICIES: dict[str, RetryPolicy] = {
    "gemini": RetryPolicy(
        provider="gemini",
        max_attempts=GEMINI_RUNTIME.retry_max_attempts,
        initial_delay=8.0,
        exponential_base=2.0,
        max_delay=90.0,
        min_delay=5.0,
        jitter_mode="equal",
    ),
    "anthropic": RetryPolicy(
        provider="anthropic",
        max_attempts=ANTHROPIC_RUNTIME.retry_max_attempts,
        initial_delay=2.0,
        max_delay=90.0,
        min_delay=2.0,
        jitter_mode="equal",
    ),
    "openai": RetryPolicy(
        provider="openai",
        max_attempts=OPENAI_RUNTIME.retry_max_attempts,
        max_delay=60,
    ),
    "fireworks": RetryPolicy(
        provider="fireworks",
        max_attempts=FIREWORKS_RUNTIME.retry_max_attempts,
        max_delay=60,
    ),
    "vllm": RetryPolicy(
        provider="vllm",
        max_attempts=VLLM_RUNTIME.retry_max_attempts,
        max_delay=10,
    ),
}
GLOBAL_LLM_RUNNER = LLMCallRunner(
    policies=DEFAULT_RETRY_POLICIES,
    concurrency_limits=DEFAULT_CONCURRENCY_LIMITS,
)

def get_runtime_config(provider: str) -> ProviderRuntimeConfig:
    return PROVIDER_RUNTIME_CONFIGS[provider]


"""Provider prompt cache configurations"""

OPENAI_PROMPT_CACHE = ProviderPromptCacheConfig(
    provider="openai",
    mode="cache_key",
    key_param="prompt_cache_key",
    param_container="extra_body",
    ttl_param="prompt_cache_retention",
    default_ttl="24h",
    supports_ttl=True,
)
ANTHROPIC_PROMPT_CACHE = ProviderPromptCacheConfig(
    provider="anthropic",
    mode="cache_control",
    cache_control_param="cache_control",
    cache_control_type="ephemeral",
    supports_ttl=True,
)
GEMINI_PROMPT_CACHE = ProviderPromptCacheConfig(
    provider="gemini",
    mode="cached_content",
    cached_content_param="cached_content",
)
PROVIDER_PROMPT_CACHE_CONFIGS: dict[str, ProviderPromptCacheConfig] = {
    "openai": OPENAI_PROMPT_CACHE,
    "anthropic": ANTHROPIC_PROMPT_CACHE,
    "gemini": GEMINI_PROMPT_CACHE,
}

def get_provider_prompt_cache_config(provider: str) -> ProviderPromptCacheConfig:
    return PROVIDER_PROMPT_CACHE_CONFIGS.get(provider, ProviderPromptCacheConfig(provider=provider))


"""Provider credentials"""

@dataclass(frozen=True)
class ProviderCredentials:
    values: dict[str, Any]

    @classmethod
    def from_sources(cls, keys: dict[str, Any] | None = None, env: dict[str, str] | None = None) -> "ProviderCredentials":
        source_env = os.environ if env is None else env
        values = dict(keys or {})
        for key in CREDENTIAL_KEYS:
            if key not in values and source_env.get(key):
                values[key] = source_env[key]
        return cls(values=values)

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)

    def has(self, key: str) -> bool:
        return key in self.values and not is_empty(self.values[key])


"""Provider capabilities and validation"""

def build_capabilities(features: tuple[str, ...], supports: Callable[[str], bool]) -> dict[str, bool]:
    return {feature: supports(feature) for feature in features}

def validate_provider_feature(supports: SupportsFeature, feature: str, context: str) -> None:
    if not supports(feature):
        raise ProviderCapabilityError(f"{context} requires provider support for {feature}.")

def validate_provider_features(supports: SupportsFeature, features: Iterable[str], context: str) -> None:
    for feature in features:
        validate_provider_feature(supports, feature, context)


"""Provider clients"""

LLMProviderClientFactory: TypeAlias = Callable[[ProviderCredentials, Logger | None], "LLMProviderClients"]
LLM_PROVIDER_CLIENT_REGISTRY: dict[str, LLMProviderClientFactory] = {}

def get_sdk_runtime_config(provider: str) -> SDKProviderRuntimeConfig:
    runtime_config = get_runtime_config(provider)
    if not isinstance(runtime_config, SDKProviderRuntimeConfig):
        raise ProviderRequestError(f"Provider {provider} does not use an SDK runtime config.")
    return runtime_config

@dataclass(frozen=True)
class LLMProviderClients:
    async_client: AsyncOpenAI | None = None
    async_emul_client: Callable[..., Awaitable[Any]] | None = None

def register_llm_provider_client(provider: str, factory: LLMProviderClientFactory) -> None:
    LLM_PROVIDER_CLIENT_REGISTRY[provider] = factory

def build_openai_clients(credentials: ProviderCredentials, logger: Logger | None = None) -> LLMProviderClients:
    runtime_config = get_sdk_runtime_config("openai")
    return LLMProviderClients(
        async_client=AsyncOpenAI(
            api_key=credentials.get(provider_api_key("openai")),
            timeout=runtime_config.timeout,
            max_retries=0,
        )
    )

def build_anthropic_clients(credentials: ProviderCredentials, logger: Logger | None = None) -> LLMProviderClients:
    from llm.providers.anthropic import async_anthropic_chat_completion_openai_format
    runtime_config = get_sdk_runtime_config("anthropic")
    return LLMProviderClients(
        async_emul_client=partial(
            async_anthropic_chat_completion_openai_format,
            api_key=credentials.get(provider_api_key("anthropic")),
            bedrock_api_key=credentials.get(BEDROCK_API_KEY),
            timeout=runtime_config.timeout,
            logger=logger,
        )
    )

def build_gemini_clients(credentials: ProviderCredentials, logger: Logger | None = None) -> LLMProviderClients:
    from llm.providers.gemini import async_gemini_chat_completion_openai_format
    return LLMProviderClients(
        async_emul_client=partial(
            async_gemini_chat_completion_openai_format,
            api_key=credentials.get(provider_api_key("gemini")),
            logger=logger,
        )
    )

def build_fireworks_clients(credentials: ProviderCredentials, logger: Logger | None = None) -> LLMProviderClients:
    runtime_config = get_sdk_runtime_config("fireworks")
    return LLMProviderClients(
        async_client=AsyncOpenAI(
            base_url="https://api.fireworks.ai/inference/v1",
            api_key=credentials.get(provider_api_key("fireworks")),
            timeout=runtime_config.timeout,
            max_retries=0,
        )
    )

def build_llm_provider_clients(
    provider: str,
    credentials: ProviderCredentials,
    *,
    logger: Logger | None = None,
) -> LLMProviderClients:
    factory = LLM_PROVIDER_CLIENT_REGISTRY.get(provider)
    if factory is None:
        raise ProviderCapabilityError(f"Provider {provider} does not have a configured LLM client factory.")
    return factory(credentials, logger)

register_llm_provider_client("openai", build_openai_clients)
register_llm_provider_client("anthropic", build_anthropic_clients)
register_llm_provider_client("gemini", build_gemini_clients)
register_llm_provider_client("fireworks", build_fireworks_clients)


"""Provider-backed handler base"""

class ProviderBackedHandler:
    model_spec: ModelSpec
    model_name: str
    base_model_name: str
    model_name_huggingface: str
    api_model_name: str
    serving_mode: str
    allow_serving_fallback: bool
    backend: ProviderName
    provider: ProviderName
    credentials: ProviderCredentials
    keys: dict[str, Any]
    logins: dict[str, Any]

    def _init_provider_state(
        self,
        model_name: str,
        keys: dict[str, Any] | None = None,
        logins: dict[str, Any] | None = None,
        *,
        serving_mode: str = "serverless",
        allow_serving_fallback: bool = False,
        api_model_info: Mapping[str, str] | None = None,
    ) -> None:
        self.model_spec = get_model_spec(model_name)
        self.model_name = model_name
        self.base_model_name = base_model_name(model_name)
        self.logins = dict(logins or {})
        model_values = dict(api_model_info or {})
        model_values.update(self._get_model_values())
        api_model_name = self.model_spec.resolve_api_model_name(
            serving_mode,
            allow_serving_fallback=allow_serving_fallback,
            model_values=model_values
        )
        self.model_name_huggingface = api_model_name
        self.api_model_name = api_model_name
        self.serving_mode = serving_mode
        self.allow_serving_fallback = allow_serving_fallback
        self.backend = self.model_spec.provider
        self.provider = self.backend
        self.credentials = ProviderCredentials.from_sources(keys)
        self.keys = self.credentials.values

    def _has_key(self, key: str) -> bool:
        return self.credentials.has(key)
    
    def _get_model_values(self) -> dict[str, str]:
        return self.logins.get(provider_login_key(self.model_spec.provider), {})
