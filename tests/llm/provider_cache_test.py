from types import SimpleNamespace

from llm.generation.handler import LLMHandler
from llm.helpers.memory_cache import CACHE_MISS, ProviderCache, ProviderPromptCacheOptions, ProviderRuntimeCache, apply_provider_prompt_cache, get_provider_prompt_cache_options, set_provider_prompt_cache_context, use_provider_runtime_cache
from llm.helpers.types import LLMRequest
from llm.providers.model_specs import ProviderName
from llm.providers.provider_base import get_provider_prompt_cache_config


class _ProviderCacheHandler(LLMHandler):
    def __init__(
        self,
        provider: ProviderName,
        *,
        cache_salt: str | None = None,
        provider_cache_enabled: bool = True,
        provider_cache_key: str | None = None,
        provider_cache_ttl: str | None = None,
        provider_cached_content: str | None = None,
    ):
        self.provider = provider
        self.cache_salt = cache_salt
        self.provider_cache_enabled = provider_cache_enabled
        self.provider_cache_key = provider_cache_key
        self.provider_cache_ttl = provider_cache_ttl
        self.provider_cached_content = provider_cached_content


def test_provider_cache_keys_include_namespace_and_operation():
    cache = ProviderCache()
    llm_key = cache.make_key(
        namespace="llm",
        provider="openai",
        model="gpt-test",
        operation="chat:fc",
        request=LLMRequest(messages=[{"role": "user", "content": "hi"}]),
    )
    embedding_key = cache.make_key(
        namespace="embedding",
        provider="openai",
        model="gpt-test",
        operation="embed",
        request={"texts": ["hi"]},
    )
    assert llm_key != embedding_key

def test_provider_cache_returns_deep_copied_values():
    cache = ProviderCache()
    key = cache.make_key(
        namespace="llm",
        provider="openai",
        model="gpt-test",
        operation="chat:fc",
        request=LLMRequest(messages=[{"role": "user", "content": "hi"}]),
    )
    cache.set(key, SimpleNamespace(values=["original"]))
    cached = cache.get(key)
    cached.values.append("changed")
    assert cache.get(key).values == ["original"]
    assert cache.get(cache.make_key(namespace="llm", provider="openai", model="gpt-test", operation="chat:fc", request={"x": 1})) is CACHE_MISS

def test_provider_prompt_cache_helper_applies_openai_cache_key():
    config = get_provider_prompt_cache_config("openai")
    params = apply_provider_prompt_cache(
        {"messages": []},
        config,
        ProviderPromptCacheOptions(key="simulation-attempt-1"),
    )
    assert params["extra_body"] == {
        "prompt_cache_key": "simulation-attempt-1",
        "prompt_cache_retention": "24h",
    }

def test_provider_prompt_cache_helper_merges_openai_extra_body():
    config = get_provider_prompt_cache_config("openai")
    params = apply_provider_prompt_cache(
        {"messages": [], "extra_body": {"metadata": {"source": "test"}}},
        config,
        ProviderPromptCacheOptions(key="simulation-attempt-1", ttl="24h"),
    )
    assert params["extra_body"] == {
        "metadata": {"source": "test"},
        "prompt_cache_key": "simulation-attempt-1",
        "prompt_cache_retention": "24h",
    }

def test_provider_prompt_cache_context_sets_and_reads_options():
    target = SimpleNamespace()
    set_provider_prompt_cache_context(
        target,
        key="generation-file:task-id",
        ttl="1h",
        cached_content="cachedContents/example",
        enabled=False,
    )
    options = get_provider_prompt_cache_options(target, default_key="fallback")
    assert options.enabled is False
    assert options.key == "generation-file:task-id"
    assert options.ttl == "1h"
    assert options.cached_content == "cachedContents/example"

def test_llm_handler_applies_openai_provider_cache_key_from_salt():
    handler = _ProviderCacheHandler("openai", cache_salt="simulation-attempt-1")
    params = handler._apply_provider_prompt_cache({"messages": []})
    assert params["extra_body"] == {
        "prompt_cache_key": "simulation-attempt-1",
        "prompt_cache_retention": "24h",
    }

def test_llm_handler_applies_anthropic_provider_cache_control():
    handler = _ProviderCacheHandler("anthropic", provider_cache_ttl="1h")
    params = handler._apply_provider_prompt_cache({"messages": []})
    assert params["cache_control"] == {"type": "ephemeral", "ttl": "1h"}

def test_llm_handler_applies_gemini_cached_content_reference():
    handler = _ProviderCacheHandler("gemini", provider_cached_content="cachedContents/example")
    params = handler._apply_provider_prompt_cache({"contents": []})
    assert params["cached_content"] == "cachedContents/example"

def test_llm_handler_uses_active_provider_runtime_cache_options():
    handler = _ProviderCacheHandler("gemini", provider_cache_key="generation-file:task-id")
    handler.model_name_huggingface = "gemini-test"
    runtime_cache = ProviderRuntimeCache()
    runtime_key = runtime_cache.make_key(provider="gemini", model="gemini-test", key="generation-file:task-id")
    runtime_cache.set(runtime_key, ProviderPromptCacheOptions(key="generation-file:task-id", cached_content="cachedContents/example"))
    with use_provider_runtime_cache(runtime_cache):
        params = handler._apply_provider_prompt_cache({"contents": []})
    assert params["cached_content"] == "cachedContents/example"

def test_llm_handler_skips_provider_cache_when_disabled():
    handler = _ProviderCacheHandler("openai", provider_cache_enabled=False, provider_cache_key="shared-prefix")
    assert handler._apply_provider_prompt_cache({"messages": []}) == {"messages": []}
