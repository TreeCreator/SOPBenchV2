"""Shared in-memory cache primitives."""

import copy
import json
from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Iterator
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Generic, Literal, TypeVar

K = TypeVar("K")
CACHE_MISS = object()


"""Templatized memory cache"""

class MemoryCache(Generic[K]):
    def __init__(self):
        self._entries: dict[K, Any] = {}

    def get(self, key: K) -> Any:
        if key not in self._entries: return CACHE_MISS
        return safe_deepcopy(self._entries[key])

    def set(self, key: K, value: Any) -> None:
        self._entries[key] = safe_deepcopy(value)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)

def safe_deepcopy(value: Any) -> Any:
    try: return copy.deepcopy(value)
    except Exception: return value

def normalize_cache_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)): return value
    if is_dataclass(value) and not isinstance(value, type): return normalize_cache_value(asdict(value))
    if isinstance(value, dict):
        return {
            str(key): normalize_cache_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)): return [normalize_cache_value(item) for item in value]
    model_dump = getattr(value, "model_dump", None) if not isinstance(value, type) else None
    if callable(model_dump):
        try: return normalize_cache_value(model_dump())
        except Exception: pass
    if hasattr(value, "__dict__") and not isinstance(value, type): return normalize_cache_value(vars(value))
    return repr(value)

def normalize_cache_json(value: Any) -> str:
    return json.dumps(normalize_cache_value(value), sort_keys=True, separators=(",", ":"))


"""Local response cache"""

@dataclass(frozen=True)
class LocalCacheKey:
    namespace: str
    provider: str
    model: str
    operation: str
    cache_salt: str
    request_json: str

class LocalCache(MemoryCache[LocalCacheKey]):
    def make_key(
        self,
        *,
        namespace: str,
        provider: str,
        model: str,
        operation: str,
        cache_salt: str | None = None,
        request: Any,
    ) -> LocalCacheKey:
        return LocalCacheKey(
            namespace=namespace,
            provider=provider,
            model=model,
            operation=operation,
            cache_salt=cache_salt or "",
            request_json=normalize_cache_json(request),
        )

GLOBAL_LOCAL_CACHE = LocalCache()
_ACTIVE_LOCAL_CACHE: ContextVar[LocalCache | None] = ContextVar("active_local_cache", default=None)
_BYPASS_LOCAL_RESPONSE_CACHE: ContextVar[bool] = ContextVar(
    "bypass_local_response_cache",
    default=False,
)
ProviderCacheKey = LocalCacheKey
ProviderCache = LocalCache
GLOBAL_PROVIDER_CACHE = GLOBAL_LOCAL_CACHE

def get_active_local_cache(default: LocalCache | None = None) -> LocalCache | None:
    active_cache = _ACTIVE_LOCAL_CACHE.get()
    if active_cache is not None: return active_cache
    return default

def local_response_cache_bypassed() -> bool:
    return _BYPASS_LOCAL_RESPONSE_CACHE.get()

@contextmanager
def bypass_local_response_cache() -> Iterator[None]:
    token = _BYPASS_LOCAL_RESPONSE_CACHE.set(True)
    try: yield
    finally: _BYPASS_LOCAL_RESPONSE_CACHE.reset(token)

@contextmanager
def use_local_cache(cache: LocalCache) -> Iterator[LocalCache]:
    token = _ACTIVE_LOCAL_CACHE.set(cache)
    try: yield cache
    finally: _ACTIVE_LOCAL_CACHE.reset(token)


"""Provider runtime cache"""

ProviderCacheMode = Literal["none", "cache_key", "cache_control", "cached_content"]

@dataclass(frozen=True)
class ProviderRuntimeCacheKey:
    provider: str
    model: str
    key: str

@dataclass(frozen=True)
class ProviderPromptCacheConfig:
    provider: str
    mode: ProviderCacheMode = "none"
    key_param: str | None = None
    param_container: str | None = None
    ttl_param: str | None = None
    default_ttl: str | None = None
    cache_control_param: str | None = None
    cache_control_type: str = "ephemeral"
    supports_ttl: bool = False
    cached_content_param: str | None = None

@dataclass(frozen=True)
class ProviderPromptCacheOptions:
    enabled: bool = True
    key: str | None = None
    ttl: str | None = None
    cached_content: str | None = None

class ProviderRuntimeCache(MemoryCache[ProviderRuntimeCacheKey]):
    def make_key(self, *, provider: str, model: str, key: str) -> ProviderRuntimeCacheKey:
        return ProviderRuntimeCacheKey(provider=provider, model=model, key=key)

GLOBAL_PROVIDER_RUNTIME_CACHE = ProviderRuntimeCache()
_ACTIVE_PROVIDER_RUNTIME_CACHE: ContextVar[ProviderRuntimeCache | None] = ContextVar("active_provider_runtime_cache", default=None)

def get_active_provider_runtime_cache(default: ProviderRuntimeCache | None = None) -> ProviderRuntimeCache | None:
    active_cache = _ACTIVE_PROVIDER_RUNTIME_CACHE.get()
    if active_cache is not None: return active_cache
    return default

@contextmanager
def use_provider_runtime_cache(cache: ProviderRuntimeCache) -> Iterator[ProviderRuntimeCache]:
    token = _ACTIVE_PROVIDER_RUNTIME_CACHE.set(cache)
    try: yield cache
    finally: _ACTIVE_PROVIDER_RUNTIME_CACHE.reset(token)

def get_provider_prompt_cache_options(source: Any, *, default_key: str | None = None) -> ProviderPromptCacheOptions:
    return ProviderPromptCacheOptions(
        enabled=getattr(source, "provider_cache_enabled", True),
        key=getattr(source, "provider_cache_key", None) or default_key,
        ttl=getattr(source, "provider_cache_ttl", None),
        cached_content=getattr(source, "provider_cached_content", None),
    )

def set_provider_prompt_cache_context(
    target: Any,
    *,
    key: str | None = None,
    ttl: str | None = None,
    cached_content: str | None = None,
    enabled: bool | None = None,
) -> None:
    if target is None: return
    if enabled is not None: target.provider_cache_enabled = enabled
    if key is not None: target.provider_cache_key = key
    if ttl is not None: target.provider_cache_ttl = ttl
    if cached_content is not None: target.provider_cached_content = cached_content

def set_provider_prompt_cache_param(
    params: dict[str, Any],
    param: str,
    value: Any,
    *,
    container: str | None = None,
) -> None:
    if container is None:
        params[param] = value
        return
    body = params.setdefault(container, {})
    body[param] = value

def apply_provider_prompt_cache(
    params: dict[str, Any],
    config: ProviderPromptCacheConfig,
    options: ProviderPromptCacheOptions,
) -> dict[str, Any]:
    cached_params = copy.deepcopy(params)
    if not options.enabled or config.mode == "none": return cached_params
    if config.mode == "cache_key":
        if config.key_param and options.key:
            set_provider_prompt_cache_param(
                cached_params,
                config.key_param,
                options.key,
                container=config.param_container,
            )
        ttl = options.ttl or config.default_ttl
        if config.ttl_param and ttl and config.supports_ttl:
            set_provider_prompt_cache_param(
                cached_params,
                config.ttl_param,
                ttl,
                container=config.param_container,
            )
        return cached_params
    if config.mode == "cache_control":
        if not config.cache_control_param: return cached_params
        cache_control = {"type": config.cache_control_type}
        ttl = options.ttl or config.default_ttl
        if ttl and config.supports_ttl: cache_control["ttl"] = ttl
        cached_params[config.cache_control_param] = cache_control
        return cached_params
    if config.mode == "cached_content":
        if config.cached_content_param and options.cached_content:
            set_provider_prompt_cache_param(
                cached_params,
                config.cached_content_param,
                options.cached_content,
                container=config.param_container,
            )
        return cached_params
    return cached_params
