"""
Shared retry and provider throttling utilities for OpenAI, Anthropic/Claude,
Gemini, Fireworks, and local OpenAI-compatible vLLM backends.

Design goals:
- One retry loop across all providers.
- Provider-specific classification without provider-specific retry code.
- Honor Retry-After when available.
- Exponential backoff with jitter.
- Fail fast on request/configuration bugs.
- Optional provider-level concurrency limits.
- Optional interruptible sleep for Gemini shutdown behavior.
"""

import email.utils
import asyncio
import logging
import random
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Literal, Mapping

LoggerLike = logging.Logger | Any
SleepFn = Callable[[float], None]
AsyncSleepFn = Callable[[float], Awaitable[None]]
AbortCheckFn = Callable[[], None]

RETRYABLE_HTTP_STATUS_CODES: set[int] = {
    408,  # Request Timeout
    409,  # Conflict / lock contention; useful for some APIs
    425,  # Too Early
    429,  # Too Many Requests
    500,
    502,
    503,
    504,
}

NON_RETRYABLE_HTTP_STATUS_CODES: set[int] = {
    400,
    401,
    403,
    404,
    422,
}


"""Error type"""

class ProviderHTTPError(RuntimeError):
    """
    Normalized HTTP error for raw-requests providers like Gemini.

    Use this instead of raising a generic RuntimeError for non-OK HTTP
    responses, so retry policy can inspect status_code and headers.
    """
    def __init__(
        self,
        *,
        provider: str,
        status_code: int,
        message: str,
        headers: Mapping[str, str] | None = None,
        error_type: str | None = None,
        request_id: str | None = None,
    ):
        self.provider = provider
        self.status_code = status_code
        self.message = message
        self.headers = dict(headers or {})
        self.error_type = error_type
        self.request_id = request_id
        super().__init__(
            f"{provider} HTTP {status_code}"
            f"{f' {error_type}' if error_type else ''}: {message}"
        )

class RetryExhausted(RuntimeError):
    def __init__(
        self,
        *,
        provider: str,
        attempts_made: int,
        max_attempts: int,
        exhaustion_reason: Literal["max_attempts", "sleep_budget"],
        decision_reason: str,
        last_error: BaseException,
    ):
        self.provider = provider
        self.attempts = attempts_made
        self.attempts_made = attempts_made
        self.max_attempts = max_attempts
        self.exhaustion_reason = exhaustion_reason
        self.decision_reason = decision_reason
        self.last_error = last_error
        super().__init__(
            f"{provider} retry exhausted after {attempts_made}/{max_attempts} attempts "
            f"({exhaustion_reason}; {decision_reason}). "
            f"Last error: {type(last_error).__name__}: {last_error}"
        )

@dataclass(frozen=True)
class RetryDecision:
    retry: bool
    reason: str
    retry_after_seconds: float | None = None
    fail_fast: bool = False

@dataclass
class RetryPolicy:
    provider: str
    max_attempts: int = 5
    # Backoff shape: min(max_delay, initial_delay * exponential_base ** attempt)
    initial_delay: float = 1.0
    exponential_base: float = 2.0
    max_delay: float = 60.0
    min_delay: float = 0.0
    # Jitter options:
    # - "full": random between 0 and computed delay
    # - "equal": computed delay / 2 + random between 0 and computed delay / 2
    # - "plus": computed delay + random between 0 and jitter_seconds
    # - "none": computed delay exactly
    jitter_mode: str = "full"
    jitter_seconds: float = 1.0
    retryable_status_codes: set[int] = field(default_factory=lambda: set(RETRYABLE_HTTP_STATUS_CODES))
    non_retryable_status_codes: set[int] = field(default_factory=lambda: set(NON_RETRYABLE_HTTP_STATUS_CODES))
    retry_on_timeout: bool = True
    retry_on_connection_error: bool = True
    retry_on_unknown_5xx: bool = True
    respect_retry_after: bool = True
    # Safety bounds
    max_total_sleep_seconds: float | None = None

def _headers_get_case_insensitive(headers: Mapping[str, Any], key: str) -> str | None:
    key_l = key.lower()
    for k, v in headers.items():
        if str(k).lower() == key_l: return str(v)
    return None

def parse_retry_after_seconds(value: str | None) -> float | None:
    """
    Supports:
    - Retry-After: 12
    - Retry-After: Wed, 21 Oct 2015 07:28:00 GMT
    """
    if not value: return None
    value = value.strip()
    try: return max(0.0, float(value))
    except ValueError: pass
    try:
        dt = email.utils.parsedate_to_datetime(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
    except Exception: return None

def get_status_code(exc: BaseException) -> int | None:
    for attr in ("status_code", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int): return value
    response = getattr(exc, "response", None)
    if response is not None:
        value = getattr(response, "status_code", None)
        if isinstance(value, int): return value
    return None

def get_headers(exc: BaseException) -> Mapping[str, Any]:
    headers = getattr(exc, "headers", None)
    if headers: return headers
    response = getattr(exc, "response", None)
    if response is not None:
        headers = getattr(response, "headers", None)
        if headers: return headers
    return {}

def get_request_id(exc: BaseException) -> str | None:
    headers = get_headers(exc)
    for key in (
        "x-request-id",
        "request-id",
        "anthropic-request-id",
        "x-goog-request-id",
    ):
        value = _headers_get_case_insensitive(headers, key)
        if value: return value
    return getattr(exc, "request_id", None)

def get_retry_after_seconds(exc: BaseException) -> float | None:
    headers = get_headers(exc)
    retry_after = (
        _headers_get_case_insensitive(headers, "retry-after")
        or _headers_get_case_insensitive(headers, "Retry-After")
    )
    return parse_retry_after_seconds(retry_after)

def _exception_name(exc: BaseException) -> str:
    return type(exc).__name__.lower()

def is_timeout_exception(exc: BaseException) -> bool:
    name = _exception_name(exc)
    if "timeout" in name: return True
    # Avoid hard dependency on requests, but support it when installed.
    try:
        import requests
        return isinstance(exc, requests.exceptions.Timeout)
    except Exception: return False

def is_connection_exception(exc: BaseException) -> bool:
    name = _exception_name(exc)
    if "connection" in name or "network" in name: return True
    try:
        import requests
        return isinstance(exc, requests.exceptions.ConnectionError)
    except Exception: return False

def is_provider_rate_limit_exception(exc: BaseException) -> bool:
    name = _exception_name(exc)
    return "ratelimit" in name or "rate_limit" in name or "too many" in str(exc).lower()

def default_retry_classifier(exc: BaseException, policy: RetryPolicy) -> RetryDecision:
    status_code = get_status_code(exc)
    if status_code is not None:
        retry_after = get_retry_after_seconds(exc)
        if status_code in policy.non_retryable_status_codes:
            return RetryDecision(
                retry=False,
                reason=f"non-retryable HTTP {status_code}",
                fail_fast=True,
            )
        if status_code in policy.retryable_status_codes:
            return RetryDecision(
                retry=True,
                reason=f"retryable HTTP {status_code}",
                retry_after_seconds=retry_after,
            )
        if status_code >= 500 and policy.retry_on_unknown_5xx:
            return RetryDecision(
                retry=True,
                reason=f"unknown retryable HTTP {status_code}",
                retry_after_seconds=retry_after,
            )
        return RetryDecision(
            retry=False,
            reason=f"unclassified non-retryable HTTP {status_code}",
            fail_fast=True,
        )
    if is_timeout_exception(exc):
        return RetryDecision(
            retry=policy.retry_on_timeout,
            reason="timeout",
        )
    if is_connection_exception(exc):
        return RetryDecision(
            retry=policy.retry_on_connection_error,
            reason="connection error",
        )
    if is_provider_rate_limit_exception(exc):
        return RetryDecision(
            retry=True,
            reason="provider rate limit exception without status_code",
            retry_after_seconds=get_retry_after_seconds(exc),
        )
    return RetryDecision(
        retry=False,
        reason=f"unknown exception type {type(exc).__name__}",
        fail_fast=True,
    )

def compute_backoff_seconds(attempt_index: int, policy: RetryPolicy) -> float:
    raw_delay = min(
        policy.max_delay,
        policy.initial_delay * (policy.exponential_base ** attempt_index),
    )
    if policy.jitter_mode == "none":
        delay = raw_delay
    elif policy.jitter_mode == "full":
        delay = random.uniform(0.0, raw_delay)
    elif policy.jitter_mode == "equal":
        half = raw_delay / 2.0
        delay = half + random.uniform(0.0, half)
    elif policy.jitter_mode == "plus":
        delay = raw_delay + random.uniform(0.0, policy.jitter_seconds)
    else:
        delay = random.uniform(0.0, raw_delay)
    return max(policy.min_delay, delay)

def retry_call(
    fn: Callable[[], Any],
    *,
    policy: RetryPolicy,
    logger: LoggerLike | None = None,
    sleep_fn: SleepFn = time.sleep,
    abort_check: AbortCheckFn | None = None,
    abort_exceptions: tuple[type[BaseException], ...] = (
        KeyboardInterrupt,
        SystemExit,
    ),
    classifier: Callable[[BaseException, RetryPolicy], RetryDecision] = default_retry_classifier,
) -> Any:
    """
    Run fn() with a provider-aware retry policy.
    - fn should be a zero-argument callable.
    - It should raise exceptions for errors.
    - It should return the successful provider response.
    """
    total_sleep = 0.0
    last_error: BaseException | None = None
    last_decision: RetryDecision | None = None
    attempts_made = 0
    exhaustion_reason: Literal["max_attempts", "sleep_budget"] = "max_attempts"
    for attempt_index in range(policy.max_attempts):
        attempt_number = attempt_index + 1
        if abort_check: abort_check()
        try: return fn()
        except abort_exceptions: raise
        except BaseException as exc:
            attempts_made = attempt_number
            last_error = exc
            decision = classifier(exc, policy)
            last_decision = decision
            request_id = get_request_id(exc)
            if logger:
                logger.warning(
                    "[%s] attempt %s/%s failed: %s: %s | decision=%s | request_id=%s",
                    policy.provider,
                    attempt_number,
                    policy.max_attempts,
                    type(exc).__name__,
                    exc,
                    decision.reason,
                    request_id,
                )
            if not decision.retry or decision.fail_fast: raise
            if attempt_number >= policy.max_attempts: break
            if policy.respect_retry_after and decision.retry_after_seconds is not None:
                sleep_seconds = min(decision.retry_after_seconds, policy.max_delay)
            else: sleep_seconds = compute_backoff_seconds(attempt_index, policy)
            if policy.max_total_sleep_seconds is not None:
                remaining_budget = policy.max_total_sleep_seconds - total_sleep
                if remaining_budget <= 0:
                    exhaustion_reason = "sleep_budget"
                    break
                sleep_seconds = min(sleep_seconds, remaining_budget)
            if logger:
                logger.warning(
                    "[%s] sleeping %.2fs before retry %s/%s",
                    policy.provider,
                    sleep_seconds,
                    attempt_number + 1,
                    policy.max_attempts,
                )
            sleep_fn(sleep_seconds)
            total_sleep += sleep_seconds
    assert last_error is not None
    assert last_decision is not None
    if logger:
        logger.error(
            "[%s] retry exhausted after %s/%s attempts. Raising RetryExhausted. Last error: %s",
            policy.provider,
            attempts_made,
            policy.max_attempts,
            last_error,
        )
    raise RetryExhausted(
        provider=policy.provider,
        attempts_made=attempts_made,
        max_attempts=policy.max_attempts,
        exhaustion_reason=exhaustion_reason,
        decision_reason=last_decision.reason,
        last_error=last_error,
    ) from last_error

async def async_retry_call(
    fn: Callable[[], Awaitable[Any]],
    *,
    policy: RetryPolicy,
    logger: LoggerLike | None = None,
    sleep_fn: AsyncSleepFn = asyncio.sleep,
    abort_check: AbortCheckFn | None = None,
    abort_exceptions: tuple[type[BaseException], ...] = (
        KeyboardInterrupt,
        SystemExit,
    ),
    classifier: Callable[[BaseException, RetryPolicy], RetryDecision] = default_retry_classifier,
) -> Any:
    total_sleep = 0.0
    last_error: BaseException | None = None
    last_decision: RetryDecision | None = None
    attempts_made = 0
    exhaustion_reason: Literal["max_attempts", "sleep_budget"] = "max_attempts"
    for attempt_index in range(policy.max_attempts):
        attempt_number = attempt_index + 1
        if abort_check: abort_check()
        try: return await fn()
        except abort_exceptions: raise
        except BaseException as exc:
            attempts_made = attempt_number
            last_error = exc
            decision = classifier(exc, policy)
            last_decision = decision
            request_id = get_request_id(exc)
            if logger:
                logger.warning(
                    "[%s] attempt %s/%s failed: %s: %s | decision=%s | request_id=%s",
                    policy.provider,
                    attempt_number,
                    policy.max_attempts,
                    type(exc).__name__,
                    exc,
                    decision.reason,
                    request_id,
                )
            if not decision.retry or decision.fail_fast: raise
            if attempt_number >= policy.max_attempts: break
            if policy.respect_retry_after and decision.retry_after_seconds is not None:
                sleep_seconds = min(decision.retry_after_seconds, policy.max_delay)
            else: sleep_seconds = compute_backoff_seconds(attempt_index, policy)
            if policy.max_total_sleep_seconds is not None:
                remaining_budget = policy.max_total_sleep_seconds - total_sleep
                if remaining_budget <= 0:
                    exhaustion_reason = "sleep_budget"
                    break
                sleep_seconds = min(sleep_seconds, remaining_budget)
            if logger:
                logger.warning(
                    "[%s] sleeping %.2fs before retry %s/%s",
                    policy.provider,
                    sleep_seconds,
                    attempt_number + 1,
                    policy.max_attempts,
                )
            await sleep_fn(sleep_seconds)
            total_sleep += sleep_seconds
    assert last_error is not None
    assert last_decision is not None
    if logger:
        logger.error(
            "[%s] retry exhausted after %s/%s attempts. Raising RetryExhausted. Last error: %s",
            policy.provider,
            attempts_made,
            policy.max_attempts,
            last_error,
        )
    raise RetryExhausted(
        provider=policy.provider,
        attempts_made=attempts_made,
        max_attempts=policy.max_attempts,
        exhaustion_reason=exhaustion_reason,
        decision_reason=last_decision.reason,
        last_error=last_error,
    ) from last_error

class ProviderConcurrencyLimiter:
    """
    Simple per-provider semaphore wrapper.
    This is deliberately separate from retry_call so you can tune concurrency
    without changing retry behavior.
    """
    def __init__(self, limits: dict[str, int] | None = None):
        limits = limits or {}
        self._semaphores: dict[str, threading.Semaphore] = {
            provider: threading.Semaphore(max(1, limit))
            for provider, limit in limits.items()
        }
        self._lock = threading.Lock()
    def get(self, provider: str) -> threading.Semaphore:
        with self._lock:
            if provider not in self._semaphores:
                self._semaphores[provider] = threading.Semaphore(999999)
            return self._semaphores[provider]
    def call(self, provider: str, fn: Callable[[], Any]) -> Any:
        sem = self.get(provider)
        with sem: return fn()

class AsyncProviderConcurrencyLimiter:
    def __init__(self, limits: dict[str, int] | None = None):
        limits = limits or {}
        self._semaphores: dict[str, asyncio.Semaphore] = {
            provider: asyncio.Semaphore(max(1, limit))
            for provider, limit in limits.items()
        }
        self._lock = asyncio.Lock()

    async def get(self, provider: str) -> asyncio.Semaphore:
        async with self._lock:
            if provider not in self._semaphores:
                self._semaphores[provider] = asyncio.Semaphore(999999)
            return self._semaphores[provider]

    async def call(self, provider: str, fn: Callable[[], Awaitable[Any]]) -> Any:
        sem = await self.get(provider)
        async with sem: return await fn()

class LLMCallRunner:
    """
    Provider call runner that combines:
    - per-provider concurrency control
    - per-provider retry policy
    """
    def __init__(
        self,
        *,
        policies: dict[str, RetryPolicy] | None = None,
        concurrency_limits: dict[str, int] | None = None,
        logger: LoggerLike | None = None,
    ):
        self.policies = dict(policies or {})
        self.limiter = ProviderConcurrencyLimiter(concurrency_limits)
        self.async_limiter = AsyncProviderConcurrencyLimiter(concurrency_limits)
        self.logger = logger
    def call(
        self,
        provider: str,
        fn: Callable[[], Any],
        *,
        retry_max_attempts: int | None = None,
        sleep_fn: SleepFn = time.sleep,
        abort_check: AbortCheckFn | None = None,
        abort_exceptions: tuple[type[BaseException], ...] = (
            KeyboardInterrupt,
            SystemExit,
        ),
    ) -> Any:
        policy = self.policies.get(provider, RetryPolicy(provider=provider))
        if retry_max_attempts is not None: policy = replace(policy, max_attempts=retry_max_attempts)
        def run_with_retry():
            return retry_call(
                fn,
                policy=policy,
                logger=self.logger,
                sleep_fn=sleep_fn,
                abort_check=abort_check,
                abort_exceptions=abort_exceptions,
            )
        return self.limiter.call(provider, run_with_retry)

    async def async_call(
        self,
        provider: str,
        fn: Callable[[], Awaitable[Any]],
        *,
        retry_max_attempts: int | None = None,
        sleep_fn: AsyncSleepFn = asyncio.sleep,
        abort_check: AbortCheckFn | None = None,
        abort_exceptions: tuple[type[BaseException], ...] = (
            KeyboardInterrupt,
            SystemExit,
        ),
    ) -> Any:
        policy = self.policies.get(provider, RetryPolicy(provider=provider))
        if retry_max_attempts is not None: policy = replace(policy, max_attempts=retry_max_attempts)
        async def run_with_retry():
            return await async_retry_call(
                fn,
                policy=policy,
                logger=self.logger,
                sleep_fn=sleep_fn,
                abort_check=abort_check,
                abort_exceptions=abort_exceptions,
            )
        return await self.async_limiter.call(provider, run_with_retry)

    def limit_only(self, provider: str, fn: Callable[[], Any]) -> Any:
        return self.limiter.call(provider, fn)

    async def async_limit_only(self, provider: str, fn: Callable[[], Awaitable[Any]]) -> Any:
        return await self.async_limiter.call(provider, fn)
