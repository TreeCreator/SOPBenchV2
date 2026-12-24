import pytest

from llm.helpers.retry import RetryExhausted, RetryPolicy, async_retry_call, retry_call
from llm.providers.provider_base import DEFAULT_RETRY_POLICIES


def retry_policy(*, max_attempts: int = 3, max_total_sleep_seconds: float | None = None) -> RetryPolicy:
    return RetryPolicy(
        provider="test-provider",
        max_attempts=max_attempts,
        initial_delay=0.0,
        min_delay=0.0,
        jitter_mode="none",
        max_total_sleep_seconds=max_total_sleep_seconds,
    )

def test_retry_call_raises_exhaustion_with_exact_attempt_evidence():
    errors: list[TimeoutError] = []
    def fail():
        error = TimeoutError(f"timeout-{len(errors) + 1}")
        errors.append(error)
        raise error

    with pytest.raises(RetryExhausted) as exc_info:
        retry_call(fail, policy=retry_policy(), sleep_fn=lambda _seconds: None)

    error = exc_info.value
    assert len(errors) == 3
    assert error.provider == "test-provider"
    assert error.attempts == error.attempts_made == 3
    assert error.max_attempts == 3
    assert error.exhaustion_reason == "max_attempts"
    assert error.decision_reason == "timeout"
    assert error.last_error is errors[-1]
    assert error.__cause__ is errors[-1]

def test_retry_call_reports_sleep_budget_exhaustion():
    calls = 0
    def fail():
        nonlocal calls
        calls += 1
        raise TimeoutError("timeout")

    with pytest.raises(RetryExhausted) as exc_info:
        retry_call(
            fail,
            policy=retry_policy(max_attempts=5, max_total_sleep_seconds=0.0),
            sleep_fn=lambda _seconds: pytest.fail("sleep should not run after budget exhaustion"),
        )

    error = exc_info.value
    assert calls == 1
    assert error.attempts_made == 1
    assert error.max_attempts == 5
    assert error.exhaustion_reason == "sleep_budget"

@pytest.mark.asyncio
async def test_async_retry_call_matches_sync_exhaustion_contract():
    errors: list[TimeoutError] = []
    async def fail():
        error = TimeoutError(f"timeout-{len(errors) + 1}")
        errors.append(error)
        raise error
    async def no_sleep(_seconds: float) -> None:
        return None

    with pytest.raises(RetryExhausted) as exc_info:
        await async_retry_call(fail, policy=retry_policy(max_attempts=2), sleep_fn=no_sleep)

    error = exc_info.value
    assert len(errors) == 2
    assert error.attempts_made == 2
    assert error.max_attempts == 2
    assert error.exhaustion_reason == "max_attempts"
    assert error.last_error is errors[-1]
    assert error.__cause__ is errors[-1]

def test_retry_call_preserves_fail_fast_exception():
    original_error = ValueError("invalid request")

    with pytest.raises(ValueError) as exc_info:
        retry_call(lambda: (_ for _ in ()).throw(original_error), policy=retry_policy())

    assert exc_info.value is original_error

def test_default_provider_policies_have_one_exhaustion_contract():
    assert DEFAULT_RETRY_POLICIES
    assert all(
        not hasattr(policy, "return_none_on_exhaustion")
        for policy in DEFAULT_RETRY_POLICIES.values()
    )
