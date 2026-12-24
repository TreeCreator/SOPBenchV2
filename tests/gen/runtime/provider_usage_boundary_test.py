import asyncio
from collections.abc import Mapping
from types import MappingProxyType, SimpleNamespace

import pytest
from openai.types import CompletionUsage
from openai.types.completion_usage import (
    CompletionTokensDetails,
    PromptTokensDetails,
)
from pydantic import BaseModel

from llm.helpers.types import (
    CompletionTokensDetails as LLMCompletionTokensDetails,
    CompletionUsage as LLMCompletionUsage,
)
from llm.providers.anthropic import AnthropicPromptTokensDetails
from llm.providers.gemini import (
    GeminiCompletionTokensDetails,
    GeminiPromptTokensDetails,
)


def _result() -> SimpleNamespace:
    return SimpleNamespace(
        prompt_tokens=2,
        completion_tokens=3,
        total_tokens=5,
    )


class _CustomUsageMapping(Mapping[str, int]):
    def __getitem__(self, key: str) -> int:
        return {
            "prompt_tokens": 2,
            "completion_tokens": 3,
            "total_tokens": 5,
        }[key]

    def __iter__(self):
        return iter(("prompt_tokens", "completion_tokens", "total_tokens"))

    def __len__(self) -> int:
        return 3


def test_provider_usage_ingress_rejects_custom_mapping() -> None:
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )

    with pytest.raises(ValueError, match="exact dict or CompletionUsage"):
        _normalize_generation_usage_semantics(
            _result(),
            _CustomUsageMapping(),
            model="usage-model",
            provider="openai",
        )


def test_provider_usage_ingress_serializes_exact_completion_usage_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )

    usage = CompletionUsage(
        prompt_tokens=2,
        completion_tokens=3,
        total_tokens=5,
    )
    original_model_dump = CompletionUsage.model_dump
    calls = 0

    def tracked_model_dump(self, *, mode):
        nonlocal calls
        calls += 1
        return original_model_dump(self, mode=mode)

    monkeypatch.setattr(CompletionUsage, "model_dump", tracked_model_dump)

    normalized = _normalize_generation_usage_semantics(
        _result(),
        usage,
        model="usage-model",
        provider="openai",
    )

    assert calls == 1
    assert normalized.prompt_tokens == 2
    assert normalized.completion_tokens == 3
    assert normalized.total_tokens == 5


def test_provider_usage_ingress_accepts_documented_completion_usage_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )

    usage = CompletionUsage(
        prompt_tokens=4,
        completion_tokens=3,
        total_tokens=7,
        prompt_tokens_details=PromptTokensDetails(
            audio_tokens=1,
            cached_tokens=2,
        ),
        completion_tokens_details=CompletionTokensDetails(
            accepted_prediction_tokens=1,
            audio_tokens=0,
            reasoning_tokens=2,
            rejected_prediction_tokens=0,
        ),
    )
    original_model_dump = CompletionUsage.model_dump
    calls = 0

    def tracked_model_dump(self, *, mode):
        nonlocal calls
        calls += 1
        return original_model_dump(self, mode=mode)

    monkeypatch.setattr(CompletionUsage, "model_dump", tracked_model_dump)
    normalized = _normalize_generation_usage_semantics(
        SimpleNamespace(prompt_tokens=4, completion_tokens=3, total_tokens=7),
        usage,
        model="usage-model",
        provider="openai",
    )

    assert calls == 1
    assert normalized.cached_prompt_tokens == 2
    assert normalized.reasoning_tokens == 2
    assert normalized.input_token_details is not None
    assert normalized.output_token_details is not None
    assert normalized.input_token_details["audio_tokens"] == 1
    assert normalized.output_token_details["accepted_prediction_tokens"] == 1


def test_provider_usage_ingress_accepts_gemini_completion_usage() -> None:
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )

    usage = LLMCompletionUsage(
        prompt_tokens=7,
        completion_tokens=5,
        total_tokens=12,
        prompt_tokens_details=GeminiPromptTokensDetails(
            cached_tokens=1,
            tool_input_tokens=2,
        ),
        completion_tokens_details=GeminiCompletionTokensDetails(
            content_tokens=3,
            reasoning_tokens=2,
        ),
    )

    normalized = _normalize_generation_usage_semantics(
        SimpleNamespace(prompt_tokens=7, completion_tokens=5, total_tokens=12),
        usage,
        model="gemini-usage-model",
        provider="gemini",
    )

    assert normalized.cached_prompt_tokens == 1
    assert normalized.reasoning_tokens == 2
    assert normalized.input_token_details["tool_input_tokens"] == 2
    assert normalized.output_token_details["content_tokens"] == 3


def test_provider_usage_ingress_accepts_anthropic_completion_usage() -> None:
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )

    usage = LLMCompletionUsage(
        prompt_tokens=10,
        completion_tokens=4,
        total_tokens=14,
        prompt_tokens_details=AnthropicPromptTokensDetails(
            cached_tokens=2,
            cache_creation_tokens=3,
            cache_creation_5m_tokens=1,
            cache_creation_1h_tokens=2,
        ),
        completion_tokens_details=LLMCompletionTokensDetails(),
    )

    normalized = _normalize_generation_usage_semantics(
        SimpleNamespace(prompt_tokens=10, completion_tokens=4, total_tokens=14),
        usage,
        model="anthropic-usage-model",
        provider="anthropic",
    )

    assert normalized.cached_prompt_tokens == 2
    assert normalized.input_token_details["cache_creation_tokens"] == 3
    assert normalized.input_token_details["cache_creation_5m_tokens"] == 1
    assert normalized.input_token_details["cache_creation_1h_tokens"] == 2


def test_downstream_rejects_manually_assembled_generation_usage() -> None:
    from env.gen_helpers.targeted_regeneration import _canonical_usage_entry
    from env.gen_helpers.task_generation import GenerationLLMUsage

    manual_usage = GenerationLLMUsage(
        provider="openai",
        model="usage-model",
        prompt_tokens=2,
        completion_tokens=3,
        total_tokens=5,
        raw_usage={
            "prompt_tokens": 2,
            "completion_tokens": 3,
            "total_tokens": 5,
        },
    )

    with pytest.raises(ValueError, match="trusted canonical"):
        _canonical_usage_entry(manual_usage)


@pytest.mark.parametrize("behavior", ["raises", "dict_subclass"])
def test_provider_usage_ingress_rejects_invalid_sdk_serialization(
    monkeypatch: pytest.MonkeyPatch,
    behavior: str,
) -> None:
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )

    usage = CompletionUsage(
        prompt_tokens=2,
        completion_tokens=3,
        total_tokens=5,
    )
    calls = 0

    class _DictSubclass(dict):
        pass

    def invalid_model_dump(self, *, mode):
        del self
        nonlocal calls
        calls += 1
        assert mode == "python"
        if behavior == "raises":
            raise RuntimeError("serializer failed")
        return _DictSubclass(
            prompt_tokens=2,
            completion_tokens=3,
            total_tokens=5,
        )

    monkeypatch.setattr(CompletionUsage, "model_dump", invalid_model_dump)

    with pytest.raises(ValueError, match="serializ"):
        _normalize_generation_usage_semantics(
            _result(),
            usage,
            model="usage-model",
            provider="openai",
        )
    assert calls == 1


@pytest.mark.parametrize(
    "usage",
    [
        pytest.param(
            type(
                "UsageDictSubclass",
                (dict,),
                {},
            )(
                prompt_tokens=2,
                completion_tokens=3,
                total_tokens=5,
            ),
            id="dict-subclass",
        ),
        pytest.param(
            SimpleNamespace(
                prompt_tokens=2,
                completion_tokens=3,
                total_tokens=5,
            ),
            id="dict-wrapper",
        ),
        pytest.param(
            {
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "total_tokens": 5,
                "metadata": _CustomUsageMapping(),
            },
            id="nested-custom-mapping",
        ),
        pytest.param(
            {
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "total_tokens": 5,
                "metadata": type("ListSubclass", (list,), {})([1, 2]),
            },
            id="nested-list-subclass",
        ),
        pytest.param(
            {
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "total_tokens": 5,
                "metadata": type("DictSubclass", (dict,), {})(value=1),
            },
            id="nested-dict-subclass",
        ),
        pytest.param(
            {
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "total_tokens": 5,
                "metadata": object(),
            },
            id="nested-arbitrary-object",
        ),
        pytest.param(
            {
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "total_tokens": 5,
                "": "empty-key",
            },
            id="empty-key",
        ),
        pytest.param(
            {
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "total_tokens": 5,
                7: "non-string-key",
            },
            id="non-string-key",
        ),
    ],
)
def test_provider_usage_ingress_rejects_nonexact_containers(usage) -> None:
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )

    with pytest.raises(ValueError):
        _normalize_generation_usage_semantics(
            _result(),
            usage,
            model="usage-model",
            provider="openai",
        )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda usage: usage.pop("total_tokens"), "required"),
        (lambda usage: usage.__setitem__("prompt_tokens", True), "nonnegative"),
        (lambda usage: usage.__setitem__("completion_tokens", -1), "nonnegative"),
        (lambda usage: usage.__setitem__("total_tokens", 6), "disagrees"),
        (lambda usage: usage.__setitem__("input_tokens", 9), "disagrees"),
        (lambda usage: usage.__setitem__("output_tokens", True), "nonnegative"),
        (
            lambda usage: usage.update(
                prompt_tokens_details={"cached_tokens": 1},
                input_token_details={"cached_tokens": 2},
            ),
            "aliases disagree",
        ),
        (
            lambda usage: usage.__setitem__(
                "prompt_tokens_details", {"cached_tokens": True}
            ),
            "nonnegative",
        ),
        (
            lambda usage: usage.__setitem__(
                "completion_tokens_details", {"reasoning_tokens": -1}
            ),
            "nonnegative",
        ),
        (
            lambda usage: usage.__setitem__(
                "prompt_tokens_details", {"reasoning_tokens": 1}
            ),
            "role",
        ),
        (
            lambda usage: usage.__setitem__(
                "completion_tokens_details", {"cached_tokens": 1}
            ),
            "role",
        ),
    ],
)
def test_provider_usage_ingress_rejects_malformed_semantics(
    mutate,
    message: str,
) -> None:
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )

    usage = {
        "prompt_tokens": 2,
        "completion_tokens": 3,
        "total_tokens": 5,
    }
    mutate(usage)
    with pytest.raises(ValueError, match=message):
        _normalize_generation_usage_semantics(
            _result(),
            usage,
            model="usage-model",
            provider="openai",
        )


def test_provider_usage_ingress_rejects_cycles_and_cross_role_identity() -> None:
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )

    cyclic_metadata = {}
    cyclic_metadata["self"] = cyclic_metadata
    with pytest.raises(ValueError, match="cycle"):
        _normalize_generation_usage_semantics(
            _result(),
            {
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "total_tokens": 5,
                "metadata": cyclic_metadata,
            },
            model="usage-model",
            provider="openai",
        )

    shared_details = {"audio_tokens": 1}
    with pytest.raises(ValueError, match="conflicting semantic roles"):
        _normalize_generation_usage_semantics(
            _result(),
            {
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "total_tokens": 5,
                "prompt_tokens_details": shared_details,
                "completion_tokens_details": shared_details,
            },
            model="usage-model",
            provider="openai",
        )


def test_exact_dict_ingress_returns_immutable_trusted_canonical_record() -> None:
    from env.gen_helpers.targeted_regeneration import _canonical_usage_entry
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )

    raw_usage = {
        "prompt_tokens": 2,
        "completion_tokens": 3,
        "total_tokens": 5,
        "input_tokens": 2,
        "output_tokens": 3,
        "prompt_tokens_details": {"cached_tokens": 1},
        "input_token_details": {"cached_tokens": 1},
        "completion_tokens_details": {"reasoning_tokens": 2},
        "metadata": {"latencies_ms": [4, 7]},
    }
    canonical = _normalize_generation_usage_semantics(
        _result(),
        raw_usage,
        model="usage-model",
        provider="openai",
    )
    raw_usage["metadata"]["latencies_ms"].append(99)

    assert _canonical_usage_entry(canonical) is canonical
    assert canonical.raw_usage is not None
    assert canonical.raw_usage["metadata"]["latencies_ms"] == (4, 7)
    with pytest.raises(TypeError):
        canonical.raw_usage["prompt_tokens"] = 99


def test_detail_alias_semantic_equality_ignores_dict_insertion_order() -> None:
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )

    canonical = _normalize_generation_usage_semantics(
        _result(),
        {
            "prompt_tokens": 2,
            "completion_tokens": 3,
            "total_tokens": 5,
            "prompt_tokens_details": {
                "cached_tokens": 1,
                "audio_tokens": 0,
            },
            "input_token_details": {
                "audio_tokens": 0,
                "cached_tokens": 1,
            },
        },
        model="usage-model",
        provider="openai",
    )

    assert canonical.cached_prompt_tokens == 1


@pytest.mark.parametrize(
    "raw_entry",
    [
        {
            "model": "usage-model",
            "prompt_tokens": 2,
            "completion_tokens": 3,
        },
        MappingProxyType(
            {
                "model": "usage-model",
                "prompt_tokens": 2,
                "completion_tokens": 3,
            }
        ),
    ],
    ids=["dict", "mapping-proxy"],
)
def test_downstream_rejects_raw_usage_mappings(raw_entry) -> None:
    from env.gen_helpers.targeted_regeneration import _canonical_usage_entry

    with pytest.raises(ValueError, match="malformed"):
        _canonical_usage_entry(raw_entry)


class _StructuredResponse(BaseModel):
    value: int


@pytest.mark.asyncio
async def test_normal_dispatch_freezes_requested_model_before_provider_await() -> None:
    from env.gen_helpers.planner.service import _build_usage_entry
    from env.gen_helpers.task_generation import async_call_llm

    started = asyncio.Event()
    release = asyncio.Event()
    chatgpt_kwargs = {"model": "deepseek-v4-pro"}
    assert type(chatgpt_kwargs) is dict

    class _SuspendedProvider:
        model_name = "deepseek-v4-pro"
        provider = "fireworks"

        async def complete_result(self, **_kwargs):
            started.set()
            await release.wait()
            return SimpleNamespace(
                text="complete",
                usage={
                    "prompt_tokens": 2,
                    "completion_tokens": 3,
                    "total_tokens": 5,
                },
                model="accounts/fireworks/models/deepseek-v4-pro",
                provider=self.provider,
                prompt_tokens=2,
                completion_tokens=3,
                total_tokens=5,
                finish_reason="stop",
            )

    pending = asyncio.create_task(
        async_call_llm(
            [{"role": "user", "content": "complete"}],
            None,
            _SuspendedProvider(),
            chatgpt_kwargs,
            1,
        )
    )
    await started.wait()
    chatgpt_kwargs["model"] = "gpt-5-nano"
    release.set()
    _content, usage = await pending

    assert usage.requested_model == "deepseek-v4-pro"
    with pytest.raises(ValueError, match="requested model context"):
        _build_usage_entry(chatgpt_kwargs["model"], usage)


@pytest.mark.asyncio
async def test_interactive_dispatch_freezes_requested_model_before_provider_await() -> None:
    from env.gen_helpers.interactive.task import _chat_completion_create
    from env.gen_helpers.planner.service import _build_usage_entry

    started = asyncio.Event()
    release = asyncio.Event()
    chatgpt_kwargs = {"model": "claude-sonnet-4-6"}
    assert type(chatgpt_kwargs) is dict

    class _SuspendedInteractiveProvider:
        model_name = "claude-sonnet-4-6"
        provider = "anthropic"

        async def complete_result(self, **_kwargs):
            started.set()
            await release.wait()
            return SimpleNamespace(
                message=None,
                usage={
                    "prompt_tokens": 2,
                    "completion_tokens": 3,
                    "total_tokens": 5,
                },
                model="claude-sonnet-4-6-2026-01-01",
                provider=self.provider,
                prompt_tokens=2,
                completion_tokens=3,
                total_tokens=5,
            )

    pending = asyncio.create_task(
        _chat_completion_create(
            _SuspendedInteractiveProvider(),
            [{"role": "user", "content": "complete"}],
            chatgpt_kwargs,
        )
    )
    await started.wait()
    chatgpt_kwargs["model"] = "gpt-5-nano"
    release.set()
    completion = await pending

    assert completion.usage.requested_model == "claude-sonnet-4-6"
    with pytest.raises(ValueError, match="requested model context"):
        _build_usage_entry(chatgpt_kwargs["model"], completion.usage)


@pytest.mark.asyncio
async def test_canonical_usage_survives_provider_parse_failure_without_reread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from env.gen_helpers.task_generation import (
        GenerationFailureException,
        _ProviderCallEvidenceCollector,
        _provider_evidence_scope,
        async_call_llm,
    )

    usage = CompletionUsage(
        prompt_tokens=2,
        completion_tokens=3,
        total_tokens=5,
    )
    original_model_dump = CompletionUsage.model_dump
    serializer_calls = 0

    def tracked_model_dump(self, *, mode):
        nonlocal serializer_calls
        serializer_calls += 1
        return original_model_dump(self, mode=mode)

    monkeypatch.setattr(CompletionUsage, "model_dump", tracked_model_dump)

    class _Provider:
        model_name = "usage-model"
        provider = "openai"

        async def complete_result(self, **_kwargs):
            return SimpleNamespace(
                text="not-json",
                usage=usage,
                model=self.model_name,
                provider=self.provider,
                prompt_tokens=2,
                completion_tokens=3,
                total_tokens=5,
                finish_reason="stop",
            )

    collector = _ProviderCallEvidenceCollector(operation_id="parse-failure")
    with _provider_evidence_scope(collector), pytest.raises(
        GenerationFailureException
    ):
        await async_call_llm(
            [{"role": "user", "content": "Return JSON"}],
            _StructuredResponse,
            _Provider(),
            {"model": "usage-model"},
            1,
        )

    assert serializer_calls == 1
    assert len(collector.usage_entries) == 1
    retained = collector.usage_entries[0]
    assert retained.prompt_tokens == 2
    assert retained.completion_tokens == 3
    assert collector.diagnostics[0]["disposition"] == "parse_error"


@pytest.mark.asyncio
async def test_complete_result_marks_local_cache_replay_without_losing_usage() -> None:
    from env.gen_helpers import task_generation as _loaded_task_generation
    from llm.generation.handler import LLMHandler
    from llm.helpers.memory_cache import (
        ProviderCache,
        bypass_local_response_cache,
        get_provider_prompt_cache_options,
    )
    from llm.providers.model_specs import get_model_spec

    del _loaded_task_generation

    class _CachedHandler(LLMHandler):
        def __init__(self):
            self.backend = "openai"
            self.provider = "openai"
            self.model_name = "gpt-test"
            self.model_name_huggingface = "gpt-test"
            self.model_spec = get_model_spec(self.model_name)
            self.middleware_hooks = []
            self.cache_enabled = True
            self.cache = ProviderCache()
            self.cache_salt = None
            self.provider_cache_enabled = True
            self.provider_cache_key = "targeted-prefix"
            self.provider_cache_ttl = None
            self.provider_cached_content = None
            self.calls = 0

        def default_inference_mode(self):
            return "chat"

        def supports_responses_api(self):
            return False

        def supports_native_tool_calling(self):
            return True

        def supports_parallel_tool_calls(self):
            return False

        async def inference(self, *_args, **_kwargs):
            self.calls += 1
            return {
                "completion": SimpleNamespace(
                    id="cached-completion",
                    model="gpt-test",
                    usage=SimpleNamespace(
                        prompt_tokens=7,
                        completion_tokens=3,
                        total_tokens=10,
                    ),
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            message=SimpleNamespace(content="cached answer"),
                        )
                    ],
                )
            }

    handler = _CachedHandler()
    provider_result = await handler.complete_result(prompt="hello")
    replayed_result = await handler.complete_result(prompt="hello")

    assert provider_result.local_cache_hit is False
    assert replayed_result.local_cache_hit is True
    assert replayed_result.text == "cached answer"
    assert replayed_result.prompt_tokens == 7
    assert replayed_result.completion_tokens == 3
    assert replayed_result.total_tokens == 10
    assert handler.calls == 1

    with bypass_local_response_cache():
        fresh_retry = await handler.complete_result(prompt="hello")
        fresh_confirmation = await handler.complete_result(prompt="hello")
        assert get_provider_prompt_cache_options(handler).enabled is True
        assert get_provider_prompt_cache_options(handler).key == (
            "targeted-prefix"
        )

    assert fresh_retry.local_cache_hit is False
    assert fresh_confirmation.local_cache_hit is False
    assert handler.calls == 3


@pytest.mark.asyncio
async def test_local_cache_replay_is_canonicalized_as_nonprovider_evidence() -> None:
    from env.gen_helpers.task_generation import (
        _ProviderCallEvidenceCollector,
        _provider_evidence_scope,
        async_call_llm,
    )

    class _CachedProvider:
        model_name = "gpt-5-mini"
        provider = "openai"

        async def complete_result(self, **_kwargs):
            from llm.helpers.types import LLMResult

            return LLMResult(
                completion=SimpleNamespace(),
                text="cached answer",
                usage={
                    "prompt_tokens": 7,
                    "completion_tokens": 3,
                    "total_tokens": 10,
                },
                model=self.model_name,
                provider=self.provider,
                prompt_tokens=7,
                completion_tokens=3,
                total_tokens=10,
                finish_reason="stop",
                local_cache_hit=True,
            )

    collector = _ProviderCallEvidenceCollector(operation_id="cache-replay")
    with _provider_evidence_scope(collector):
        content, usage = await async_call_llm(
            [{"role": "user", "content": "complete"}],
            None,
            _CachedProvider(),
            {"model": "gpt-5-mini"},
            1,
        )

    assert content == "cached answer"
    assert usage.local_cache_hit is True
    assert usage.prompt_tokens == 7
    assert usage.completion_tokens == 3
    assert collector.usage_entries == [usage]
    assert collector.diagnostics == [
        {
            "phase": "provider",
            "call_id": "cache-replay:1",
            "disposition": "accepted",
            "local_cache_hit": True,
        }
    ]


def test_unsupported_wrapper_cannot_claim_local_cache_replay() -> None:
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage,
    )

    wrapper = SimpleNamespace(
        usage={
            "prompt_tokens": 7,
            "completion_tokens": 3,
            "total_tokens": 10,
        },
        model="gpt-5-mini",
        provider="openai",
        prompt_tokens=7,
        completion_tokens=3,
        total_tokens=10,
        local_cache_hit=True,
    )
    handler = SimpleNamespace(
        model_name="gpt-5-mini",
        provider="openai",
    )

    usage = _normalize_generation_usage(
        wrapper,
        handler,
        requested_model="gpt-5-mini",
    )

    assert usage.local_cache_hit is False


def test_exception_evidence_preserves_canonical_peers_unchanged() -> None:
    from env.gen_helpers.targeted_regeneration import _safe_evidence_groups
    from env.gen_helpers.task_generation import (
        GenerationLLMUsage,
        _normalize_generation_usage_semantics,
    )

    first = _normalize_generation_usage_semantics(
        _result(),
        {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        model="first",
        provider="openai",
    )
    second = _normalize_generation_usage_semantics(
        _result(),
        {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        model="second",
        provider="openai",
    )
    untrusted = GenerationLLMUsage(
        provider="openai",
        model="untrusted",
        prompt_tokens=2,
        completion_tokens=3,
        total_tokens=5,
    )

    safe_usage, diagnostics, error = _safe_evidence_groups(
        (first, untrusted, second),
    )

    assert safe_usage == (first, second)
    assert safe_usage[0] is first
    assert safe_usage[1] is second
    assert error is not None
    assert len(diagnostics) == 1
    assert "usage[1]" in diagnostics[0]["error"]


def test_cost_and_downstream_consumers_never_serialize_or_copy_canonical_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from env.gen_helpers.targeted_regeneration import _canonical_usage_entry
    from env.gen_helpers.task_generation import (
        GenerationLLMUsage,
        _normalize_generation_usage_semantics,
    )
    from env.misc_helpers.gen_cost_tracking import normalize_usage_entry

    usage = CompletionUsage(
        prompt_tokens=2,
        completion_tokens=3,
        total_tokens=5,
    )
    canonical = _normalize_generation_usage_semantics(
        _result(),
        usage,
        model="gpt-5-mini",
        provider="openai",
    )

    def forbidden_serializer(self, **_kwargs):
        del self
        raise AssertionError("serializer reread")

    def forbidden_copy(self, _memo):
        del self, _memo
        raise AssertionError("canonical usage copied")

    monkeypatch.setattr(CompletionUsage, "model_dump", forbidden_serializer)
    monkeypatch.setattr(
        GenerationLLMUsage,
        "__deepcopy__",
        forbidden_copy,
        raising=False,
    )

    assert _canonical_usage_entry(canonical) is canonical
    normalized_cost = normalize_usage_entry(canonical)
    assert normalized_cost.prompt_tokens == 2
    assert normalized_cost.completion_tokens == 3


def test_cost_normalization_rejects_untrusted_usage_shapes() -> None:
    from env.gen_helpers.task_generation import GenerationLLMUsage
    from env.misc_helpers.gen_cost_tracking import normalize_usage_entry

    manual = GenerationLLMUsage(
        provider="openai",
        model="gpt-5-mini",
        prompt_tokens=2,
        completion_tokens=3,
        total_tokens=5,
    )
    with pytest.raises(ValueError, match="trusted canonical"):
        normalize_usage_entry(manual)
    with pytest.raises(ValueError, match="canonical"):
        normalize_usage_entry(
            {
                "model": "gpt-5-mini",
                "prompt_tokens": 2,
                "completion_tokens": 3,
            }
        )


def test_planner_bridge_preserves_complete_trusted_usage_by_identity() -> None:
    from dataclasses import FrozenInstanceError

    from env.gen_helpers.planner.service import _build_usage_entry
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )

    canonical = _normalize_generation_usage_semantics(
        _result(),
        {
            "prompt_tokens": 2,
            "completion_tokens": 3,
            "total_tokens": 5,
            "metadata": {"tier": "priority"},
        },
        model="gpt-5-mini",
        provider="openai",
    )

    bridged = _build_usage_entry("gpt-5-mini", canonical)

    assert bridged is canonical
    assert bridged.provider == "openai"
    assert bridged.model == "gpt-5-mini"
    assert bridged.total_tokens == 5
    assert bridged.raw_usage == {
        "prompt_tokens": 2,
        "completion_tokens": 3,
        "total_tokens": 5,
        "metadata": {"tier": "priority"},
    }
    with pytest.raises(FrozenInstanceError):
        setattr(bridged, "prompt_tokens", 99)


@pytest.mark.parametrize(
    "consumer",
    ["planner_bridge", "targeted_evidence", "cost"],
)
def test_manual_mutable_planner_usage_is_rejected_by_live_boundaries(
    consumer: str,
) -> None:
    from env.gen_helpers.planner.service import _build_usage_entry
    from env.gen_helpers.planner.types import PlannerUsageEntry
    from env.gen_helpers.targeted_regeneration import _canonical_usage_entry
    from env.misc_helpers.gen_cost_tracking import normalize_usage_entry

    manual = PlannerUsageEntry(
        model="gpt-5-mini",
        prompt_tokens=2,
        completion_tokens=3,
    )
    manual.prompt_tokens = 99
    assert manual.prompt_tokens == 99

    with pytest.raises(ValueError, match="trusted canonical"):
        if consumer == "planner_bridge":
            _build_usage_entry("gpt-5-mini", manual)
        elif consumer == "targeted_evidence":
            _canonical_usage_entry(manual)
        else:
            normalize_usage_entry(manual)


def test_manual_malformed_cost_usage_is_rejected_by_live_boundary() -> None:
    from env.misc_helpers.gen_cost_tracking import UsageEntry, normalize_usage_entry

    manual = UsageEntry(
        model="gpt-5-mini",
        prompt_tokens=True,
        completion_tokens=-7,
        total_tokens_value=123,
        raw_usage=object(),
    )

    with pytest.raises(ValueError, match="trusted canonical"):
        normalize_usage_entry(manual)


def test_cost_projection_retains_canonical_identity_and_immutable_payload() -> None:
    from dataclasses import FrozenInstanceError

    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )
    from env.misc_helpers.gen_cost_tracking import normalize_usage_entry

    canonical = _normalize_generation_usage_semantics(
        _result(),
        {
            "prompt_tokens": 2,
            "completion_tokens": 3,
            "total_tokens": 5,
            "metadata": {"tier": "priority"},
        },
        model="gpt-5-mini",
        provider="openai",
    )

    cost_entry = normalize_usage_entry(canonical)

    assert cost_entry.canonical_usage is canonical
    assert cost_entry.provider == canonical.provider
    assert cost_entry.total_tokens == canonical.total_tokens
    assert cost_entry.raw_usage == canonical.raw_usage
    with pytest.raises(FrozenInstanceError):
        setattr(cost_entry, "prompt_tokens", 99)
    raw_usage = cost_entry.raw_usage
    assert raw_usage is not None
    with pytest.raises(TypeError):
        raw_usage["prompt_tokens"] = 99
