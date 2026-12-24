import pytest

from llm.providers.constants import GEMINI_MODELS
from llm.providers.gemini import _create_usage
from llm.providers.model_specs import get_model_spec


@pytest.mark.parametrize("model_name", GEMINI_MODELS)
def test_registered_gemini_models_declare_api_version(model_name):
    spec = get_model_spec(model_name)
    assert spec.provider == "gemini"
    assert spec.api_version == "v1beta"


def test_unlisted_model_has_no_provider_api_version():
    assert get_model_spec("future-openai-compatible-model").api_version is None


def test_create_usage_includes_gemini_tool_and_thought_tokens():
    usage = _create_usage({
        "promptTokenCount": 10,
        "toolUsePromptTokenCount": 2,
        "candidatesTokenCount": 3,
        "thoughtsTokenCount": 4,
        "cachedContentTokenCount": 5,
        "totalTokenCount": 19,
    })

    assert usage.prompt_tokens == 12
    assert usage.completion_tokens == 7
    assert usage.total_tokens == 19
    assert usage.prompt_tokens_details.cached_tokens == 5
    assert usage.prompt_tokens_details.tool_input_tokens == 2
    assert usage.completion_tokens_details.content_tokens == 3
    assert usage.completion_tokens_details.reasoning_tokens == 4


def test_create_usage_preserves_unreported_gemini_details_as_none():
    usage = _create_usage({
        "promptTokenCount": 10,
        "candidatesTokenCount": 3,
        "totalTokenCount": 13,
    })

    assert usage.prompt_tokens == 10
    assert usage.completion_tokens == 3
    assert usage.prompt_tokens_details.cached_tokens is None
    assert usage.prompt_tokens_details.tool_input_tokens is None
    assert usage.completion_tokens_details.content_tokens == 3
    assert usage.completion_tokens_details.reasoning_tokens is None


def test_create_usage_recomputes_incomplete_gemini_total():
    usage = _create_usage({
        "promptTokenCount": 10,
        "toolUsePromptTokenCount": 2,
        "candidatesTokenCount": 3,
        "thoughtsTokenCount": 4,
        "totalTokenCount": 13,
    })

    assert usage.prompt_tokens == 12
    assert usage.completion_tokens == 7
    assert usage.total_tokens == 19
