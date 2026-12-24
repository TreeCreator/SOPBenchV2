from types import SimpleNamespace

from llm.embeddings.adapters import EmbeddingProviderAdapter
from llm.embeddings.handler import EmbeddingHandler, EmbeddingRequest, EmbeddingResult
from llm.helpers.memory_cache import ProviderCache
from llm.helpers.types import ProviderRequestError
from llm.providers.provider_base import provider_api_key


class _FakeEmbeddingAdapter(EmbeddingProviderAdapter):
    def __init__(self):
        self.params = {}
        self.calls = 0
    def supports(self, feature: str) -> bool:
        return feature in ("embed", "embed_query", "batch_embed")
    def capabilities(self) -> dict[str, bool]:
        return {
            "embed": True,
            "embed_query": True,
            "batch_embed": True,
        }
    def embed_no_retry(self, texts: list[str], **params):
        self.calls += 1
        self.params = dict(params)
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1, 0.2]) for _ in texts],
            model="embedding-model",
            usage={"total_tokens": 2},
        )


def test_embedding_handler_initializes_shared_provider_state():
    handler = EmbeddingHandler(
        "future-openai-compatible-model",
        keys={provider_api_key("openai"): "key"},
        dimensions=256,
        batch_size=64,
    )
    assert handler.provider == "openai"
    assert handler.api_model_name == "future-openai-compatible-model"
    assert handler.credentials.get(provider_api_key("openai")) == "key"
    assert handler.dimensions == 256
    assert handler.batch_size == 64

def test_embedding_handler_reports_stub_capabilities():
    handler = EmbeddingHandler("future-openai-compatible-model")
    assert handler.supports("embed") is True
    assert handler.supports("embed_query") is True
    assert handler.supports("batch_embed") is True
    assert handler.supports("chat") is False
    assert handler.capabilities() == {
        "embed": True,
        "embed_query": True,
        "batch_embed": True,
    }

def test_embedding_handler_embed_requires_initialized_client():
    handler = EmbeddingHandler("future-openai-compatible-model")
    try:
        handler.embed(["hello"])
    except ProviderRequestError as e:
        assert "embeddings SDK client" in str(e)
    else:
        raise AssertionError("Expected ProviderRequestError without embeddings client")

def test_embedding_handler_normalizes_adapter_response():
    handler = EmbeddingHandler("future-openai-compatible-model", dimensions=128)
    adapter = _FakeEmbeddingAdapter()
    handler.adapter = adapter
    result = handler.embed(["hello"])
    assert result.embeddings == [[0.1, 0.2]]
    assert result.model == "embedding-model"
    assert result.usage == {"total_tokens": 2}
    assert adapter.params["dimensions"] == 128

def test_embedding_handler_uses_cache_by_default_when_enabled():
    handler = EmbeddingHandler("future-openai-compatible-model", cache=ProviderCache())
    adapter = _FakeEmbeddingAdapter()
    handler.adapter = adapter
    first = handler.embed(["hello"])
    second = handler.embed(["hello"])
    assert first is not second
    assert first.embeddings == second.embeddings
    assert adapter.calls == 1

def test_embedding_handler_can_disable_cache():
    handler = EmbeddingHandler("future-openai-compatible-model", cache_enabled=False, cache=ProviderCache())
    adapter = _FakeEmbeddingAdapter()
    handler.adapter = adapter
    handler.embed(["hello"])
    handler.embed(["hello"])
    assert adapter.calls == 2

def test_embedding_request_and_result_shapes():
    request = EmbeddingRequest(texts=["a", "b"], params={"dimensions": 128})
    result = EmbeddingResult(
        embeddings=[[0.1, 0.2], [0.3, 0.4]],
        model="embedding-model",
        usage={"total_tokens": 2},
        raw_response={"id": "resp"},
    )
    assert request.texts == ["a", "b"]
    assert request.params["dimensions"] == 128
    assert result.embeddings[0] == [0.1, 0.2]
    assert result.usage == {"total_tokens": 2}
