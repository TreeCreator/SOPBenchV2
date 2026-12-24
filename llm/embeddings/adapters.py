"""Provider adapters for embedding handlers."""

from typing import Any, Protocol, TypeAlias

from llm.providers.model_specs import OPENAI_COMPATIBLE_BACKENDS
from llm.providers.provider_base import build_capabilities
from llm.helpers.types import ProviderCapabilityError, ProviderRequestError

EMBEDDING_FEATURES = ("embed", "embed_query", "batch_embed")
EmbeddingAdapterClass: TypeAlias = type["EmbeddingProviderAdapter"]
EMBEDDING_ADAPTER_REGISTRY: list[tuple[set[str], EmbeddingAdapterClass]] = []


class SupportsEmbeddingProvider(Protocol):
    api_model_name: str
    client: Any

    @property
    def backend(self) -> str: ...


class EmbeddingProviderAdapter:
    def __init__(self, handler: SupportsEmbeddingProvider):
        self.handler = handler
        self.provider = handler.backend

    def embed_no_retry(self, texts: list[str], **params):
        raise ProviderCapabilityError(f"{self.provider} backend does not support embeddings through this handler yet.")

    def supports(self, feature: str) -> bool:
        return feature in EMBEDDING_FEATURES

    def capabilities(self) -> dict[str, bool]:
        return build_capabilities(EMBEDDING_FEATURES, self.supports)


class OpenAICompatibleEmbeddingAdapter(EmbeddingProviderAdapter):
    def embed_no_retry(self, texts: list[str], **params):
        client = self.handler.client
        if client is None:
            raise ProviderRequestError(f"{self.provider} backend was not initialized with an embeddings SDK client.")
        return client.embeddings.create(model=self.handler.api_model_name, input=texts, **params)


def register_embedding_adapter(providers: set[str], adapter_cls: EmbeddingAdapterClass) -> None:
    EMBEDDING_ADAPTER_REGISTRY.append((providers, adapter_cls))

def build_embedding_adapter(handler: SupportsEmbeddingProvider) -> EmbeddingProviderAdapter:
    for providers, adapter_cls in EMBEDDING_ADAPTER_REGISTRY:
        if handler.backend in providers: return adapter_cls(handler)
    return EmbeddingProviderAdapter(handler)


register_embedding_adapter(set(OPENAI_COMPATIBLE_BACKENDS), OpenAICompatibleEmbeddingAdapter)
