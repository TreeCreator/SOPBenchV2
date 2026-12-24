"""Generic embedding handler stub.

This intentionally mirrors the LLM handler's reusable setup pieces while keeping
embedding calls separate from completion/chat calls.
"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llm.embeddings.adapters import EMBEDDING_FEATURES, EmbeddingProviderAdapter, build_embedding_adapter
from llm.helpers.memory_cache import CACHE_MISS, GLOBAL_PROVIDER_CACHE, ProviderCache
from llm.helpers.types import ProviderCapabilityError, ProviderCredentialError
from llm.providers.provider_base import ProviderBackedHandler, get_sdk_runtime_config, validate_provider_feature

from openai import OpenAI


@dataclass
class EmbeddingResult:
    embeddings: list[list[float]]
    model: str
    usage: Any | None = None
    raw_response: Any | None = None


@dataclass
class EmbeddingRequest:
    texts: list[str]
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class EmbeddingSearchResult:
    record: dict[str, Any]
    score: float

    @property
    def payload(self) -> dict[str, Any]:
        payload = self.record.get("payload")
        return payload if isinstance(payload, dict) else {}


def _iter_embedding_jsonl_paths(root: Path, shard_prefix: str = "embeddings"):
    if root.is_file():
        yield root
        return
    if not root.exists(): return
    for path in sorted(root.rglob(f"{shard_prefix}_*.jsonl")):
        if path.name != "manifest.jsonl": yield path

def load_prepared_embedding_records(path: str | Path, *, shard_prefix: str = "embeddings") -> list[dict[str, Any]]:
    """Load prepared embedding records from one JSONL file or sharded directory."""
    records: list[dict[str, Any]] = []
    for jsonl_path in _iter_embedding_jsonl_paths(Path(path), shard_prefix):
        with jsonl_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip(): continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict) and isinstance(record.get("vector"), list):
                    records.append(record)
    return records

def get_cosine_similarity(left: list[float], right: list[float]) -> float | None:
    """Return cosine similarity, or None when vectors cannot be compared."""
    if not left or len(left) != len(right): return None
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm: return None
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)

def _record_matches_filters(record: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters: return True
    payload = record.get("payload")
    payload = payload if isinstance(payload, dict) else {}
    for key, expected in filters.items():
        value = record.get(key, payload.get(key))
        if isinstance(expected, (set, list, tuple)):
            if value not in expected: return False
        elif value != expected:
            return False
    return True


class PreparedEmbeddingStore:
    """In-memory search over prepared embedding JSONL artifacts."""

    def __init__(self, records: list[dict[str, Any]]):
        self.records = [
            record
            for record in records
            if isinstance(record.get("vector"), list)
        ]

    @classmethod
    def from_jsonl(cls, path: str | Path, *, shard_prefix: str = "embeddings") -> "PreparedEmbeddingStore":
        return cls(load_prepared_embedding_records(path, shard_prefix=shard_prefix))

    def search(
        self,
        query_vector: list[float],
        *,
        top_k: int = 8,
        filters: dict[str, Any] | None = None,
    ) -> list[EmbeddingSearchResult]:
        if top_k < 1: return []
        results: list[EmbeddingSearchResult] = []
        for record in self.records:
            if not _record_matches_filters(record, filters): continue
            score = get_cosine_similarity(query_vector, record["vector"])
            if score is None: continue
            results.append(EmbeddingSearchResult(record=record, score=score))
        return sorted(results, key=lambda result: result.score, reverse=True)[:top_k]


class EmbeddingHandler(ProviderBackedHandler):
    adapter: EmbeddingProviderAdapter

    def __init__(
        self,
        model_name: str,
        *,
        keys: dict[str, Any] | None = None,
        dimensions: int | None = None,
        batch_size: int = 128,
        cache_enabled: bool = True,
        cache: ProviderCache | None = None,
    ):
        self._init_provider_state(model_name, keys)
        self.client = self._build_client()
        self.adapter = build_embedding_adapter(self)
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.cache_enabled = cache_enabled
        self.cache = cache or GLOBAL_PROVIDER_CACHE

    def _build_client(self):
        if self.backend == "openai":
            if not self._has_key("OPENAI_API_KEY"): return None
            runtime_config = get_sdk_runtime_config("openai")
            return OpenAI(
                api_key=self.credentials.get("OPENAI_API_KEY"),
                timeout=runtime_config.timeout,
                max_retries=0,
            )
        if self.backend == "fireworks":
            if not self._has_key("FIREWORKS_API_KEY"): return None
            runtime_config = get_sdk_runtime_config("fireworks")
            return OpenAI(
                base_url="https://api.fireworks.ai/inference/v1",
                api_key=self.credentials.get("FIREWORKS_API_KEY"),
                timeout=runtime_config.timeout,
                max_retries=0,
            )
        if self.backend in ("gemini", "claude"):
            raise ProviderCapabilityError(f"{self.backend} backend does not support embeddings through this handler yet.")
        if self.backend == "vllm":
            raise ProviderCredentialError("vllm embeddings require an already-running OpenAI-compatible server.")
        return None

    def supports(self, feature: str) -> bool:
        return self.adapter.supports(feature)

    def capabilities(self) -> dict[str, bool]:
        return self.adapter.capabilities()

    def embed(self, texts: list[str], **params) -> EmbeddingResult:
        validate_provider_feature(self.supports, "embed", f"{self.model_name} embeddings")
        if self.dimensions is not None and "dimensions" not in params:
            params["dimensions"] = self.dimensions
        request = EmbeddingRequest(texts=texts, params=params)
        cache_key = None
        if self.cache_enabled:
            cache_key = self.cache.make_key(
                namespace="embedding",
                provider=self.provider,
                model=self.api_model_name,
                operation="embed",
                request=request,
            )
            cached_result = self.cache.get(cache_key)
            if cached_result is not CACHE_MISS: return cached_result
        response = self.adapter.embed_no_retry(texts, **params)
        result = self._result_from_response(response)
        if cache_key is not None: self.cache.set(cache_key, result)
        return result

    def embed_query(self, text: str, **params) -> list[float]:
        return self.embed([text], **params).embeddings[0]

    def batch_embed(self, texts: list[str], **params) -> EmbeddingResult:
        return self.embed(texts, **params)

    def _result_from_response(self, response: Any) -> EmbeddingResult:
        data = getattr(response, "data", None) or []
        embeddings = [
            item["embedding"] if isinstance(item, dict) else getattr(item, "embedding")
            for item in data
        ]
        return EmbeddingResult(
            embeddings=embeddings,
            model=getattr(response, "model", self.api_model_name),
            usage=getattr(response, "usage", None),
            raw_response=response,
        )
