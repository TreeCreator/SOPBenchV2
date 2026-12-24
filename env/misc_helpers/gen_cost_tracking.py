"""
Generation cost-tracking helpers for normalizing usage, aggregating per-run totals,
writing per-run sidecars, and rendering terminal/markdown summaries.

Covered edge cases:
- completed runs
- incomplete runs that still unwind through Python cleanup, such as ordinary
  exceptions or `KeyboardInterrupt`
- resumed runs that need to merge newly incurred usage into an existing sidecar
- mixed-model runs where planner, critic, and generator usage all contribute to
  one summary
- models without configured pricing, which are recorded as token-available but
  cost-unavailable

Best-effort but not fully guaranteed:
- crashes after some usage has been accumulated in memory but before the next
  sidecar write
- malformed or missing historical sidecars, which callers should treat as an
  unsafe resume condition rather than reconstructing guessed totals

Not covered:
- hard termination where Python cleanup does not run, such as `kill -9`,
  interpreter aborts, machine shutdowns, or power loss
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import uuid
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import datetime
from pathlib import Path
from collections.abc import Iterable, Mapping
from typing import Any

from env.helpers.display_info import get_dict_str, get_title_str
from llm.helpers.types import LLMUsage
from llm.providers.constants import MODEL_COST_PER_1M_TOKENS
from llm.providers.model_specs import get_model_spec


COST_RUN_JSON_SUBDIR = "records"
_USAGE_ENTRY_TRUST = object()
_TARGETED_REGENERATION_PERSISTED_MARKERS = frozenset(
    {
        "operation_id",
        "operation_type",
        "source_runs",
        "requested_replacements",
        "accepted_replacements",
    }
)


def _json_safe(value: Any, _active_ids: set[int] | None = None) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    active_ids = _active_ids if _active_ids is not None else set()
    value_id = id(value)
    if value_id in active_ids:
        return "<cycle>"
    active_ids.add(value_id)
    try:
        if isinstance(value, Mapping):
            return {str(key): _json_safe(item, active_ids) for key, item in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [_json_safe(item, active_ids) for item in value]
        if is_dataclass(value) and not isinstance(value, type):
            return {
                item.name: _json_safe(getattr(value, item.name), active_ids)
                for item in fields(value)
            }
        model_dump = getattr(value, "model_dump", None)
        if callable(model_dump):
            return _json_safe(model_dump(mode="json"), active_ids)
        if hasattr(value, "__dict__"):
            return _json_safe(vars(value), active_ids)
        return str(value)
    finally:
        active_ids.remove(value_id)


@dataclass(frozen=True)
class UsageEntry:
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens_value: int | None = None
    provider: str | None = None
    raw_usage: Any | None = None
    cost_usd: float = 0.0
    cost_available: bool = True
    local_cache_hit: bool = False
    canonical_usage: Any | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    source_model: str | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    requested_model: str | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    _trust: object | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )

    @property
    def total_tokens(self) -> int | None:
        if self.total_tokens_value is not None:
            return self.total_tokens_value
        if self.prompt_tokens is None or self.completion_tokens is None:
            return None
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        _require_trusted_cost_usage(self)
        data = {
            "model": self.source_model or self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "cost_available": self.cost_available,
        }
        if self.provider is not None:
            data["provider"] = self.provider
        if self.requested_model is not None:
            data["requested_model"] = self.requested_model
        if self.raw_usage is not None:
            data["raw_usage"] = _json_safe(self.raw_usage)
        if self.local_cache_hit:
            data["local_cache_hit"] = True
        return data


def _seal_cost_usage(
    *,
    model: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    total_tokens_value: int | None,
    provider: str | None,
    raw_usage: Any | None,
    cost_usd: float,
    cost_available: bool,
    canonical_usage: Any | None = None,
    source_model: str | None = None,
    requested_model: str | None = None,
    local_cache_hit: bool = False,
) -> UsageEntry:
    entry = UsageEntry(
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens_value=total_tokens_value,
        provider=provider,
        raw_usage=raw_usage,
        cost_usd=cost_usd,
        cost_available=cost_available,
        local_cache_hit=local_cache_hit,
    )
    object.__setattr__(entry, "canonical_usage", canonical_usage)
    object.__setattr__(entry, "source_model", source_model or model)
    object.__setattr__(entry, "requested_model", requested_model)
    object.__setattr__(entry, "_trust", _USAGE_ENTRY_TRUST)
    return entry


def _require_trusted_cost_usage(entry: Any) -> UsageEntry:
    if type(entry) is not UsageEntry or entry._trust is not _USAGE_ENTRY_TRUST:
        raise ValueError("cost usage is not a trusted canonical record")
    if type(entry.local_cache_hit) is not bool:
        raise ValueError("cost usage local cache marker is malformed")
    return entry


def _freeze_persisted_json_value(
    value: Any,
    *,
    label: str,
    _active_ids: set[int] | None = None,
) -> Any:
    if value is None or type(value) in {bool, int, str}:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"persisted usage {label} contains a non-finite float")
        return value
    if type(value) not in {dict, list}:
        raise ValueError(f"persisted usage {label} contains a non-JSON value")

    active_ids = _active_ids if _active_ids is not None else set()
    value_id = id(value)
    if value_id in active_ids:
        raise ValueError(f"persisted usage {label} contains a cycle")
    active_ids.add(value_id)
    try:
        if type(value) is list:
            return tuple(
                _freeze_persisted_json_value(
                    item,
                    label=f"{label}[{index}]",
                    _active_ids=active_ids,
                )
                for index, item in enumerate(value)
            )

        items: list[tuple[str, Any]] = []
        for key, item in value.items():
            if type(key) is not str or not key:
                raise ValueError(
                    f"persisted usage {label} contains a malformed key"
                )
            items.append(
                (
                    key,
                    _freeze_persisted_json_value(
                        item,
                        label=f"{label}.{key}",
                        _active_ids=active_ids,
                    ),
                )
            )
        from env.gen_helpers.task_generation import _CanonicalUsageMapping

        return _CanonicalUsageMapping(tuple(items))
    finally:
        active_ids.remove(value_id)


def _persisted_optional_token_count(value: Any, *, label: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ValueError(
            f"persisted usage {label} must be a nonnegative integer or null"
        )
    return value


def _deserialize_persisted_usage_entry(
    value: Any,
    *,
    configured_models: tuple[Any, ...] = (),
    require_requested_model: bool = False,
) -> UsageEntry:
    if type(value) is not dict:
        raise ValueError("persisted usage entry must be an exact built-in dict")
    allowed_keys = {
        "model",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "provider",
        "requested_model",
        "raw_usage",
        "cost_usd",
        "cost_available",
        "local_cache_hit",
    }
    required_keys = {
        "model",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cost_usd",
        "cost_available",
    }
    if set(value) - allowed_keys:
        raise ValueError("persisted usage entry contains unsupported keys")
    if required_keys - set(value):
        raise ValueError("persisted usage entry is missing required keys")

    model = value["model"]
    if type(model) is not str or not model:
        raise ValueError("persisted usage model must be a nonempty string")
    provider = value.get("provider")
    if provider is not None and (type(provider) is not str or not provider):
        raise ValueError("persisted usage provider is malformed")
    if require_requested_model and "requested_model" not in value:
        raise ValueError("persisted usage requested_model is required")
    requested_model = value.get("requested_model")
    if require_requested_model and (
        type(requested_model) is not str or not requested_model
    ):
        raise ValueError("persisted usage requested_model is malformed")
    if requested_model is not None and (
        type(requested_model) is not str or not requested_model
    ):
        raise ValueError("persisted usage requested_model is malformed")
    configured_model_names = tuple(
        dict.fromkeys(
            model
            for model in configured_models
            if type(model) is str and model
        )
    )
    if (
        requested_model is not None
        and configured_model_names
        and requested_model not in configured_model_names
    ):
        raise ValueError(
            "persisted usage requested_model contradicts configured models"
        )
    if requested_model is None:
        matching_models = tuple(
            candidate
            for candidate in configured_model_names
            if _canonical_usage_model(model, candidate) == candidate
        )
        if len(matching_models) == 1:
            requested_model = matching_models[0]
    prompt_tokens = _persisted_optional_token_count(
        value["prompt_tokens"], label="prompt_tokens"
    )
    completion_tokens = _persisted_optional_token_count(
        value["completion_tokens"], label="completion_tokens"
    )
    total_tokens = _persisted_optional_token_count(
        value["total_tokens"], label="total_tokens"
    )
    expected_total = (
        None
        if prompt_tokens is None or completion_tokens is None
        else prompt_tokens + completion_tokens
    )
    if total_tokens != expected_total:
        raise ValueError("persisted usage total_tokens is inconsistent")

    raw_usage_value = value.get("raw_usage")
    if raw_usage_value is not None and type(raw_usage_value) is not dict:
        raise ValueError("persisted usage raw_usage must be an exact built-in dict")
    raw_usage = (
        None
        if raw_usage_value is None
        else _freeze_persisted_json_value(raw_usage_value, label="raw_usage")
    )

    cost_usd = value["cost_usd"]
    if (
        type(cost_usd) not in {int, float}
        or not math.isfinite(cost_usd)
        or cost_usd < 0
    ):
        raise ValueError("persisted usage cost_usd is malformed")
    cost_available = value["cost_available"]
    if type(cost_available) is not bool:
        raise ValueError("persisted usage cost_available is malformed")
    local_cache_hit = value.get("local_cache_hit", False)
    if type(local_cache_hit) is not bool:
        raise ValueError("persisted usage local_cache_hit is malformed")
    if local_cache_hit:
        cost_usd = 0.0
        cost_available = True
    return _seal_cost_usage(
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens_value=total_tokens,
        provider=provider,
        raw_usage=raw_usage,
        cost_usd=float(cost_usd),
        cost_available=cost_available,
        source_model=model,
        requested_model=requested_model,
        local_cache_hit=local_cache_hit,
    )


def _persisted_targeted_regeneration_models(
    data: dict[str, Any],
) -> tuple[str, ...]:
    from env.gen_helpers.generation_run_index import (
        PERSISTED_GENERATION_IDENTITY_KEYS,
        build_generation_run_identity_key,
    )

    missing_markers = _TARGETED_REGENERATION_PERSISTED_MARKERS.difference(data)
    if missing_markers:
        raise ValueError("persisted targeted operation is incomplete")
    if data["operation_type"] != "targeted_regeneration":
        raise ValueError("persisted targeted operation type is malformed")
    requested_replacements = data["requested_replacements"]
    accepted_replacements = data["accepted_replacements"]
    if (
        type(requested_replacements) is not int
        or requested_replacements < 0
        or type(accepted_replacements) is not int
        or accepted_replacements < 0
        or accepted_replacements > requested_replacements
    ):
        raise ValueError("persisted targeted operation counts are malformed")
    operation_id = data["operation_id"]
    if type(operation_id) is not str or not operation_id:
        raise ValueError("persisted targeted operation ID is malformed")
    source_runs = data.get("source_runs")
    if type(source_runs) is not list or not source_runs:
        raise ValueError(
            "persisted targeted source_runs must be a nonempty exact built-in list"
        )
    expected_row_keys = {
        "operation_id",
        "operation_type",
        "source_run_identity",
        "source_run_label",
        "target_sequence_ids",
        "sequence_statuses",
        "sequence_attempts",
        "final_disposition",
        "committed_transaction_identity",
    }
    expected_identity_keys = {"digest", *PERSISTED_GENERATION_IDENTITY_KEYS}
    models: list[str] = []
    source_digests: set[str] = set()
    for source_run in source_runs:
        if type(source_run) is not dict or set(source_run) != expected_row_keys:
            raise ValueError("persisted targeted source run is malformed")
        if (
            source_run["operation_id"] != operation_id
            or source_run["operation_type"] != "targeted_regeneration"
        ):
            raise ValueError("persisted targeted source run operation is inconsistent")
        identity = source_run["source_run_identity"]
        if type(identity) is not dict or set(identity) != expected_identity_keys:
            raise ValueError("persisted targeted source identity is malformed")
        source_digest = identity["digest"]
        if (
            type(source_digest) is not str
            or not source_digest
            or source_digest in source_digests
        ):
            raise ValueError("persisted targeted source identity digest is malformed")
        identity_payload = {
            key: identity[key] for key in PERSISTED_GENERATION_IDENTITY_KEYS
        }
        try:
            rebuilt_identity = build_generation_run_identity_key(identity_payload)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "persisted targeted source identity is not canonical"
            ) from error
        if rebuilt_identity.digest != source_digest:
            raise ValueError(
                "persisted targeted source identity digest does not match payload"
            )
        source_digests.add(source_digest)
        models.extend(
            model
            for model in (
                identity["generation_model"],
                identity["planner_model"],
                identity["critic_model"],
            )
            if type(model) is str and model
        )
    derived_requested = sum(
        len(source_run["target_sequence_ids"])
        for source_run in source_runs
    )
    derived_accepted = sum(
        status == "REGENERATED"
        for source_run in source_runs
        if source_run["final_disposition"]
        in {"COMMITTED", "COMMITTED_PARTIAL_SUCCESS"}
        for status in source_run["sequence_statuses"].values()
    )
    if not (
        requested_replacements
        == data.get("requested_sequences")
        == derived_requested
        and accepted_replacements
        == data.get("completed_sequences")
        == derived_accepted
    ):
        raise ValueError("persisted targeted operation counts are inconsistent")
    return tuple(dict.fromkeys(models))


@dataclass
class GenerationCostSummary:
    run_id: str = ""
    domain: str | None = None
    status: str = "completed"
    status_reason: str | None = None
    num_tasks_in_single_sequence: int | None = None
    requested_sequences: int | None = None
    completed_sequences: int | None = None
    start_time: float | None = None
    end_time: float | None = None
    primary_model: str | None = None
    planner_model: str | None = None
    critic_model: str | None = None
    models_used: tuple[str, ...] = ()
    prompt_tokens: int | None = 0
    completion_tokens: int | None = 0
    total_cost_usd: float = 0.0
    cost_unavailable: bool = False
    unavailable_models: tuple[str, ...] = ()
    usage_entries: tuple[UsageEntry, ...] = ()
    per_model: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int | None:
        if self.prompt_tokens is None or self.completion_tokens is None:
            return None
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        data = {
            item.name: getattr(self, item.name)
            for item in fields(self)
            if item.name != "usage_entries"
        }
        data["models_used"] = list(self.models_used)
        data["unavailable_models"] = list(self.unavailable_models)
        data["usage_entries"] = [entry.to_dict() for entry in self.usage_entries]
        data["total_tokens"] = self.total_tokens
        return data

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "GenerationCostSummary":
        if type(data) is not dict:
            raise ValueError(
                "persisted cost summary must be an exact built-in dict"
            )
        primary_model = data.get("primary_model")
        planner_model = data.get("planner_model")
        critic_model = data.get("critic_model")
        has_targeted_markers = bool(
            _TARGETED_REGENERATION_PERSISTED_MARKERS.intersection(data)
        )
        targeted_models = (
            _persisted_targeted_regeneration_models(data)
            if has_targeted_markers
            else ()
        )
        raw_usage_entries = data.get("usage_entries", [])
        if type(raw_usage_entries) is not list:
            raise ValueError("persisted usage entries must be an exact built-in list")
        recalculated = None
        if raw_usage_entries:
            persisted_entries = [
                _deserialize_persisted_usage_entry(
                    entry,
                    configured_models=(
                        primary_model,
                        planner_model,
                        critic_model,
                        *targeted_models,
                    ),
                    require_requested_model=has_targeted_markers,
                )
                for entry in raw_usage_entries
            ]
            recalculated = aggregate_usage_entries(
                persisted_entries,
                default_model=primary_model,
                primary_model=primary_model,
                planner_model=planner_model,
                critic_model=critic_model,
            )
        return cls(
            run_id=str(data.get("run_id", "")),
            domain=data.get("domain"),
            status=str(data.get("status", "completed")),
            status_reason=data.get("status_reason"),
            num_tasks_in_single_sequence=data.get("num_tasks_in_single_sequence"),
            requested_sequences=data.get("requested_sequences"),
            completed_sequences=data.get("completed_sequences"),
            start_time=data.get("start_time"),
            end_time=data.get("end_time"),
            primary_model=primary_model,
            planner_model=planner_model,
            critic_model=critic_model,
            models_used=tuple(recalculated["models_used"] if recalculated else (data.get("models_used", ()) or ())),
            prompt_tokens=recalculated["prompt_tokens"] if recalculated else (
                None if data.get("prompt_tokens") is None else int(data.get("prompt_tokens", 0) or 0)
            ),
            completion_tokens=recalculated["completion_tokens"] if recalculated else (
                None if data.get("completion_tokens") is None else int(data.get("completion_tokens", 0) or 0)
            ),
            total_cost_usd=round(recalculated["total_cost_usd"], 5) if recalculated else float(data.get("total_cost_usd", 0.0) or 0.0),
            cost_unavailable=recalculated["cost_unavailable"] if recalculated else bool(data.get("cost_unavailable", False)),
            unavailable_models=tuple(recalculated["unavailable_models"] if recalculated else (data.get("unavailable_models", ()) or ())),
            usage_entries=tuple(recalculated["usage_entries"]) if recalculated else (),
            per_model=dict(recalculated["per_model"] if recalculated else (data.get("per_model", {}) or {})),
        )


def _coerce_int(value: Any) -> int:
    if value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _resolve_model_pricing(model: str | None) -> tuple[float | None, float | None]:
    if not model:
        return None, None
    pricing = MODEL_COST_PER_1M_TOKENS.get(model)
    if not pricing:
        return None, None
    return pricing.get("input"), pricing.get("output")


def _matches_api_model_target(reported_model: str, api_model_target: str | None) -> bool:
    """Match a provider model against a literal or path-segment template target."""
    if not api_model_target:
        return False
    reported_parts = reported_model.split("/")
    target_parts = api_model_target.split("/")
    if len(reported_parts) != len(target_parts):
        return False
    for reported_part, target_part in zip(reported_parts, target_parts):
        if target_part.startswith("{") and target_part.endswith("}"):
            if not reported_part:
                return False
        elif reported_part != target_part:
            return False
    return True


def _canonical_usage_model(reported_model: str | None, default_model: str | None) -> str:
    """Map a provider/deployment identifier back to the requested model name."""
    reported = reported_model or default_model or "unknown"
    if not default_model:
        return reported
    if reported == default_model or reported.startswith(f"{default_model}-"):
        return default_model
    model_spec = get_model_spec(default_model)
    if any(
        _matches_api_model_target(reported, api_model_target)
        for api_model_target in (
            model_spec.api_model_name,
            model_spec.api_model_name_deployment,
        )
    ):
        return default_model
    return reported


def normalize_usage_entry(entry: Any, default_model: str | None = None) -> UsageEntry:
    """Price repository-owned LLM, generation, and planner usage records."""
    provider: str | None
    raw_usage: Any | None
    total_tokens: int | None
    if type(entry) is LLMUsage:
        canonical = entry
        usage = canonical.usage
        model = canonical.model
        provider = canonical.provider
        prompt_tokens = usage.prompt_tokens
        completion_tokens = usage.completion_tokens
        total_tokens = usage.total_tokens
        if any(
            type(token_count) is not int or token_count < 0
            for token_count in (prompt_tokens, completion_tokens, total_tokens)
        ):
            raise ValueError("LLM usage token counts must be nonnegative integers")
        if total_tokens != prompt_tokens + completion_tokens:
            raise ValueError(
                "LLM usage total_tokens disagrees with prompt_tokens plus completion_tokens"
            )
        raw_usage = usage
        canonical_usage = canonical
        source_model = canonical.model
        pricing_model_context = canonical.requested_model or default_model
        requested_model = canonical.requested_model
        local_cache_hit = canonical.local_cache_hit
    elif type(entry) is UsageEntry:
        persisted = _require_trusted_cost_usage(entry)
        model = persisted.model
        provider = persisted.provider
        raw_usage = persisted.raw_usage
        prompt_tokens = persisted.prompt_tokens
        completion_tokens = persisted.completion_tokens
        total_tokens = persisted.total_tokens
        canonical_usage = persisted.canonical_usage
        source_model = persisted.source_model or persisted.model
        pricing_model_context = persisted.requested_model or default_model
        requested_model = persisted.requested_model
        local_cache_hit = persisted.local_cache_hit
    else:
        from env.gen_helpers.task_generation import (
            GenerationLLMUsage,
            _require_trusted_generation_usage,
        )
        if type(entry) is not GenerationLLMUsage:
            raise ValueError("cost usage is not a trusted canonical record")
        canonical = _require_trusted_generation_usage(entry)
        model = canonical.model
        provider = canonical.provider
        prompt_tokens = canonical.prompt_tokens
        completion_tokens = canonical.completion_tokens
        total_tokens = canonical.total_tokens
        raw_usage = canonical.raw_usage
        canonical_usage = canonical
        source_model = canonical.model
        pricing_model_context = canonical.requested_model
        requested_model = canonical.requested_model
        local_cache_hit = canonical.local_cache_hit

    canonical_model = _canonical_usage_model(model, pricing_model_context)
    if type(entry) is UsageEntry and canonical_model == entry.model:
        return entry
    model = canonical_model
    if local_cache_hit:
        return _seal_cost_usage(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens_value=total_tokens,
            provider=provider,
            raw_usage=raw_usage,
            cost_usd=0.0,
            cost_available=True,
            canonical_usage=canonical_usage,
            source_model=source_model,
            requested_model=requested_model,
            local_cache_hit=True,
        )
    input_cost, output_cost = _resolve_model_pricing(model)
    if input_cost is None or output_cost is None or prompt_tokens is None or completion_tokens is None:
        return _seal_cost_usage(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens_value=total_tokens,
            provider=provider,
            raw_usage=raw_usage,
            cost_usd=0.0,
            cost_available=False,
            canonical_usage=canonical_usage,
            source_model=source_model,
            requested_model=requested_model,
            local_cache_hit=local_cache_hit,
        )
    cost_usd = ((input_cost * prompt_tokens) + (output_cost * completion_tokens)) / 1_000_000
    return _seal_cost_usage(
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens_value=total_tokens,
        provider=provider,
        raw_usage=raw_usage,
        cost_usd=cost_usd,
        cost_available=True,
        canonical_usage=canonical_usage,
        source_model=source_model,
        requested_model=requested_model,
        local_cache_hit=local_cache_hit,
    )


def _iter_normalized_entries(entries: Iterable[Any], default_model: str | None = None) -> list[UsageEntry]:
    return [normalize_usage_entry(entry, default_model=default_model) for entry in entries]


def aggregate_usage_entries(
    entries: Iterable[Any],
    default_model: str | None = None,
    *,
    primary_model: str | None = None,
    planner_model: str | None = None,
    critic_model: str | None = None,
) -> dict[str, Any]:
    normalized_entries = _iter_normalized_entries(entries, default_model=default_model)
    per_model: dict[str, dict[str, Any]] = {}
    unavailable_models: list[str] = []
    prompt_tokens: int | None = 0
    completion_tokens: int | None = 0
    total_cost_usd = 0.0
    for entry in normalized_entries:
        if prompt_tokens is not None:
            prompt_tokens = None if entry.prompt_tokens is None else prompt_tokens + entry.prompt_tokens
        if completion_tokens is not None:
            completion_tokens = None if entry.completion_tokens is None else completion_tokens + entry.completion_tokens
        total_cost_usd += entry.cost_usd
        model_bucket = per_model.setdefault(
            entry.model,
            {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "provider": entry.provider,
                "cost_usd": 0.0,
                "cost_available": True,
            },
        )
        model_bucket["prompt_tokens"] = (
            None
            if model_bucket["prompt_tokens"] is None or entry.prompt_tokens is None
            else model_bucket["prompt_tokens"] + entry.prompt_tokens
        )
        model_bucket["completion_tokens"] = (
            None
            if model_bucket["completion_tokens"] is None or entry.completion_tokens is None
            else model_bucket["completion_tokens"] + entry.completion_tokens
        )
        model_bucket["total_tokens"] = (
            None
            if model_bucket["total_tokens"] is None or entry.total_tokens is None
            else model_bucket["total_tokens"] + entry.total_tokens
        )
        model_bucket["cost_usd"] += entry.cost_usd
        model_bucket["cost_available"] = model_bucket["cost_available"] and entry.cost_available
        if not entry.cost_available and entry.model not in unavailable_models:
            unavailable_models.append(entry.model)
    models_used = sorted(per_model)
    return {
        "usage_entries": normalized_entries,
        "models_used": models_used,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": None if prompt_tokens is None or completion_tokens is None else prompt_tokens + completion_tokens,
        "total_cost_usd": total_cost_usd,
        "cost_unavailable": bool(unavailable_models),
        "unavailable_models": unavailable_models,
        "per_model": per_model,
        "primary_model": primary_model,
        "planner_model": planner_model,
        "critic_model": critic_model,
        "model_display": build_model_display(models_used, primary_model, planner_model, critic_model)
        if any(model is not None for model in (primary_model, planner_model, critic_model))
        else None,
    }


def calculate_run_cost(entries: Iterable[Any], default_model: str | None = None) -> float:
    return aggregate_usage_entries(entries, default_model=default_model)["total_cost_usd"]


def summarize_usage_entries(
    entries: Iterable[Any],
    default_model: str | None = None,
    *,
    primary_model: str | None = None,
    planner_model: str | None = None,
    critic_model: str | None = None,
) -> dict[str, Any]:
    return aggregate_usage_entries(
        entries,
        default_model=default_model,
        primary_model=primary_model,
        planner_model=planner_model,
        critic_model=critic_model,
    )


def build_model_display(
    models_used: Iterable[str] | None,
    primary_model: str | None,
    planner_model: str | None,
    critic_model: str | None,
) -> str:
    unique_models = {
        model
        for model in (*tuple(models_used or ()), primary_model, planner_model, critic_model)
        if model
    }
    if len(unique_models) == 1:
        return next(iter(unique_models))

    parts: list[str] = []
    seen: set[str] = set()

    def _append(label: str, model: str | None) -> None:
        if not model or model in seen:
            return
        seen.add(model)
        parts.append(f"{label}={model}")

    _append("primary", primary_model)
    _append("planner", planner_model)
    _append("critic", critic_model)
    for model in sorted(models_used or []):
        if model not in seen:
            seen.add(model)
            parts.append(model)
    return "; ".join(parts) if parts else "unknown"


def _summary_like_to_display_mapping(summary: GenerationCostSummary | Mapping[str, Any]) -> dict[str, Any]:
    def _usd(value: Any) -> str:
        try:
            return f"${float(value):.5f}"
        except (TypeError, ValueError):
            return str(value)

    if isinstance(summary, GenerationCostSummary):
        display = {
            "Total Tokens": summary.total_tokens,
            "Prompt Tokens": summary.prompt_tokens,
            "Completion Tokens": summary.completion_tokens,
            "Models Used": ", ".join(summary.models_used) if summary.models_used else "unknown",
            "Cost Status": (
                "unavailable: " + ", ".join(summary.unavailable_models)
                if summary.cost_unavailable and summary.unavailable_models
                else ("unavailable" if summary.cost_unavailable else "available")
            ),
            "Total Cost (USD)": _usd(round(summary.total_cost_usd, 5)),
        }
        if summary.run_id:
            display["Run ID"] = summary.run_id
        if summary.domain:
            display["Domain"] = summary.domain
        if summary.status:
            display["Status"] = summary.status
        if summary.status_reason:
            display["Status Reason"] = summary.status_reason
        if summary.num_tasks_in_single_sequence is not None:
            display["Task / Seq"] = summary.num_tasks_in_single_sequence
        if summary.requested_sequences is not None:
            display["Requested Sequences"] = summary.requested_sequences
        if summary.completed_sequences is not None:
            display["Completed Sequences"] = summary.completed_sequences
        if summary.primary_model or summary.planner_model or summary.critic_model:
            display["Model Display"] = build_model_display(
                summary.models_used,
                summary.primary_model,
                summary.planner_model,
                summary.critic_model,
            )
        return display

    mapping = dict(summary)
    if {"Total Tokens", "Prompt Tokens", "Completion Tokens"}.issubset(mapping):
        display = dict(mapping)
        if "Cost Status" not in display:
            display["Cost Status"] = "available"
        if "Task / Seq" not in display and display.get("num_tasks_in_single_sequence") is not None:
            display["Task / Seq"] = display.get("num_tasks_in_single_sequence")
        model_display = display.pop("model_display", None)
        if not model_display and any(display.get(key) for key in ("primary_model", "planner_model", "critic_model")):
            model_display = build_model_display(
                display.get("models_used", []),
                display.get("primary_model"),
                display.get("planner_model"),
                display.get("critic_model"),
            )
        if model_display:
            display["Model Display"] = model_display
        all_experiment_cost = display.pop("all_experiment_cost_usd", None)
        if "All Experiment Cost (USD)" not in display and all_experiment_cost is not None:
            display["All Experiment Cost (USD)"] = all_experiment_cost
        elif "All Experiment Cost (USD)" in display and display["All Experiment Cost (USD)"] is None:
            display.pop("All Experiment Cost (USD)", None)
        for key in list(display):
            if "USD" in key:
                try:
                    display[key] = f"${float(display[key]):.5f}"
                except (TypeError, ValueError):
                    display[key] = str(display[key])
        return display
    return {
        "Total Tokens": _coerce_int(mapping.get("total_tokens", 0)),
        "Prompt Tokens": _coerce_int(mapping.get("prompt_tokens", 0)),
        "Completion Tokens": _coerce_int(mapping.get("completion_tokens", 0)),
        "Models Used": ", ".join(mapping.get("models_used", []) or []) or "unknown",
        "Cost Status": (
            "unavailable: " + ", ".join(mapping.get("unavailable_models", []) or [])
            if mapping.get("cost_unavailable") and mapping.get("unavailable_models")
            else ("unavailable" if mapping.get("cost_unavailable") else "available")
        ),
        "Total Cost (USD)": _usd(mapping.get("Total Cost (USD)", mapping.get("total_cost_usd", 0.0)) or 0.0),
        "model_display": mapping.get("model_display"),
        "primary_model": mapping.get("primary_model"),
        "planner_model": mapping.get("planner_model"),
        "critic_model": mapping.get("critic_model"),
        **(
            {
                "All Experiment Cost (USD)": _usd(
                    mapping.get("All Experiment Cost (USD)", mapping.get("all_experiment_cost_usd", 0.0)) or 0.0
                )
            }
            if mapping.get("All Experiment Cost (USD)") is not None or mapping.get("all_experiment_cost_usd") is not None
            else {}
        ),
    }


def render_generation_cost_summary(summary: GenerationCostSummary | Mapping[str, Any]) -> str:
    display = _summary_like_to_display_mapping(summary)
    model_display = display.pop("model_display", None)
    primary_model = display.pop("primary_model", None)
    planner_model = display.pop("planner_model", None)
    critic_model = display.pop("critic_model", None)
    if model_display or primary_model or planner_model or critic_model:
        display["Model Display"] = model_display or build_model_display(
            display.get("models_used", []),
            primary_model,
            planner_model,
            critic_model,
        )
    token_keys = [key for key in display if "USD" not in key]
    usd_keys = [key for key in display if "USD" in key]
    token_block = get_dict_str({key: display[key] for key in token_keys})
    usd_block = get_dict_str({key: display[key] for key in usd_keys})
    parts = [get_title_str("Total Experiment Cost")]
    if token_block:
        parts.append(token_block)
    if usd_block:
        parts.append(usd_block)
    return "\n".join(parts)


def _format_timestamp(start_time: float | None) -> str:
    if start_time is None:
        return ""
    return datetime.fromtimestamp(start_time).strftime("%Y-%m-%d %H:%M:%S")


def _summary_row(summary: GenerationCostSummary) -> dict[str, str]:
    requested = summary.requested_sequences
    completed = summary.completed_sequences
    seq_generated = "?"
    if requested is not None and completed is not None:
        seq_generated = f"{completed} / {requested}"
    elif completed is not None:
        seq_generated = str(completed)
    task_seq = summary.num_tasks_in_single_sequence
    if task_seq is None:
        task_seq = summary.requested_sequences
    return {
        "task/seq": str(task_seq if task_seq is not None else ""),
        "seq generated": seq_generated,
        "model used": build_model_display(
            summary.models_used,
            summary.primary_model,
            summary.planner_model,
            summary.critic_model,
        ),
        "timestamp": _format_timestamp(summary.start_time),
        "tokens used": f"{summary.total_tokens} ({summary.prompt_tokens}/{summary.completion_tokens})",
        "cost": (
            "unavailable"
            if summary.cost_unavailable
            else f"${round(summary.total_cost_usd, 5):.5f}"
        ),
    }


def _coerce_run_summaries(run_summaries: Iterable[GenerationCostSummary | Mapping[str, Any]]) -> list[GenerationCostSummary]:
    coerced: list[GenerationCostSummary] = []
    for summary in run_summaries:
        if isinstance(summary, GenerationCostSummary):
            coerced.append(summary)
        else:
            coerced.append(GenerationCostSummary.from_mapping(summary))
    return coerced


def _aggregate_summaries(run_summaries: list[GenerationCostSummary]) -> GenerationCostSummary:
    if not run_summaries:
        return GenerationCostSummary()
    prompt_tokens = (
        None
        if any(summary.prompt_tokens is None for summary in run_summaries)
        else sum(summary.prompt_tokens or 0 for summary in run_summaries)
    )
    completion_tokens = (
        None
        if any(summary.completion_tokens is None for summary in run_summaries)
        else sum(summary.completion_tokens or 0 for summary in run_summaries)
    )
    total_cost_usd = sum(summary.total_cost_usd for summary in run_summaries)
    unavailable_models: list[str] = []
    models_used: list[str] = []
    for summary in run_summaries:
        for model in summary.models_used:
            if model not in models_used:
                models_used.append(model)
        for model in summary.unavailable_models:
            if model not in unavailable_models:
                unavailable_models.append(model)
    return GenerationCostSummary(
        run_id="aggregate",
        status="completed",
        models_used=tuple(sorted(models_used)),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_cost_usd=total_cost_usd,
        cost_unavailable=bool(unavailable_models) or any(summary.cost_unavailable for summary in run_summaries),
        unavailable_models=tuple(sorted(unavailable_models)),
    )


def _format_cost_usd(value: float) -> str:
    return f"${value:.5f}"


def _format_domain_label(domain: str | None) -> str:
    raw = (domain or "unknown").strip()
    if "_" in raw:
        parts = [part for part in raw.split("_") if part]
        if all(len(part) <= 3 for part in parts):
            return " ".join(part.upper() for part in parts)
        return " ".join(part.capitalize() for part in parts)
    return raw.upper() if len(raw) <= 3 else raw.capitalize()


def _aggregate_domain_totals(run_summaries: list[GenerationCostSummary]) -> list[tuple[str, int | None, float]]:
    grouped: dict[str, tuple[int | None, float]] = {}
    for summary in run_summaries:
        domain = summary.domain or "unknown"
        tokens, cost = grouped.get(domain, (0, 0.0))
        grouped[domain] = (
            None if tokens is None or summary.total_tokens is None else tokens + summary.total_tokens,
            cost + summary.total_cost_usd,
        )
    return [(domain, tokens, cost) for domain, (tokens, cost) in sorted(grouped.items())]


def render_cost_markdown(run_summaries: Iterable[GenerationCostSummary | Mapping[str, Any]]) -> str:
    summaries = _coerce_run_summaries(run_summaries)
    overall = _aggregate_summaries(summaries)
    domain_totals = _aggregate_domain_totals(summaries)
    sections: list[str] = [
        "# Generation Cost Summary",
        "",
        "## Overall cost summary",
        f"- Total tokens used across all domains: {overall.total_tokens}",
        f"- Total cost across all domains: {_format_cost_usd(overall.total_cost_usd)}",
    ]
    for domain, total_tokens, total_cost in domain_totals:
        sections.append(f"- {_format_domain_label(domain)}: {total_tokens} tokens, {_format_cost_usd(total_cost)}")
    grouped: dict[str, list[GenerationCostSummary]] = {}
    for summary in summaries:
        domain = summary.domain or "unknown"
        grouped.setdefault(domain, []).append(summary)
    for domain in sorted(grouped):
        sections.extend(["", f"## {_format_domain_label(domain)}"])
        rows = sorted(
            grouped[domain],
            key=lambda item: (item.start_time is None, -(item.start_time or 0.0), item.run_id),
        )
        if not rows:
            sections.append("_No runs_")
            continue
        headers = ["task/seq", "seq generated", "model used", "timestamp", "tokens used", "cost"]
        sections.append("| " + " | ".join(headers) + " |")
        sections.append("| " + " | ".join("---" for _ in headers) + " |")
        for row_summary in rows:
            row = _summary_row(row_summary)
            sections.append("| " + " | ".join(row[header] for header in headers) + " |")
    return "\n".join(sections).rstrip() + "\n"


def _atomic_write_text(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".__tmp__.{path.name}.", suffix=".tmp", text=True)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return str(path)


def write_cost_markdown(costs_gen_dir: str | Path, run_summaries: Iterable[GenerationCostSummary | Mapping[str, Any]]) -> str:
    path = Path(costs_gen_dir) / "cost.md"
    return _atomic_write_text(path, render_cost_markdown(run_summaries))


def _cost_run_json_dir(costs_gen_dir: str | Path) -> Path:
    return Path(costs_gen_dir) / COST_RUN_JSON_SUBDIR


def refresh_cost_markdown(costs_gen_dir: str | Path) -> str:
    from env.misc_helpers.lock_manager import dir_lock

    costs_gen_dir = Path(costs_gen_dir)
    with dir_lock(costs_gen_dir):
        run_summaries = read_cost_run_jsons(costs_gen_dir)
        return write_cost_markdown(costs_gen_dir, run_summaries)


def write_cost_run_json(costs_gen_dir: str | Path, summary: GenerationCostSummary | Mapping[str, Any]) -> str:
    path = _cost_run_json_dir(costs_gen_dir)
    path.mkdir(parents=True, exist_ok=True)
    summary_obj = summary if isinstance(summary, GenerationCostSummary) else GenerationCostSummary.from_mapping(summary)
    run_id = summary_obj.run_id or f"run-{uuid.uuid4().hex}"
    output_path = path / f"{run_id}.json"
    summary_dict = summary_obj.to_dict()
    summary_dict["run_id"] = run_id
    return _atomic_write_text(output_path, json.dumps(summary_dict, indent=2))


def read_cost_run_jsons(costs_gen_dir: str | Path) -> list[GenerationCostSummary]:
    path = Path(costs_gen_dir)
    if not path.exists():
        return []
    by_run_id: dict[str, tuple[float, GenerationCostSummary]] = {}
    json_paths = sorted(path.glob("*.json")) + sorted(_cost_run_json_dir(path).glob("*.json"))
    for json_path in json_paths:
        try:
            raw = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(raw, Mapping):
            continue
        summary = GenerationCostSummary.from_mapping(raw)
        if not summary.run_id:
            continue
        sort_key = summary.start_time if summary.start_time is not None else json_path.stat().st_mtime
        existing = by_run_id.get(summary.run_id)
        if existing is None or sort_key >= existing[0]:
            by_run_id[summary.run_id] = (sort_key, summary)
    return [item[1] for item in sorted(by_run_id.values(), key=lambda item: (item[1].domain or "", item[0]))]


class GenerationCostTracker:
    def __init__(
        self,
        *,
        run_id: str = "",
        domain: str | None = None,
        status: str = "completed",
        status_reason: str | None = None,
        num_tasks_in_single_sequence: int | None = None,
        requested_sequences: int | None = None,
        completed_sequences: int | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        primary_model: str | None = None,
        planner_model: str | None = None,
        critic_model: str | None = None,
        default_model: str | None = None,
    ):
        self.run_id = run_id
        self.domain = domain
        self.status = status
        self.status_reason = status_reason
        self.num_tasks_in_single_sequence = num_tasks_in_single_sequence
        self.requested_sequences = requested_sequences
        self.completed_sequences = completed_sequences
        self.start_time = start_time
        self.end_time = end_time
        self.primary_model = primary_model
        self.planner_model = planner_model
        self.critic_model = critic_model
        self.default_model = default_model
        self._usage_entries: list[UsageEntry] = []

    def record_usage(self, usage: Any, model: str | None = None) -> UsageEntry:
        entry = normalize_usage_entry(
            usage,
            default_model=model or self.default_model,
        )
        self._usage_entries.append(entry)
        return entry

    def extend(self, usages: Iterable[Any]) -> None:
        for usage in usages:
            self.record_usage(usage)

    def summarize(self) -> GenerationCostSummary:
        aggregated = aggregate_usage_entries(self._usage_entries)
        return GenerationCostSummary(
            run_id=self.run_id,
            domain=self.domain,
            status=self.status,
            status_reason=self.status_reason,
            num_tasks_in_single_sequence=self.num_tasks_in_single_sequence,
            requested_sequences=self.requested_sequences,
            completed_sequences=self.completed_sequences,
            start_time=self.start_time,
            end_time=self.end_time,
            primary_model=self.primary_model,
            planner_model=self.planner_model,
            critic_model=self.critic_model,
            models_used=tuple(aggregated["models_used"]),
            prompt_tokens=aggregated["prompt_tokens"],
            completion_tokens=aggregated["completion_tokens"],
            total_cost_usd=round(aggregated["total_cost_usd"], 5),
            cost_unavailable=aggregated["cost_unavailable"],
            unavailable_models=tuple(aggregated["unavailable_models"]),
            usage_entries=tuple(aggregated["usage_entries"]),
            per_model=aggregated["per_model"],
        )

    def to_dict(self) -> dict[str, Any]:
        return self.summarize().to_dict()

    def render_terminal_summary(self) -> str:
        return render_generation_cost_summary(self.summarize())

    def write_run_json(self, costs_gen_dir: str | Path) -> str:
        return write_cost_run_json(costs_gen_dir, self.summarize())

    def write_markdown(self, costs_gen_dir: str | Path, run_summaries: Iterable[GenerationCostSummary | Mapping[str, Any]]) -> str:
        return write_cost_markdown(costs_gen_dir, run_summaries)
