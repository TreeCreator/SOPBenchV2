"""Cost-sidecar helpers for generation runs."""

import copy
import json
import logging
import os
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Optional

from tqdm import tqdm

from env.helpers import OptionChecker, get_dict_str, get_title_str
from env.gen_helpers.generation_diagnostics import _build_generation_run_id
from env.misc_helpers.gen_cost_tracking import (
    GenerationCostSummary,
    GenerationCostTracker,
    build_model_display,
    read_cost_run_jsons,
)


def _freeze_cost_summary_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {
                copy.deepcopy(key): _freeze_cost_summary_value(item)
                for key, item in value.items()
            }
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_cost_summary_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_cost_summary_value(item) for item in value)
    return copy.deepcopy(value)


def _freeze_cost_summary_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    frozen = _freeze_cost_summary_value(value)
    if not isinstance(frozen, Mapping):
        raise TypeError("cost summary mapping freeze returned a non-mapping")
    return frozen


def _thaw_cost_summary_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    def thaw(item: Any) -> Any:
        if isinstance(item, Mapping):
            return {copy.deepcopy(key): thaw(value) for key, value in item.items()}
        if isinstance(item, (tuple, list, set, frozenset)):
            return [thaw(value) for value in item]
        return copy.deepcopy(item)

    return {copy.deepcopy(key): thaw(item) for key, item in value.items()}


@dataclass(frozen=True)
class ImmutableGenerationCostSummary:
    run_id: str
    domain: str | None
    status: str
    status_reason: str | None
    num_tasks_in_single_sequence: int | None
    requested_sequences: int | None
    completed_sequences: int | None
    start_time: float | None
    end_time: float | None
    primary_model: str | None
    planner_model: str | None
    critic_model: str | None
    models_used: tuple[str, ...]
    prompt_tokens: int | None
    completion_tokens: int | None
    total_cost_usd: float
    cost_unavailable: bool
    unavailable_models: tuple[str, ...]
    usage_entries: tuple[Any, ...]
    per_model: Mapping[str, Any]

    @property
    def total_tokens(self) -> int | None:
        if self.prompt_tokens is None or self.completion_tokens is None:
            return None
        return self.prompt_tokens + self.completion_tokens

    @classmethod
    def from_summary(
        cls, summary: GenerationCostSummary
    ) -> "ImmutableGenerationCostSummary":
        return cls(
            run_id=summary.run_id,
            domain=summary.domain,
            status=summary.status,
            status_reason=summary.status_reason,
            num_tasks_in_single_sequence=summary.num_tasks_in_single_sequence,
            requested_sequences=summary.requested_sequences,
            completed_sequences=summary.completed_sequences,
            start_time=summary.start_time,
            end_time=summary.end_time,
            primary_model=summary.primary_model,
            planner_model=summary.planner_model,
            critic_model=summary.critic_model,
            models_used=tuple(summary.models_used),
            prompt_tokens=summary.prompt_tokens,
            completion_tokens=summary.completion_tokens,
            total_cost_usd=summary.total_cost_usd,
            cost_unavailable=summary.cost_unavailable,
            unavailable_models=tuple(summary.unavailable_models),
            usage_entries=tuple(summary.usage_entries),
            per_model=_freeze_cost_summary_mapping(summary.per_model),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "domain": self.domain,
            "status": self.status,
            "status_reason": self.status_reason,
            "num_tasks_in_single_sequence": self.num_tasks_in_single_sequence,
            "requested_sequences": self.requested_sequences,
            "completed_sequences": self.completed_sequences,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "primary_model": self.primary_model,
            "planner_model": self.planner_model,
            "critic_model": self.critic_model,
            "models_used": list(self.models_used),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_cost_usd": self.total_cost_usd,
            "cost_unavailable": self.cost_unavailable,
            "unavailable_models": list(self.unavailable_models),
            "usage_entries": [entry.to_dict() for entry in self.usage_entries],
            "per_model": _thaw_cost_summary_mapping(self.per_model),
            "total_tokens": self.total_tokens,
        }


def _type_sensitive_cost_value(value: Any) -> Any:
    from env.misc_helpers.gen_cost_tracking import (
        UsageEntry,
        _require_trusted_cost_usage,
    )

    if value is None:
        return ("none",)
    if type(value) is bool:
        return ("bool", value)
    if type(value) is int:
        return ("int", value)
    if type(value) is float:
        return ("float", value.hex())
    if type(value) is str:
        return ("str", value)
    if type(value) is tuple:
        return (
            "tuple",
            tuple(_type_sensitive_cost_value(item) for item in value),
        )
    if type(value) is list:
        return (
            "list",
            tuple(_type_sensitive_cost_value(item) for item in value),
        )
    if type(value) is MappingProxyType:
        if any(type(key) is not str or not key for key in value):
            raise ValueError("targeted regeneration cost summary key is malformed")
        return (
            "mappingproxy",
            tuple(
                (key, _type_sensitive_cost_value(item))
                for key, item in sorted(value.items())
            ),
        )
    if type(value) is dict:
        if any(type(key) is not str or not key for key in value):
            raise ValueError("targeted regeneration cost summary key is malformed")
        return (
            "dict",
            tuple(
                (key, _type_sensitive_cost_value(item))
                for key, item in sorted(value.items())
            ),
        )
    if type(value) is UsageEntry:
        _require_trusted_cost_usage(value)
        return ("cost_usage", _type_sensitive_cost_value(value.to_dict()))
    raise ValueError("targeted regeneration cost summary is not canonical")


def _canonical_cost_summary_representation(
    summary: ImmutableGenerationCostSummary,
) -> tuple[tuple[str, Any], ...]:
    if type(summary) is not ImmutableGenerationCostSummary:
        raise ValueError("targeted regeneration cost summary is untrusted")
    return tuple(
        (item.name, _type_sensitive_cost_value(getattr(summary, item.name)))
        for item in fields(ImmutableGenerationCostSummary)
    )


_TARGETED_REGENERATION_COST_OPERATION_SEAL = object()
_TARGETED_REGENERATION_OPERATION_ID_CHARACTERS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
)


def _validate_targeted_regeneration_operation_id(operation_id: Any) -> None:
    if (
        type(operation_id) is not str
        or not operation_id
        or any(
            character not in _TARGETED_REGENERATION_OPERATION_ID_CHARACTERS
            for character in operation_id
        )
    ):
        raise ValueError("targeted regeneration cost operation ID is malformed")


def _validate_targeted_regeneration_model_context(
    *,
    primary_model: Any,
    planner_model: Any,
    critic_model: Any,
) -> None:
    for label, model in (
        ("primary", primary_model),
        ("planner", planner_model),
        ("critic", critic_model),
    ):
        if model is not None and (type(model) is not str or not model):
            raise ValueError(
                f"targeted regeneration cost {label} model is malformed"
            )


@dataclass(frozen=True, init=False)
class TargetedRegenerationCostOperation:
    operation_id: str
    operation_type: str
    source_diagnostics: tuple[Any, ...]
    requested_replacements: int
    accepted_replacements: int
    usage_entries: tuple[Any, ...]
    primary_model: str | None
    planner_model: str | None
    critic_model: str | None
    summary: ImmutableGenerationCostSummary
    _trusted_seal: object = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        self._require_trusted()

    def _require_trusted(self) -> None:
        if (
            type(self) is not TargetedRegenerationCostOperation
            or getattr(self, "_trusted_seal", None)
            is not _TARGETED_REGENERATION_COST_OPERATION_SEAL
        ):
            raise ValueError(
                "targeted regeneration cost operation is not a trusted record"
            )
        _validate_targeted_regeneration_cost_operation(self)

    def to_dict(self) -> dict[str, Any]:
        self._require_trusted()
        data = self.summary.to_dict()
        data.update(
            {
                "operation_id": self.operation_id,
                "operation_type": self.operation_type,
                "requested_replacements": self.requested_replacements,
                "accepted_replacements": self.accepted_replacements,
                "source_runs": [
                    diagnostics.to_dict()
                    for diagnostics in self.source_diagnostics
                ],
            }
        )
        return data


def _targeted_regeneration_cost_evidence(
    source_diagnostics: tuple[Any, ...],
) -> tuple[tuple[Any, ...], int, int]:
    source_keys: set[str] = set()
    for row in source_diagnostics:
        source_key = row.source_run_identity["digest"]
        if source_key in source_keys:
            raise ValueError(
                "targeted regeneration cost contains a duplicate source run"
            )
        source_keys.add(source_key)
    usage_entries = tuple(
        usage
        for row in source_diagnostics
        for usage in row.usage_entries
    )
    requested = sum(len(row.target_sequence_ids) for row in source_diagnostics)
    accepted = sum(
        status == "REGENERATED"
        for row in source_diagnostics
        if row.final_disposition in {"COMMITTED", "COMMITTED_PARTIAL_SUCCESS"}
        for status in row.sequence_statuses.values()
    )
    return usage_entries, requested, accepted


def _summarize_targeted_regeneration_cost_operation(
    *,
    operation_id: str,
    source_diagnostics: tuple[Any, ...],
    usage_entries: tuple[Any, ...],
    requested_replacements: int,
    accepted_replacements: int,
    primary_model: str | None,
    planner_model: str | None,
    critic_model: str | None,
) -> ImmutableGenerationCostSummary:
    domains = {
        row.source_run_identity.get("domain")
        for row in source_diagnostics
        if type(row.source_run_identity.get("domain")) is str
    }
    tracker = GenerationCostTracker(
        run_id=operation_id,
        domain=next(iter(domains)) if len(domains) == 1 else None,
        status="completed",
        requested_sequences=requested_replacements,
        completed_sequences=accepted_replacements,
        primary_model=primary_model,
        planner_model=planner_model,
        critic_model=critic_model,
        default_model=primary_model,
    )
    tracker.extend(usage_entries)
    return ImmutableGenerationCostSummary.from_summary(tracker.summarize())


def _validate_targeted_regeneration_cost_operation(
    operation: TargetedRegenerationCostOperation,
) -> None:
    from env.gen_helpers.generation_diagnostics import (
        TargetedRegenerationDiagnostics,
    )
    from env.gen_helpers.task_generation import _require_trusted_generation_usage
    from env.misc_helpers.gen_cost_tracking import _require_trusted_cost_usage

    _validate_targeted_regeneration_operation_id(operation.operation_id)
    _validate_targeted_regeneration_model_context(
        primary_model=operation.primary_model,
        planner_model=operation.planner_model,
        critic_model=operation.critic_model,
    )
    if operation.operation_type != "targeted_regeneration":
        raise ValueError(
            "targeted regeneration cost operation type is malformed"
        )
    if (
        type(operation.source_diagnostics) is not tuple
        or not operation.source_diagnostics
        or any(
            type(row) is not TargetedRegenerationDiagnostics
            or row.operation_id != operation.operation_id
            for row in operation.source_diagnostics
        )
    ):
        raise ValueError("targeted regeneration cost sources are inconsistent")
    for row in operation.source_diagnostics:
        row._require_trusted()

    usage_entries, requested, accepted = _targeted_regeneration_cost_evidence(
        operation.source_diagnostics
    )
    if (
        type(operation.requested_replacements) is not int
        or operation.requested_replacements != requested
        or type(operation.accepted_replacements) is not int
        or operation.accepted_replacements != accepted
        or type(operation.usage_entries) is not tuple
        or operation.usage_entries != usage_entries
    ):
        raise ValueError("targeted regeneration cost operation counts are inconsistent")
    for usage in operation.usage_entries:
        _require_trusted_generation_usage(usage)
    if type(operation.summary) is not ImmutableGenerationCostSummary:
        raise ValueError("targeted regeneration cost summary is untrusted")
    if type(operation.summary.usage_entries) is not tuple:
        raise ValueError("targeted regeneration cost summary usage is malformed")
    for usage in operation.summary.usage_entries:
        _require_trusted_cost_usage(usage)
    expected_summary = _summarize_targeted_regeneration_cost_operation(
        operation_id=operation.operation_id,
        source_diagnostics=operation.source_diagnostics,
        usage_entries=operation.usage_entries,
        requested_replacements=operation.requested_replacements,
        accepted_replacements=operation.accepted_replacements,
        primary_model=operation.primary_model,
        planner_model=operation.planner_model,
        critic_model=operation.critic_model,
    )
    if _canonical_cost_summary_representation(
        operation.summary
    ) != _canonical_cost_summary_representation(expected_summary):
        raise ValueError("targeted regeneration cost summary is inconsistent")


def _new_targeted_regeneration_cost_operation(
    *,
    operation_id: str,
    source_diagnostics: tuple[Any, ...],
    requested_replacements: int,
    accepted_replacements: int,
    usage_entries: tuple[Any, ...],
    primary_model: str | None,
    planner_model: str | None,
    critic_model: str | None,
    summary: ImmutableGenerationCostSummary,
) -> TargetedRegenerationCostOperation:
    operation = object.__new__(TargetedRegenerationCostOperation)
    object.__setattr__(operation, "operation_id", operation_id)
    object.__setattr__(operation, "operation_type", "targeted_regeneration")
    object.__setattr__(operation, "source_diagnostics", source_diagnostics)
    object.__setattr__(
        operation, "requested_replacements", requested_replacements
    )
    object.__setattr__(operation, "accepted_replacements", accepted_replacements)
    object.__setattr__(operation, "usage_entries", usage_entries)
    object.__setattr__(operation, "primary_model", primary_model)
    object.__setattr__(operation, "planner_model", planner_model)
    object.__setattr__(operation, "critic_model", critic_model)
    object.__setattr__(operation, "summary", summary)
    object.__setattr__(
        operation,
        "_trusted_seal",
        _TARGETED_REGENERATION_COST_OPERATION_SEAL,
    )
    operation.__post_init__()
    return operation


def build_targeted_regeneration_cost_operation(
    *,
    operation_id: str,
    source_diagnostics: tuple[Any, ...],
    primary_model: str | None = None,
    planner_model: str | None = None,
    critic_model: str | None = None,
) -> TargetedRegenerationCostOperation:
    """Price canonical usage retained by immutable regeneration diagnostics."""
    from env.gen_helpers.generation_diagnostics import (
        TargetedRegenerationDiagnostics,
    )
    from env.gen_helpers.task_generation import _require_trusted_generation_usage

    _validate_targeted_regeneration_operation_id(operation_id)
    _validate_targeted_regeneration_model_context(
        primary_model=primary_model,
        planner_model=planner_model,
        critic_model=critic_model,
    )
    if type(source_diagnostics) is not tuple or not source_diagnostics:
        raise ValueError("targeted regeneration cost sources are unavailable")
    if any(
        type(row) is not TargetedRegenerationDiagnostics
        or row.operation_id != operation_id
        for row in source_diagnostics
    ):
        raise ValueError("targeted regeneration cost sources are inconsistent")
    for row in source_diagnostics:
        row._require_trusted()
    raw_usage_entries, requested, accepted = (
        _targeted_regeneration_cost_evidence(source_diagnostics)
    )
    usage_entries = tuple(
        _require_trusted_generation_usage(usage)
        for usage in raw_usage_entries
    )
    summary = _summarize_targeted_regeneration_cost_operation(
        operation_id=operation_id,
        source_diagnostics=source_diagnostics,
        usage_entries=usage_entries,
        requested_replacements=requested,
        accepted_replacements=accepted,
        primary_model=primary_model,
        planner_model=planner_model,
        critic_model=critic_model,
    )
    return _new_targeted_regeneration_cost_operation(
        operation_id=operation_id,
        source_diagnostics=source_diagnostics,
        requested_replacements=requested,
        accepted_replacements=accepted,
        usage_entries=usage_entries,
        primary_model=primary_model,
        planner_model=planner_model,
        critic_model=critic_model,
        summary=summary,
    )


def write_targeted_regeneration_cost_operation(
    diagnostics_dir: str | Path,
    operation: TargetedRegenerationCostOperation,
) -> str:
    """Publish a new repair-operation cost record without rewriting history."""
    from env.misc_helpers.data_read_and_write import write_fsynced_bytes

    if type(operation) is not TargetedRegenerationCostOperation:
        raise ValueError("targeted regeneration cost operation is untrusted")
    operation._require_trusted()
    _validate_targeted_regeneration_operation_id(operation.operation_id)
    payload = json.dumps(
        operation.to_dict(), indent=2, ensure_ascii=False
    ).encode("utf-8")
    output_dir = (
        Path(diagnostics_dir)
        / "targeted_regeneration"
        / "costs"
        / "records"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{operation.operation_id}.json"
    write_fsynced_bytes(
        output_path,
        payload,
        exclusive=True,
    )
    return str(output_path)


def _get_generation_costs_dir(diagnostics_dir: str) -> str:
    return os.path.join(diagnostics_dir, "costs", "gen")


def setup_generation_cost_tracking(
    *,
    args: Any,
    timestamp: str,
    requested_task_sequences: int,
    start_time: float,
) -> tuple[str, GenerationCostTracker]:
    costs_gen_dir = _get_generation_costs_dir(args.diagnostics_dir)
    generation_cost_tracker = GenerationCostTracker(
        run_id=_build_generation_run_id(args.domain, timestamp),
        domain=args.domain,
        status="running",
        num_tasks_in_single_sequence=args.num_tasks_in_single_sequence,
        requested_sequences=requested_task_sequences,
        completed_sequences=0,
        start_time=start_time,
        primary_model=args.generation_model,
        planner_model=getattr(args, "planner_model", args.generation_model),
        critic_model=getattr(args, "critic_model", args.generation_model),
        default_model=args.generation_model,
    )
    return costs_gen_dir, generation_cost_tracker


def _find_matching_generation_cost_summary(
    *,
    costs_gen_dir: str,
    domain: str,
    requested_sequences: int,
    start_time: float | None,
) -> Optional[GenerationCostSummary]:
    if start_time is None:
        return None
    for summary in read_cost_run_jsons(costs_gen_dir):
        if summary.domain != domain:
            continue
        if summary.requested_sequences != requested_sequences:
            continue
        if summary.start_time != start_time:
            continue
        return summary
    return None


def _log_usage_cost_summary(
    logger: logging.Logger,
    summary: GenerationCostSummary,
    *,
    markdown_path: str,
    print_pipeline: bool,
    option_checker: OptionChecker,
) -> None:
    seq_generated = "?"
    if summary.requested_sequences is not None and summary.completed_sequences is not None:
        seq_generated = f"{summary.completed_sequences} / {summary.requested_sequences}"
    elif summary.completed_sequences is not None:
        seq_generated = str(summary.completed_sequences)

    output_entries: dict[str, Any] = {
        "Domain": summary.domain or "unknown",
        "Status": summary.status,
        "Task / Seq": summary.num_tasks_in_single_sequence if summary.num_tasks_in_single_sequence is not None else "?",
        "Seq Generated": seq_generated,
        "Model Used": build_model_display(
            summary.models_used,
            summary.primary_model,
            summary.planner_model,
            summary.critic_model,
        ),
        "Started": (
            datetime.fromtimestamp(summary.start_time).strftime("%Y-%m-%d %H:%M:%S")
            if summary.start_time is not None
            else ""
        ),
        "Finished": (
            datetime.fromtimestamp(summary.end_time).strftime("%Y-%m-%d %H:%M:%S")
            if summary.end_time is not None
            else ""
        ),
        "Tokens Used": f"{summary.total_tokens} ({summary.prompt_tokens} prompt / {summary.completion_tokens} completion)",
        "Cost": "unavailable" if summary.cost_unavailable else f"${summary.total_cost_usd:.5f}",
        "Artifacts": markdown_path,
    }
    if summary.status_reason:
        output_entries["Reason"] = summary.status_reason

    output_sections = [get_title_str("Generation Cost Summary"), get_dict_str(output_entries)]
    logger.info("\n".join(output_sections))
    if not print_pipeline:
        return
    tqdm.write("\n".join(output_sections))


def finalize_generation_cost_outputs(
    *,
    logger: logging.Logger,
    final_cost_summary: Optional[GenerationCostSummary],
    costs_gen_dir: str,
    print_pipeline: bool,
    option_checker: OptionChecker,
) -> None:
    try:
        if final_cost_summary is not None:
            cost_markdown_path = os.path.join(costs_gen_dir, "cost.md")
            _log_usage_cost_summary(
                logger,
                final_cost_summary,
                markdown_path=cost_markdown_path,
                print_pipeline=print_pipeline,
                option_checker=option_checker,
            )
    except Exception as cost_error:
        logger.error(f"Failed to emit generation cost summary: {cost_error}")


def _merge_generation_cost_summaries(
    baseline: GenerationCostSummary,
    current: GenerationCostSummary,
) -> GenerationCostSummary:
    merged_per_model = copy.deepcopy(baseline.per_model)
    for model, current_bucket in current.per_model.items():
        baseline_bucket = merged_per_model.setdefault(
            model,
            {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
                "cost_available": True,
            },
        )
        for token_key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            current_value = current_bucket.get(token_key)
            baseline_value = baseline_bucket.get(token_key)
            baseline_bucket[token_key] = (
                None
                if current_value is None or baseline_value is None
                else int(baseline_value) + int(current_value)
            )
        baseline_bucket["cost_usd"] += float(current_bucket.get("cost_usd", 0.0) or 0.0)
        baseline_bucket["cost_available"] = bool(baseline_bucket.get("cost_available", True)) and bool(
            current_bucket.get("cost_available", True)
        )

    merged_models_used = tuple(sorted(set(baseline.models_used) | set(current.models_used)))
    merged_unavailable_models = tuple(sorted(set(baseline.unavailable_models) | set(current.unavailable_models)))
    return GenerationCostSummary(
        run_id=baseline.run_id or current.run_id,
        domain=current.domain or baseline.domain,
        status=current.status,
        status_reason=(None if current.status == "completed" else current.status_reason or baseline.status_reason),
        num_tasks_in_single_sequence=(
            current.num_tasks_in_single_sequence
            if current.num_tasks_in_single_sequence is not None
            else baseline.num_tasks_in_single_sequence
        ),
        requested_sequences=current.requested_sequences,
        completed_sequences=current.completed_sequences,
        start_time=baseline.start_time if baseline.start_time is not None else current.start_time,
        end_time=current.end_time,
        primary_model=current.primary_model or baseline.primary_model,
        planner_model=current.planner_model or baseline.planner_model,
        critic_model=current.critic_model or baseline.critic_model,
        models_used=merged_models_used,
        prompt_tokens=(
            None
            if baseline.prompt_tokens is None or current.prompt_tokens is None
            else baseline.prompt_tokens + current.prompt_tokens
        ),
        completion_tokens=(
            None
            if baseline.completion_tokens is None or current.completion_tokens is None
            else baseline.completion_tokens + current.completion_tokens
        ),
        total_cost_usd=round(baseline.total_cost_usd + current.total_cost_usd, 5),
        cost_unavailable=baseline.cost_unavailable or current.cost_unavailable,
        unavailable_models=merged_unavailable_models,
        usage_entries=baseline.usage_entries + current.usage_entries,
        per_model=merged_per_model,
    )
