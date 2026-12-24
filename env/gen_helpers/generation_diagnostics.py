"""Diagnostics identity, status, and progress helpers for generation."""

from __future__ import annotations

import logging
import os
import uuid
import copy
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from argparse import ArgumentParser
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, cast

from tqdm import tqdm

from env.gen_helpers.gen_pipeline_progress import generation_progress_job_id
from env.gen_helpers.generation_run_index import (
    PERSISTED_GENERATION_IDENTITY_KEYS,
    build_generation_run_identity_key,
)
from env.helpers import GREEN, RED, RESET, OptionChecker, get_dict_str, get_equal_length_strs, get_title_str
from env.misc_helpers.logs_and_metrics import (
    set_logger,
    set_provider_meter_metrics,
    set_transform_logger,
    setup_logger,
    setup_provider_meter_metrics,
)


GENERATION_RUNTIME_ARG_KEYS = frozenset({"progress_sink"})


GENERATION_DIAGNOSTIC_LABEL_FORMS = {
    "GENERATION_RUN_UNAVAILABLE": (
        "generation run unavailable",
        "generation runs unavailable",
    ),
    "GENERATION_RECOVERY_REQUIRED": (
        "generation recovery required",
        "generation recoveries required",
    ),
    "INVALID_RUN_FILE": ("invalid run file", "invalid run files"),
    "INVALID_SEQUENCE_ID": ("invalid sequence ID", "invalid sequence IDs"),
    "UNEXPECTED_SEQUENCE": ("unexpected sequence", "unexpected sequences"),
    "ORPHAN_TASK_INFO_SEQUENCE": (
        "orphan task-info sequence",
        "orphan task-info sequences",
    ),
    "MISSING_SEQUENCE": ("missing sequence", "missing sequences"),
    "MISSING_TASK_INFO_SEQUENCE": (
        "missing task-info sequence",
        "missing task-info sequences",
    ),
    "MISSING_SEQUENCE_FIELD": (
        "missing sequence field",
        "missing sequence fields",
    ),
    "INVALID_SEQUENCE_FIELD": (
        "invalid sequence field",
        "invalid sequence fields",
    ),
    "SEQUENCE_LENGTH_MISMATCH": (
        "sequence length mismatch",
        "sequence length mismatches",
    ),
    "ORIGINAL_DEPENDENCY_DRIFT": (
        "authored dependency drift",
        "authored dependency drift",
    ),
    "DEPENDENCY_NOT_SELECTABLE": (
        "dependency not selectable",
        "dependencies not selectable",
    ),
    "DEPENDENCY_GROUP_INCOMPATIBLE": (
        "dependency-group incompatibility",
        "dependency-group incompatibilities",
    ),
    "EXPANDED_DEPENDENCY_DRIFT": (
        "expanded dependency drift",
        "expanded dependency drift",
    ),
    "TASK_INFO_DRIFT": ("task-info drift", "task-info drift"),
    "INITIAL_DATABASE_FORMAT_INVALID": (
        "invalid initial-database format",
        "invalid initial-database formats",
    ),
    "INITIAL_DATABASE_FILTER_REJECTED": (
        "initial-database filter rejection",
        "initial-database filter rejections",
    ),
    "DEPENDENCY_PARAMETERS_FORMAT_INVALID": (
        "invalid dependency-parameter format",
        "invalid dependency-parameter formats",
    ),
    "DEPENDENCY_PARAMETERS_FILTER_REJECTED": (
        "dependency-parameter filter rejection",
        "dependency-parameter filter rejections",
    ),
    "SEQUENCE_FILTER_REJECTED": (
        "sequence-filter rejection",
        "sequence-filter rejections",
    ),
    "SEQUENCE_STATE_FILTER_REJECTED": (
        "sequence-state filter rejection",
        "sequence-state filter rejections",
    ),
    "USER_KNOWN_FORMAT_INVALID": (
        "invalid user-known format",
        "invalid user-known formats",
    ),
    "USER_KNOWN_FILTER_REJECTED": (
        "user-known filter rejection",
        "user-known filter rejections",
    ),
    "SEMANTIC_REPLAY_ERROR": ("semantic replay error", "semantic replay errors"),
    "SEMANTIC_REPLAY_MISMATCH": (
        "semantic replay mismatch",
        "semantic replay mismatches",
    ),
    "SEQUENCE_SUFFIX_FILTER_REJECTED": (
        "sequence-suffix filter rejection",
        "sequence-suffix filter rejections",
    ),
    "DERIVED_OUTPUT_INVALID": ("invalid derived output", "invalid derived outputs"),
    "VALIDATION_CONTEXT_ERROR": (
        "validation-context error",
        "validation-context errors",
    ),
    "VALIDATION_LAYER_ERROR": (
        "validation-layer error",
        "validation-layer errors",
    ),
    "PASS": ("pass", "pass"),
}

GENERATION_DIAGNOSTIC_LABELS = {
    code: singular
    for code, (singular, _plural) in GENERATION_DIAGNOSTIC_LABEL_FORMS.items()
}


def generation_diagnostic_label(code: str, count: int = 1) -> str:
    """Return the explicit singular or plural label for a stable code."""
    forms = GENERATION_DIAGNOSTIC_LABEL_FORMS.get(code)
    if forms is None:
        return code
    return forms[0] if count == 1 else forms[1]

DETERMINISTIC_REPAIR_ISSUE_CODES = frozenset(
    {
        "ORIGINAL_DEPENDENCY_DRIFT",
        "EXPANDED_DEPENDENCY_DRIFT",
        "TASK_INFO_DRIFT",
    }
)

TERMINAL_REPAIR_UNAVAILABLE_ISSUE_CODES = frozenset(
    {
        "DEPENDENCY_GROUP_INCOMPATIBLE",
    }
)

SCENARIO_REGENERATION_ISSUE_CODES = frozenset(
    {
        "INITIAL_DATABASE_FORMAT_INVALID",
        "INITIAL_DATABASE_FILTER_REJECTED",
        "DEPENDENCY_PARAMETERS_FORMAT_INVALID",
        "DEPENDENCY_PARAMETERS_FILTER_REJECTED",
        "SEQUENCE_STATE_FILTER_REJECTED",
        "USER_KNOWN_FORMAT_INVALID",
        "USER_KNOWN_FILTER_REJECTED",
        "SEMANTIC_REPLAY_MISMATCH",
        "DERIVED_OUTPUT_INVALID",
    }
)

FROZEN_BLUEPRINT_TERMINAL_ISSUE_CODES = frozenset(
    {
        "SEQUENCE_FILTER_REJECTED",
        "SEQUENCE_SUFFIX_FILTER_REJECTED",
    }
)

POST_MIGRATION_ISSUE_CODES = frozenset(
    SCENARIO_REGENERATION_ISSUE_CODES
    | FROZEN_BLUEPRINT_TERMINAL_ISSUE_CODES
    | TERMINAL_REPAIR_UNAVAILABLE_ISSUE_CODES
)

UNAVAILABLE_OR_ERROR_ISSUE_CODES = frozenset(
    {
        "GENERATION_RUN_UNAVAILABLE",
        "GENERATION_RECOVERY_REQUIRED",
        "INVALID_RUN_FILE",
        "INVALID_SEQUENCE_ID",
        "UNEXPECTED_SEQUENCE",
        "ORPHAN_TASK_INFO_SEQUENCE",
        "MISSING_SEQUENCE",
        "MISSING_TASK_INFO_SEQUENCE",
        "MISSING_SEQUENCE_FIELD",
        "INVALID_SEQUENCE_FIELD",
        "SEQUENCE_LENGTH_MISMATCH",
        "DEPENDENCY_NOT_SELECTABLE",
        "SEMANTIC_REPLAY_ERROR",
        "VALIDATION_CONTEXT_ERROR",
        "VALIDATION_LAYER_ERROR",
    }
)

GENERATION_RUN_UNAVAILABLE_REASON = (
    "GENERATION_RUN_UNAVAILABLE: indexed generation run could not be safely resolved"
)
GENERATION_RECOVERY_REQUIRED_REASON = (
    "GENERATION_RECOVERY_REQUIRED: pending generation pair transaction "
    "requires normal-mode recovery"
)

REGENERATION_UNAVAILABLE_DISPOSITION = "REGENERATION_UNAVAILABLE"
REPAIR_UNAVAILABLE_DISPOSITION = "REPAIR_UNAVAILABLE"
MODEL_EXECUTION_DISABLED_DISPOSITION = "MODEL_EXECUTION_DISABLED"


def _immutable_diagnostic_value(value: Any, *, label: str) -> Any:
    if value is None or type(value) in {bool, int, str}:
        return value
    if type(value) is float:
        if not (float("-inf") < value < float("inf")):
            raise ValueError(f"{label} contains a non-finite number")
        return value
    if type(value) is list or type(value) is tuple:
        return tuple(
            _immutable_diagnostic_value(item, label=label) for item in value
        )
    if type(value) is dict:
        if any(type(key) is not str or not key for key in value):
            raise ValueError(f"{label} contains a malformed key")
        return MappingProxyType(
            {
                key: _immutable_diagnostic_value(item, label=label)
                for key, item in value.items()
            }
        )
    raise ValueError(f"{label} contains a non-canonical value")


def _require_immutable_diagnostic_value(value: Any, *, label: str) -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not (float("-inf") < value < float("inf")):
            raise ValueError(f"{label} contains a non-finite number")
        return
    if type(value) is tuple:
        for item in value:
            _require_immutable_diagnostic_value(item, label=label)
        return
    if type(value) is MappingProxyType:
        if any(type(key) is not str or not key for key in value):
            raise ValueError(f"{label} contains a malformed key")
        for item in value.values():
            _require_immutable_diagnostic_value(item, label=label)
        return
    raise ValueError(f"{label} is not an immutable canonical value")


def _diagnostic_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _diagnostic_json_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_diagnostic_json_value(item) for item in value]
    return value


_TARGETED_REGENERATION_DIAGNOSTICS_SEAL = object()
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
        raise ValueError("targeted regeneration operation ID is malformed")


@dataclass(frozen=True, init=False)
class TargetedRegenerationDiagnostics:
    operation_id: str
    operation_type: str
    source_run_identity: Mapping[str, Any]
    source_run_label: str
    target_sequence_ids: tuple[str, ...]
    sequence_statuses: Mapping[str, str]
    sequence_attempts: Mapping[str, tuple[Mapping[str, Any], ...]]
    final_disposition: str
    committed_transaction_identity: str | None = None
    _trusted_seal: object = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        self._require_trusted()

    def _require_trusted(self) -> None:
        if (
            type(self) is not TargetedRegenerationDiagnostics
            or getattr(self, "_trusted_seal", None)
            is not _TARGETED_REGENERATION_DIAGNOSTICS_SEAL
        ):
            raise ValueError(
                "targeted regeneration diagnostics are not a trusted record"
            )
        _validate_targeted_regeneration_diagnostics_record(
            operation_id=self.operation_id,
            operation_type=self.operation_type,
            source_run_identity=self.source_run_identity,
            source_run_label=self.source_run_label,
            target_sequence_ids=self.target_sequence_ids,
            sequence_statuses=self.sequence_statuses,
            sequence_attempts=self.sequence_attempts,
            final_disposition=self.final_disposition,
            committed_transaction_identity=self.committed_transaction_identity,
            canonical=True,
        )

    @property
    def usage_entries(self) -> tuple[Any, ...]:
        self._require_trusted()
        return tuple(
            usage
            for sequence_id in self.target_sequence_ids
            for attempt in self.sequence_attempts[sequence_id]
            for usage in attempt["usage_entries"]
        )

    def to_dict(self) -> dict[str, Any]:
        from env.misc_helpers.gen_cost_tracking import normalize_usage_entry

        self._require_trusted()
        attempts: dict[str, list[dict[str, Any]]] = {}
        for sequence_id in self.target_sequence_ids:
            attempts[sequence_id] = []
            for attempt in self.sequence_attempts[sequence_id]:
                rendered = {
                    key: _diagnostic_json_value(value)
                    for key, value in attempt.items()
                    if key != "usage_entries"
                }
                rendered["usage_entries"] = [
                    normalize_usage_entry(usage).to_dict()
                    for usage in attempt["usage_entries"]
                ]
                attempts[sequence_id].append(rendered)
        return {
            "operation_id": self.operation_id,
            "operation_type": self.operation_type,
            "source_run_identity": _diagnostic_json_value(
                self.source_run_identity
            ),
            "source_run_label": self.source_run_label,
            "target_sequence_ids": list(self.target_sequence_ids),
            "sequence_statuses": dict(self.sequence_statuses),
            "sequence_attempts": attempts,
            "final_disposition": self.final_disposition,
            "committed_transaction_identity": (
                self.committed_transaction_identity
            ),
        }


_TARGETED_REGENERATION_TERMINAL_STATUSES = frozenset(
    {
        "REGENERATED",
        "REGENERATION_UNAVAILABLE",
        "REGENERATION_EXHAUSTED",
        "UNSATISFIABLE_BLUEPRINT",
        "CANCELLED",
    }
)
_TARGETED_REGENERATION_ATTEMPT_KEYS = frozenset(
    {
        "phase",
        "attempt",
        "disposition",
        "rationale",
        "planning_result",
        "validation_errors",
        "diagnostics",
        "usage_entries",
    }
)
_TARGETED_REGENERATION_ATTEMPT_PHASES = frozenset({"planner", "realization"})


def _validate_targeted_regeneration_disposition(
    *,
    sequence_statuses: Mapping[str, str],
    final_disposition: str,
    committed_transaction_identity: str | None,
) -> None:
    if any(
        status not in _TARGETED_REGENERATION_TERMINAL_STATUSES
        for status in sequence_statuses.values()
    ):
        raise ValueError("targeted regeneration sequence status is malformed")
    if type(final_disposition) is not str or final_disposition not in {
        "NO_COMMIT",
        "COMMITTED",
        "COMMITTED_PARTIAL_SUCCESS",
    }:
        raise ValueError("targeted regeneration final disposition is malformed")

    regenerated_count = sum(
        status == "REGENERATED" for status in sequence_statuses.values()
    )
    target_count = len(sequence_statuses)
    if final_disposition == "NO_COMMIT":
        valid = committed_transaction_identity is None
    elif final_disposition == "COMMITTED":
        valid = (
            committed_transaction_identity is not None
            and regenerated_count == target_count
        )
    else:
        valid = (
            committed_transaction_identity is not None
            and 0 < regenerated_count < target_count
        )
    if not valid:
        raise ValueError(
            "targeted regeneration final disposition contradicts transaction "
            "identity or sequence statuses"
        )


def _validate_targeted_regeneration_diagnostics_record(
    *,
    operation_id: Any,
    operation_type: Any,
    source_run_identity: Any,
    source_run_label: Any,
    target_sequence_ids: Any,
    sequence_statuses: Any,
    sequence_attempts: Any,
    final_disposition: Any,
    committed_transaction_identity: Any,
    canonical: bool,
) -> None:
    from env.gen_helpers.task_generation import _require_trusted_generation_usage

    _validate_targeted_regeneration_operation_id(operation_id)
    if type(operation_type) is not str or operation_type != "targeted_regeneration":
        raise ValueError(
            "targeted regeneration diagnostics operation type is malformed"
        )
    expected_mapping_type = MappingProxyType if canonical else dict
    if type(source_run_identity) is not expected_mapping_type:
        raise ValueError(
            "targeted regeneration source run identity is not canonical"
        )
    if canonical:
        _require_immutable_diagnostic_value(
            source_run_identity, label="source run identity"
        )
    else:
        _immutable_diagnostic_value(
            source_run_identity, label="source run identity"
        )
    expected_source_identity_keys = {
        "digest",
        *PERSISTED_GENERATION_IDENTITY_KEYS,
    }
    if set(source_run_identity) != expected_source_identity_keys:
        raise ValueError(
            "targeted regeneration source run identity has invalid schema"
        )
    source_digest = source_run_identity["digest"]
    if type(source_digest) is not str or not source_digest:
        raise ValueError(
            "targeted regeneration source run identity digest is malformed"
        )
    source_identity_payload = {
        key: source_run_identity[key]
        for key in PERSISTED_GENERATION_IDENTITY_KEYS
    }
    try:
        rebuilt_source_identity = build_generation_run_identity_key(
            source_identity_payload
        )
        supplied_payload_json = json.dumps(
            source_identity_payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "targeted regeneration source run identity payload is not canonical"
        ) from exc
    if supplied_payload_json != rebuilt_source_identity.canonical_json:
        raise ValueError(
            "targeted regeneration source run identity payload is not canonical"
        )
    if source_digest != rebuilt_source_identity.digest:
        raise ValueError(
            "targeted regeneration source run identity digest does not match payload"
        )
    if type(source_run_label) is not str or not source_run_label:
        raise ValueError("targeted regeneration source label is malformed")
    if (
        type(target_sequence_ids) is not tuple
        or not target_sequence_ids
        or any(type(item) is not str or not item for item in target_sequence_ids)
        or tuple(sorted(target_sequence_ids)) != target_sequence_ids
        or len(set(target_sequence_ids)) != len(target_sequence_ids)
    ):
        raise ValueError("targeted regeneration sequence IDs are malformed")
    target_ids = set(target_sequence_ids)
    if (
        type(sequence_statuses) is not expected_mapping_type
        or type(sequence_attempts) is not expected_mapping_type
        or set(sequence_statuses) != target_ids
        or set(sequence_attempts) != target_ids
        or any(
            type(status) is not str or not status
            for status in sequence_statuses.values()
        )
    ):
        raise ValueError("targeted regeneration sequence evidence is incomplete")
    if committed_transaction_identity is not None and (
        type(committed_transaction_identity) is not str
        or not committed_transaction_identity
    ):
        raise ValueError("targeted regeneration transaction identity is malformed")

    for sequence_id in target_sequence_ids:
        attempts = sequence_attempts[sequence_id]
        if type(attempts) is not tuple:
            raise ValueError("targeted regeneration attempts must be a tuple")
        for attempt in attempts:
            if (
                type(attempt) is not expected_mapping_type
                or set(attempt) != _TARGETED_REGENERATION_ATTEMPT_KEYS
            ):
                raise ValueError("targeted regeneration attempt is malformed")
            phase = attempt["phase"]
            attempt_number = attempt["attempt"]
            disposition = attempt["disposition"]
            rationale = attempt["rationale"]
            planning_result = attempt["planning_result"]
            validation_errors = attempt["validation_errors"]
            diagnostics = attempt["diagnostics"]
            usage_entries = attempt["usage_entries"]
            if (
                type(phase) is not str
                or phase not in _TARGETED_REGENERATION_ATTEMPT_PHASES
                or type(attempt_number) is not int
                or attempt_number <= 0
                or type(disposition) is not str
                or not disposition
                or type(rationale) is not str
                or (
                    planning_result is not None
                    and type(planning_result) is not expected_mapping_type
                )
                or type(validation_errors) is not tuple
                or any(type(error) is not str for error in validation_errors)
                or type(diagnostics) is not tuple
                or any(
                    type(diagnostic) is not expected_mapping_type
                    for diagnostic in diagnostics
                )
                or type(usage_entries) is not tuple
            ):
                raise ValueError("targeted regeneration attempt is malformed")
            for usage in usage_entries:
                _require_trusted_generation_usage(usage)
            for key, value in attempt.items():
                if type(key) is not str or not key:
                    raise ValueError("targeted regeneration attempt is malformed")
                if key == "usage_entries":
                    continue
                if canonical:
                    _require_immutable_diagnostic_value(value, label="attempt")
                else:
                    _immutable_diagnostic_value(value, label="attempt")

    _validate_targeted_regeneration_disposition(
        sequence_statuses=sequence_statuses,
        final_disposition=final_disposition,
        committed_transaction_identity=committed_transaction_identity,
    )


def _new_targeted_regeneration_diagnostics(
    *,
    operation_id: str,
    source_run_identity: Mapping[str, Any],
    source_run_label: str,
    target_sequence_ids: tuple[str, ...],
    sequence_statuses: Mapping[str, str],
    sequence_attempts: Mapping[str, tuple[Mapping[str, Any], ...]],
    final_disposition: str,
    committed_transaction_identity: str | None,
) -> TargetedRegenerationDiagnostics:
    diagnostics = object.__new__(TargetedRegenerationDiagnostics)
    object.__setattr__(diagnostics, "operation_id", operation_id)
    object.__setattr__(diagnostics, "operation_type", "targeted_regeneration")
    object.__setattr__(diagnostics, "source_run_identity", source_run_identity)
    object.__setattr__(diagnostics, "source_run_label", source_run_label)
    object.__setattr__(diagnostics, "target_sequence_ids", target_sequence_ids)
    object.__setattr__(diagnostics, "sequence_statuses", sequence_statuses)
    object.__setattr__(diagnostics, "sequence_attempts", sequence_attempts)
    object.__setattr__(diagnostics, "final_disposition", final_disposition)
    object.__setattr__(
        diagnostics,
        "committed_transaction_identity",
        committed_transaction_identity,
    )
    object.__setattr__(
        diagnostics,
        "_trusted_seal",
        _TARGETED_REGENERATION_DIAGNOSTICS_SEAL,
    )
    diagnostics.__post_init__()
    return diagnostics


def build_targeted_regeneration_diagnostics(
    *,
    operation_id: str,
    source_run_identity: dict[str, Any],
    source_run_label: str,
    target_sequence_ids: tuple[str, ...],
    sequence_statuses: dict[str, str],
    sequence_attempts: dict[str, tuple[dict[str, Any], ...]],
    final_disposition: str,
    committed_transaction_identity: str | None = None,
) -> TargetedRegenerationDiagnostics:
    """Seal one source-run row without rereading provider-owned usage objects."""
    from env.gen_helpers.task_generation import _require_trusted_generation_usage

    _validate_targeted_regeneration_diagnostics_record(
        operation_id=operation_id,
        operation_type="targeted_regeneration",
        source_run_identity=source_run_identity,
        source_run_label=source_run_label,
        target_sequence_ids=target_sequence_ids,
        sequence_statuses=sequence_statuses,
        sequence_attempts=sequence_attempts,
        final_disposition=final_disposition,
        committed_transaction_identity=committed_transaction_identity,
        canonical=False,
    )

    canonical_attempts: dict[str, tuple[Mapping[str, Any], ...]] = {}
    for sequence_id in target_sequence_ids:
        raw_attempts = sequence_attempts[sequence_id]
        attempts: list[Mapping[str, Any]] = []
        for raw_attempt in raw_attempts:
            raw_usage = raw_attempt.get("usage_entries", ())
            usage_entries = tuple(
                _require_trusted_generation_usage(usage) for usage in raw_usage
            )
            canonical_attempt = {
                key: _immutable_diagnostic_value(value, label="attempt")
                for key, value in raw_attempt.items()
                if key != "usage_entries"
            }
            canonical_attempt["usage_entries"] = usage_entries
            attempts.append(MappingProxyType(canonical_attempt))
        canonical_attempts[sequence_id] = tuple(attempts)

    return _new_targeted_regeneration_diagnostics(
        operation_id=operation_id,
        source_run_identity=_immutable_diagnostic_value(
            source_run_identity, label="source run identity"
        ),
        source_run_label=source_run_label,
        target_sequence_ids=target_sequence_ids,
        sequence_statuses=MappingProxyType(dict(sequence_statuses)),
        sequence_attempts=MappingProxyType(canonical_attempts),
        final_disposition=final_disposition,
        committed_transaction_identity=committed_transaction_identity,
    )


def write_targeted_regeneration_diagnostics(
    diagnostics_dir: str | Path,
    diagnostics: TargetedRegenerationDiagnostics,
) -> str:
    """Publish one immutable operation/source diagnostic record exactly once."""
    from env.misc_helpers.data_read_and_write import write_fsynced_bytes

    if type(diagnostics) is not TargetedRegenerationDiagnostics:
        raise ValueError("targeted regeneration diagnostics are untrusted")
    diagnostics._require_trusted()
    _validate_targeted_regeneration_operation_id(diagnostics.operation_id)
    source_hash = hashlib.sha256(
        json.dumps(
            _diagnostic_json_value(diagnostics.source_run_identity),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]
    payload = json.dumps(
        diagnostics.to_dict(), indent=2, ensure_ascii=False
    ).encode("utf-8")
    output_dir = (
        Path(diagnostics_dir)
        / "targeted_regeneration"
        / "diagnostics"
        / diagnostics.operation_id
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{source_hash}.json"
    write_fsynced_bytes(
        output_path,
        payload,
        exclusive=True,
    )
    return str(output_path)


@dataclass
class GenerationDiagnosticsContext:
    timestamp: str
    diagnostics_identity: str
    logger: logging.Logger
    log_path: str
    transform_log_path: str
    metrics_path: str
    provider: Any
    args_dict: dict[str, Any]
    progress_job_id: str


def int_to_hex_counter(value: int, max_value: int) -> str:
    """Convert int to zero-padded hex string based on max counter value."""
    width = len(f"{max_value:X}")
    return f"{value:0{width}X}"


def _emit_pipeline_status(message: str, logger: logging.Logger, print_pipeline: bool) -> None:
    logger.info(message)
    if print_pipeline:
        tqdm.write(message)


def _format_pipeline_prefix(label: str, message: str) -> str:
    return f"[{label}] {message}"


def _format_step_span(start_idx: int, end_idx: int) -> str:
    start_1based = start_idx + 1
    end_1based = end_idx + 1
    if start_1based == end_1based:
        return str(start_1based)
    return ",".join(str(i) for i in range(start_1based, end_1based + 1))


def _get_generation_print_labels() -> list[str]:
    list_print_label = [
        f"{RED}Failed{RESET} generation:",
        f"{GREEN}Succeeded{RESET} generation:",
        f"Generated post-generation information:",
    ]
    return get_equal_length_strs(list_print_label)


def _build_generation_run_id(domain: str, timestamp: str) -> str:
    return f"{domain}-{timestamp}-{uuid.uuid4().hex[:8]}"


def build_generation_args_snapshot(
    args: Any,
    hidden_arg_keys: list[str],
    sensitive_information: list[str],
) -> dict[str, Any]:
    excluded_keys = set(hidden_arg_keys) | set(sensitive_information) | set(GENERATION_RUNTIME_ARG_KEYS)
    return {
        key: copy.deepcopy(value)
        for key, value in vars(args).items()
        if key not in excluded_keys
    }


def resolve_generation_diagnostics_identity(
    args: Any,
    parser: ArgumentParser,
    encoded_arg_keys: list[str],
    hidden_arg_keys: list[str],
    exposed_arg_keys: list[str],
) -> str:
    del parser, encoded_arg_keys, hidden_arg_keys, exposed_arg_keys
    identity = build_generation_run_identity_key(args)
    return (
        f"{args.domain}_{args.num_tasks_in_single_sequence}_{args.num_sequences}_"
        f"{identity.digest}"
    )


def build_generation_log_prefix(args: Any, diagnostics_identity: str, timestamp: str) -> str:
    exposed_prefix = f"{args.domain}_{args.num_tasks_in_single_sequence}_{args.num_sequences}_"
    encoding = diagnostics_identity.removeprefix(exposed_prefix)
    return (
        f"geneartaion_{args.domain}_{args.num_tasks_in_single_sequence}_"
        f"{args.num_sequences}_{timestamp}_{encoding}"
    )


def setup_generation_diagnostics(
    *,
    args: Any,
    parser: ArgumentParser,
    encoded_arg_keys: list[str],
    hidden_arg_keys: list[str],
    exposed_arg_keys: list[str],
    sensitive_information: list[str],
    option_checker: OptionChecker,
    print_pipeline: bool,
    init_color: Callable[..., Any],
    setup_logger_func: Callable[..., tuple[logging.Logger, str | None]] = setup_logger,
    set_logger_func: Callable[[logging.Logger | None], Any] = set_logger,
    set_transform_logger_func: Callable[[logging.Logger | None], Any] = set_transform_logger,
    setup_provider_meter_metrics_func: Callable[..., tuple[Any, Any, Any, str]] = setup_provider_meter_metrics,
    set_provider_meter_metrics_func: Callable[[Any, Any, Any], None] = set_provider_meter_metrics,
) -> GenerationDiagnosticsContext:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    diagnostics_identity = resolve_generation_diagnostics_identity(
        args,
        parser,
        encoded_arg_keys,
        hidden_arg_keys,
        exposed_arg_keys,
    )
    init_color(autoreset=True, convert=True)
    logs_path = os.path.join(args.diagnostics_dir, args.logs_dir)
    logger, log_path = setup_logger_func(
        logs_path,
        prefix=build_generation_log_prefix(args, diagnostics_identity, timestamp),
        timestamp=timestamp,
        include_timestamp=False,
        cleanup_prefix=(f"geneartaion_{args.domain}_", f"generation_{args.domain}_"),
        console_print=option_checker.check_option(0),
    )
    set_logger_func(logger)

    generation_transforms_path = os.path.join(args.diagnostics_dir, "generation_transforms")
    transform_logger, transform_log_path = setup_logger_func(
        generation_transforms_path,
        prefix=f"generation_transforms_{diagnostics_identity}",
        timestamp=timestamp,
        include_timestamp=False,
        cleanup_prefix=f"generation_transforms_{args.domain}_",
        console_print=False,
    )
    set_transform_logger_func(transform_logger)
    if not option_checker.check_option(0) and option_checker.check_option(1):
        print(f"Logs written to \u2192 {log_path}.")

    metrics_directory = os.path.join(args.diagnostics_dir, args.metrics_dir)
    exporter_kwargs = {
        "metrics_directory": metrics_directory,
        "metrics_filename_prefix": f"generation_{diagnostics_identity}",
        "timestamp": timestamp,
        "include_timestamp": False,
    }
    provider, meter, metrics, metrics_path = setup_provider_meter_metrics_func("generation_handler", exporter_kwargs)
    set_provider_meter_metrics_func(provider, meter, metrics)
    metric_path_message = f"Metrics written to \u2192 {metrics_path}."
    logger.info(metric_path_message)
    if not option_checker.check_option(0) and option_checker.check_option(1):
        print(metric_path_message)

    logger.info(get_title_str("Generation started."))
    logger.info(f"Generation transform log path: {transform_log_path}")
    args_dict = build_generation_args_snapshot(args, hidden_arg_keys, sensitive_information)
    logger.info(f"These are the arguments passed in:\n{get_dict_str(args_dict)}")

    progress_job_id = generation_progress_job_id(args)
    return GenerationDiagnosticsContext(
        timestamp=timestamp,
        diagnostics_identity=diagnostics_identity,
        logger=logger,
        log_path=cast(str, log_path),
        transform_log_path=cast(str, transform_log_path),
        metrics_path=metrics_path,
        provider=provider,
        args_dict=args_dict,
        progress_job_id=progress_job_id,
    )
