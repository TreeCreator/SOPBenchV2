"""Fail-closed reconstruction of authoritative targeted-regeneration inputs."""

from __future__ import annotations

import asyncio
import copy
import functools
import inspect
import json
import threading
import types
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

if TYPE_CHECKING:
    from env.generation_planned import (
        OrdinaryGenerationCheckpoint,
        OrdinaryGenerationRetryDirective,
        OrdinaryInitialStateEscalationEvidence,
    )

from env.gen_helpers.generation_diagnostics import int_to_hex_counter
from env.gen_helpers.generation_run_index import (
    GenerationRunIdentityKey,
    build_generation_run_identity_key,
)
from env.gen_helpers.planner.guidance.common import GENERIC_PLANNER_CONFIG
from env.gen_helpers.planner.service import DOMAIN_PLANNER_ADAPTERS
from env.gen_helpers.planner.types import PlannerEvidencePacket, PlannerRequirements
from env.gen_helpers.planner.types import (
    BlueprintAdmissibilityDecision,
    SequencePlanningResult,
)
from env.gen_helpers.planner.validator import validate_sequence_planning_result
from env.gen_helpers.planning.evidence import build_planner_evidence_packet
from env.gen_helpers.generation_outputs import (
    build_repaired_task_sequence_additional_info,
    build_task_sequence_data,
)
from env.gen_helpers.generation_repair import (
    GenerationRunRepairResult,
    RepairClassification,
    build_repair_outcome_metadata,
    validate_repaired_task_info_replay_evidence_schema,
)
from env.gen_helpers.generation_persistence import (
    CompletePairValidationRejected,
    CompleteValidationDecision,
    build_repaired_generation_pair_view,
    canonical_persisted_json_value,
    persist_repaired_generation_pair_snapshot_with_result,
)
from env.gen_helpers.sequence_identity import (
    canonical_atomic_result,
    canonical_dependency_identity,
    canonical_hconstr_key,
    canonicalize_sequence_identity,
    decode_constraint_result_vectors,
    reconstruct_frozen_constraint_assignments,
    reconstruct_paired_sequence_identity,
)
from env.gen_helpers.sequence_filter.base import (
    SequenceFilterVerifier,
    TaskSequenceFilter,
)
from env.helpers.types import Dep, HConstr
from env.misc_helpers.logs_and_metrics import get_logger
from env.variables import GEN_KEYS


ReconstructionStatus = Literal[
    "READY", "REGENERATION_UNAVAILABLE", "ORDINARY_CONTINUATION"
]
PreflightStatus = Literal["READY", "REGENERATION_UNAVAILABLE"]
RegenerationStatus = Literal[
    "REGENERATED",
    "REGENERATION_UNAVAILABLE",
    "REGENERATION_EXHAUSTED",
    "UNSATISFIABLE_BLUEPRINT",
    "CANCELLED",
]
_TERMINAL_REGENERATION_STATUSES = frozenset(
    {
        "REGENERATED",
        "REGENERATION_UNAVAILABLE",
        "REGENERATION_EXHAUSTED",
        "UNSATISFIABLE_BLUEPRINT",
        "CANCELLED",
    }
)


def _log_targeted_decision(
    *,
    phase: str,
    attempt: int,
    decision: str,
    reason: str = "",
    artifact: Mapping[str, Any] | None = None,
) -> None:
    artifact_section = ""
    if artifact is not None:
        artifact_section = "\nartifact:\n" + json.dumps(
            artifact,
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
        )
    get_logger().info(
        "TARGETED REGENERATION DECISION\n"
        f"phase: {phase}\n"
        f"attempt: {attempt}\n"
        f"decision: {decision}\n"
        f"reason: {reason}"
        f"{artifact_section}"
    )


def _complete_validation_artifact_summary(
    value: Any,
) -> dict[str, Any] | None:
    from env.gen_helpers.generation_dry_run import GenerationValidationPlan

    if type(value) is not CompleteValidationDecision:
        return None
    plan = value.artifact
    if type(plan) is not GenerationValidationPlan:
        return None
    return canonical_persisted_json_value(
        {
            "run_issues": [issue.to_dict() for issue in plan.run_issues],
            "sequence_results": dict(plan.sequence_results),
            "sequence_errors": dict(plan.sequence_errors),
            "sequence_diagnostics": copy.deepcopy(
                plan.sequence_diagnostics
            ),
        }
    )
_PLANNER_CONFIRMATION_REQUIREMENT = (
    "Perform an independent contradiction review of the prior rejection. "
    "Do not repeat it unless the frozen blueprint has an inherent "
    "contradiction that no generated database, dependency parameter, or "
    "user-known value can repair."
)


def _deep_freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {copy.deepcopy(key): _deep_freeze(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_deep_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(_deep_freeze(item) for item in value)
    return copy.deepcopy(value)


def _deep_thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {copy.deepcopy(key): _deep_thaw(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_deep_thaw(item) for item in value]
    return copy.deepcopy(value)


def _semantic_fingerprint(
    value: Any,
    _active: set[int] | None = None,
) -> Any:
    if value is None or type(value) in {bool, int, float, str}:
        return value
    if isinstance(value, types.CodeType):
        return (
            "code",
            value.co_code.hex(),
            _semantic_fingerprint(value.co_consts, _active),
            value.co_names,
            value.co_varnames,
            value.co_freevars,
            value.co_cellvars,
        )
    active = _active if _active is not None else set()
    identity = id(value)
    if identity in active:
        return (
            "recursive",
            type(value).__module__,
            type(value).__qualname__,
        )
    active.add(identity)
    try:
        if isinstance(value, types.ModuleType):
            return ("module", value.__name__)
        if isinstance(value, (staticmethod, classmethod)):
            return (
                type(value).__name__,
                _semantic_fingerprint(value.__func__, active),
            )
        if isinstance(value, property):
            return (
                "property",
                _semantic_fingerprint(value.fget, active),
                _semantic_fingerprint(value.fset, active),
                _semantic_fingerprint(value.fdel, active),
            )
        if isinstance(value, type):
            class_state = {
                name: item
                for name, item in vars(value).items()
                if name
                not in {
                    "__dict__",
                    "__doc__",
                    "__module__",
                    "__weakref__",
                }
            }
            return (
                "class",
                value.__module__,
                value.__qualname__,
                _semantic_fingerprint(class_state, active),
            )
        if isinstance(value, Mapping):
            return tuple(
                sorted(
                    [
                        (
                            _semantic_fingerprint(key, active),
                            _semantic_fingerprint(item, active),
                        )
                        for key, item in value.items()
                    ],
                    key=repr,
                )
            )
        if isinstance(value, (list, tuple)):
            return tuple(
                _semantic_fingerprint(item, active) for item in value
            )
        if isinstance(value, (set, frozenset)):
            return tuple(
                sorted(
                    (
                        _semantic_fingerprint(item, active)
                        for item in value
                    ),
                    key=repr,
                )
            )
        if isinstance(value, functools.partial):
            return (
                "partial",
                _semantic_fingerprint(value.func, active),
                _semantic_fingerprint(value.args, active),
                _semantic_fingerprint(value.keywords or {}, active),
            )
        function = getattr(value, "__func__", value)
        code = getattr(function, "__code__", None)
        if code is not None or isinstance(value, types.MethodType):
            closure = getattr(function, "__closure__", None) or ()
            closure_values: list[Any] = []
            for cell in closure:
                try:
                    closure_value = cell.cell_contents
                except ValueError:
                    closure_value = ("empty_cell",)
                closure_values.append(
                    _semantic_fingerprint(closure_value, active)
                )
            bound_self = getattr(value, "__self__", None)
            function_globals = getattr(function, "__globals__", None)
            referenced_globals = (
                {
                    name: function_globals[name]
                    for name in code.co_names
                    if name in function_globals
                }
                if code is not None and isinstance(function_globals, dict)
                else {}
            )
            return (
                "function",
                getattr(function, "__module__", type(function).__module__),
                getattr(function, "__qualname__", type(function).__qualname__),
                _semantic_fingerprint(code, active),
                _semantic_fingerprint(
                    getattr(function, "__defaults__", None), active
                ),
                _semantic_fingerprint(
                    getattr(function, "__kwdefaults__", None), active
                ),
                tuple(closure_values),
                _semantic_fingerprint(referenced_globals, active),
                (
                    None
                    if bound_self is None
                    else _semantic_fingerprint(bound_self, active)
                ),
            )
        state = getattr(value, "__dict__", None)
        if isinstance(state, dict):
            if type(value) is SequenceFilterVerifier:
                state = {
                    name: item
                    for name, item in state.items()
                    if name
                    not in {
                        "last_failed_filters",
                        "last_failed_prompts",
                        "last_failure_details",
                    }
                }
            return (
                "callable_object" if callable(value) else "object",
                _semantic_fingerprint(type(value), active),
                _semantic_fingerprint(state, active),
            )
        return ("type", type(value).__module__, type(value).__qualname__)
    finally:
        active.remove(identity)


def _sequence_filter_assertion(
    sequence_filter: Any,
    blueprint: "FrozenSequenceBlueprint",
) -> tuple[list[str], Any, tuple[Any, ...]]:
    result = sequence_filter.filter_task_sequence(
        list(blueprint.actions),
        [dict(step) for step in blueprint.constraint_assignments],
        [int(value) for value in blueprint.expected_successes],
        list(blueprint.constraint_action_labels),
    )
    if not isinstance(result, tuple) or len(result) != 4:
        raise ValueError("sequence filter returned a malformed assertion")
    valid, guidance, verifier, failed_filters = result
    if type(valid) is not bool:
        raise ValueError("sequence filter returned malformed validity")
    if not isinstance(guidance, list) or any(type(item) is not str for item in guidance):
        raise ValueError("sequence filter returned malformed guidance")
    if not isinstance(failed_filters, list) or any(
        type(item) is not str for item in failed_filters
    ):
        raise ValueError("sequence filter returned malformed failures")
    fingerprint = (
        valid,
        tuple(guidance),
        tuple(failed_filters),
        _semantic_fingerprint(sequence_filter.filter_task_sequence),
        _semantic_fingerprint(verifier),
    )
    if not valid:
        details = ", ".join(failed_filters)
        raise ValueError(
            "frozen sequence filter assertion failed"
            + (f": {details}" if details else "")
        )
    return list(guidance), verifier, fingerprint


class _SemanticCallableGuard:
    def __init__(self, delegate: Any) -> None:
        self._delegate = delegate
        self._fingerprint = _semantic_fingerprint(delegate)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if _semantic_fingerprint(self._delegate) != self._fingerprint:
            raise ValueError("sequence-filter verifier semantics changed during realization")
        result = self._delegate(*args, **kwargs)
        if _semantic_fingerprint(self._delegate) != self._fingerprint:
            raise ValueError("sequence-filter verifier semantics changed during realization")
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)


class _SemanticSequenceFilterGuard(TaskSequenceFilter):
    def __init__(self, delegate: Any) -> None:
        self._delegate = delegate
        self._method_fingerprint = _semantic_fingerprint(
            delegate.filter_task_sequence
        )

    def filter_task_sequence(self, *args: Any, **kwargs: Any) -> Any:
        if (
            _semantic_fingerprint(self._delegate.filter_task_sequence)
            != self._method_fingerprint
        ):
            raise ValueError("sequence-filter semantics changed during realization")
        result = self._delegate.filter_task_sequence(*args, **kwargs)
        if (
            _semantic_fingerprint(self._delegate.filter_task_sequence)
            != self._method_fingerprint
        ):
            raise ValueError("sequence-filter semantics changed during realization")
        if isinstance(result, tuple) and len(result) == 4 and result[2] is not None:
            result = (result[0], result[1], _SemanticCallableGuard(result[2]), result[3])
        return result

    @property
    def list_filter_sequence(self) -> list[Callable]:
        return self._delegate.list_filter_sequence

    @property
    def list_filter_single(self) -> list[Callable]:
        return self._delegate.list_filter_single

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)


@dataclass(frozen=True)
class FrozenSequenceBlueprint:
    sequence_id: str
    sequence_seed: int | str
    actions: tuple[str, ...]
    action_parameters: Mapping[str, tuple[str, ...]]
    original_dependencies: Mapping[str, Dep]
    expanded_dependencies: Mapping[str, Dep]
    enriched_dependencies: Mapping[str, Dep]
    expected_successes: tuple[bool, ...]
    constraint_action_labels: tuple[int, ...]
    constraint_assignments: tuple[
        tuple[tuple[HConstr, int], ...], ...
    ]
    generation_type: str
    run_args: Mapping[str, Any]
    sequence_identity: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.sequence_id, str) or not self.sequence_id:
            raise ValueError("frozen blueprint requires a sequence ID")
        if not (
            type(self.sequence_seed) is int
            or (type(self.sequence_seed) is str and bool(self.sequence_seed))
        ):
            raise ValueError(
                "frozen blueprint seq_seed must be a nonempty string or integer"
            )

        if not isinstance(self.actions, (list, tuple)) or not self.actions:
            raise ValueError("frozen blueprint actions must be nonempty")
        actions = tuple(copy.deepcopy(action) for action in self.actions)
        if any(type(action) is not str or not action for action in actions):
            raise ValueError("frozen blueprint actions must be nonempty strings")

        if not isinstance(self.expected_successes, (list, tuple)) or any(
            type(value) is not bool for value in self.expected_successes
        ):
            raise ValueError("frozen blueprint expected labels must be booleans")
        expected_successes = tuple(self.expected_successes)
        if not isinstance(self.constraint_action_labels, (list, tuple)) or any(
            type(value) is not int or value not in {-1, 0, 1}
            for value in self.constraint_action_labels
        ):
            raise ValueError(
                "frozen blueprint constraint-action labels must be -1, 0, or 1"
            )
        constraint_action_labels = tuple(self.constraint_action_labels)

        raw_sequence_identity = _require_blueprint_mapping(
            self.sequence_identity, label="sequence identity"
        )
        if set(raw_sequence_identity) != {
            "key",
            "step_keys",
            "constraint_results",
        }:
            raise ValueError("frozen blueprint sequence identity has invalid schema")
        canonical_identity = canonicalize_sequence_identity(raw_sequence_identity)
        identity_steps = canonical_identity["step_keys"]
        identity_actions = tuple(step[0] for step in identity_steps)
        identity_results = tuple(bool(step[2]) for step in identity_steps)
        canonical_assignments = reconstruct_frozen_constraint_assignments(
            canonical_identity
        )
        supplied_assignments = _canonicalize_constraint_assignments(
            self.constraint_assignments
        )
        if not (
            len(actions)
            == len(expected_successes)
            == len(constraint_action_labels)
            == len(supplied_assignments)
        ):
            raise ValueError("frozen blueprint step data lengths disagree")
        if identity_actions != actions or identity_results != expected_successes:
            raise ValueError(
                "frozen blueprint sequence identity disagrees with step authority"
            )
        if tuple(map(dict, supplied_assignments)) != tuple(
            map(dict, canonical_assignments)
        ):
            raise ValueError(
                "frozen blueprint constraint assignments disagree with identity"
            )
        supplied_assignments = canonical_assignments

        raw_action_parameters = _require_blueprint_mapping(
            self.action_parameters, label="action parameters"
        )
        normalized_action_parameters: dict[str, tuple[str, ...]] = {}
        for action, parameters in raw_action_parameters.items():
            if type(action) is not str or not action:
                raise ValueError("frozen blueprint action-parameter key is invalid")
            if not isinstance(parameters, (list, tuple, set, frozenset)) or any(
                type(parameter) is not str or not parameter
                for parameter in parameters
            ):
                raise ValueError(
                    "frozen blueprint action parameters must be string collections"
                )
            normalized = tuple(sorted(parameters))
            if len(normalized) != len(set(normalized)):
                raise ValueError("frozen blueprint action parameters contain duplicates")
            normalized_action_parameters[action] = normalized

        dependency_mappings: dict[str, dict[str, Any]] = {}
        for label, raw_mapping in (
            ("original dependencies", self.original_dependencies),
            ("expanded dependencies", self.expanded_dependencies),
            ("enriched dependencies", self.enriched_dependencies),
        ):
            dependency_mapping = _require_blueprint_mapping(
                raw_mapping, label=label
            )
            for action, dependency in dependency_mapping.items():
                if type(action) is not str or not action:
                    raise ValueError(f"frozen blueprint {label} key is invalid")
                canonical_dependency_identity(dependency)
            dependency_mappings[label] = dependency_mapping

        authoritative_keys = set(dependency_mappings["original dependencies"])
        if not authoritative_keys or any(
            set(mapping) != authoritative_keys
            for mapping in dependency_mappings.values()
        ):
            raise ValueError("frozen blueprint dependency mapping keys disagree")
        if set(normalized_action_parameters) != authoritative_keys:
            raise ValueError(
                "frozen blueprint action-parameter keys disagree with dependencies"
            )
        if not set(actions).issubset(authoritative_keys):
            raise ValueError("frozen blueprint action lacks dependency authority")
        enriched_dependencies = dependency_mappings["enriched dependencies"]
        for index, action in enumerate(actions):
            if canonical_dependency_identity(enriched_dependencies[action]) != (
                identity_steps[index][1]
            ):
                raise ValueError(
                    "frozen blueprint enriched dependency disagrees with identity"
                )

        run_identity = build_generation_run_identity_key(self.run_args)
        canonical_run_args = run_identity.payload
        if (
            self.generation_type != "future_aware"
            or canonical_run_args["generation_type"] != "future_aware"
        ):
            raise ValueError(
                "frozen blueprint requires matching future_aware run authority"
            )
        expected_action_count = canonical_run_args["num_tasks_in_single_sequence"]
        if len(actions) != expected_action_count:
            raise ValueError(
                "frozen blueprint action count disagrees with canonical run authority: "
                f"expected {expected_action_count}, got {len(actions)}"
            )
        num_sequences = canonical_run_args["num_sequences"]
        canonical_sequence_ids = {
            int_to_hex_counter(index, num_sequences)
            for index in range(num_sequences)
        }
        if self.sequence_id not in canonical_sequence_ids:
            raise ValueError(
                "frozen blueprint sequence ID is not a canonical sequence ID for "
                f"the run: {self.sequence_id!r}"
            )

        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "expected_successes", expected_successes)
        object.__setattr__(
            self, "constraint_action_labels", constraint_action_labels
        )
        object.__setattr__(self, "constraint_assignments", supplied_assignments)
        object.__setattr__(
            self, "action_parameters", _deep_freeze(normalized_action_parameters)
        )
        object.__setattr__(
            self,
            "original_dependencies",
            _deep_freeze(dependency_mappings["original dependencies"]),
        )
        object.__setattr__(
            self,
            "expanded_dependencies",
            _deep_freeze(dependency_mappings["expanded dependencies"]),
        )
        object.__setattr__(
            self,
            "enriched_dependencies",
            _deep_freeze(enriched_dependencies),
        )
        object.__setattr__(self, "run_args", _deep_freeze(canonical_run_args))
        object.__setattr__(
            self, "sequence_identity", _deep_freeze(canonical_identity)
        )


def _require_blueprint_mapping(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"frozen blueprint {label} must be a mapping")
    return _deep_thaw(value)


def _canonicalize_constraint_assignments(
    value: Any,
) -> tuple[tuple[tuple[HConstr, int], ...], ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError("frozen blueprint constraint assignments must be step data")
    canonical_steps: list[tuple[tuple[HConstr, int], ...]] = []
    for raw_step in value:
        if not isinstance(raw_step, (list, tuple)):
            raise ValueError("frozen blueprint constraint assignment step is invalid")
        canonical_step: dict[HConstr, int] = {}
        for raw_assignment in raw_step:
            if not isinstance(raw_assignment, (list, tuple)) or len(raw_assignment) != 2:
                raise ValueError("frozen blueprint constraint assignment is invalid")
            key = canonical_hconstr_key(raw_assignment[0])
            if key in canonical_step:
                raise ValueError(
                    "frozen blueprint constraint assignment contains duplicates"
                )
            canonical_step[key] = canonical_atomic_result(raw_assignment[1])
        canonical_steps.append(
            tuple(sorted(canonical_step.items(), key=lambda item: repr(item[0])))
        )
    return tuple(canonical_steps)


def _validated_blueprint_copy(
    blueprint: FrozenSequenceBlueprint,
) -> FrozenSequenceBlueprint:
    if not isinstance(blueprint, FrozenSequenceBlueprint):
        raise TypeError("READY reconstruction requires a frozen blueprint")
    return FrozenSequenceBlueprint(
        sequence_id=blueprint.sequence_id,
        sequence_seed=blueprint.sequence_seed,
        actions=blueprint.actions,
        action_parameters=blueprint.action_parameters,
        original_dependencies=blueprint.original_dependencies,
        expanded_dependencies=blueprint.expanded_dependencies,
        enriched_dependencies=blueprint.enriched_dependencies,
        expected_successes=blueprint.expected_successes,
        constraint_action_labels=blueprint.constraint_action_labels,
        constraint_assignments=blueprint.constraint_assignments,
        generation_type=blueprint.generation_type,
        run_args=blueprint.run_args,
        sequence_identity=blueprint.sequence_identity,
    )


def _blueprint_source_run_identity(
    blueprint: FrozenSequenceBlueprint,
) -> GenerationRunIdentityKey:
    if not isinstance(blueprint, FrozenSequenceBlueprint):
        raise TypeError("READY reconstruction requires a frozen blueprint")
    if not isinstance(blueprint.sequence_id, str) or not blueprint.sequence_id:
        raise ValueError("READY blueprint requires a sequence ID")
    run_identity = build_generation_run_identity_key(blueprint.run_args)
    if blueprint.generation_type != run_identity.payload["generation_type"]:
        raise ValueError("READY blueprint generation type disagrees with run authority")
    return run_identity


_RECONSTRUCTION_SEAL = object()


@dataclass(frozen=True, init=False)
class FrozenBlueprintReconstruction:
    status: ReconstructionStatus
    blueprint: FrozenSequenceBlueprint | None
    _planner_requirements_snapshot: Mapping[str, Any] | None
    _planner_evidence_snapshot: Mapping[str, Any] | None
    reason: str
    _trusted_seal: object = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        self._require_trusted()
        if self.status not in {
            "READY",
            "REGENERATION_UNAVAILABLE",
            "ORDINARY_CONTINUATION",
        }:
            raise ValueError(f"invalid reconstruction status: {self.status!r}")
        if not isinstance(self.reason, str):
            raise TypeError("reconstruction reason must be a string")
        if self.status == "READY":
            if self.blueprint is None:
                raise ValueError("READY reconstruction requires a frozen blueprint")
            blueprint = _validated_blueprint_copy(self.blueprint)
            object.__setattr__(self, "blueprint", blueprint)
            _blueprint_source_run_identity(blueprint)
            if self._planner_requirements_snapshot is None:
                raise ValueError("READY reconstruction requires planner requirements")
            if self._planner_evidence_snapshot is None:
                raise ValueError("READY reconstruction requires planner evidence")
            requirements = PlannerRequirements.model_validate(
                _deep_thaw(self._planner_requirements_snapshot)
            )
            evidence = PlannerEvidencePacket.model_validate(
                _deep_thaw(self._planner_evidence_snapshot)
            )
            object.__setattr__(
                self,
                "_planner_requirements_snapshot",
                _deep_freeze(requirements.model_dump(mode="python")),
            )
            object.__setattr__(
                self,
                "_planner_evidence_snapshot",
                _deep_freeze(evidence.model_dump(mode="python")),
            )
        elif (
            self.blueprint is not None
            or self._planner_requirements_snapshot is not None
            or self._planner_evidence_snapshot is not None
        ):
            raise ValueError(
                f"{self.status} reconstruction cannot carry released inputs"
            )

    def _require_trusted(self) -> None:
        if getattr(self, "_trusted_seal", None) is not _RECONSTRUCTION_SEAL:
            raise ValueError(
                "reconstruction was not created by the trusted authority boundary"
            )

    @property
    def planner_requirements(self) -> PlannerRequirements | None:
        self._require_trusted()
        if self._planner_requirements_snapshot is None:
            return None
        return PlannerRequirements.model_validate(
            _deep_thaw(self._planner_requirements_snapshot)
        )

    @property
    def planner_evidence(self) -> PlannerEvidencePacket | None:
        self._require_trusted()
        if self._planner_evidence_snapshot is None:
            return None
        return PlannerEvidencePacket.model_validate(
            _deep_thaw(self._planner_evidence_snapshot)
        )

    def planner_inputs(self) -> tuple[PlannerRequirements, PlannerEvidencePacket]:
        requirements = self.planner_requirements
        evidence = self.planner_evidence
        if requirements is None or evidence is None:
            raise ValueError("reconstruction has no validated planner inputs")
        return requirements, evidence


def _new_reconstruction(
    *,
    status: ReconstructionStatus,
    blueprint: FrozenSequenceBlueprint | None = None,
    planner_requirements_snapshot: Mapping[str, Any] | None = None,
    planner_evidence_snapshot: Mapping[str, Any] | None = None,
    reason: str = "",
) -> FrozenBlueprintReconstruction:
    reconstruction = object.__new__(FrozenBlueprintReconstruction)
    object.__setattr__(reconstruction, "status", status)
    object.__setattr__(reconstruction, "blueprint", blueprint)
    object.__setattr__(
        reconstruction,
        "_planner_requirements_snapshot",
        planner_requirements_snapshot,
    )
    object.__setattr__(
        reconstruction,
        "_planner_evidence_snapshot",
        planner_evidence_snapshot,
    )
    object.__setattr__(reconstruction, "reason", reason)
    object.__setattr__(reconstruction, "_trusted_seal", _RECONSTRUCTION_SEAL)
    reconstruction.__post_init__()
    return reconstruction


def _ready_reconstruction(
    *,
    blueprint: FrozenSequenceBlueprint,
    planner_requirements: PlannerRequirements,
    planner_evidence: PlannerEvidencePacket,
) -> FrozenBlueprintReconstruction:
    return _new_reconstruction(
        status="READY",
        blueprint=blueprint,
        planner_requirements_snapshot=_deep_freeze(
            planner_requirements.model_dump(mode="python")
        ),
        planner_evidence_snapshot=_deep_freeze(
            planner_evidence.model_dump(mode="python")
        ),
    )


def _unavailable_reconstruction(reason: str) -> FrozenBlueprintReconstruction:
    return _new_reconstruction(status="REGENERATION_UNAVAILABLE", reason=reason)


def _ordinary_continuation_reconstruction() -> FrozenBlueprintReconstruction:
    return _new_reconstruction(status="ORDINARY_CONTINUATION")


@dataclass(frozen=True)
class FrozenBlueprintTarget:
    source_run_identity: GenerationRunIdentityKey
    sequence_id: str
    display_run_label: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.source_run_identity, GenerationRunIdentityKey):
            raise TypeError("target requires a canonical source-run identity")
        if (
            build_generation_run_identity_key(self.source_run_identity.payload)
            != self.source_run_identity
        ):
            raise ValueError("target source-run identity is not canonical")
        if not isinstance(self.sequence_id, str) or not self.sequence_id:
            raise ValueError("target requires a sequence ID")
        if not isinstance(self.display_run_label, str):
            raise TypeError("target display run label must be a string")


@dataclass(frozen=True)
class FrozenBlueprintAuthority:
    tasks: Mapping[str, Any]
    tasks_info: Mapping[str, Any]
    run_args: Mapping[str, Any]
    validation_context: Any
    sequence_filter: Any
    prompting_static_info: tuple
    prompting_constructed_info: tuple


_PREFLIGHT_SEAL = object()


@dataclass(frozen=True, init=False)
class FrozenBlueprintPreflight:
    status: PreflightStatus
    results: Mapping[FrozenBlueprintTarget, FrozenBlueprintReconstruction]
    blueprints: Mapping[FrozenBlueprintTarget, FrozenSequenceBlueprint] | None
    _sequence_filter_templates: Mapping[FrozenBlueprintTarget, Any] | None
    _sequence_filter_fingerprints: Mapping[FrozenBlueprintTarget, tuple[Any, ...]] | None
    _trusted_seal: object = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        self._require_trusted()
        if self.status not in {"READY", "REGENERATION_UNAVAILABLE"}:
            raise ValueError(f"invalid preflight status: {self.status!r}")
        if not isinstance(self.results, Mapping):
            raise ValueError("preflight results must be a mapping")
        results = dict(self.results)
        for target, result in results.items():
            if not isinstance(target, FrozenBlueprintTarget):
                raise ValueError("preflight result target is invalid")
            if not isinstance(result, FrozenBlueprintReconstruction):
                raise ValueError("preflight reconstruction result is invalid")
            result._require_trusted()
        if self.status == "READY":
            if not isinstance(self.blueprints, Mapping):
                raise ValueError("READY preflight requires released blueprints")
            blueprints = dict(self.blueprints)
            if not isinstance(self._sequence_filter_templates, Mapping) or not isinstance(
                self._sequence_filter_fingerprints, Mapping
            ):
                raise ValueError("READY preflight requires sequence-filter authority")
            sequence_filter_templates = dict(self._sequence_filter_templates)
            sequence_filter_fingerprints = dict(self._sequence_filter_fingerprints)
            if set(blueprints) != set(results):
                raise ValueError("READY preflight target coverage disagrees")
            if (
                set(sequence_filter_templates) != set(results)
                or set(sequence_filter_fingerprints) != set(results)
                or any(
                    sequence_filter is None
                    for sequence_filter in sequence_filter_templates.values()
                )
            ):
                raise ValueError("READY preflight sequence-filter coverage disagrees")
            for target, result in results.items():
                blueprint = blueprints[target]
                if (
                    result.status != "READY"
                    or result.blueprint is None
                    or blueprint is not result.blueprint
                ):
                    raise ValueError("READY preflight result is inconsistent")
                if (
                    blueprint.sequence_id != target.sequence_id
                    or _blueprint_source_run_identity(blueprint)
                    != target.source_run_identity
                ):
                    raise ValueError("READY preflight target authority disagrees")
                result.planner_inputs()
            object.__setattr__(self, "blueprints", MappingProxyType(blueprints))
            object.__setattr__(
                self,
                "_sequence_filter_templates",
                MappingProxyType(sequence_filter_templates),
            )
            object.__setattr__(
                self,
                "_sequence_filter_fingerprints",
                MappingProxyType(sequence_filter_fingerprints),
            )
        else:
            if (
                self.blueprints is not None
                or self._sequence_filter_templates is not None
                or self._sequence_filter_fingerprints is not None
            ):
                raise ValueError(
                    "unavailable preflight cannot release authority"
                )
            if results and all(
                result.status == "READY" for result in results.values()
            ):
                raise ValueError(
                    "unavailable preflight requires an unavailable result"
                )
        object.__setattr__(self, "results", MappingProxyType(results))

    def _require_trusted(self) -> None:
        if getattr(self, "_trusted_seal", None) is not _PREFLIGHT_SEAL:
            raise ValueError(
                "preflight was not created by the trusted authority aggregate"
            )

    def planner_inputs(
        self, target: FrozenBlueprintTarget
    ) -> tuple[PlannerRequirements, PlannerEvidencePacket]:
        self._require_trusted()
        if self.status != "READY" or self.blueprints is None:
            raise ValueError("preflight did not release planner inputs")
        if target not in self.results or target not in self.blueprints:
            raise ValueError("preflight target was not released")
        result = self.results[target]
        if result.status != "READY" or result.blueprint is not self.blueprints[target]:
            raise ValueError("preflight target release is inconsistent")
        return result.planner_inputs()

    def _operation_sequence_filters(
        self, target: FrozenBlueprintTarget
    ) -> tuple[Any, Any, tuple[Any, ...]]:
        self._require_trusted()
        if (
            self.status != "READY"
            or self._sequence_filter_templates is None
            or self._sequence_filter_fingerprints is None
        ):
            raise ValueError("preflight did not release sequence-filter authority")
        if target not in self._sequence_filter_templates:
            raise ValueError("preflight target was not released")
        template = self._sequence_filter_templates[target]
        return (
            copy.deepcopy(template),
            copy.deepcopy(template),
            copy.deepcopy(self._sequence_filter_fingerprints[target]),
        )


@dataclass(frozen=True)
class FixedBlueprintGenerationRequest:
    blueprint: FrozenSequenceBlueprint
    planning_result: SequencePlanningResult
    planner_evidence: PlannerEvidencePacket
    list_sequence_prompt: tuple[str, ...]
    sequence_filter_verifier: Any
    operation_sequence_filter: Any
    generation_limit_task: int
    generation_limit_taskseq: int
    sequence_attempt: int
    prior_validation_reason: str | None = None
    retry_guidance_prompts: tuple[str, ...] = ()
    ordinary_attempt_offset: int = 0
    realization_checkpoint: OrdinaryGenerationCheckpoint | None = None
    _provider_evidence_binding: Any = None


@dataclass(frozen=True)
class RegenerationAttemptEvidence:
    phase: Literal["planner", "realization"]
    attempt: int
    disposition: str
    rationale: str = ""
    planning_result: Mapping[str, Any] | None = None
    validation_errors: tuple[str, ...] = ()
    usage_entries: tuple[Any, ...] = ()
    diagnostics: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class FixedBlueprintPlannerAdmission:
    admission: BlueprintAdmissibilityDecision
    diagnostics: tuple[Mapping[str, Any], ...] = ()

    @property
    def admitted(self) -> bool:
        return self.admission.admitted

    @property
    def planning_result(self) -> SequencePlanningResult | None:
        return self.admission.planning_result

    @property
    def validator_errors(self) -> list[str]:
        return self.admission.validator_errors

    @property
    def usage_entries(self) -> list[Any]:
        return self.admission.usage_entries


@dataclass(frozen=True)
class FixedBlueprintRegenerationResult:
    status: RegenerationStatus
    target: FrozenBlueprintTarget
    attempts: tuple[RegenerationAttemptEvidence, ...] = ()
    candidate_task: Mapping[str, Any] | None = None
    candidate_task_info: Mapping[str, Any] | None = None
    resolved_generation_limit_task: int = 5
    resolved_generation_limit_taskseq: int = 0
    reason: str = ""
    cleanup_diagnostics: tuple[Mapping[str, Any], ...] = ()
    operation_diagnostics: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class CumulativeRegenerationCommit:
    committed: bool
    accepted_sequence_ids: tuple[str, ...]
    repair_result: GenerationRunRepairResult
    validation_artifact: Any = None
    transaction_identity: str | None = None


class CumulativeRegenerationRun:
    """Validate and retain accepted candidates against one cumulative source pair."""

    def __init__(
        self,
        *,
        source_snapshot: Any,
        source_plan: Any,
        targets: frozenset[FrozenBlueprintTarget],
        blueprints: Mapping[FrozenBlueprintTarget, FrozenSequenceBlueprint],
        validation_plan_builder: Callable[[Any], Any],
    ) -> None:
        from env.gen_helpers.generation_dry_run import GenerationValidationPlan

        if type(targets) is not frozenset or not targets:
            raise ValueError("cumulative regeneration targets are invalid")
        if not callable(validation_plan_builder):
            raise ValueError("cumulative validation plan builder is unavailable")
        source_tasks = source_snapshot.tasks_run.document.get(GEN_KEYS.TASKS)
        source_tasks_info = source_snapshot.tasks_info_run.document.get(
            GEN_KEYS.TASKS_INFO
        )
        if type(source_tasks) is not dict or type(source_tasks_info) is not dict:
            raise ValueError("cumulative regeneration source pair maps are malformed")
        if set(source_tasks) != set(source_tasks_info):
            raise ValueError("cumulative regeneration source pair maps disagree")
        if type(source_plan) is not GenerationValidationPlan or (
            set(source_plan.sequence_results) != set(source_tasks)
        ):
            raise ValueError("cumulative regeneration source validation is incomplete")
        source_identity = build_generation_run_identity_key(
            source_snapshot.tasks_run.args
        )
        if build_generation_run_identity_key(
            source_snapshot.tasks_info_run.args
        ) != source_identity:
            raise ValueError("cumulative regeneration source identities disagree")
        target_ids: set[str] = set()
        canonical_blueprints: dict[
            FrozenBlueprintTarget, FrozenSequenceBlueprint
        ] = {}
        for target in targets:
            if (
                type(target) is not FrozenBlueprintTarget
                or target.source_run_identity != source_identity
                or target.sequence_id not in source_tasks
                or target.sequence_id in target_ids
            ):
                raise ValueError("cumulative regeneration target is invalid")
            blueprint = blueprints.get(target)
            if type(blueprint) is not FrozenSequenceBlueprint:
                raise ValueError("cumulative regeneration blueprint is unavailable")
            canonical_blueprints[target] = blueprint
            target_ids.add(target.sequence_id)

        self._source_snapshot = source_snapshot
        self._source_plan = copy.deepcopy(source_plan)
        self._source_tasks = canonical_persisted_json_value(source_tasks)
        self._source_tasks_info = canonical_persisted_json_value(source_tasks_info)
        self._source_documents = (
            copy.deepcopy(source_snapshot.tasks_run.document),
            copy.deepcopy(source_snapshot.tasks_info_run.document),
        )
        self._targets = {target.sequence_id: target for target in targets}
        self._blueprints = canonical_blueprints
        self._validation_plan_builder = validation_plan_builder
        self._accepted: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        self._lock = threading.Lock()

    @property
    def accepted_candidates(self) -> dict[
        str, tuple[dict[str, Any], dict[str, Any]]
    ]:
        with self._lock:
            return copy.deepcopy(self._accepted)

    def _require_source_unchanged(self) -> None:
        if (
            self._source_snapshot.tasks_run.document != self._source_documents[0]
            or self._source_snapshot.tasks_info_run.document
            != self._source_documents[1]
        ):
            raise RuntimeError("cumulative regeneration source changed after inspection")

    def _candidate_frozen_fields_match(
        self,
        target: FrozenBlueprintTarget,
        task: Mapping[str, Any],
        task_info: Mapping[str, Any],
    ) -> bool:
        source_task = self._source_tasks[target.sequence_id]
        source_task_info = self._source_tasks_info[target.sequence_id]
        if type(task) is not dict or type(task_info) is not dict:
            return False
        frozen_task_keys = (
            GEN_KEYS.SEQ_SEED,
            GEN_KEYS.USER_GOAL_LIST,
            GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST,
            GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST,
            GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL,
            GEN_KEYS.ACTION_DEPENDENCIES,
        )
        try:
            if any(
                canonical_persisted_json_value(task.get(key))
                != canonical_persisted_json_value(source_task.get(key))
                for key in frozen_task_keys
            ):
                return False
            return canonical_persisted_json_value(
                task_info.get(GEN_KEYS.SEQUENCE_IDENTITY)
            ) == canonical_persisted_json_value(
                source_task_info.get(GEN_KEYS.SEQUENCE_IDENTITY)
            )
        except (TypeError, ValueError):
            return False

    def _repair_result(
        self,
        *,
        additional_candidate: tuple[
            FrozenBlueprintTarget, Mapping[str, Any], Mapping[str, Any]
        ]
        | None = None,
        outcomes: Mapping[str, FixedBlueprintRegenerationResult] | None = None,
    ) -> GenerationRunRepairResult:
        tasks = copy.deepcopy(self._source_tasks)
        tasks_info = copy.deepcopy(self._source_tasks_info)
        accepted = copy.deepcopy(self._accepted)
        if additional_candidate is not None:
            target, task, task_info = additional_candidate
            accepted[target.sequence_id] = (
                canonical_persisted_json_value(task),
                canonical_persisted_json_value(task_info),
            )
        for sequence_id, (task, task_info) in accepted.items():
            tasks[sequence_id] = task
            tasks_info[sequence_id] = task_info

        classifications: dict[str, RepairClassification] = {}
        for sequence_id in tasks:
            if sequence_id in accepted:
                classifications[sequence_id] = RepairClassification.REPAIRED
            elif sequence_id not in self._targets:
                classifications[sequence_id] = RepairClassification.UNCHANGED
            elif outcomes is None:
                classifications[sequence_id] = (
                    RepairClassification.REGENERATION_REQUIRED
                )
            else:
                status = outcomes[sequence_id].status
                classifications[sequence_id] = (
                    RepairClassification.UNSATISFIABLE_BLUEPRINT
                    if status == "UNSATISFIABLE_BLUEPRINT"
                    else (
                        RepairClassification.REPAIR_UNAVAILABLE
                        if status == "REGENERATION_UNAVAILABLE"
                        else RepairClassification.REGENERATION_REQUIRED
                    )
                )
        return GenerationRunRepairResult(
            tasks=tasks,
            tasks_info=tasks_info,
            classifications=classifications,
            post_repair_issues={},
        )

    def _evaluate(
        self,
        *,
        view: Any,
        plan: Any,
        result: GenerationRunRepairResult,
    ) -> CompleteValidationDecision[Any]:
        from env.gen_helpers.generation_dry_run import GenerationValidationPlan

        def reject(reason: str) -> CompleteValidationDecision[Any]:
            return CompleteValidationDecision(False, plan, reason)

        if type(plan) is not GenerationValidationPlan:
            raise TypeError("cumulative complete validator returned an invalid plan")
        if plan.run_issues:
            return reject("cumulative complete validation reported a run-level issue")
        if plan.sequence_errors:
            return reject("cumulative complete validation reported a validator error")
        if set(plan.sequence_results) != set(self._source_tasks):
            return reject("cumulative complete validation results are incomplete")
        candidate_tasks = view.tasks_run.document.get(GEN_KEYS.TASKS)
        candidate_tasks_info = view.tasks_info_run.document.get(GEN_KEYS.TASKS_INFO)
        if (
            candidate_tasks != canonical_persisted_json_value(result.tasks)
            or candidate_tasks_info
            != canonical_persisted_json_value(result.tasks_info)
        ):
            return reject("cumulative candidate pair disagrees with accepted state")
        for sequence_id, classification in result.classifications.items():
            changed = (
                candidate_tasks[sequence_id] != self._source_tasks[sequence_id]
                or candidate_tasks_info[sequence_id]
                != self._source_tasks_info[sequence_id]
            )
            if classification is RepairClassification.REPAIRED:
                if not changed or plan.sequence_results[sequence_id] != "PASS":
                    return reject("accepted cumulative candidate did not pass")
            elif changed or (
                plan.sequence_results[sequence_id]
                != self._source_plan.sequence_results[sequence_id]
            ):
                return reject("unrelated or unsuccessful sibling changed")
        return CompleteValidationDecision(True, plan)

    def try_accept(
        self,
        target: FrozenBlueprintTarget,
        candidate_task: Mapping[str, Any],
        candidate_task_info: Mapping[str, Any],
    ) -> CompleteValidationDecision[Any]:
        with self._lock:
            self._require_source_unchanged()
            if (
                type(target) is not FrozenBlueprintTarget
                or self._targets.get(target.sequence_id) != target
            ):
                raise ValueError("candidate target is outside the source run")
            if target.sequence_id in self._accepted:
                return CompleteValidationDecision(
                    False,
                    None,
                    "target already has one accepted replacement",
                )
            if not self._candidate_frozen_fields_match(
                target, candidate_task, candidate_task_info
            ):
                return CompleteValidationDecision(
                    False,
                    None,
                    "candidate changed one or more frozen blueprint fields",
                )
            if (
                candidate_task == self._source_tasks[target.sequence_id]
                and candidate_task_info == self._source_tasks_info[target.sequence_id]
            ):
                return CompleteValidationDecision(
                    False,
                    None,
                    "candidate did not replace the complete source entry",
                )
            result = self._repair_result(
                additional_candidate=(target, candidate_task, candidate_task_info)
            )
            repair_outcome = build_repair_outcome_metadata(result)
            view = build_repaired_generation_pair_view(
                self._source_snapshot,
                result.tasks,
                result.tasks_info,
                repair_outcome=repair_outcome,
            )
            plan = self._validation_plan_builder(view)
            decision = self._evaluate(view=view, plan=plan, result=result)
            if not decision.accepted:
                return decision
            self._accepted[target.sequence_id] = (
                canonical_persisted_json_value(candidate_task),
                canonical_persisted_json_value(candidate_task_info),
            )
            return CompleteValidationDecision(
                True,
                decision.artifact,
                "accepted by cumulative complete validation",
            )

    def commit(
        self,
        outcomes: Mapping[str, FixedBlueprintRegenerationResult],
        *,
        directory_handles: Any,
    ) -> CumulativeRegenerationCommit:
        """Complete-validate and publish all accepted siblings in one transaction."""
        with self._lock:
            self._require_source_unchanged()
            if type(outcomes) is not dict or set(outcomes) != set(self._targets):
                raise ValueError("cumulative regeneration outcomes are incomplete")
            for sequence_id, outcome in outcomes.items():
                if (
                    type(outcome) is not FixedBlueprintRegenerationResult
                    or outcome.target != self._targets[sequence_id]
                ):
                    raise ValueError("cumulative regeneration outcome is malformed")
                if outcome.status not in _TERMINAL_REGENERATION_STATUSES:
                    raise ValueError(
                        "cumulative regeneration outcome status is invalid"
                    )
                if sequence_id in self._accepted:
                    expected_task, expected_info = self._accepted[sequence_id]
                    if (
                        outcome.status != "REGENERATED"
                        or canonical_persisted_json_value(outcome.candidate_task)
                        != expected_task
                        or canonical_persisted_json_value(outcome.candidate_task_info)
                        != expected_info
                    ):
                        raise ValueError(
                            "accepted candidate disagrees with its terminal outcome"
                        )
                elif (
                    outcome.status == "REGENERATED"
                    or outcome.candidate_task is not None
                    or outcome.candidate_task_info is not None
                ):
                    raise ValueError(
                        "unaccepted outcome claims a replacement candidate"
                    )

            result = self._repair_result(outcomes=outcomes)
            accepted_ids = tuple(sorted(self._accepted))
            if not accepted_ids:
                return CumulativeRegenerationCommit(
                    committed=False,
                    accepted_sequence_ids=(),
                    repair_result=result,
                )
            repair_outcome = build_repair_outcome_metadata(result)
            precommit_view = build_repaired_generation_pair_view(
                self._source_snapshot,
                result.tasks,
                result.tasks_info,
                repair_outcome=repair_outcome,
            )
            precommit_plan = self._validation_plan_builder(precommit_view)
            precommit_decision = self._evaluate(
                view=precommit_view,
                plan=precommit_plan,
                result=result,
            )
            if not precommit_decision.accepted:
                raise CompletePairValidationRejected(
                    "precommit validator rejected the cumulative regeneration pair",
                    artifact=precommit_decision.artifact,
                )

            def complete_validator(view: Any) -> CompleteValidationDecision[Any]:
                plan = self._validation_plan_builder(view)
                return self._evaluate(view=view, plan=plan, result=result)

            persistence_result = persist_repaired_generation_pair_snapshot_with_result(
                self._source_snapshot,
                result.tasks,
                result.tasks_info,
                repair_outcome=repair_outcome,
                complete_validator=complete_validator,
                precommit_decision=precommit_decision,
                directory_handles=directory_handles,
            )
            return CumulativeRegenerationCommit(
                committed=True,
                accepted_sequence_ids=accepted_ids,
                repair_result=result,
                validation_artifact=persistence_result.artifact,
                transaction_identity=persistence_result.transaction_id,
            )


def build_regeneration_run_diagnostics(
    *,
    operation_id: str,
    outcomes: dict[str, FixedBlueprintRegenerationResult],
    final_disposition: str,
    committed_transaction_identity: str | None = None,
) -> Any:
    """Seal all terminal attempts for one source run into operation evidence."""
    from env.gen_helpers.generation_diagnostics import (
        build_targeted_regeneration_diagnostics,
    )

    if type(outcomes) is not dict or not outcomes:
        raise ValueError("regeneration diagnostic outcomes are unavailable")
    sequence_ids = tuple(sorted(outcomes))
    first = outcomes[sequence_ids[0]]
    if type(first) is not FixedBlueprintRegenerationResult:
        raise ValueError("regeneration diagnostic outcome is malformed")
    source_identity = first.target.source_run_identity
    source_label = first.target.display_run_label
    sequence_statuses: dict[str, str] = {}
    sequence_attempts: dict[str, tuple[dict[str, Any], ...]] = {}
    for sequence_id in sequence_ids:
        outcome = outcomes[sequence_id]
        if (
            type(outcome) is not FixedBlueprintRegenerationResult
            or outcome.target.sequence_id != sequence_id
            or outcome.target.source_run_identity != source_identity
            or outcome.target.display_run_label != source_label
        ):
            raise ValueError("regeneration diagnostic outcomes mix source runs")
        sequence_statuses[sequence_id] = outcome.status
        attempts: list[dict[str, Any]] = []
        for attempt in outcome.attempts:
            if type(attempt) is not RegenerationAttemptEvidence:
                raise ValueError("regeneration diagnostic attempt is malformed")
            attempts.append(
                {
                    "phase": attempt.phase,
                    "attempt": attempt.attempt,
                    "disposition": attempt.disposition,
                    "rationale": attempt.rationale,
                    "planning_result": (
                        None
                        if attempt.planning_result is None
                        else _deep_thaw(attempt.planning_result)
                    ),
                    "validation_errors": attempt.validation_errors,
                    "diagnostics": tuple(
                        _deep_thaw(diagnostic)
                        for diagnostic in attempt.diagnostics
                    ),
                    "usage_entries": attempt.usage_entries,
                }
            )
        if outcome.cleanup_diagnostics:
            cleanup_diagnostics = tuple(
                _deep_thaw(diagnostic)
                for diagnostic in _canonical_diagnostics(
                    outcome.cleanup_diagnostics
                )
            )
            if attempts:
                attempts[-1]["diagnostics"] = (
                    *attempts[-1]["diagnostics"],
                    *cleanup_diagnostics,
                )
            else:
                attempts.append(
                    {
                        "phase": "realization",
                        "attempt": 1,
                        "disposition": "PROVIDER_CLEANUP_FAILURE",
                        "rationale": (
                            "provider cleanup failed after the canonical outcome"
                        ),
                        "planning_result": None,
                        "validation_errors": (),
                        "diagnostics": cleanup_diagnostics,
                        "usage_entries": (),
                    }
                )
        if outcome.operation_diagnostics:
            operation_diagnostics = tuple(
                _deep_thaw(diagnostic)
                for diagnostic in _canonical_diagnostics(
                    outcome.operation_diagnostics
                )
            )
            if attempts:
                attempts[-1]["diagnostics"] = (
                    *attempts[-1]["diagnostics"],
                    *operation_diagnostics,
                )
            else:
                attempts.append(
                    {
                        "phase": "realization",
                        "attempt": 1,
                        "disposition": "OPERATION_DIAGNOSTICS",
                        "rationale": outcome.reason,
                        "planning_result": None,
                        "validation_errors": (),
                        "diagnostics": operation_diagnostics,
                        "usage_entries": (),
                    }
                )
        sequence_attempts[sequence_id] = tuple(attempts)
    return build_targeted_regeneration_diagnostics(
        operation_id=operation_id,
        source_run_identity={
            "digest": source_identity.digest,
            **canonical_persisted_json_value(dict(source_identity.payload)),
        },
        source_run_label=source_label,
        target_sequence_ids=sequence_ids,
        sequence_statuses=sequence_statuses,
        sequence_attempts=sequence_attempts,
        final_disposition=final_disposition,
        committed_transaction_identity=committed_transaction_identity,
    )


@dataclass(frozen=True)
class FixedBlueprintRealization:
    initial_databases: list[Any]
    dependency_parameters: dict[str, Any]
    user_knowns: list[dict[str, Any]]
    post_generation_info: list[dict[str, Any]]
    verification_results: list[Any]
    usage_entries: list[Any]
    redaction_plan_info: list[dict[str, Any]]
    checkpoint: OrdinaryGenerationCheckpoint | None = None
    diagnostics: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class RetryablePartialRealization:
    checkpoint: OrdinaryGenerationCheckpoint | None
    failed_index: int | None
    directive: OrdinaryGenerationRetryDirective
    initial_state_escalation_evidence: (
        OrdinaryInitialStateEscalationEvidence | None
    ) = None
    usage_entries: tuple[Any, ...] = ()
    diagnostics: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class TerminalRealizationFailure:
    reason: str
    usage_entries: tuple[Any, ...] = ()
    diagnostics: tuple[Mapping[str, Any], ...] = ()


RealizationOutcome: TypeAlias = (
    FixedBlueprintRealization
    | RetryablePartialRealization
    | TerminalRealizationFailure
)


@dataclass(frozen=True)
class FutureAwareRegenerationRuntime:
    planner: Callable[..., Any]
    realize: Callable[
        [FixedBlueprintGenerationRequest], Awaitable[RealizationOutcome]
    ]
    complete_validator: Callable[[Mapping[str, Any], Mapping[str, Any]], Any]
    _provider_evidence_binding: Any = None


def _new_operation_provider_evidence_collector() -> Any:
    from env.gen_helpers.task_generation import _ProviderCallEvidenceCollector

    return _ProviderCallEvidenceCollector(operation_id="operation")


@dataclass(frozen=True)
class _OperationProviderEvidenceBinding:
    collector: Any = field(
        default_factory=_new_operation_provider_evidence_collector
    )


class RegenerationAdapterFailure(RuntimeError):
    def __init__(
        self,
        error: Exception,
        *,
        partial_usage: tuple[Any, ...],
        partial_diagnostics: tuple[Mapping[str, Any], ...],
        malformed_evidence: bool = False,
        retry_outcome: Any = None,
    ) -> None:
        super().__init__(f"{type(error).__name__}: {error}")
        self.partial_usage = partial_usage
        self.partial_diagnostics = partial_diagnostics
        self.malformed_evidence = malformed_evidence
        self.retry_outcome = retry_outcome


def _authoritative_partial_entries(
    collected: list[Any] | tuple[Any, ...],
    exceptional: Any,
) -> tuple[Any, ...]:
    left = tuple(collected)
    right = tuple(exceptional) if isinstance(exceptional, (list, tuple)) else ()
    return left if left else right


def _canonical_diagnostics(entries: Any) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(entries, (list, tuple)):
        raise ValueError("diagnostics must be a list or tuple")
    canonical: list[Mapping[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError("diagnostic must be a mapping")
        phase = entry.get("phase")
        if type(phase) is not str or not phase:
            raise ValueError("diagnostic requires a nonempty phase")
        call_id = entry.get("call_id", "absent")
        if "call_id" in entry and (type(call_id) is not str or not call_id):
            raise ValueError("diagnostic call ID is malformed")
        disposition = entry.get("disposition", "absent")
        if "disposition" in entry and (
            type(disposition) is not str or not disposition
        ):
            raise ValueError("diagnostic disposition is malformed")
        _validate_canonical_diagnostic_value(entry, label="diagnostic")
        canonical.append(_deep_freeze(dict(entry)))
    return tuple(canonical)


def _evidence_validation_diagnostic(error: Exception) -> Mapping[str, Any]:
    return _deep_freeze(
        {
            "phase": "evidence_validation",
            "disposition": "malformed_diagnostics",
            "error_type": type(error).__name__,
            "error": str(error),
        }
    )


def _canonical_diagnostic_groups(
    *groups: tuple[str, Any],
) -> tuple[tuple[Mapping[str, Any], ...], Exception | None]:
    canonical: list[Mapping[str, Any]] = []
    errors: list[str] = []
    for label, entries in groups:
        if not isinstance(entries, (list, tuple)):
            errors.append(
                f"{label}: ValueError: diagnostics must be a list or tuple"
            )
            continue
        for index, entry in enumerate(entries):
            try:
                canonical.extend(_canonical_diagnostics((entry,)))
            except Exception as error:
                errors.append(
                    f"{label}[{index}]: {type(error).__name__}: {error}"
                )
    if not errors:
        return tuple(canonical), None
    validation_error = ValueError("; ".join(errors))
    canonical.append(_evidence_validation_diagnostic(validation_error))
    return tuple(canonical), validation_error


def _validate_canonical_diagnostic_value(value: Any, *, label: str) -> None:
    if value is None or type(value) in {bool, int, float, str}:
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if type(key) is not str or not key:
                raise ValueError(f"{label} contains a malformed mapping key")
            _validate_canonical_diagnostic_value(item, label=label)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _validate_canonical_diagnostic_value(item, label=label)
        return
    raise ValueError(f"{label} contains a non-canonical value")


def _validated_realization_diagnostics(
    entries: Any,
) -> tuple[Mapping[str, Any], ...]:
    if type(entries) is not tuple:
        raise ValueError("realization diagnostics must be a tuple")
    return _canonical_diagnostics(entries)


def _canonical_usage_entry_uncached(
    entry: Any,
    *,
    usage_graph: Any = None,
) -> Any:
    from env.gen_helpers.task_generation import (
        GenerationLLMUsage,
        _require_trusted_generation_usage,
    )

    del usage_graph
    try:
        return _require_trusted_generation_usage(entry)
    except ValueError as error:
        raise ValueError(
            "realization usage is malformed: not a trusted canonical record"
        ) from error


def _canonical_usage_entry(entry: Any) -> Any:
    return _canonical_usage_entry_uncached(entry)


def _validated_realization(
    value: Any,
    blueprint: FrozenSequenceBlueprint,
) -> FixedBlueprintRealization:
    from env.generation_planned import (
        OrdinaryGenerationCheckpoint,
        _thaw_checkpoint_value,
    )

    if type(value) is not FixedBlueprintRealization:
        raise TypeError("runtime returned an untrusted realization object")
    action_count = len(blueprint.actions)
    if type(value.initial_databases) is not list or len(value.initial_databases) != 1:
        raise ValueError("realization requires exactly one initial database")
    if type(value.initial_databases[0]) is not dict:
        raise ValueError("realization initial database is malformed")
    if type(value.dependency_parameters) is not dict:
        raise ValueError("realization dependency parameters are malformed")
    for label, collection in (
        ("user-knowns", value.user_knowns),
        ("post-generation information", value.post_generation_info),
        ("verification results", value.verification_results),
        ("redaction plans", value.redaction_plan_info),
    ):
        if type(collection) is not list or len(collection) != action_count:
            raise ValueError(f"realization {label} are incomplete")
    if any(type(item) is not dict for item in value.user_knowns):
        raise ValueError("realization user-known entry is malformed")
    if any(type(item) is not dict for item in value.redaction_plan_info):
        raise ValueError("realization redaction entry is malformed")
    for item in value.post_generation_info:
        if type(item) is not dict:
            raise ValueError("realization post-generation entry is malformed")
        for key in ("prompt_simulated_user", "prompt_simulated_user_oneround"):
            if type(item.get(key)) is not str:
                raise ValueError(
                    "realization post-generation prompt fields are malformed"
                )
    for step_index, raw_step in enumerate(value.verification_results):
        if type(raw_step) is bool:
            if blueprint.constraint_assignments[step_index]:
                raise ValueError("realization verification result is incomplete")
            continue
        if type(raw_step) is not dict:
            raise ValueError("realization verification step is malformed")
        for constraint, raw_result in raw_step.items():
            if type(constraint) is not tuple or not constraint:
                raise ValueError("realization verification constraint is malformed")
            _validated_verification_disposition(raw_result)
    if type(value.usage_entries) is not list:
        raise ValueError("realization usage entries must be a list")
    checkpoint = value.checkpoint
    if (
        type(checkpoint) is not OrdinaryGenerationCheckpoint
        or checkpoint.next_action_index != action_count
        or _thaw_checkpoint_value(checkpoint.initial_database)
        != value.initial_databases[0]
        or _thaw_checkpoint_value(checkpoint.dependency_parameters)
        != value.dependency_parameters
        or list(
            _thaw_checkpoint_value(checkpoint.accepted_user_known_prefix)
        )
        != value.user_knowns
        or list(_thaw_checkpoint_value(checkpoint.verification_results))
        != value.verification_results
    ):
        raise ValueError("realization completion checkpoint is inconsistent")
    canonical_usage_entries = [
        _canonical_usage_entry(entry)
        for entry in value.usage_entries
    ]
    diagnostics = _validated_realization_diagnostics(value.diagnostics)
    return FixedBlueprintRealization(
        initial_databases=copy.deepcopy(value.initial_databases),
        dependency_parameters=copy.deepcopy(value.dependency_parameters),
        user_knowns=copy.deepcopy(value.user_knowns),
        post_generation_info=copy.deepcopy(value.post_generation_info),
        verification_results=copy.deepcopy(value.verification_results),
        usage_entries=canonical_usage_entries,
        redaction_plan_info=copy.deepcopy(value.redaction_plan_info),
        checkpoint=checkpoint,
        diagnostics=diagnostics,
    )


def _validated_verification_disposition(value: Any) -> tuple[int, int]:
    if type(value) is not tuple or len(value) != 2:
        raise ValueError("realization verification disposition is malformed")
    expected, actual = value
    if (
        type(expected) is not int
        or expected not in {-1, 0, 1}
        or type(actual) is not int
        or actual not in {0, 1}
    ):
        raise ValueError("realization verification disposition is malformed")
    return expected, actual


def _safe_realization_evidence(
    value: Any,
) -> tuple[tuple[Any, ...], tuple[Mapping[str, Any], ...]]:
    raw_usage, usage_access_error = _safe_evidence_field(
        value, "usage_entries", ()
    )
    raw_diagnostics, diagnostics_access_error = _safe_evidence_field(
        value, "diagnostics", ()
    )
    access_errors = tuple(
        error
        for error in (usage_access_error, diagnostics_access_error)
        if error is not None
    )
    safe_usage, safe_diagnostics, _error = _safe_evidence_groups(
        raw_usage,
        ("realization diagnostics", raw_diagnostics),
        access_errors=access_errors,
    )
    return safe_usage, safe_diagnostics


def _safe_evidence_groups(
    raw_usage: Any,
    *diagnostic_groups: tuple[str, Any],
    access_errors: tuple[str, ...] = (),
) -> tuple[
    tuple[Any, ...],
    tuple[Mapping[str, Any], ...],
    Exception | None,
]:
    safe_usage: list[Any] = []
    safe_diagnostics: list[Mapping[str, Any]] = []
    errors: list[str] = list(access_errors)
    if not isinstance(raw_usage, (list, tuple)):
        errors.append("usage: ValueError: usage must be a list or tuple")
    else:
        for index, entry in enumerate(raw_usage):
            try:
                canonical_entry = _canonical_usage_entry(entry)
            except Exception as error:
                errors.append(
                    f"usage[{index}]: {type(error).__name__}: {error}"
                )
            else:
                safe_usage.append(canonical_entry)
    for label, entries in diagnostic_groups:
        if not isinstance(entries, (list, tuple)):
            errors.append(
                f"{label}: ValueError: diagnostics must be a list or tuple"
            )
            continue
        for index, entry in enumerate(entries):
            try:
                safe_diagnostics.extend(_canonical_diagnostics((entry,)))
            except Exception as error:
                errors.append(
                    f"{label}[{index}]: {type(error).__name__}: {error}"
                )
    if not errors:
        return tuple(safe_usage), tuple(safe_diagnostics), None
    validation_error = ValueError("; ".join(errors))
    safe_diagnostics.append(_evidence_validation_diagnostic(validation_error))
    return tuple(safe_usage), tuple(safe_diagnostics), validation_error


def _safe_evidence_field(
    value: Any,
    field_name: str,
    default: Any,
) -> tuple[Any, str | None]:
    try:
        return getattr(value, field_name), None
    except Exception as error:
        return (
            default,
            f"{field_name}: {type(error).__name__}: {error}",
        )


def _safe_exception_metadata(
    error: Exception,
) -> tuple[bool, Any, Any, tuple[str, ...]]:
    def optional_field(field_name: str, default: Any) -> tuple[Any, str | None]:
        try:
            inspect.getattr_static(error, field_name)
        except AttributeError:
            return default, None
        return _safe_evidence_field(error, field_name, default)

    raw_malformed_evidence, malformed_access_error = optional_field(
        "malformed_evidence", False
    )
    raw_usage, usage_access_error = optional_field("partial_usage", ())
    raw_diagnostics, diagnostics_access_error = optional_field(
        "partial_diagnostics", ()
    )
    access_errors = [
        item
        for item in (
            malformed_access_error,
            usage_access_error,
            diagnostics_access_error,
        )
        if item is not None
    ]
    if type(raw_malformed_evidence) is not bool:
        access_errors.append(
            "malformed_evidence: ValueError: malformed evidence flag must be a bool"
        )
        raw_malformed_evidence = False
    return (
        raw_malformed_evidence,
        raw_usage,
        raw_diagnostics,
        tuple(access_errors),
    )


def _safe_exception_retry_outcome(error: Exception) -> tuple[Any, str | None]:
    try:
        inspect.getattr_static(error, "retry_outcome")
    except AttributeError:
        return None, None
    return _safe_evidence_field(error, "retry_outcome", None)


def _new_preflight(
    *,
    status: PreflightStatus,
    results: Mapping[FrozenBlueprintTarget, FrozenBlueprintReconstruction],
    blueprints: Mapping[FrozenBlueprintTarget, FrozenSequenceBlueprint] | None = None,
    sequence_filter_templates: Mapping[FrozenBlueprintTarget, Any] | None = None,
    sequence_filter_fingerprints: Mapping[
        FrozenBlueprintTarget, tuple[Any, ...]
    ] | None = None,
) -> FrozenBlueprintPreflight:
    preflight = object.__new__(FrozenBlueprintPreflight)
    object.__setattr__(preflight, "status", status)
    object.__setattr__(preflight, "results", results)
    object.__setattr__(preflight, "blueprints", blueprints)
    object.__setattr__(
        preflight, "_sequence_filter_templates", sequence_filter_templates
    )
    object.__setattr__(
        preflight,
        "_sequence_filter_fingerprints",
        sequence_filter_fingerprints,
    )
    object.__setattr__(preflight, "_trusted_seal", _PREFLIGHT_SEAL)
    preflight.__post_init__()
    return preflight


def _require_int_list(value: Any, *, label: str, allow_negative_one: bool) -> list[int]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    allowed = {-1, 0, 1} if allow_negative_one else {0, 1}
    if any(type(item) is not int or item not in allowed for item in value):
        raise ValueError(f"{label} contains an invalid label")
    return value


def _freeze_action_parameters(
    authoritative_dependencies: Mapping[str, Dep],
    action_parameters: Mapping[str, Any],
) -> Mapping[str, tuple[str, ...]]:
    return _deep_freeze(
        {
            action: tuple(sorted(action_parameters[action]))
            for action in authoritative_dependencies
        }
    )


def _validated_reconstruction(
    result: object,
    *,
    expected_sequence_id: str | None = None,
    expected_source_run_identity: GenerationRunIdentityKey | None = None,
) -> FrozenBlueprintReconstruction:
    if not isinstance(result, FrozenBlueprintReconstruction):
        raise TypeError(
            "reconstruction callback must return FrozenBlueprintReconstruction"
        )
    result._require_trusted()
    if result.status != "READY":
        return _new_reconstruction(status=result.status, reason=result.reason)
    if result.blueprint is None:
        raise ValueError("READY reconstruction requires a frozen blueprint")
    blueprint = _validated_blueprint_copy(result.blueprint)
    source_run_identity = _blueprint_source_run_identity(blueprint)
    if (
        expected_sequence_id is not None
        and blueprint.sequence_id != expected_sequence_id
    ):
        return _unavailable_reconstruction(
            "reconstructed blueprint sequence ID "
            f"{blueprint.sequence_id!r} disagrees with target sequence ID "
            f"{expected_sequence_id!r}"
        )
    if (
        expected_source_run_identity is not None
        and source_run_identity != expected_source_run_identity
    ):
        return _unavailable_reconstruction(
            "reconstructed blueprint source run identity "
            f"{source_run_identity.digest!r} disagrees with target source run "
            f"identity {expected_source_run_identity.digest!r}"
        )
    requirements, evidence = result.planner_inputs()
    return _ready_reconstruction(
        blueprint=blueprint,
        planner_requirements=requirements,
        planner_evidence=evidence,
    )


def reconstruct_frozen_blueprint(
    *,
    sequence_id: str,
    tasks: Mapping[str, Any],
    tasks_info: Mapping[str, Any],
    run_args: Mapping[str, Any],
    validation_context: Any,
    sequence_filter: Any,
    prompting_static_info: tuple,
    prompting_constructed_info: tuple,
) -> FrozenBlueprintReconstruction:
    """Reconstruct and preflight one future-aware blueprint without a model."""
    try:
        if not isinstance(sequence_id, str) or not sequence_id:
            raise ValueError("sequence ID is missing")
        if sequence_id not in tasks or sequence_id not in tasks_info:
            raise ValueError(
                "selected sequence ID lacks complete paired wrapper authority"
            )
        task = tasks[sequence_id]
        task_info = tasks_info[sequence_id]
        if not isinstance(task, dict) or not isinstance(task_info, dict):
            raise ValueError("paired task authority must contain objects")
        canonical_run_args = build_generation_run_identity_key(run_args).payload
        if canonical_run_args["generation_type"] != "future_aware":
            raise ValueError("targeted regeneration supports only future_aware")
        sequence_seed = task[GEN_KEYS.SEQ_SEED]
        if not (
            type(sequence_seed) is int
            or (type(sequence_seed) is str and bool(sequence_seed))
        ):
            raise ValueError("persisted seq_seed must be a nonempty string or integer")
        actions = task[GEN_KEYS.USER_GOAL_LIST]
        if not isinstance(actions, list) or not actions or any(
            type(action) is not str for action in actions
        ):
            raise ValueError("persisted actions must be a nonempty string list")
        expected_results = _require_int_list(
            task[GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST],
            label="expected action results",
            allow_negative_one=False,
        )
        constraint_action_results = _require_int_list(
            task[GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST],
            label="constraint-action results",
            allow_negative_one=True,
        )
        if len(actions) != len(expected_results) or len(actions) != len(
            constraint_action_results
        ):
            raise ValueError("persisted step data lengths disagree")

        identity, enriched_dependencies = reconstruct_paired_sequence_identity(
            task,
            task_info,
            expected_action_keys=set(validation_context.original_dependencies),
            constraint_links=validation_context.constraint_links,
            constraint_dependencies=validation_context.constraint_dependencies,
            action_innate_dependencies=validation_context.innate_dependencies,
            action_parameters=validation_context.action_parameters,
            prune_dep=True,
        )
        action_task_perms = decode_constraint_result_vectors(
            identity["constraint_results"]
        )
        valid, list_sequence_prompt, _verifier, failed_filters = (
            sequence_filter.filter_task_sequence(
                actions,
                action_task_perms,
                expected_results,
                constraint_action_results,
            )
        )
        if type(valid) is not bool or not valid:
            details = ", ".join(str(item) for item in failed_filters)
            raise ValueError(
                "frozen structural blueprint disagrees with sequence filter"
                + (f": {details}" if details else "")
            )
        if not isinstance(list_sequence_prompt, list) or any(
            type(item) is not str for item in list_sequence_prompt
        ):
            raise ValueError("sequence filter guidance is ambiguous")

        evidence = build_planner_evidence_packet(
            domain_str=canonical_run_args["domain"],
            actions=actions,
            action_task_perms=action_task_perms,
            action_task_results=expected_results,
            constr_action_results=constraint_action_results,
            list_sequence_prompt=list_sequence_prompt,
            action_dependency_trees=enriched_dependencies,
            prompting_static_info=prompting_static_info,
            prompting_constructed_info=prompting_constructed_info,
        )
        config = DOMAIN_PLANNER_ADAPTERS.get(
            canonical_run_args["domain"], GENERIC_PLANNER_CONFIG
        )
        requirements = config.build_requirements(
            actions,
            action_task_perms,
            expected_results,
            constraint_action_results,
            list_sequence_prompt,
        )
        blueprint = FrozenSequenceBlueprint(
            sequence_id=sequence_id,
            sequence_seed=sequence_seed,
            actions=tuple(actions),
            action_parameters=_freeze_action_parameters(
                task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL],
                validation_context.action_parameters,
            ),
            original_dependencies=_deep_freeze(
                task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]
            ),
            expanded_dependencies=_deep_freeze(task[GEN_KEYS.ACTION_DEPENDENCIES]),
            enriched_dependencies=_deep_freeze(enriched_dependencies),
            expected_successes=tuple(bool(item) for item in expected_results),
            constraint_action_labels=tuple(constraint_action_results),
            constraint_assignments=reconstruct_frozen_constraint_assignments(
                identity
            ),
            generation_type=canonical_run_args["generation_type"],
            run_args=_deep_freeze(canonical_run_args),
            sequence_identity=_deep_freeze(identity),
        )
        return _ready_reconstruction(
            blueprint=blueprint,
            planner_requirements=requirements,
            planner_evidence=evidence,
        )
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
        return _unavailable_reconstruction(str(error))


def reconstruct_target_sequence(
    *,
    sequence_id: str,
    tasks: Mapping[str, Any],
    tasks_info: Mapping[str, Any],
    run_complete: bool,
    reconstruct: Callable[[str, Any, Any], object],
) -> FrozenBlueprintReconstruction:
    """Route incomplete-run absence without releasing callback-built authority."""
    if sequence_id not in tasks and sequence_id not in tasks_info and not run_complete:
        return _ordinary_continuation_reconstruction()
    if sequence_id not in tasks or sequence_id not in tasks_info:
        return _unavailable_reconstruction(
            "target sequence lacks complete paired authority"
        )
    try:
        result = _validated_reconstruction(
            reconstruct(sequence_id, tasks[sequence_id], tasks_info[sequence_id]),
            expected_sequence_id=sequence_id,
        )
        if result.status == "READY":
            return _unavailable_reconstruction(
                "callback-based reconstruction cannot release READY; use the "
                "trusted raw authority reconstruction path"
            )
        return result
    except Exception as error:
        return _unavailable_reconstruction(
            f"{type(error).__name__}: {error}"
        )


def preflight_frozen_blueprints(
    authority_resolvers: Mapping[
        FrozenBlueprintTarget, Callable[[], object]
    ],
) -> FrozenBlueprintPreflight:
    """Release blueprints only when every selected target passes preflight."""
    results: dict[FrozenBlueprintTarget, FrozenBlueprintReconstruction] = {}
    sequence_filter_templates: dict[FrozenBlueprintTarget, Any] = {}
    sequence_filter_fingerprints: dict[
        FrozenBlueprintTarget, tuple[Any, ...]
    ] = {}
    for target, resolve_authority in authority_resolvers.items():
        try:
            if not isinstance(target, FrozenBlueprintTarget):
                raise TypeError("preflight requires typed frozen-blueprint targets")
            authority = resolve_authority()
            if type(authority) is not FrozenBlueprintAuthority:
                raise TypeError(
                    "preflight source resolver must return FrozenBlueprintAuthority"
                )
            result = _validated_reconstruction(
                reconstruct_frozen_blueprint(
                    sequence_id=target.sequence_id,
                    tasks=authority.tasks,
                    tasks_info=authority.tasks_info,
                    run_args=authority.run_args,
                    validation_context=authority.validation_context,
                    sequence_filter=authority.sequence_filter,
                    prompting_static_info=authority.prompting_static_info,
                    prompting_constructed_info=(
                        authority.prompting_constructed_info
                    ),
                ),
                expected_sequence_id=target.sequence_id,
                expected_source_run_identity=target.source_run_identity,
            )
            if result.status == "READY" and result.blueprint is not None:
                sequence_filter_template = copy.deepcopy(authority.sequence_filter)
                guidance, _verifier, fingerprint = _sequence_filter_assertion(
                    sequence_filter_template, result.blueprint
                )
                _requirements, planner_evidence = result.planner_inputs()
                if guidance != planner_evidence.deterministic_filter_guidance:
                    raise ValueError(
                        "sequence-filter snapshot guidance disagrees with planner evidence"
                    )
                sequence_filter_templates[target] = sequence_filter_template
                sequence_filter_fingerprints[target] = fingerprint
        except Exception as error:
            result = _unavailable_reconstruction(
                f"{type(error).__name__}: {error}"
            )
        results[target] = result
    invalid_targets = {
        target
        for target, result in results.items()
        if result.status != "READY"
    }
    if invalid_targets:
        diagnostic_results = MappingProxyType(
            {
                target: (
                    result
                    if target in invalid_targets
                    else _unavailable_reconstruction(
                        "target reconstruction succeeded, but aggregate preflight "
                        "is unavailable; authority was not released"
                    )
                )
                for target, result in results.items()
            }
        )
        return _new_preflight(
            status="REGENERATION_UNAVAILABLE",
            results=diagnostic_results,
        )
    frozen_results = MappingProxyType(dict(results))
    blueprints = MappingProxyType(
        {
            target: result.blueprint
            for target, result in results.items()
            if result.blueprint is not None
        }
    )
    return _new_preflight(
        status="READY",
        results=frozen_results,
        blueprints=blueprints,
        sequence_filter_templates=MappingProxyType(
            dict(sequence_filter_templates)
        ),
        sequence_filter_fingerprints=MappingProxyType(
            dict(sequence_filter_fingerprints)
        ),
    )


def _regeneration_result(
    *,
    status: RegenerationStatus,
    target: FrozenBlueprintTarget,
    attempts: list[RegenerationAttemptEvidence] | None = None,
    candidate_task: Mapping[str, Any] | None = None,
    candidate_task_info: Mapping[str, Any] | None = None,
    resolved_generation_limit_task: int = 5,
    resolved_generation_limit_taskseq: int = 0,
    reason: str = "",
) -> FixedBlueprintRegenerationResult:
    return FixedBlueprintRegenerationResult(
        status=status,
        target=target,
        attempts=tuple(attempts or ()),
        candidate_task=candidate_task,
        candidate_task_info=candidate_task_info,
        resolved_generation_limit_task=resolved_generation_limit_task,
        resolved_generation_limit_taskseq=resolved_generation_limit_taskseq,
        reason=reason,
    )


def _complete_realization_payloads(
    realization: Any,
    blueprint: FrozenSequenceBlueprint,
) -> tuple[dict[str, Any], dict[str, Any]]:
    initial_databases = realization.initial_databases
    user_knowns = realization.user_knowns
    post_generation_info = realization.post_generation_info
    verification_results = realization.verification_results
    redaction_plan_info = realization.redaction_plan_info
    action_count = len(blueprint.actions)
    if not isinstance(initial_databases, list) or not initial_databases:
        raise ValueError("realization lacks an initial database")
    if not isinstance(realization.dependency_parameters, dict):
        raise ValueError("realization dependency parameters are malformed")
    for label, value in (
        ("user-knowns", user_knowns),
        ("post-generation information", post_generation_info),
        ("verification results", verification_results),
        ("redaction plans", redaction_plan_info),
    ):
        if not isinstance(value, list) or len(value) != action_count:
            raise ValueError(f"realization {label} are incomplete")

    display_results: list[dict[tuple, int]] = []
    actual_results: list[dict[tuple, int]] = []
    for step_index, raw_step in enumerate(verification_results):
        if type(raw_step) is bool:
            if blueprint.constraint_assignments[step_index]:
                raise ValueError(
                    f"realization verification results at step {step_index} are incomplete"
                )
            display_results.append({})
            actual_results.append({})
            continue
        if type(raw_step) is not dict:
            raise ValueError(
                f"realization verification results at step {step_index} are malformed"
            )
        display_step: dict[tuple, int] = {}
        actual_step: dict[tuple, int] = {}
        expected_assignments = dict(
            blueprint.constraint_assignments[step_index]
        )
        for constraint, raw_result in raw_step.items():
            if type(constraint) is not tuple or not constraint:
                raise ValueError("realization verification constraint is malformed")
            expected, actual = _validated_verification_disposition(raw_result)
            if expected == -1:
                canonical_constraint = canonical_dependency_identity(constraint)
                if canonical_constraint not in expected_assignments:
                    continue
                expected = expected_assignments[canonical_constraint]
            display_step[constraint] = expected
            actual_step[constraint] = actual
        display_results.append(display_step)
        actual_results.append(actual_step)

    sequence_seed: Any = blueprint.sequence_seed
    task = build_task_sequence_data(
        actions=list(blueprint.actions),
        seq_seed=sequence_seed,
        list_user_known=copy.deepcopy(user_knowns),
        action_task_results=[int(value) for value in blueprint.expected_successes],
        constr_action_results=list(blueprint.constraint_action_labels),
        action_dependencies_original_full=_deep_thaw(
            blueprint.original_dependencies
        ),
        action_dependencies_full=_deep_thaw(blueprint.expanded_dependencies),
        initial_database=copy.deepcopy(initial_databases[0]),
        dep_param=copy.deepcopy(realization.dependency_parameters),
        list_post_generation_info=copy.deepcopy(post_generation_info),
    )
    task_info = build_repaired_task_sequence_additional_info(
        sequence_identity=_deep_thaw(blueprint.sequence_identity),
        display_results=display_results,
        actual_results=actual_results,
        list_user_known_redaction_plan_info=copy.deepcopy(redaction_plan_info),
    )
    validate_repaired_task_info_replay_evidence_schema(
        tasks_info={blueprint.sequence_id: task_info},
        classifications={
            blueprint.sequence_id: RepairClassification.REPAIRED
        },
    )
    from env.gen_helpers.generation_dry_run import (
        _canonical_versioned_replay_evidence,
    )

    termination, canonical_actuals = _canonical_versioned_replay_evidence(
        task, task_info
    )
    if (
        termination is not None
        or canonical_actuals is None
        or len(canonical_actuals) != action_count
    ):
        raise ValueError("realization did not produce complete canonical replay evidence")
    return task, task_info


def _validation_decision(value: Any) -> tuple[bool, str]:
    if type(value) is CompleteValidationDecision:
        if type(value.accepted) is not bool:
            raise ValueError("complete validator acceptance flag is malformed")
        if value.reason is not None and type(value.reason) is not str:
            raise ValueError("complete validator rejection reason is malformed")
        return value.accepted, value.reason or ""
    if type(value) is bool:
        return value, ""
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and type(value[0]) is bool
        and isinstance(value[1], str)
    ):
        return value
    raise ValueError("complete validator returned a malformed decision")


def _complete_validation_retry_index(
    value: Any,
    blueprint: FrozenSequenceBlueprint,
) -> int:
    default_index = len(blueprint.actions) - 1
    if type(value) is not CompleteValidationDecision:
        return default_index
    from env.gen_helpers.generation_dry_run import GenerationValidationPlan

    artifact = value.artifact
    if type(artifact) is not GenerationValidationPlan:
        return default_index
    diagnostic = artifact.sequence_diagnostics.get(blueprint.sequence_id)
    if type(diagnostic) is not dict:
        return default_index
    context = diagnostic.get("context")
    if type(context) is not dict:
        return default_index
    for key in ("step_index", "terminal_step_index"):
        candidate = context.get(key)
        if type(candidate) is int and 0 <= candidate < len(blueprint.actions):
            return candidate
    return default_index


def _validated_admission(value: Any) -> BlueprintAdmissibilityDecision:
    if type(value) is not BlueprintAdmissibilityDecision:
        raise TypeError("planner returned an untrusted admission object")
    if type(value.admitted) is not bool:
        raise ValueError("planner admission flag is malformed")
    if value.planning_result is not None and type(value.planning_result) is not SequencePlanningResult:
        raise ValueError("planner admission contains a malformed planning result")
    if not isinstance(value.validator_errors, list) or any(
        type(item) is not str for item in value.validator_errors
    ):
        raise ValueError("planner admission contains malformed validator errors")
    if type(value.usage_entries) is not list:
        raise ValueError("planner admission contains malformed usage entries")
    canonical_usage = [
        _canonical_usage_entry(item) for item in value.usage_entries
    ]
    planning_result = (
        None
        if value.planning_result is None
        else SequencePlanningResult.model_validate(
            value.planning_result.model_dump(mode="python")
        )
    )
    canonical_errors = (
        ["planner returned no planning result"]
        if planning_result is None
        else validate_sequence_planning_result(planning_result)
    )
    if value.validator_errors != canonical_errors:
        raise ValueError("planner admission validator disposition is inconsistent")
    expected_admitted = bool(
        planning_result is not None
        and planning_result.decision != "reject"
        and not canonical_errors
    )
    if value.admitted is not expected_admitted:
        raise ValueError("planner admission flag is inconsistent")
    return BlueprintAdmissibilityDecision(
        admitted=value.admitted,
        planning_result=planning_result,
        validator_errors=list(value.validator_errors),
        usage_entries=canonical_usage,
    )


def _validated_planner_admission(
    value: Any,
) -> tuple[BlueprintAdmissibilityDecision, tuple[Mapping[str, Any], ...]]:
    if type(value) is FixedBlueprintPlannerAdmission:
        if type(value.diagnostics) is not tuple:
            raise ValueError("planner admission diagnostics must be a tuple")
        return (
            _validated_admission(value.admission),
            _canonical_diagnostics(value.diagnostics),
        )
    return _validated_admission(value), ()


def build_future_aware_regeneration_runtime(
    *,
    database_filter: Any,
    client: Any,
    planner_client: Any,
    critic_client: Any,
    chatgpt_kwargs: dict[str, Any],
    planner_chatgpt_kwargs: dict[str, Any],
    critic_chatgpt_kwargs: dict[str, Any],
    prompting_static_info: tuple,
    prompting_constructed_info: tuple,
    verification_static_info: tuple,
    indent_amount: int,
    assist_name: str,
    global_seed: int,
    complete_validator: Callable[[Mapping[str, Any], Mapping[str, Any]], Any],
    status_callback: Callable[[str], None] | None = None,
) -> FutureAwareRegenerationRuntime:
    """Bind already-authorized clients to the ordinary future-aware adapters."""
    from env import generation_planned
    from env.gen_helpers.planner import service as planner_service
    from env.gen_helpers.task_generation import (
        _provider_evidence_phase,
        _provider_evidence_scope,
    )
    from llm.helpers.memory_cache import bypass_local_response_cache

    provider_evidence_binding = _OperationProviderEvidenceBinding()

    async def planner(
        *,
        requirements: PlannerRequirements,
        evidence: PlannerEvidencePacket,
        confirmation: bool,
        planner_max_retries: int,
        _operation_provider_evidence_binding: Any = None,
    ) -> FixedBlueprintPlannerAdmission:
        operation_requirements = requirements.model_copy(deep=True)
        if (
            confirmation
            and _PLANNER_CONFIRMATION_REQUIREMENT
            not in operation_requirements.prompt_requirements
        ):
            operation_requirements.prompt_requirements.append(
                _PLANNER_CONFIRMATION_REQUIREMENT
            )
        operation_binding = (
            _operation_provider_evidence_binding
            if type(_operation_provider_evidence_binding)
            is _OperationProviderEvidenceBinding
            else provider_evidence_binding
        )
        operation_provider_evidence = operation_binding.collector
        usage_entries: list[Any] = []
        diagnostics: list[dict[str, Any]] = []
        checkpoint = operation_provider_evidence.checkpoint()
        try:
            with _provider_evidence_scope(
                operation_provider_evidence
            ), _provider_evidence_phase(
                "planner"
            ), bypass_local_response_cache():
                planning_result = (
                    await planner_service.async_generate_sequence_planning_result(
                        domain_str=evidence.domain,
                        actions=[],
                        action_task_results=[],
                        constr_action_results=[],
                        requirements=operation_requirements,
                        evidence=evidence,
                        client=planner_client,
                        planner_chatgpt_kwargs=planner_chatgpt_kwargs,
                        planner_max_retries=planner_max_retries,
                        status_callback=status_callback,
                        _usage_entries_out=usage_entries,
                        _attempt_evidence_out=diagnostics,
                    )
                )
        except Exception as error:
            provider_usage, provider_diagnostics = (
                operation_provider_evidence.evidence_since(checkpoint)
            )
            (
                malformed_evidence,
                exceptional_usage,
                exceptional_diagnostics,
                access_errors,
            ) = _safe_exception_metadata(error)
            selected_usage = (
                provider_usage
                if provider_usage
                else _authoritative_partial_entries(
                    usage_entries, exceptional_usage
                )
            )
            selected_diagnostics: Any = (
                diagnostics
                if diagnostics
                else exceptional_diagnostics
            )
            partial_usage, canonical_diagnostics, evidence_error = (
                _safe_evidence_groups(
                    selected_usage,
                    ("provider diagnostics", provider_diagnostics),
                    ("planner diagnostics", selected_diagnostics),
                    access_errors=access_errors,
                )
            )
            raise RegenerationAdapterFailure(
                evidence_error or error,
                partial_usage=partial_usage,
                partial_diagnostics=canonical_diagnostics,
                malformed_evidence=(
                    malformed_evidence or evidence_error is not None
                ),
            ) from error
        provider_usage, provider_diagnostics = (
            operation_provider_evidence.evidence_since(checkpoint)
        )
        canonical_diagnostics, evidence_error = _canonical_diagnostic_groups(
            ("provider diagnostics", provider_diagnostics),
            ("planner diagnostics", diagnostics),
        )
        if evidence_error is not None:
            raise RegenerationAdapterFailure(
                evidence_error,
                partial_usage=tuple(provider_usage or usage_entries),
                partial_diagnostics=canonical_diagnostics,
                malformed_evidence=True,
            )
        validation_errors = validate_sequence_planning_result(planning_result)
        return FixedBlueprintPlannerAdmission(
            admission=BlueprintAdmissibilityDecision(
                admitted=(
                    planning_result.decision != "reject" and not validation_errors
                ),
                planning_result=planning_result,
                validator_errors=validation_errors,
                usage_entries=(list(provider_usage) if provider_usage else usage_entries),
            ),
            diagnostics=canonical_diagnostics,
        )

    async def realize(
        request: FixedBlueprintGenerationRequest,
    ) -> RealizationOutcome:
        operation_binding = (
            request._provider_evidence_binding
            if type(request._provider_evidence_binding)
            is _OperationProviderEvidenceBinding
            else provider_evidence_binding
        )
        operation_provider_evidence = operation_binding.collector
        blueprint = request.blueprint
        action_task_perms = [
            dict(step) for step in blueprint.constraint_assignments
        ]
        action_task_results = [
            int(value) for value in blueprint.expected_successes
        ]
        sequence_seed: Any = blueprint.sequence_seed
        usage_entries: list[Any] = []
        diagnostics: list[dict[str, Any]] = []
        ordinary_retry_outcomes: list[
            generation_planned.OrdinaryGenerationRetryOutcome
        ] = []
        ordinary_complete_checkpoints: list[
            generation_planned.OrdinaryGenerationCheckpoint
        ] = []

        def ordinary_retry_outcome() -> Any:
            if not ordinary_retry_outcomes:
                return None
            if (
                len(ordinary_retry_outcomes) != 1
                or type(ordinary_retry_outcomes[0])
                is not generation_planned.OrdinaryGenerationRetryOutcome
            ):
                raise ValueError("ordinary generation retry outcome is malformed")
            return ordinary_retry_outcomes[0]

        def ordinary_retry_evidence(
            entries: tuple[Mapping[str, Any], ...],
        ) -> tuple[
            Any,
            tuple[Mapping[str, Any], ...],
            Exception | None,
        ]:
            try:
                return ordinary_retry_outcome(), entries, None
            except Exception as error:
                validation_error = ValueError(
                    f"ordinary generation retry outcome: {error}"
                )
                return (
                    None,
                    (*entries, _evidence_validation_diagnostic(validation_error)),
                    validation_error,
                )

        checkpoint = operation_provider_evidence.checkpoint()
        try:
            with _provider_evidence_scope(
                operation_provider_evidence
            ), _provider_evidence_phase(
                "realization"
            ), bypass_local_response_cache():
                result = await generation_planned.async_generate_task_sequence_planned(
                    actions=list(blueprint.actions),
                    action_task_perms=action_task_perms,
                    action_task_results=action_task_results,
                    constr_action_results=list(
                        blueprint.constraint_action_labels
                    ),
                    sequence_filter=request.operation_sequence_filter,
                    list_sequence_prompt=list(request.list_sequence_prompt),
                    sequence_filter_verifier=request.sequence_filter_verifier,
                    database_filter=database_filter,
                    client=client,
                    chatgpt_kwargs=chatgpt_kwargs,
                    critic_chatgpt_kwargs=critic_chatgpt_kwargs,
                    indent_amount=indent_amount,
                    prompting_static_info=prompting_static_info,
                    prompting_constructed_info=prompting_constructed_info,
                    verification_static_info=verification_static_info,
                    verification_constructed_info=(
                        _deep_thaw(blueprint.expanded_dependencies),
                        _deep_thaw(blueprint.enriched_dependencies),
                        {
                            action: set(parameters)
                            for action, parameters in blueprint.action_parameters.items()
                        },
                    ),
                    assist_name=assist_name,
                    generation_limit_task=request.generation_limit_task,
                    generation_limit_taskseq=request.generation_limit_taskseq,
                    global_seed=global_seed,
                    admitted_planning_result=request.planning_result,
                    planner_evidence=request.planner_evidence,
                    status_callback=status_callback,
                    seq_seed=sequence_seed,
                    critic_client=critic_client,
                    usage_collector=usage_entries,
                    attempt_evidence_collector=diagnostics,
                    targeted_retry_guidance_prompts=(
                        request.retry_guidance_prompts
                        if request.retry_guidance_prompts
                        else (
                            ()
                            if request.prior_validation_reason is None
                            else (request.prior_validation_reason,)
                        )
                    ),
                    retry_attempt_offset=request.ordinary_attempt_offset,
                    targeted_retry_outcome_out=ordinary_retry_outcomes,
                    targeted_complete_checkpoint_out=(
                        ordinary_complete_checkpoints
                    ),
                    targeted_realization_checkpoint=(
                        request.realization_checkpoint
                    ),
                )
        except Exception as error:
            provider_usage, provider_diagnostics = (
                operation_provider_evidence.evidence_since(checkpoint)
            )
            (
                malformed_evidence,
                exceptional_usage,
                exceptional_diagnostics,
                access_errors,
            ) = _safe_exception_metadata(error)
            selected_usage = (
                provider_usage
                if provider_usage
                else _authoritative_partial_entries(
                    usage_entries, exceptional_usage
                )
            )
            selected_diagnostics: Any = (
                diagnostics
                if diagnostics
                else exceptional_diagnostics
            )
            partial_usage, canonical_diagnostics, evidence_error = (
                _safe_evidence_groups(
                    selected_usage,
                    ("provider diagnostics", provider_diagnostics),
                    ("ordinary diagnostics", selected_diagnostics),
                    access_errors=access_errors,
                )
            )
            retry_outcome, canonical_diagnostics, retry_outcome_error = (
                ordinary_retry_evidence(canonical_diagnostics)
            )
            raise RegenerationAdapterFailure(
                evidence_error or retry_outcome_error or error,
                partial_usage=partial_usage,
                partial_diagnostics=canonical_diagnostics,
                malformed_evidence=(
                    malformed_evidence
                    or evidence_error is not None
                    or retry_outcome_error is not None
                ),
                retry_outcome=retry_outcome,
            ) from error
        try:
            provider_usage, provider_diagnostics = (
                operation_provider_evidence.evidence_since(checkpoint)
            )
            canonical_diagnostics, evidence_error = _canonical_diagnostic_groups(
                ("provider diagnostics", provider_diagnostics),
                ("ordinary diagnostics", diagnostics),
            )
            if evidence_error is not None:
                retry_outcome, canonical_diagnostics, retry_outcome_error = (
                    ordinary_retry_evidence(canonical_diagnostics)
                )
                raise RegenerationAdapterFailure(
                    retry_outcome_error or evidence_error,
                    partial_usage=tuple(
                        provider_usage or usage_entries
                    ),
                    partial_diagnostics=canonical_diagnostics,
                    malformed_evidence=True,
                    retry_outcome=retry_outcome,
                )
            if type(result) is not tuple or len(result) != 7:
                raise ValueError("malformed ordinary generation result tuple")
            (
                initial_databases,
                dependency_parameters,
                user_knowns,
                post_generation_info,
                verification_results,
                returned_usage_entries,
                redaction_plan_info,
            ) = result
            retry_outcome = ordinary_retry_outcome()
            if retry_outcome is not None:
                if ordinary_complete_checkpoints:
                    raise ValueError(
                        "partial realization cannot carry a complete checkpoint"
                    )
                canonical_usage = tuple(
                    _canonical_usage_entry(entry)
                    for entry in (
                        provider_usage
                        or _authoritative_partial_entries(
                            usage_entries,
                            returned_usage_entries,
                        )
                    )
                )
                directive = retry_outcome.directive
                if retry_outcome.checkpoint is not None:
                    checkpoint_value = retry_outcome.checkpoint
                    expected_history = list(
                        generation_planned._thaw_checkpoint_value(
                            checkpoint_value.database_history
                        )
                    )
                    expected_dependency_parameters = (
                        generation_planned._thaw_checkpoint_value(
                            checkpoint_value.dependency_parameters
                        )
                    )
                    expected_user_knowns = list(
                        generation_planned._thaw_checkpoint_value(
                            checkpoint_value.accepted_user_known_prefix
                        )
                    )
                    expected_verification = list(
                        generation_planned._thaw_checkpoint_value(
                            checkpoint_value.verification_results
                        )
                    )
                    if (
                        initial_databases != expected_history
                        or dependency_parameters
                        != expected_dependency_parameters
                        or user_knowns != expected_user_knowns
                        or verification_results != expected_verification
                        or post_generation_info != []
                        or redaction_plan_info != []
                    ):
                        raise ValueError(
                            "inconsistent partial checkpoint evidence"
                        )
                elif any(
                    value not in ([], {})
                    for value in (
                        initial_databases,
                        dependency_parameters,
                        user_knowns,
                        post_generation_info,
                        verification_results,
                        redaction_plan_info,
                    )
                ):
                    raise ValueError(
                        "inconsistent initial-state partial evidence"
                    )
                return RetryablePartialRealization(
                    checkpoint=retry_outcome.checkpoint,
                    failed_index=retry_outcome.failed_index,
                    directive=directive,
                    initial_state_escalation_evidence=(
                        retry_outcome.initial_state_escalation_evidence
                    ),
                    usage_entries=canonical_usage,
                    diagnostics=canonical_diagnostics,
                )
            expected_database_history_length = len(blueprint.actions) + 1
            if (
                type(initial_databases) is not list
                or len(initial_databases)
                != expected_database_history_length
                or any(
                    type(database_snapshot) is not dict
                    for database_snapshot in initial_databases
                )
            ):
                raise ValueError(
                    "ordinary database history must contain exactly one "
                    "initial state and one post-action state per blueprint "
                    "action"
                )
            if (
                len(ordinary_complete_checkpoints) != 1
                or type(ordinary_complete_checkpoints[0])
                is not generation_planned.OrdinaryGenerationCheckpoint
            ):
                raise ValueError(
                    "complete realization checkpoint is malformed"
                )
            complete_checkpoint = ordinary_complete_checkpoints[0]
            if list(
                generation_planned._thaw_checkpoint_value(
                    complete_checkpoint.database_history
                )
            ) != initial_databases:
                raise ValueError(
                    "complete realization checkpoint history is inconsistent"
                )
            realization = FixedBlueprintRealization(
                initial_databases=[initial_databases[0]],
                dependency_parameters=dependency_parameters,
                user_knowns=user_knowns,
                post_generation_info=post_generation_info,
                verification_results=verification_results,
                usage_entries=list(
                    provider_usage
                    or _authoritative_partial_entries(
                        usage_entries, returned_usage_entries
                    )
                ),
                redaction_plan_info=redaction_plan_info,
                checkpoint=complete_checkpoint,
                diagnostics=canonical_diagnostics,
            )
            return _validated_realization(realization, blueprint)
        except RegenerationAdapterFailure:
            raise
        except Exception as error:
            malformed_error = ValueError(
                f"malformed ordinary generation result: {error}"
            )
            retry_outcome, canonical_diagnostics, retry_outcome_error = (
                ordinary_retry_evidence(canonical_diagnostics)
            )
            raise RegenerationAdapterFailure(
                retry_outcome_error or malformed_error,
                partial_usage=tuple(
                    provider_usage or usage_entries
                ),
                partial_diagnostics=canonical_diagnostics,
                malformed_evidence=retry_outcome_error is not None,
                retry_outcome=retry_outcome,
            ) from error

    return FutureAwareRegenerationRuntime(
        planner=planner,
        realize=realize,
        complete_validator=complete_validator,
        _provider_evidence_binding=provider_evidence_binding,
    )


async def regenerate_fixed_blueprint(
    *,
    preflight: FrozenBlueprintPreflight,
    target: FrozenBlueprintTarget,
    runtime_factory: Callable[[], Any],
    regeneration_limit_task: int = 5,
    regeneration_limit_taskseq_multiplier: int = 2,
    regeneration_planner_max_retries: int = 5,
    run_acceptance: CumulativeRegenerationRun | None = None,
    capture_cancellation: bool = False,
) -> FixedBlueprintRegenerationResult:
    """Realize one future-aware frozen blueprint without persistence or scheduling."""

    async def await_blocking_validation(
        callback: Callable[..., Any],
        *callback_args: Any,
    ) -> tuple[Any, bool]:
        if not capture_cancellation:
            return await asyncio.to_thread(callback, *callback_args), False
        task = asyncio.create_task(
            asyncio.to_thread(callback, *callback_args)
        )
        cancellation_requested = False
        while True:
            try:
                return (
                    await asyncio.shield(task),
                    cancellation_requested,
                )
            except asyncio.CancelledError:
                cancellation_requested = True
                if task.done():
                    try:
                        return task.result(), True
                    except BaseException as error:
                        return error, True
            except BaseException as error:
                if cancellation_requested:
                    return error, True
                raise

    generation_type = target.source_run_identity.payload["generation_type"]
    if run_acceptance is not None and type(run_acceptance) is not CumulativeRegenerationRun:
        return _regeneration_result(
            status="REGENERATION_UNAVAILABLE",
            target=target,
            reason="cumulative source-run acceptance is malformed",
        )
    if generation_type != "future_aware":
        return _regeneration_result(
            status="REGENERATION_UNAVAILABLE",
            target=target,
            reason=f"targeted regeneration is unavailable for {generation_type}",
        )
    if not isinstance(preflight, FrozenBlueprintPreflight):
        return _regeneration_result(
            status="REGENERATION_UNAVAILABLE",
            target=target,
            reason="frozen-blueprint preflight is unavailable",
        )
    try:
        preflight._require_trusted()
        if (
            preflight.status != "READY"
            or preflight.blueprints is None
            or target not in preflight.blueprints
        ):
            preflight_reason = (
                preflight.results[target].reason
                if target in preflight.results
                else "target was not preflighted"
            )
            return _regeneration_result(
                status="REGENERATION_UNAVAILABLE",
                target=target,
                reason="frozen-blueprint preflight did not release the target: "
                + preflight_reason,
            )
        blueprint = preflight.blueprints[target]
        requirements, evidence = preflight.planner_inputs(target)
        (
            assertion_filter,
            runtime_filter,
            sealed_filter_fingerprint,
        ) = preflight._operation_sequence_filters(target)
        persisted_limit = blueprint.run_args["generation_limit_taskseq"]
        if type(persisted_limit) is not int or persisted_limit <= 0:
            raise ValueError("persisted generation_limit_taskseq is invalid")
        if (
            type(regeneration_limit_task) is not int
            or regeneration_limit_task <= 0
            or type(regeneration_limit_taskseq_multiplier) is not int
            or regeneration_limit_taskseq_multiplier <= 0
            or type(regeneration_planner_max_retries) is not int
            or regeneration_planner_max_retries < 0
        ):
            raise ValueError("regeneration retry limits are invalid")
        resolved_limit = persisted_limit * regeneration_limit_taskseq_multiplier
    except Exception as error:
        return _regeneration_result(
            status="REGENERATION_UNAVAILABLE",
            target=target,
            reason=f"{type(error).__name__}: {error}",
        )

    try:
        (
            list_sequence_prompt,
            _assertion_verifier,
            assertion_fingerprint,
        ) = _sequence_filter_assertion(assertion_filter, blueprint)
        if assertion_fingerprint != sealed_filter_fingerprint:
            raise ValueError(
                "sequence-filter assertion fingerprint disagrees with preflight"
            )
        if list_sequence_prompt != evidence.deterministic_filter_guidance:
            raise ValueError(
                "sequence filter guidance disagrees with frozen planner evidence"
            )
    except Exception as error:
        return _regeneration_result(
            status="REGENERATION_UNAVAILABLE",
            target=target,
            resolved_generation_limit_task=regeneration_limit_task,
            resolved_generation_limit_taskseq=resolved_limit,
            reason=f"{type(error).__name__}: {error}",
        )

    attempts: list[RegenerationAttemptEvidence] = []
    try:
        runtime = runtime_factory()
        if type(runtime) is not FutureAwareRegenerationRuntime:
            raise TypeError("runtime factory returned an untrusted runtime")
        operation_provider_evidence_binding = _OperationProviderEvidenceBinding()

        def revalidate_runtime_filter() -> tuple[list[str], Any]:
            (
                current_sequence_prompt,
                current_verifier,
                current_fingerprint,
            ) = _sequence_filter_assertion(runtime_filter, blueprint)
            if current_fingerprint != sealed_filter_fingerprint:
                raise ValueError(
                    "runtime sequence-filter fingerprint disagrees with preflight"
                )
            if current_sequence_prompt != evidence.deterministic_filter_guidance:
                raise ValueError(
                    "sequence filter guidance disagrees with frozen planner evidence"
                )
            return current_sequence_prompt, current_verifier

        (
            list_sequence_prompt,
            sequence_filter_verifier,
        ) = revalidate_runtime_filter()
    except Exception as error:
        return _regeneration_result(
            status="REGENERATION_UNAVAILABLE",
            target=target,
            resolved_generation_limit_task=regeneration_limit_task,
            resolved_generation_limit_taskseq=resolved_limit,
            reason=f"{type(error).__name__}: {error}",
        )

    admitted_planning_result: SequencePlanningResult | None = None
    first_rejection_completion_id: str | None = None
    for confirmation_index in range(2):
        planner_requirements = requirements.model_copy(deep=True)
        if confirmation_index:
            planner_requirements.prompt_requirements.append(
                _PLANNER_CONFIRMATION_REQUIREMENT
            )
        raw_admission: Any = None
        cancellation_checkpoint = operation_provider_evidence_binding.collector.checkpoint()
        try:
            raw_admission = await runtime.planner(
                requirements=planner_requirements,
                evidence=evidence.model_copy(deep=True),
                confirmation=bool(confirmation_index),
                planner_max_retries=regeneration_planner_max_retries,
                _operation_provider_evidence_binding=(
                    operation_provider_evidence_binding
                ),
            )
        except asyncio.CancelledError:
            if not capture_cancellation:
                raise
            usage, diagnostics = (
                operation_provider_evidence_binding.collector.evidence_since(
                    cancellation_checkpoint
                )
            )
            canonical_diagnostics, evidence_error = _canonical_diagnostic_groups(
                ("cancelled planner diagnostics", diagnostics),
            )
            del evidence_error
            attempts.append(
                RegenerationAttemptEvidence(
                    phase="planner",
                    attempt=confirmation_index + 1,
                    disposition="CANCELLED",
                    rationale="operation cancelled",
                    usage_entries=tuple(usage),
                    diagnostics=canonical_diagnostics,
                )
            )
            return _regeneration_result(
                status="CANCELLED",
                target=target,
                attempts=attempts,
                resolved_generation_limit_task=regeneration_limit_task,
                resolved_generation_limit_taskseq=resolved_limit,
                reason="operation cancelled",
            )
        except Exception as error:
            (
                malformed_evidence,
                raw_usage,
                raw_diagnostics,
                access_errors,
            ) = _safe_exception_metadata(error)
            (
                failure_usage,
                failure_diagnostics,
                evidence_error,
            ) = _safe_evidence_groups(
                raw_usage,
                ("planner exception diagnostics", raw_diagnostics),
                access_errors=access_errors,
            )
            malformed_evidence = malformed_evidence or evidence_error is not None
            attempts.append(
                RegenerationAttemptEvidence(
                    phase="planner",
                    attempt=confirmation_index + 1,
                    disposition=(
                        "STRUCTURAL_EXHAUSTION"
                        if malformed_evidence
                        else "PROVIDER_EXHAUSTION"
                    ),
                    rationale=f"{type(error).__name__}: {error}",
                    usage_entries=failure_usage,
                    diagnostics=failure_diagnostics,
                )
            )
            return _regeneration_result(
                status="REGENERATION_EXHAUSTED",
                target=target,
                attempts=attempts,
                resolved_generation_limit_task=regeneration_limit_task,
                resolved_generation_limit_taskseq=resolved_limit,
                reason=str(error),
            )
        try:
            admission, admission_diagnostics = _validated_planner_admission(
                raw_admission
            )
        except Exception as error:
            raw_planning_result, planning_result_access_error = (
                _safe_evidence_field(
                    raw_admission, "planning_result", None
                )
            )
            planning_result_evidence = (
                _deep_freeze(raw_planning_result.model_dump(mode="python"))
                if type(raw_planning_result) is SequencePlanningResult
                else None
            )
            raw_usage, usage_access_error = _safe_evidence_field(
                raw_admission, "usage_entries", ()
            )
            raw_diagnostics, diagnostics_access_error = _safe_evidence_field(
                raw_admission, "diagnostics", ()
            )
            access_errors = tuple(
                access_error
                for access_error in (
                    planning_result_access_error,
                    usage_access_error,
                    diagnostics_access_error,
                )
                if access_error is not None
            )
            safe_usage, safe_diagnostics, _evidence_error = _safe_evidence_groups(
                raw_usage,
                (
                    "planner admission diagnostics",
                    raw_diagnostics,
                ),
                access_errors=access_errors,
            )
            structural_diagnostic = _canonical_diagnostics(
                (
                    {
                        "phase": "planner",
                        "validation_errors": (str(error),),
                    },
                )
            )
            attempts.append(
                RegenerationAttemptEvidence(
                    phase="planner",
                    attempt=confirmation_index + 1,
                    disposition="STRUCTURAL_EXHAUSTION",
                    rationale=f"{type(error).__name__}: {error}",
                    planning_result=planning_result_evidence,
                    validation_errors=(str(error),),
                    usage_entries=safe_usage,
                    diagnostics=(*safe_diagnostics, *structural_diagnostic),
                )
            )
            return _regeneration_result(
                status="REGENERATION_EXHAUSTED",
                target=target,
                attempts=attempts,
                resolved_generation_limit_task=regeneration_limit_task,
                resolved_generation_limit_taskseq=resolved_limit,
                reason=f"planner returned a malformed admission: {error}",
            )
        try:
            (
                list_sequence_prompt,
                sequence_filter_verifier,
            ) = revalidate_runtime_filter()
        except Exception as error:
            return _regeneration_result(
                status="REGENERATION_UNAVAILABLE",
                target=target,
                attempts=attempts,
                resolved_generation_limit_task=regeneration_limit_task,
                resolved_generation_limit_taskseq=resolved_limit,
                reason=f"{type(error).__name__}: {error}",
            )
        planning_result = admission.planning_result
        validation_errors = list(admission.validator_errors)
        if validation_errors:
            attempts.append(
                RegenerationAttemptEvidence(
                    phase="planner",
                    attempt=confirmation_index + 1,
                    disposition="STRUCTURAL_EXHAUSTION",
                    rationale=(planning_result.rationale if planning_result else ""),
                    planning_result=(
                        _deep_freeze(planning_result.model_dump(mode="python"))
                        if planning_result is not None
                        else None
                    ),
                    validation_errors=tuple(validation_errors),
                    usage_entries=tuple(admission.usage_entries),
                    diagnostics=admission_diagnostics,
                )
            )
            return _regeneration_result(
                status="REGENERATION_EXHAUSTED",
                target=target,
                attempts=attempts,
                resolved_generation_limit_task=regeneration_limit_task,
                resolved_generation_limit_taskseq=resolved_limit,
                reason=(
                    "planner structural retries exhausted: "
                    + "; ".join(validation_errors)
                ),
            )
        assert planning_result is not None
        if planning_result.decision == "reject":
            rejection_call_ids = [
                diagnostic["call_id"]
                for diagnostic in admission_diagnostics
                if type(diagnostic.get("call_id")) is str
            ]
            rejection_completion_id = (
                rejection_call_ids[-1] if rejection_call_ids else None
            )
            rejection_has_local_replay = any(
                diagnostic.get("local_cache_hit") is True
                for diagnostic in admission_diagnostics
            )
            attempts.append(
                RegenerationAttemptEvidence(
                    phase="planner",
                    attempt=confirmation_index + 1,
                    disposition="VALID_REJECT",
                    rationale=planning_result.rationale,
                    planning_result=_deep_freeze(
                        planning_result.model_dump(mode="python")
                    ),
                    usage_entries=tuple(admission.usage_entries),
                    diagnostics=admission_diagnostics,
                )
            )
            if confirmation_index == 0:
                if not rejection_has_local_replay:
                    first_rejection_completion_id = (
                        rejection_completion_id
                    )
                continue
            if (
                rejection_has_local_replay
                or first_rejection_completion_id is None
                or rejection_completion_id is None
                or rejection_completion_id
                == first_rejection_completion_id
            ):
                return _regeneration_result(
                    status="REGENERATION_EXHAUSTED",
                    target=target,
                    attempts=attempts,
                    resolved_generation_limit_task=regeneration_limit_task,
                    resolved_generation_limit_taskseq=resolved_limit,
                    reason=(
                        "two rejects lacked distinct uncached planner "
                        "completions"
                    ),
                )
            return _regeneration_result(
                status="UNSATISFIABLE_BLUEPRINT",
                target=target,
                attempts=attempts,
                resolved_generation_limit_task=regeneration_limit_task,
                resolved_generation_limit_taskseq=resolved_limit,
                reason="two independent planner admissions rejected the blueprint",
            )
        attempts.append(
            RegenerationAttemptEvidence(
                phase="planner",
                attempt=confirmation_index + 1,
                disposition="ADMITTED",
                rationale=planning_result.rationale,
                planning_result=_deep_freeze(
                    planning_result.model_dump(mode="python")
                ),
                usage_entries=tuple(admission.usage_entries),
                diagnostics=admission_diagnostics,
            )
        )
        admitted_planning_result = planning_result
        break

    if admitted_planning_result is None:
        return _regeneration_result(
            status="REGENERATION_EXHAUSTED",
            target=target,
            attempts=attempts,
            resolved_generation_limit_task=regeneration_limit_task,
            resolved_generation_limit_taskseq=resolved_limit,
            reason="planner admission ended without a decision",
        )

    prior_validation_reason: str | None = None
    retry_guidance_prompts: tuple[str, ...] = ()
    ordinary_attempt_offset = 0
    realization_checkpoint: OrdinaryGenerationCheckpoint | None = None

    def merge_retry_guidance(*groups: tuple[str, ...]) -> tuple[str, ...]:
        merged: list[str] = []
        for group in groups:
            for prompt in group:
                if prompt and prompt not in merged:
                    merged.append(prompt)
        return tuple(merged)

    for sequence_attempt in range(1, resolved_limit + 1):
        try:
            (
                list_sequence_prompt,
                sequence_filter_verifier,
            ) = revalidate_runtime_filter()
        except Exception as error:
            return _regeneration_result(
                status="REGENERATION_UNAVAILABLE",
                target=target,
                attempts=attempts,
                resolved_generation_limit_task=regeneration_limit_task,
                resolved_generation_limit_taskseq=resolved_limit,
                reason=f"{type(error).__name__}: {error}",
            )
        request = FixedBlueprintGenerationRequest(
            blueprint=blueprint,
            planning_result=admitted_planning_result.model_copy(deep=True),
            planner_evidence=evidence.model_copy(deep=True),
            list_sequence_prompt=tuple(list_sequence_prompt),
            sequence_filter_verifier=(
                None
                if sequence_filter_verifier is None
                else _SemanticCallableGuard(sequence_filter_verifier)
            ),
            operation_sequence_filter=_SemanticSequenceFilterGuard(
                runtime_filter
            ),
            generation_limit_task=regeneration_limit_task,
            generation_limit_taskseq=1,
            sequence_attempt=sequence_attempt,
            prior_validation_reason=prior_validation_reason,
            retry_guidance_prompts=retry_guidance_prompts,
            ordinary_attempt_offset=ordinary_attempt_offset,
            realization_checkpoint=realization_checkpoint,
            _provider_evidence_binding=operation_provider_evidence_binding,
        )
        realization: RealizationOutcome | None = None
        cancellation_checkpoint = operation_provider_evidence_binding.collector.checkpoint()
        try:
            realization = await runtime.realize(request)
        except asyncio.CancelledError:
            if not capture_cancellation:
                raise
            usage, diagnostics = (
                operation_provider_evidence_binding.collector.evidence_since(
                    cancellation_checkpoint
                )
            )
            canonical_diagnostics, evidence_error = _canonical_diagnostic_groups(
                ("cancelled realization diagnostics", diagnostics),
            )
            del evidence_error
            attempts.append(
                RegenerationAttemptEvidence(
                    phase="realization",
                    attempt=sequence_attempt,
                    disposition="CANCELLED",
                    rationale="operation cancelled",
                    usage_entries=tuple(usage),
                    diagnostics=canonical_diagnostics,
                )
            )
            return _regeneration_result(
                status="CANCELLED",
                target=target,
                attempts=attempts,
                resolved_generation_limit_task=regeneration_limit_task,
                resolved_generation_limit_taskseq=resolved_limit,
                reason="operation cancelled",
            )
        except Exception as error:
            (
                malformed_evidence,
                raw_usage,
                raw_diagnostics,
                access_errors,
            ) = _safe_exception_metadata(error)
            retry_outcome, retry_outcome_access_error = _safe_exception_retry_outcome(
                error
            )
            if retry_outcome_access_error is not None:
                access_errors = (*access_errors, retry_outcome_access_error)
            (
                failure_usage,
                failure_diagnostics,
                evidence_error,
            ) = _safe_evidence_groups(
                raw_usage,
                ("realization exception diagnostics", raw_diagnostics),
                access_errors=access_errors,
            )
            malformed_evidence = malformed_evidence or evidence_error is not None
            attempts.append(
                RegenerationAttemptEvidence(
                    phase="realization",
                    attempt=sequence_attempt,
                    disposition=(
                        "MALFORMED_REALIZATION_RETRY"
                        if malformed_evidence
                        else "REALIZATION_RETRY"
                    ),
                    rationale=f"{type(error).__name__}: {error}",
                    usage_entries=failure_usage,
                    diagnostics=failure_diagnostics,
                )
            )
            if retry_outcome is not None:
                from env.generation_planned import OrdinaryGenerationRetryOutcome

                if (
                    type(retry_outcome) is not OrdinaryGenerationRetryOutcome
                    or retry_outcome.directive.next_attempt_offset
                    <= ordinary_attempt_offset
                ):
                    return _regeneration_result(
                        status="REGENERATION_UNAVAILABLE",
                        target=target,
                        attempts=attempts,
                        resolved_generation_limit_task=regeneration_limit_task,
                        resolved_generation_limit_taskseq=resolved_limit,
                        reason="ordinary generation retry outcome is malformed",
                    )
                retry_guidance_prompts = merge_retry_guidance(
                    retry_guidance_prompts,
                    retry_outcome.directive.guidance_prompts,
                )
                ordinary_attempt_offset = (
                    retry_outcome.directive.next_attempt_offset
                )
                realization_checkpoint = (
                    retry_outcome.checkpoint
                    if retry_outcome.directive.stage == "user_known_suffix"
                    else None
                )
            else:
                ordinary_attempt_offset += 1
            continue
        if type(realization) is RetryablePartialRealization:
            from env.generation_planned import (
                OrdinaryGenerationCheckpoint,
                OrdinaryGenerationRetryDirective,
                OrdinaryInitialStateEscalationEvidence,
            )

            directive = realization.directive
            if (
                type(directive) is not OrdinaryGenerationRetryDirective
                or directive.next_attempt_offset <= ordinary_attempt_offset
            ):
                return _regeneration_result(
                    status="REGENERATION_UNAVAILABLE",
                    target=target,
                    attempts=attempts,
                    resolved_generation_limit_task=regeneration_limit_task,
                    resolved_generation_limit_taskseq=resolved_limit,
                    reason="ordinary generation retry directive is malformed",
                )
            disposition = "PARTIAL_REALIZATION_RETRY"
            if directive.stage == "user_known_suffix":
                if (
                    type(realization.checkpoint)
                    is not OrdinaryGenerationCheckpoint
                    or realization.failed_index
                    != realization.checkpoint.next_action_index
                ):
                    return _regeneration_result(
                        status="REGENERATION_UNAVAILABLE",
                        target=target,
                        attempts=attempts,
                        resolved_generation_limit_task=(
                            regeneration_limit_task
                        ),
                        resolved_generation_limit_taskseq=resolved_limit,
                        reason="ordinary realization checkpoint is malformed",
                )
                realization_checkpoint = realization.checkpoint
            else:
                escalation_evidence = (
                    realization.initial_state_escalation_evidence
                )
                if realization.checkpoint is not None:
                    if (
                        type(realization.checkpoint)
                        is not OrdinaryGenerationCheckpoint
                        or type(realization.failed_index) is not int
                        or realization.failed_index
                        != realization.checkpoint.next_action_index
                        or type(escalation_evidence)
                        is not OrdinaryInitialStateEscalationEvidence
                        or escalation_evidence.action_index
                        != realization.failed_index
                    ):
                        return _regeneration_result(
                            status="REGENERATION_UNAVAILABLE",
                            target=target,
                            attempts=attempts,
                            resolved_generation_limit_task=(
                                regeneration_limit_task
                            ),
                            resolved_generation_limit_taskseq=resolved_limit,
                            reason=(
                                "ordinary initial-state escalation evidence "
                                "is malformed"
                            ),
                        )
                    disposition = "INITIAL_STATE_ESCALATION_RETRY"
                elif (
                    realization.failed_index is not None
                    or escalation_evidence is not None
                ):
                    return _regeneration_result(
                        status="REGENERATION_UNAVAILABLE",
                        target=target,
                        attempts=attempts,
                        resolved_generation_limit_task=(
                            regeneration_limit_task
                        ),
                        resolved_generation_limit_taskseq=resolved_limit,
                        reason="ordinary initial-state retry is malformed",
                    )
                realization_checkpoint = None
            control_diagnostics = realization.diagnostics
            if disposition == "INITIAL_STATE_ESCALATION_RETRY":
                control_diagnostics = (
                    *control_diagnostics,
                    *_canonical_diagnostics(
                        (
                            {
                                "phase": "realization_control",
                                "disposition": "initial_state_escalation",
                                "reason": (
                                    realization
                                    .initial_state_escalation_evidence.reason
                                ),
                            },
                        )
                    ),
                )
            attempts.append(
                RegenerationAttemptEvidence(
                    phase="realization",
                    attempt=sequence_attempt,
                    disposition=disposition,
                    rationale="; ".join(directive.guidance_prompts),
                    usage_entries=realization.usage_entries,
                    diagnostics=control_diagnostics,
                )
            )
            retry_guidance_prompts = merge_retry_guidance(
                retry_guidance_prompts,
                directive.guidance_prompts,
            )
            ordinary_attempt_offset = directive.next_attempt_offset
            continue
        if type(realization) is TerminalRealizationFailure:
            attempts.append(
                RegenerationAttemptEvidence(
                    phase="realization",
                    attempt=sequence_attempt,
                    disposition="TERMINAL_REALIZATION_FAILURE",
                    rationale=realization.reason,
                    usage_entries=realization.usage_entries,
                    diagnostics=realization.diagnostics,
                )
            )
            return _regeneration_result(
                status="REGENERATION_UNAVAILABLE",
                target=target,
                attempts=attempts,
                resolved_generation_limit_task=regeneration_limit_task,
                resolved_generation_limit_taskseq=resolved_limit,
                reason=realization.reason,
            )
        try:
            (
                list_sequence_prompt,
                sequence_filter_verifier,
            ) = revalidate_runtime_filter()
        except Exception as error:
            safe_usage, safe_diagnostics = _safe_realization_evidence(
                realization,
            )
            attempts.append(
                RegenerationAttemptEvidence(
                    phase="realization",
                    attempt=sequence_attempt,
                    disposition="REALIZATION_RETRY",
                    rationale=f"{type(error).__name__}: {error}",
                    usage_entries=safe_usage,
                    diagnostics=safe_diagnostics,
                )
            )
            return _regeneration_result(
                status="REGENERATION_UNAVAILABLE",
                target=target,
                attempts=attempts,
                resolved_generation_limit_task=regeneration_limit_task,
                resolved_generation_limit_taskseq=resolved_limit,
                reason=f"{type(error).__name__}: {error}",
            )
        try:
            realization = _validated_realization(
                realization,
                blueprint,
            )
        except Exception as error:
            _log_targeted_decision(
                phase="adapter_validation",
                attempt=sequence_attempt,
                decision="reject",
                reason=f"{type(error).__name__}: {error}",
            )
            safe_usage, safe_diagnostics = _safe_realization_evidence(
                realization,
            )
            attempts.append(
                RegenerationAttemptEvidence(
                    phase="realization",
                    attempt=sequence_attempt,
                    disposition="MALFORMED_REALIZATION_RETRY",
                    rationale=f"{type(error).__name__}: {error}",
                    usage_entries=safe_usage,
                    diagnostics=safe_diagnostics,
                )
            )
            ordinary_attempt_offset += 1
            continue
        _log_targeted_decision(
            phase="adapter_validation",
            attempt=sequence_attempt,
            decision="accept",
        )
        try:
            candidate_task, candidate_task_info = _complete_realization_payloads(
                realization, blueprint
            )
        except Exception as error:
            _log_targeted_decision(
                phase="payload_construction",
                attempt=sequence_attempt,
                decision="reject",
                reason=f"{type(error).__name__}: {error}",
            )
            attempts.append(
                RegenerationAttemptEvidence(
                    phase="realization",
                    attempt=sequence_attempt,
                    disposition="PAYLOAD_CONSTRUCTION_FAILURE",
                    rationale=f"{type(error).__name__}: {error}",
                    usage_entries=tuple(realization.usage_entries),
                    diagnostics=realization.diagnostics,
                )
            )
            return _regeneration_result(
                status="REGENERATION_UNAVAILABLE",
                target=target,
                attempts=attempts,
                resolved_generation_limit_task=regeneration_limit_task,
                resolved_generation_limit_taskseq=resolved_limit,
                reason=f"{type(error).__name__}: {error}",
            )
        _log_targeted_decision(
            phase="payload_construction",
            attempt=sequence_attempt,
            decision="accept",
        )
        try:
            validator_result, validation_cancelled = await await_blocking_validation(
                runtime.complete_validator,
                candidate_task,
                candidate_task_info,
            )
            if validation_cancelled:
                attempts.append(
                    RegenerationAttemptEvidence(
                        phase="realization",
                        attempt=sequence_attempt,
                        disposition="CANCELLED",
                        rationale=(
                            "operation cancelled during complete validation"
                        ),
                        usage_entries=tuple(realization.usage_entries),
                        diagnostics=realization.diagnostics,
                    )
                )
                return _regeneration_result(
                    status="CANCELLED",
                    target=target,
                    attempts=attempts,
                    resolved_generation_limit_task=regeneration_limit_task,
                    resolved_generation_limit_taskseq=resolved_limit,
                    reason="operation cancelled during complete validation",
                )
            accepted, validation_reason = _validation_decision(validator_result)
            validation_decision_result = validator_result
            _log_targeted_decision(
                phase="complete_validation",
                attempt=sequence_attempt,
                decision="accept" if accepted else "reject",
                reason=validation_reason,
                artifact=_complete_validation_artifact_summary(
                    validator_result
                ),
            )
        except Exception as error:
            _log_targeted_decision(
                phase="complete_validation",
                attempt=sequence_attempt,
                decision="infrastructure_failure",
                reason=f"{type(error).__name__}: {error}",
            )
            attempts.append(
                RegenerationAttemptEvidence(
                    phase="realization",
                    attempt=sequence_attempt,
                    disposition="VALIDATOR_INFRASTRUCTURE_FAILURE",
                    rationale=f"{type(error).__name__}: {error}",
                    usage_entries=tuple(realization.usage_entries),
                    diagnostics=realization.diagnostics,
                )
            )
            return _regeneration_result(
                status="REGENERATION_UNAVAILABLE",
                target=target,
                attempts=attempts,
                resolved_generation_limit_task=regeneration_limit_task,
                resolved_generation_limit_taskseq=resolved_limit,
                reason=f"{type(error).__name__}: {error}",
            )
        try:
            (
                list_sequence_prompt,
                sequence_filter_verifier,
            ) = revalidate_runtime_filter()
        except Exception as error:
            attempts.append(
                RegenerationAttemptEvidence(
                    phase="realization",
                    attempt=sequence_attempt,
                    disposition="REALIZATION_RETRY",
                    rationale=f"{type(error).__name__}: {error}",
                    usage_entries=tuple(realization.usage_entries),
                    diagnostics=realization.diagnostics,
                )
            )
            return _regeneration_result(
                status="REGENERATION_UNAVAILABLE",
                target=target,
                attempts=attempts,
                resolved_generation_limit_task=regeneration_limit_task,
                resolved_generation_limit_taskseq=resolved_limit,
                reason=f"{type(error).__name__}: {error}",
            )
        if accepted and run_acceptance is not None:
            try:
                (
                    acceptance_result,
                    acceptance_cancelled,
                ) = await await_blocking_validation(
                    run_acceptance.try_accept,
                    target,
                    candidate_task,
                    candidate_task_info,
                )
                if acceptance_cancelled:
                    attempts.append(
                        RegenerationAttemptEvidence(
                            phase="realization",
                            attempt=sequence_attempt,
                            disposition="CANCELLED",
                            rationale=(
                                "operation cancelled during cumulative "
                                "complete validation"
                            ),
                            usage_entries=tuple(realization.usage_entries),
                            diagnostics=realization.diagnostics,
                        )
                    )
                    return _regeneration_result(
                        status="CANCELLED",
                        target=target,
                        attempts=attempts,
                        resolved_generation_limit_task=(
                            regeneration_limit_task
                        ),
                        resolved_generation_limit_taskseq=resolved_limit,
                        reason=(
                            "operation cancelled during cumulative complete "
                            "validation"
                        ),
                    )
                accepted, cumulative_reason = _validation_decision(
                    acceptance_result
                )
                validation_decision_result = acceptance_result
                _log_targeted_decision(
                    phase="cumulative_validation",
                    attempt=sequence_attempt,
                    decision="accept" if accepted else "reject",
                    reason=cumulative_reason,
                    artifact=_complete_validation_artifact_summary(
                        acceptance_result
                    ),
                )
            except Exception as error:
                _log_targeted_decision(
                    phase="cumulative_validation",
                    attempt=sequence_attempt,
                    decision="infrastructure_failure",
                    reason=f"{type(error).__name__}: {error}",
                )
                attempts.append(
                    RegenerationAttemptEvidence(
                        phase="realization",
                        attempt=sequence_attempt,
                        disposition="VALIDATOR_INFRASTRUCTURE_FAILURE",
                        rationale=f"{type(error).__name__}: {error}",
                        usage_entries=tuple(realization.usage_entries),
                        diagnostics=realization.diagnostics,
                    )
                )
                return _regeneration_result(
                    status="REGENERATION_UNAVAILABLE",
                    target=target,
                    attempts=attempts,
                    resolved_generation_limit_task=regeneration_limit_task,
                    resolved_generation_limit_taskseq=resolved_limit,
                    reason=f"{type(error).__name__}: {error}",
                )
            validation_reason = cumulative_reason
        attempt_diagnostics = realization.diagnostics
        if not accepted:
            from env.generation_planned import (
                truncate_ordinary_generation_checkpoint,
            )

            complete_retry_index = _complete_validation_retry_index(
                validation_decision_result,
                blueprint,
            )
            realization_checkpoint = truncate_ordinary_generation_checkpoint(
                realization.checkpoint,
                next_action_index=complete_retry_index,
                admitted_planning_result=admitted_planning_result,
            )
            attempt_diagnostics = (
                *attempt_diagnostics,
                *_canonical_diagnostics(
                    (
                        {
                            "phase": "realization_control",
                            "disposition": "complete_validation_suffix_retry",
                            "failed_index": complete_retry_index,
                            "reason": validation_reason,
                        },
                    )
                ),
            )
        attempts.append(
            RegenerationAttemptEvidence(
                phase="realization",
                attempt=sequence_attempt,
                disposition=(
                    "ACCEPTED"
                    if accepted
                    else (
                        "CUMULATIVE_VALIDATOR_RETRY"
                        if run_acceptance is not None
                        else "COMPLETE_VALIDATOR_RETRY"
                    )
                ),
                rationale=validation_reason,
                usage_entries=tuple(getattr(realization, "usage_entries", ())),
                diagnostics=_canonical_diagnostics(attempt_diagnostics),
            )
        )
        if accepted:
            return _regeneration_result(
                status="REGENERATED",
                target=target,
                attempts=attempts,
                candidate_task=candidate_task,
                candidate_task_info=candidate_task_info,
                resolved_generation_limit_task=regeneration_limit_task,
                resolved_generation_limit_taskseq=resolved_limit,
            )
        prior_validation_reason = (
            validation_reason
            or "Complete candidate validation rejected the previous realization."
        )
        retry_guidance_prompts = merge_retry_guidance(
            retry_guidance_prompts,
            (prior_validation_reason,),
        )
        ordinary_attempt_offset += 1

    return _regeneration_result(
        status="REGENERATION_EXHAUSTED",
        target=target,
        attempts=attempts,
        resolved_generation_limit_task=regeneration_limit_task,
        resolved_generation_limit_taskseq=resolved_limit,
        reason="fixed-blueprint realization budget exhausted",
    )
