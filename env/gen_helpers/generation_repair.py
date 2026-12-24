"""Pure deterministic dependency comparison and repair primitives."""

import copy
from dataclasses import dataclass
from enum import Enum
from itertools import product
from typing import Any, Callable, Mapping, Sequence, TypeAlias

from env.gen_helpers.generation_diagnostics import (
    DETERMINISTIC_REPAIR_ISSUE_CODES,
    FROZEN_BLUEPRINT_TERMINAL_ISSUE_CODES,
    POST_MIGRATION_ISSUE_CODES,
    SCENARIO_REGENERATION_ISSUE_CODES,
    TERMINAL_REPAIR_UNAVAILABLE_ISSUE_CODES,
    UNAVAILABLE_OR_ERROR_ISSUE_CODES,
)

from env.helpers.dep_construction import (
    dependency_values_equal,
    dfsplace_dep_param_names,
    expand_action_dependencies_for_persistence,
    get_cl_param_mapping,
    reconstruct_enriched_action_dependencies,
)
from env.helpers.basic_operation import (
    InvalidConstraintOption,
    InvalidDependency,
    hashable_dep,
    is_optional_param_mapping,
    is_value_param_mapping,
)
from env.helpers.pruning import dfsprune_dep_pro
from env.helpers.types import Dep, is_emptyconstr
from env.gen_helpers.sequence_identity import (
    SequenceIdentity,
    build_sequence_identity,
    canonical_atomic_result,
    canonical_dependency_identity,
    canonical_hconstr_key,
    canonicalize_sequence_identity,
    constraint_name_is_negated,
    decode_constraint_result_vectors,
    dependency_truth,
    propagate_short_circuit_display_results,
    reconstruct_paired_sequence_identity,
    validate_unique_sequence_identities,
)
from env.gen_helpers.generation_outputs import (
    build_repaired_task_sequence_additional_info,
)
from env.variables import GEN_KEYS, REPLAY_EVIDENCE_SCHEMA_VERSION


ParameterMappingKey: TypeAlias = tuple[tuple[str, str], ...]
CanonicalDependencyKey: TypeAlias = str
ROLE_DECODE_WORK_LIMIT = 100_000
TRUTH_MIGRATION_ASSIGNMENT_LIMIT = 1_024


class DependencyDrift(str, Enum):
    ORIGINAL_DEPENDENCY_DRIFT = "ORIGINAL_DEPENDENCY_DRIFT"
    EXPANDED_DEPENDENCY_DRIFT = "EXPANDED_DEPENDENCY_DRIFT"
    ORIGINAL = ORIGINAL_DEPENDENCY_DRIFT
    EXPANDED = EXPANDED_DEPENDENCY_DRIFT


class RepairClassification(str, Enum):
    UNCHANGED = "UNCHANGED"
    REPAIRED = "REPAIRED"
    REGENERATION_REQUIRED = "REGENERATION_REQUIRED"
    UNSATISFIABLE_BLUEPRINT = "UNSATISFIABLE_BLUEPRINT"
    REPAIR_UNAVAILABLE = "REPAIR_UNAVAILABLE"


class TruthMigrationStatus(str, Enum):
    MIGRATED = "MIGRATED"
    UNSATISFIABLE_BLUEPRINT = "UNSATISFIABLE_BLUEPRINT"
    REPAIR_UNAVAILABLE = "REPAIR_UNAVAILABLE"


class DependencyRepairError(ValueError):
    def __init__(self, message: str):
        super().__init__(message)
        self.classification = RepairClassification.REPAIR_UNAVAILABLE


@dataclass(frozen=True)
class RepairedDependency:
    dependencies: dict[str, Dep]
    changed_actions: tuple[str, ...]


@dataclass(frozen=True)
class TruthMigrationResult:
    status: TruthMigrationStatus
    base_results: dict[tuple, int]
    display_results: dict[tuple, int]
    ignored_constraints: set[tuple]


@dataclass(frozen=True)
class SequenceTruthMigrationResult:
    status: TruthMigrationStatus
    action_task_perms: list[dict[tuple, int]]
    display_results: list[dict[tuple, int]]
    ignored_constraints: list[set[tuple]]
    sequence_identity: SequenceIdentity | None


@dataclass(frozen=True)
class GenerationRunRepairResult:
    tasks: dict[str, Any]
    tasks_info: dict[str, Any]
    classifications: dict[str, RepairClassification]
    post_repair_issues: dict[str, str]


def validate_repaired_task_info_replay_evidence_schema(
    *,
    tasks_info: Mapping[str, Any],
    classifications: Mapping[str, RepairClassification],
) -> None:
    """Require current replay evidence on every repaired task-info entry."""
    for sequence_id, classification in classifications.items():
        if classification is not RepairClassification.REPAIRED:
            continue
        task_info = tasks_info.get(sequence_id)
        if (
            not isinstance(task_info, dict)
            or type(task_info.get(GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION)) is not int
            or task_info[GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION]
            != REPLAY_EVIDENCE_SCHEMA_VERSION
        ):
            raise ValueError(
                "repaired task-info lacks current replay evidence schema"
            )


def validate_scenario_regeneration_result(
    *,
    source_tasks: Mapping[str, Any],
    source_tasks_info: Mapping[str, Any],
    source_issue_codes: Mapping[str, str],
    sequence_ids: frozenset[str],
    result: GenerationRunRepairResult,
) -> None:
    """Require a fake scenario result to replace exactly its frozen selection."""
    source_ids = set(source_tasks) | set(source_tasks_info)
    if set(source_tasks) != source_ids or set(source_tasks_info) != source_ids:
        raise ValueError("scenario regeneration source pair maps disagree")
    if not sequence_ids or not sequence_ids.issubset(source_ids):
        raise ValueError("scenario regeneration selection is invalid")
    if any(
        source_issue_codes.get(sequence_id) not in SCENARIO_REGENERATION_ISSUE_CODES
        for sequence_id in sequence_ids
    ):
        raise ValueError("scenario regeneration selection contains a non-scenario issue")
    if (
        set(result.tasks) != source_ids
        or set(result.tasks_info) != source_ids
        or set(result.classifications) != source_ids
        or result.post_repair_issues
    ):
        raise ValueError("scenario regeneration result is incomplete or malformed")
    validate_repaired_task_info_replay_evidence_schema(
        tasks_info=result.tasks_info,
        classifications=result.classifications,
    )
    for sequence_id in source_ids:
        selected = sequence_id in sequence_ids
        expected_classification = (
            RepairClassification.REPAIRED
            if selected
            else RepairClassification.UNCHANGED
        )
        if result.classifications[sequence_id] is not expected_classification:
            raise ValueError("scenario regeneration classifications disagree")
        entry_changed = (
            result.tasks[sequence_id] != source_tasks[sequence_id]
            or result.tasks_info[sequence_id] != source_tasks_info[sequence_id]
        )
        if entry_changed != selected:
            raise ValueError("scenario regeneration changed the wrong entries")


REPAIR_CLASSIFICATION_ORDER: tuple[RepairClassification, ...] = (
    RepairClassification.REPAIRED,
    RepairClassification.REPAIR_UNAVAILABLE,
    RepairClassification.UNSATISFIABLE_BLUEPRINT,
    RepairClassification.REGENERATION_REQUIRED,
    RepairClassification.UNCHANGED,
)
REPAIR_OUTCOME_METADATA_KEYS = (
    GEN_KEYS.SCHEMA_VERSION,
    GEN_KEYS.OVERALL_STATUS,
    GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION,
    GEN_KEYS.POST_REPAIR_ISSUE_CODES,
)


class InvalidRepairOutcomeMetadata(ValueError):
    """One stable failure type for malformed pair-level repair metadata."""

    def __init__(self, reason: str):
        super().__init__(f"repair outcome metadata is invalid: {reason}")


def _canonical_repair_sequence_id(value: object) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        return value == f"{int(value, 16):0{len(value)}X}"
    except ValueError:
        return False


def validate_repair_outcome_metadata(
    metadata: object,
    *,
    sequence_ids: set[str],
) -> None:
    """Validate one canonical metadata block against its exact pair IDs."""
    if not isinstance(metadata, dict) or tuple(metadata) != REPAIR_OUTCOME_METADATA_KEYS:
        raise InvalidRepairOutcomeMetadata("schema keys or order disagree")
    if type(metadata[GEN_KEYS.SCHEMA_VERSION]) is not int or (
        metadata[GEN_KEYS.SCHEMA_VERSION] != 1
    ):
        raise InvalidRepairOutcomeMetadata("schema version is unsupported")
    overall_status = metadata[GEN_KEYS.OVERALL_STATUS]
    if type(overall_status) is not str or overall_status not in {"complete", "mixed"}:
        raise InvalidRepairOutcomeMetadata("overall status is unsupported")

    groups = metadata[GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION]
    classification_names = tuple(
        classification.value for classification in REPAIR_CLASSIFICATION_ORDER
    )
    if not isinstance(groups, dict) or tuple(groups) != classification_names:
        raise InvalidRepairOutcomeMetadata("classification keys or order disagree")
    grouped_sequence_ids: list[str] = []
    for classification_name in classification_names:
        classified_ids = groups[classification_name]
        if (
            not isinstance(classified_ids, list)
            or not all(
                _canonical_repair_sequence_id(sequence_id)
                for sequence_id in classified_ids
            )
            or classified_ids != sorted(classified_ids)
            or len(classified_ids) != len(set(classified_ids))
        ):
            raise InvalidRepairOutcomeMetadata(
                "classification sequence IDs are malformed"
            )
        grouped_sequence_ids.extend(classified_ids)
    if len(grouped_sequence_ids) != len(set(grouped_sequence_ids)) or set(
        grouped_sequence_ids
    ) != sequence_ids:
        raise InvalidRepairOutcomeMetadata("classification coverage disagrees")

    repaired_ids = set(groups[RepairClassification.REPAIRED.value])
    if not repaired_ids:
        raise InvalidRepairOutcomeMetadata("at least one repaired sequence is required")
    post_repair_issues = metadata[GEN_KEYS.POST_REPAIR_ISSUE_CODES]
    if (
        not isinstance(post_repair_issues, dict)
        or not all(isinstance(sequence_id, str) for sequence_id in post_repair_issues)
        or list(post_repair_issues) != sorted(post_repair_issues)
        or not set(post_repair_issues).issubset(repaired_ids)
        or not all(
            type(issue_code) is str
            and issue_code in POST_MIGRATION_ISSUE_CODES
            for issue_code in post_repair_issues.values()
        )
    ):
        raise InvalidRepairOutcomeMetadata("post-repair issue relationships are invalid")

    has_terminal_classification = any(
        groups[classification.value]
        for classification in (
            RepairClassification.REPAIR_UNAVAILABLE,
            RepairClassification.UNSATISFIABLE_BLUEPRINT,
            RepairClassification.REGENERATION_REQUIRED,
        )
    )
    expected_status = (
        "mixed"
        if has_terminal_classification or post_repair_issues
        else "complete"
    )
    if overall_status != expected_status:
        raise InvalidRepairOutcomeMetadata("overall status disagrees with outcomes")


def build_repair_outcome_metadata(
    result: GenerationRunRepairResult,
) -> dict[str, Any]:
    """Build the deterministic pair-level summary for one repair result."""
    if not all(
        isinstance(value, dict)
        for value in (
            result.tasks,
            result.tasks_info,
            result.classifications,
            result.post_repair_issues,
        )
    ):
        raise InvalidRepairOutcomeMetadata("repair result maps are malformed")
    sequence_ids = set(result.tasks) | set(result.tasks_info)
    if (
        not all(isinstance(sequence_id, str) for sequence_id in sequence_ids)
        or set(result.classifications) != sequence_ids
        or not all(
            isinstance(sequence_id, str)
            and type(classification) is RepairClassification
            for sequence_id, classification in result.classifications.items()
        )
    ):
        raise InvalidRepairOutcomeMetadata("repair result classifications disagree")
    if not all(
        isinstance(sequence_id, str)
        for sequence_id in result.post_repair_issues
    ):
        raise InvalidRepairOutcomeMetadata("post-repair issue IDs are malformed")
    sequence_ids_by_classification = {
        classification.value: sorted(
            sequence_id
            for sequence_id, actual in result.classifications.items()
            if actual is classification
        )
        for classification in REPAIR_CLASSIFICATION_ORDER
    }
    post_repair_issue_codes = {
        sequence_id: result.post_repair_issues[sequence_id]
        for sequence_id in sorted(result.post_repair_issues)
    }
    complete = (
        all(
            classification
            in {RepairClassification.REPAIRED, RepairClassification.UNCHANGED}
            for classification in result.classifications.values()
        )
        and not post_repair_issue_codes
    )
    metadata = {
        GEN_KEYS.SCHEMA_VERSION: 1,
        GEN_KEYS.OVERALL_STATUS: "complete" if complete else "mixed",
        GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION: sequence_ids_by_classification,
        GEN_KEYS.POST_REPAIR_ISSUE_CODES: post_repair_issue_codes,
    }
    validate_repair_outcome_metadata(metadata, sequence_ids=sequence_ids)
    return metadata


@dataclass(frozen=True)
class SequenceRepairReplayResult:
    actual_results: list[dict[tuple, int]]
    issue_code: str | None
    terminal_step_index: int | None = None
    unreached_step_indices: tuple[int, ...] = ()


SequenceRepairReplayCallback: TypeAlias = Callable[
    [str, dict[str, Any], dict[str, Any], list[dict[tuple, int]]],
    SequenceRepairReplayResult,
]


def _repair_authorized_original_dependency(
    stored_original: Mapping[str, Dep],
    current_original_variants: Mapping[str, Sequence[Dep]],
    *,
    domain: str | None,
    constraint_links: Mapping[str, tuple[str, dict[str, str]] | str],
    constraint_dependencies: Mapping[str, Dep],
    action_innate_dependencies: Mapping[str, Dep],
    action_parameters: Mapping[str, set[str]],
    current_required_dependencies: Mapping[str, Dep],
    current_customizable_dependencies: Mapping[str, Dep | list[Dep]],
) -> RepairedDependency:
    if domain not in {"abcd", "bank"}:
        raise DependencyRepairError(
            "authored dependency migration is not approved for this domain"
        )
    if set(stored_original) != set(current_original_variants):
        raise DependencyRepairError(
            "authored dependency maps do not cover the same action set"
        )
    if domain == "bank" and (
        set(current_required_dependencies) != set(stored_original)
        or set(current_customizable_dependencies) != set(stored_original)
    ):
        raise DependencyRepairError(
            "current authored dependency unit metadata is incomplete"
        )
    stored_enriched = reconstruct_enriched_action_dependencies(
        stored_original,
        constraint_links=constraint_links,
        action_innate_dependencies=action_innate_dependencies,
        constraint_dependencies=constraint_dependencies,
        action_parameters=action_parameters,
        prune_dep=True,
    )
    repaired = copy.deepcopy(dict(stored_original))
    changed_actions: list[str] = []
    for action, stored_dependency in stored_original.items():
        variants = current_original_variants[action]
        exact_matches = [
            variant
            for variant in variants
            if dependency_values_equal(stored_dependency, variant)
        ]
        if len(exact_matches) == 1:
            continue
        if len(exact_matches) > 1:
            raise DependencyRepairError(
                f"authored dependency repair for action {action!r} is ambiguous"
            )

        generic_matches: list[Dep] = []
        if domain == "bank":
            current_unit_factors = _current_authored_factor_identities(
                variants,
                current_required_dependencies[action],
                current_customizable_dependencies[action],
            )
            current_signless_factors = {
                signless for signless, _signed in current_unit_factors
            }
            preserved_signed_factors = {
                signed
                for signless, signed in _top_level_authored_factor_identities(
                    stored_dependency
                )
                if signless in current_signless_factors
            }
            for variant in variants:
                candidate_original = copy.deepcopy(dict(stored_original))
                candidate_original[action] = copy.deepcopy(variant)
                candidate_enriched = reconstruct_enriched_action_dependencies(
                    candidate_original,
                    constraint_links=constraint_links,
                    action_innate_dependencies=action_innate_dependencies,
                    constraint_dependencies=constraint_dependencies,
                    action_parameters=action_parameters,
                    prune_dep=True,
                )
                candidate_signed_factors = {
                    signed
                    for _signless, signed in _top_level_authored_factor_identities(
                        variant
                    )
                }
                if preserved_signed_factors.issubset(
                    candidate_signed_factors
                ) and all(
                    canonical_dependency_identity(
                        stored_enriched[enriched_action]
                    )
                    == canonical_dependency_identity(
                        candidate_enriched[enriched_action]
                    )
                    for enriched_action in stored_enriched
                ):
                    generic_matches.append(variant)
        if len(generic_matches) > 1:
            raise DependencyRepairError(
                f"canonical authored dependency repair for action {action!r} "
                "is ambiguous"
            )
        candidates = generic_matches
        if not candidates and domain == "abcd":
            candidates = [
                variant
                for variant in variants
                if _is_approved_abcd_authored_transition(
                    action, stored_dependency, variant
                )
            ]
        if len(candidates) != 1:
            raise DependencyRepairError(
                f"authored dependency repair for action {action!r} has "
                f"{len(candidates)} approved current candidates"
            )
        repaired[action] = copy.deepcopy(candidates[0])
        changed_actions.append(action)
    if not changed_actions:
        raise DependencyRepairError("authored dependency repair made no change")
    return RepairedDependency(repaired, tuple(sorted(changed_actions)))


def _current_authored_factor_identities(
    variants: Sequence[Dep],
    required_dependency: Dep,
    customizable_dependencies: Dep | list[Dep],
) -> set[tuple[Any, Any]]:
    customizable_units = (
        customizable_dependencies
        if isinstance(customizable_dependencies, list)
        else [customizable_dependencies]
    )
    identities: set[tuple[Any, Any]] = set()
    for dependency in (required_dependency, *customizable_units, *variants):
        identities.update(_top_level_authored_factor_identities(dependency))
    return identities


def _top_level_authored_factor_identities(
    dependency: Dep,
) -> set[tuple[Any, Any]]:
    factors = (
        dependency[1]
        if isinstance(dependency, (list, tuple))
        and len(dependency) == 2
        and dependency[0] == "and"
        and isinstance(dependency[1], (list, tuple))
        else [dependency]
    )
    return {
        (
            canonical_dependency_identity(factor),
            _canonical_signed_dependency_identity(factor),
        )
        for factor in factors
    }


def _canonical_signed_dependency_identity(dependency: Any) -> Any:
    if is_emptyconstr(dependency):
        return dependency
    if not isinstance(dependency, (list, tuple)) or not dependency:
        raise DependencyRepairError("authored dependency factor is malformed")
    option = dependency[0]
    if option == "single":
        canonical = canonical_dependency_identity(dependency)
        if not isinstance(canonical, tuple) or len(canonical) != 3:
            raise DependencyRepairError(
                "authored single dependency factor is malformed"
            )
        return ("single", dependency[1], canonical[2])
    if option not in {"and", "or", "chain", "gate"}:
        raise DependencyRepairError(
            f"authored dependency factor option {option!r} is invalid"
        )
    children = tuple(
        _canonical_signed_dependency_identity(child) for child in dependency[1]
    )
    if option in {"and", "or"}:
        children = tuple(sorted(children, key=repr))
    return option, children


def _is_approved_abcd_authored_transition(
    action: str,
    stored_dependency: Dep,
    candidate: Dep,
) -> bool:
    factors = (
        list(candidate[1])
        if isinstance(candidate, tuple)
        and len(candidate) == 2
        and candidate[0] == "and"
        and isinstance(candidate[1], list)
        else [candidate]
    )
    transformed: list[Dep] = []
    capacity_count = 0
    lifecycle_count = 0
    for factor in factors:
        single_parts = _single_dependency_parts(factor)
        if single_parts is None:
            transformed.append(copy.deepcopy(factor))
            continue
        name, params = single_parts
        if action in {"initiate_refund", "update_refund"} and (
            name == "all_products_refundable"
        ):
            capacity_count += 1
            continue
        if action == "return_item" and name == "all_products_returnable":
            capacity_count += 1
            transformed.append(
                ("single", "all_products_purchased", copy.deepcopy(params))
            )
            continue
        if action == "update_refund" and name == "refund_updateable":
            lifecycle_count += 1
            transformed.append(
                ("single", "refund_initiated", copy.deepcopy(params))
            )
            continue
        transformed.append(copy.deepcopy(factor))
    if action == "initiate_refund":
        valid_counts = capacity_count == 1 and lifecycle_count == 0
    elif action == "update_refund":
        valid_counts = capacity_count == 1 and lifecycle_count == 1
    elif action == "return_item":
        valid_counts = capacity_count == 1 and lifecycle_count == 0
    else:
        return False
    if not valid_counts:
        return False
    if not transformed:
        inverse: Dep = None
    elif len(transformed) == 1:
        inverse = transformed[0]
    else:
        inverse = dfsprune_dep_pro(("and", transformed))
    return dependency_values_equal(stored_dependency, inverse)


def _single_dependency_parts(
    dependency: Dep,
) -> tuple[str, dict[str, str] | None] | None:
    if not isinstance(dependency, tuple) or len(dependency) != 3:
        return None
    option, name, params = dependency
    if (
        option != "single"
        or not isinstance(name, str)
        or (
            params is not None
            and (
                not isinstance(params, dict)
                or not all(
                    isinstance(key, str) and isinstance(value, str)
                    for key, value in params.items()
                )
            )
        )
    ):
        return None
    return name, params


def _reconstruct_persisted_historical_dependencies(
    actions: list[str],
    identity: SequenceIdentity,
    stored_authored_enriched: Mapping[str, Dep],
) -> dict[str, Dep]:
    step_keys = identity["step_keys"]
    if len(actions) != len(step_keys):
        raise DependencyRepairError(
            "persisted historical identity does not align with actions"
        )
    reconstructed: dict[str, Dep] = {}
    signs_by_action: dict[str, dict[tuple, set[bool]]] = {}
    for action in set(actions):
        if action not in stored_authored_enriched:
            raise DependencyRepairError(
                f"persisted historical dependency for action {action!r} is unavailable"
            )
        signs: dict[tuple, set[bool]] = {}
        for key, negated in _dependency_literals(stored_authored_enriched[action]):
            signs.setdefault(key, set()).add(negated)
        signs_by_action[action] = signs
    for action, step_key in zip(actions, step_keys):
        if step_key[0] != action:
            raise DependencyRepairError(
                "persisted historical identity action order disagrees"
            )
        stored_enriched_dependency = stored_authored_enriched[action]
        if canonical_dependency_identity(stored_enriched_dependency) == step_key[1]:
            dependency = _restore_structurally_aligned_historical_signs(
                step_key[1],
                _canonical_dependency_with_signs(stored_enriched_dependency),
            )
        else:
            dependency = _restore_historical_dependency_signs(
                step_key[1], signs_by_action[action]
            )
        previous = reconstructed.get(action)
        if previous is not None and not dependency_values_equal(previous, dependency):
            raise DependencyRepairError(
                f"persisted historical dependency for action {action!r} is ambiguous"
            )
        reconstructed[action] = dependency
    return reconstructed


def _canonical_dependency_with_signs(dependency: Any) -> Any:
    if is_emptyconstr(dependency):
        return dependency
    if not isinstance(dependency, (list, tuple)) or not dependency:
        raise DependencyRepairError("stored enriched dependency is malformed")
    option = dependency[0]
    if option == "single":
        canonical = canonical_dependency_identity(dependency)
        if not isinstance(canonical, tuple) or len(canonical) != 3:
            raise DependencyRepairError("stored enriched single is malformed")
        return "single", dependency[1], canonical[2]
    if option not in {"and", "or", "chain", "gate"}:
        raise DependencyRepairError(
            f"stored enriched dependency option {option!r} is invalid"
        )
    children = list(dependency[1])
    if option in {"and", "or"}:
        children.sort(key=lambda child: repr(canonical_dependency_identity(child)))
    return (
        option,
        tuple(_canonical_dependency_with_signs(child) for child in children),
    )


def _restore_structurally_aligned_historical_signs(
    canonical_dependency: Any,
    signed_dependency: Any,
) -> Dep:
    if is_emptyconstr(canonical_dependency):
        if canonical_dependency != signed_dependency:
            raise DependencyRepairError(
                "persisted and stored enriched empty dependencies disagree"
            )
        return canonical_dependency
    if not (
        isinstance(canonical_dependency, (list, tuple))
        and isinstance(signed_dependency, (list, tuple))
        and canonical_dependency
        and signed_dependency
        and canonical_dependency[0] == signed_dependency[0]
    ):
        raise DependencyRepairError(
            "persisted and stored enriched dependency shapes disagree"
        )
    option = canonical_dependency[0]
    if option == "single":
        if canonical_dependency[1:] != (
            signed_dependency[1].removeprefix("not "),
            signed_dependency[2],
        ):
            raise DependencyRepairError(
                "persisted and stored enriched single dependencies disagree"
            )
        raw_params = signed_dependency[2]
        params = (
            None
            if raw_params is None
            else dict(zip(raw_params[::2], raw_params[1::2]))
        )
        return "single", signed_dependency[1], params
    if option not in {"and", "or", "chain", "gate"} or len(
        canonical_dependency[1]
    ) != len(signed_dependency[1]):
        raise DependencyRepairError(
            "persisted and stored enriched combination dependencies disagree"
        )
    return (
        option,
        [
            _restore_structurally_aligned_historical_signs(
                canonical_child,
                signed_child,
            )
            for canonical_child, signed_child in zip(
                canonical_dependency[1], signed_dependency[1]
            )
        ],
    )


def _restore_historical_dependency_signs(
    canonical_dependency: Any,
    signs: Mapping[tuple, set[bool]],
) -> Dep:
    if is_emptyconstr(canonical_dependency):
        return canonical_dependency
    if not isinstance(canonical_dependency, (list, tuple)) or not canonical_dependency:
        raise DependencyRepairError("persisted historical dependency is malformed")
    option = canonical_dependency[0]
    if option == "single":
        canonical_key = canonical_hconstr_key(canonical_dependency)
        matching_signs = signs.get(canonical_key, set())
        if len(matching_signs) != 1:
            raise DependencyRepairError(
                "persisted historical dependency sign is missing or ambiguous"
            )
        raw_params = canonical_dependency[2]
        if raw_params is None:
            params = None
        elif (
            isinstance(raw_params, (list, tuple))
            and len(raw_params) % 2 == 0
            and all(isinstance(part, str) for part in raw_params)
        ):
            params = dict(zip(raw_params[::2], raw_params[1::2]))
        else:
            raise DependencyRepairError(
                "persisted historical dependency parameters are malformed"
            )
        negated = next(iter(matching_signs))
        name = f"not {canonical_dependency[1]}" if negated else canonical_dependency[1]
        return ("single", name, params)
    if option not in {"and", "or", "chain", "gate"}:
        raise DependencyRepairError(
            f"persisted historical dependency option {option!r} is invalid"
        )
    return (
        option,
        [
            _restore_historical_dependency_signs(child, signs)
            for child in canonical_dependency[1]
        ],
    )


def repair_generation_run(
    *,
    tasks: Mapping[str, Any],
    tasks_info: Mapping[str, Any],
    sequence_issue_codes: Mapping[str, str],
    accepted_historical_original_drift_sequence_ids: frozenset[str] = frozenset(),
    original_drift_migration_domain: str | None = None,
    current_original_variants: Mapping[str, Sequence[Dep]],
    old_required_dependencies: Mapping[str, Dep],
    old_customizable_dependencies: Mapping[str, Dep | list[Dep]],
    current_required_dependencies: Mapping[str, Dep],
    current_customizable_dependencies: Mapping[str, Dep | list[Dep]],
    constraint_links: Mapping[str, tuple[str, dict[str, str]] | str],
    constraint_dependencies: Mapping[str, Dep],
    action_innate_dependencies: Mapping[str, Dep],
    action_parameters: dict[str, set[str]],
    replay_callback: SequenceRepairReplayCallback,
) -> GenerationRunRepairResult:
    repaired_tasks = copy.deepcopy(dict(tasks))
    repaired_tasks_info = copy.deepcopy(dict(tasks_info))
    classifications: dict[str, RepairClassification] = {}
    post_repair_issues: dict[str, str] = {}
    repaired_sequence_ids: list[str] = []
    for sequence_id in sorted(
        set(tasks) | set(tasks_info) | set(sequence_issue_codes), key=str
    ):
        issue_code = sequence_issue_codes.get(sequence_id)
        if issue_code is None:
            classifications[sequence_id] = RepairClassification.UNCHANGED
            continue
        if issue_code in TERMINAL_REPAIR_UNAVAILABLE_ISSUE_CODES:
            classifications[sequence_id] = RepairClassification.REPAIR_UNAVAILABLE
            continue
        if issue_code in SCENARIO_REGENERATION_ISSUE_CODES:
            classifications[sequence_id] = (
                RepairClassification.REGENERATION_REQUIRED
            )
            continue
        if issue_code in FROZEN_BLUEPRINT_TERMINAL_ISSUE_CODES:
            classifications[sequence_id] = (
                RepairClassification.UNSATISFIABLE_BLUEPRINT
            )
            continue
        if issue_code in UNAVAILABLE_OR_ERROR_ISSUE_CODES:
            classifications[sequence_id] = RepairClassification.REPAIR_UNAVAILABLE
            continue
        if issue_code not in DETERMINISTIC_REPAIR_ISSUE_CODES:
            classifications[sequence_id] = RepairClassification.REPAIR_UNAVAILABLE
            continue
        if issue_code == "EXPANDED_DEPENDENCY_DRIFT":
            classifications[sequence_id] = RepairClassification.REPAIR_UNAVAILABLE
            continue
        task = tasks.get(sequence_id)
        task_info = tasks_info.get(sequence_id)
        if not isinstance(task, dict) or not isinstance(task_info, dict):
            classifications[sequence_id] = RepairClassification.REPAIR_UNAVAILABLE
            continue
        try:
            stored_original = task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]
            stored_expanded = task[GEN_KEYS.ACTION_DEPENDENCIES]
            identity = canonicalize_sequence_identity(
                task_info[GEN_KEYS.SEQUENCE_IDENTITY]
            )
            if issue_code == "ORIGINAL_DEPENDENCY_DRIFT":
                corrected_original = _repair_authorized_original_dependency(
                    stored_original,
                    current_original_variants,
                    domain=original_drift_migration_domain,
                    constraint_links=constraint_links,
                    constraint_dependencies=constraint_dependencies,
                    action_innate_dependencies=action_innate_dependencies,
                    action_parameters=action_parameters,
                    current_required_dependencies=current_required_dependencies,
                    current_customizable_dependencies=(
                        current_customizable_dependencies
                    ),
                ).dependencies
                corrected_expanded = repair_expanded_dependency(
                    corrected_original,
                    stored_expanded,
                    constraint_links,
                    constraint_dependencies,
                    action_parameters,
                ).dependencies
                stored_authored_enriched = reconstruct_enriched_action_dependencies(
                    stored_original,
                    constraint_links=constraint_links,
                    action_innate_dependencies=action_innate_dependencies,
                    constraint_dependencies=constraint_dependencies,
                    action_parameters=action_parameters,
                    prune_dep=True,
                )
                old_enriched = _reconstruct_persisted_historical_dependencies(
                    task[GEN_KEYS.USER_GOAL_LIST],
                    identity,
                    stored_authored_enriched,
                )
            else:
                corrected_original = copy.deepcopy(stored_original)
                corrected_expanded = copy.deepcopy(stored_expanded)
                old_enriched = reconstruct_enriched_action_dependencies(
                    corrected_original,
                    constraint_links=constraint_links,
                    action_innate_dependencies=action_innate_dependencies,
                    constraint_dependencies=constraint_dependencies,
                    action_parameters=action_parameters,
                    prune_dep=True,
                )
            corrected_enriched = reconstruct_enriched_action_dependencies(
                corrected_original,
                constraint_links=constraint_links,
                action_innate_dependencies=action_innate_dependencies,
                constraint_dependencies=constraint_dependencies,
                action_parameters=action_parameters,
                prune_dep=True,
            )
            old_action_task_perms = decode_constraint_result_vectors(
                identity["constraint_results"]
            )
            migrated = migrate_sequence_truth_assignments(
                sequence_id=sequence_id,
                actions=task[GEN_KEYS.USER_GOAL_LIST],
                old_dependencies_by_action=old_enriched,
                corrected_dependencies_by_action=corrected_enriched,
                old_action_task_perms=old_action_task_perms,
                action_task_results=task[GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST],
                other_sequence_identities={},
            )
        except (
            AttributeError,
            DependencyRepairError,
            IndexError,
            InvalidConstraintOption,
            KeyError,
            TypeError,
            ValueError,
        ):
            classifications[sequence_id] = RepairClassification.REPAIR_UNAVAILABLE
            continue
        if migrated.status is TruthMigrationStatus.UNSATISFIABLE_BLUEPRINT:
            classifications[sequence_id] = (
                RepairClassification.UNSATISFIABLE_BLUEPRINT
            )
            continue
        if migrated.status is not TruthMigrationStatus.MIGRATED:
            classifications[sequence_id] = RepairClassification.REPAIR_UNAVAILABLE
            continue
        assert migrated.sequence_identity is not None
        repaired_task = copy.deepcopy(task)
        repaired_task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = corrected_original
        repaired_task[GEN_KEYS.ACTION_DEPENDENCIES] = corrected_expanded
        redaction_plan = task_info.get(
            GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST, []
        )
        if not isinstance(redaction_plan, list):
            classifications[sequence_id] = RepairClassification.REPAIR_UNAVAILABLE
            continue
        provisional_info = copy.deepcopy(task_info)
        provisional_info[GEN_KEYS.SEQUENCE_IDENTITY] = migrated.sequence_identity
        provisional_info.pop(GEN_KEYS.VERIFICATION_RESULTS_LIST, None)
        provisional_info.pop(GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION, None)
        try:
            replay = replay_callback(
                sequence_id,
                copy.deepcopy(repaired_task),
                copy.deepcopy(provisional_info),
                copy.deepcopy(migrated.display_results),
            )
            expected_step_count = len(migrated.display_results)
            actual_step_count = len(replay.actual_results)
            if actual_step_count > expected_step_count:
                raise ValueError("replay diagnostic step count exceeds sequence")
            if (
                replay.issue_code is not None
                and replay.issue_code not in POST_MIGRATION_ISSUE_CODES
            ):
                raise ValueError("replay terminal issue code is not legitimate")
            if replay.issue_code is None:
                if (
                    actual_step_count != expected_step_count
                    or replay.terminal_step_index is not None
                    or replay.unreached_step_indices
                ):
                    raise ValueError("complete replay boundary disagrees")
            elif actual_step_count == expected_step_count:
                if replay.terminal_step_index not in (
                    None,
                    expected_step_count - 1,
                ) or replay.unreached_step_indices:
                    raise ValueError("final replay terminal boundary disagrees")
            else:
                expected_unreached = tuple(
                    range(actual_step_count, expected_step_count)
                )
                if (
                    actual_step_count == 0
                    or replay.terminal_step_index != actual_step_count - 1
                    or replay.unreached_step_indices != expected_unreached
                ):
                    raise ValueError("early replay terminal boundary disagrees")
            for expected, actual in zip(
                migrated.display_results[:actual_step_count], replay.actual_results
            ):
                if set(actual) != set(expected) or any(
                    type(value) is not int or value not in (0, 1)
                    for value in actual.values()
                ):
                    raise ValueError("replay diagnostics are incomplete")
        except Exception:
            classifications[sequence_id] = RepairClassification.REPAIR_UNAVAILABLE
            continue
        repaired_info = build_repaired_task_sequence_additional_info(
            sequence_identity=migrated.sequence_identity,
            display_results=migrated.display_results,
            actual_results=replay.actual_results,
            list_user_known_redaction_plan_info=copy.deepcopy(redaction_plan),
            terminal_step_index=(
                expected_step_count - 1
                if replay.issue_code is not None
                and replay.terminal_step_index is None
                else replay.terminal_step_index
            ),
            terminal_issue_code=replay.issue_code,
            unreached_step_indices=replay.unreached_step_indices,
        )
        repaired_tasks[sequence_id] = repaired_task
        repaired_tasks_info[sequence_id] = repaired_info
        classifications[sequence_id] = RepairClassification.REPAIRED
        if replay.issue_code is not None:
            post_repair_issues[sequence_id] = replay.issue_code
        repaired_sequence_ids.append(sequence_id)

    active_repaired_ids = set(repaired_sequence_ids)
    while active_repaired_ids:
        identities: dict[str, SequenceIdentity] = {}
        ids_by_key: dict[str, list[str]] = {}
        identity_unavailable = False
        for sequence_id in set(repaired_tasks) | set(repaired_tasks_info):
            issue_code = sequence_issue_codes.get(sequence_id)
            accepted_historical_original_drift = (
                issue_code == "ORIGINAL_DEPENDENCY_DRIFT"
                and sequence_id
                in accepted_historical_original_drift_sequence_ids
            )
            if (
                issue_code
                in {"ORIGINAL_DEPENDENCY_DRIFT", "EXPANDED_DEPENDENCY_DRIFT"}
                and not accepted_historical_original_drift
                and classifications.get(sequence_id)
                is not RepairClassification.REPAIRED
            ):
                identity_unavailable = True
                continue
            task = repaired_tasks.get(sequence_id)
            task_info = repaired_tasks_info.get(sequence_id)
            identity = (
                task_info.get(GEN_KEYS.SEQUENCE_IDENTITY)
                if isinstance(task_info, dict)
                else None
            )
            try:
                if accepted_historical_original_drift:
                    if not isinstance(identity, dict):
                        raise ValueError("historical drift identity is unavailable")
                    canonical_identity = canonicalize_sequence_identity(identity)
                else:
                    canonical_identity, _enriched_dependencies = (
                        reconstruct_paired_sequence_identity(
                            task,
                            task_info,
                            expected_action_keys=set(action_parameters),
                            constraint_links=constraint_links,
                            constraint_dependencies=constraint_dependencies,
                            action_innate_dependencies=action_innate_dependencies,
                            action_parameters=action_parameters,
                            prune_dep=True,
                        )
                    )
            except (
                AttributeError,
                IndexError,
                KeyError,
                TypeError,
                ValueError,
                InvalidConstraintOption,
            ):
                identity_unavailable = True
                continue
            identities[sequence_id] = canonical_identity
            canonical_key = canonical_identity["key"]
            ids_by_key.setdefault(canonical_key, []).append(sequence_id)
        if identity_unavailable:
            for sequence_id in active_repaired_ids:
                repaired_tasks[sequence_id] = copy.deepcopy(tasks[sequence_id])
                repaired_tasks_info[sequence_id] = copy.deepcopy(
                    tasks_info[sequence_id]
                )
                classifications[sequence_id] = (
                    RepairClassification.REPAIR_UNAVAILABLE
                )
                post_repair_issues.pop(sequence_id, None)
            active_repaired_ids.clear()
            break
        duplicate_sequence_id_groups = [
            sequence_ids
            for sequence_ids in ids_by_key.values()
            if len(sequence_ids) > 1
        ]
        if any(
            active_repaired_ids.isdisjoint(sequence_ids)
            for sequence_ids in duplicate_sequence_id_groups
        ):
            for sequence_id in active_repaired_ids:
                repaired_tasks[sequence_id] = copy.deepcopy(tasks[sequence_id])
                repaired_tasks_info[sequence_id] = copy.deepcopy(
                    tasks_info[sequence_id]
                )
                classifications[sequence_id] = (
                    RepairClassification.REPAIR_UNAVAILABLE
                )
                post_repair_issues.pop(sequence_id, None)
            active_repaired_ids.clear()
            break
        colliding_repaired_ids = {
            sequence_id
            for sequence_ids in duplicate_sequence_id_groups
            for sequence_id in sequence_ids
            if sequence_id in active_repaired_ids
        }
        if not colliding_repaired_ids:
            validate_unique_sequence_identities(identities)
            break
        for sequence_id in colliding_repaired_ids:
            repaired_tasks[sequence_id] = copy.deepcopy(tasks[sequence_id])
            repaired_tasks_info[sequence_id] = copy.deepcopy(
                tasks_info[sequence_id]
            )
            classifications[sequence_id] = RepairClassification.REPAIR_UNAVAILABLE
            post_repair_issues.pop(sequence_id, None)
        active_repaired_ids -= colliding_repaired_ids
    return GenerationRunRepairResult(
        repaired_tasks, repaired_tasks_info, classifications, post_repair_issues
    )


def migrate_constraint_truth_assignment(
    old_dependency: Dep,
    corrected_dependency: Dep,
    old_base_results: Mapping[tuple, int],
    *,
    expected_result: int,
) -> TruthMigrationResult:
    try:
        expected_result = canonical_atomic_result(expected_result)
    except ValueError as error:
        raise DependencyRepairError(
            f"expected action result 0 or 1, got {expected_result!r}"
        ) from error
    normalized_old_results = _normalize_base_results(old_base_results)
    old_display_results, old_ignored_constraints = (
        propagate_short_circuit_display_results(
            old_dependency, normalized_old_results
        )
    )
    old_truth = dependency_truth(old_dependency, normalized_old_results)
    if old_truth != bool(expected_result):
        return TruthMigrationResult(
            TruthMigrationStatus.UNSATISFIABLE_BLUEPRINT,
            dict(old_base_results),
            old_display_results,
            old_ignored_constraints,
        )

    corrected_literals = _dependency_literals(corrected_dependency)
    corrected_keys = tuple(dict.fromkeys(key for key, _negated in corrected_literals))
    fixed_results = {
        key: normalized_old_results[key]
        for key in corrected_keys
        if key in normalized_old_results and key not in old_ignored_constraints
    }
    new_keys = tuple(key for key in corrected_keys if key not in fixed_results)
    preferred_base_results = {
        key: int(not negated)
        for key, negated in corrected_literals
        if key in new_keys and key not in fixed_results
    }
    old_witness = _reachable_failure_witness(
        old_dependency,
        normalized_old_results,
        old_ignored_constraints,
    )
    corrected_literal_set = set(corrected_literals)
    preserve_witness = (
        old_witness
        if not expected_result and old_witness in corrected_literal_set
        else None
    )

    best: tuple[
        tuple[int, int, tuple[int, ...]],
        dict[tuple, int],
        dict,
        set,
    ] | None = None
    if 2 ** len(new_keys) > TRUTH_MIGRATION_ASSIGNMENT_LIMIT:
        return TruthMigrationResult(
            TruthMigrationStatus.REPAIR_UNAVAILABLE,
            dict(old_base_results),
            old_display_results,
            old_ignored_constraints,
        )
    value_options = [
        (preferred_base_results[key], 1 - preferred_base_results[key])
        for key in new_keys
    ]
    for values in product(*value_options):
        candidate = {**fixed_results, **dict(zip(new_keys, values))}
        if dependency_truth(corrected_dependency, candidate) != bool(expected_result):
            continue
        display_results, ignored_constraints = (
            propagate_short_circuit_display_results(
                corrected_dependency, candidate
            )
        )
        if preserve_witness is not None:
            witness_key, witness_negated = preserve_witness
            if witness_key in ignored_constraints or _literal_truth(
                candidate[witness_key], witness_negated
            ):
                continue
        reachable_new_failures = sum(
            not _literal_truth(candidate[key], negated)
            for key, negated in corrected_literals
            if key in new_keys and key not in ignored_constraints
        )
        ignored_new_successes = sum(
            _literal_truth(candidate[key], negated)
            for key, negated in corrected_literals
            if key in new_keys and key in ignored_constraints
        )
        score = (
            reachable_new_failures,
            ignored_new_successes,
            tuple(candidate[key] for key in new_keys),
        )
        if best is None or score < best[0]:
            best = (score, candidate, display_results, ignored_constraints)

    if best is None:
        return TruthMigrationResult(
            TruthMigrationStatus.UNSATISFIABLE_BLUEPRINT,
            dict(old_base_results),
            old_display_results,
            old_ignored_constraints,
        )
    _score, base_results, display_results, ignored_constraints = best
    return TruthMigrationResult(
        TruthMigrationStatus.MIGRATED,
        base_results,
        display_results,
        ignored_constraints,
    )


def migrate_sequence_truth_assignments(
    *,
    sequence_id: str,
    actions: list[str],
    old_dependencies_by_action: Mapping[str, Dep],
    corrected_dependencies_by_action: Mapping[str, Dep],
    old_action_task_perms: list[dict[tuple, int]],
    action_task_results: list[int],
    other_sequence_identities: Mapping[str, SequenceIdentity],
) -> SequenceTruthMigrationResult:
    if not (
        len(actions) == len(old_action_task_perms) == len(action_task_results)
    ):
        raise DependencyRepairError(
            "sequence actions, truth assignments, and expected labels must align"
        )
    if any(
        action not in old_dependencies_by_action
        or action not in corrected_dependencies_by_action
        for action in actions
    ):
        raise DependencyRepairError(
            "sequence dependency metadata is incomplete for the frozen action list"
        )

    migrated_perms: list[dict[tuple, int]] = []
    display_results: list[dict[tuple, int]] = []
    ignored_constraints: list[set[tuple]] = []
    for index, action in enumerate(actions):
        migrated = migrate_constraint_truth_assignment(
            old_dependencies_by_action[action],
            corrected_dependencies_by_action[action],
            old_action_task_perms[index],
            expected_result=action_task_results[index],
        )
        if migrated.status is not TruthMigrationStatus.MIGRATED:
            old_displays: list[dict[tuple, int]] = []
            old_ignored: list[set[tuple]] = []
            for old_action, old_perm in zip(actions, old_action_task_perms):
                normalized = _normalize_base_results(old_perm)
                step_display, step_ignored = (
                    propagate_short_circuit_display_results(
                        old_dependencies_by_action[old_action], normalized
                    )
                )
                old_displays.append(step_display)
                old_ignored.append(step_ignored)
            return SequenceTruthMigrationResult(
                migrated.status,
                copy.deepcopy(old_action_task_perms),
                old_displays,
                old_ignored,
                None,
            )
        migrated_perms.append(migrated.base_results)
        display_results.append(migrated.display_results)
        ignored_constraints.append(migrated.ignored_constraints)

    sequence_identity = build_sequence_identity(
        actions,
        dict(corrected_dependencies_by_action),
        migrated_perms,
        action_task_results,
    )
    run_identities = dict(other_sequence_identities)
    if sequence_id in run_identities:
        raise ValueError(
            f"sequence ID {sequence_id!r} already has a run-wide identity"
        )
    run_identities[sequence_id] = sequence_identity
    validate_unique_sequence_identities(run_identities)
    return SequenceTruthMigrationResult(
        TruthMigrationStatus.MIGRATED,
        migrated_perms,
        display_results,
        ignored_constraints,
        sequence_identity,
    )


def _normalize_base_results(
    base_results: Mapping[tuple, int],
) -> dict[tuple, int]:
    normalized: dict[tuple, int] = {}
    for key, value in base_results.items():
        try:
            normalized_value = canonical_atomic_result(value)
        except ValueError as error:
            raise DependencyRepairError(
                f"expected atomic constraint result 0 or 1, got {value!r}"
            ) from error
        try:
            canonical = canonical_hconstr_key(key)
        except ValueError as error:
            raise DependencyRepairError(
                f"expected hashable single-constraint key, got {key!r}"
            ) from error
        if canonical in normalized:
            if normalized[canonical] != normalized_value:
                raise DependencyRepairError(
                    f"conflicting base results for constraint {canonical!r}"
                )
            raise DependencyRepairError(
                f"duplicate base results for constraint {canonical!r}"
            )
        normalized[canonical] = normalized_value
    return normalized


def _dependency_literals(dependency: Dep) -> list[tuple[tuple, bool]]:
    if is_emptyconstr(dependency):
        return []
    if dependency[0] == "single":
        canonical = canonical_dependency_identity(dependency)
        if not isinstance(canonical, tuple):
            raise DependencyRepairError(
                f"invalid canonical constraint identity for {dependency!r}"
            )
        return [(canonical, constraint_name_is_negated(dependency[1]))]
    if dependency[0] not in {"and", "or", "chain", "gate"}:
        raise DependencyRepairError(
            f"invalid dependency option {dependency[0]!r}"
        )
    return [
        literal
        for child in dependency[1]
        for literal in _dependency_literals(child)
    ]


def _literal_truth(base_result: int, negated: bool) -> bool:
    return bool(base_result) != negated


def _reachable_failure_witness(
    dependency: Dep,
    base_results: Mapping[tuple, int],
    ignored_constraints: set,
) -> tuple[tuple, bool] | None:
    for key, negated in _dependency_literals(dependency):
        if key not in ignored_constraints and not _literal_truth(
            base_results[key], negated
        ):
            return key, negated
    return None


def classify_dependency_drift(
    stored_original: Mapping[str, Dep],
    stored_expanded: Mapping[str, Dep],
    current_original_variants: Mapping[str, Sequence[Dep]],
    constraint_links: Mapping[str, tuple[str, dict[str, str]] | str],
    constraint_dependencies: Mapping[str, Dep],
    action_parameters: dict[str, set[str]],
) -> DependencyDrift | None:
    if set(stored_original) != set(current_original_variants):
        return DependencyDrift.ORIGINAL
    for action, dependency in stored_original.items():
        if not any(
            dependency_values_equal(dependency, variant)
            for variant in current_original_variants[action]
        ):
            return DependencyDrift.ORIGINAL
    repaired = repair_expanded_dependency(
        stored_original,
        stored_expanded,
        constraint_links,
        constraint_dependencies,
        action_parameters,
    )
    return DependencyDrift.EXPANDED if repaired.changed_actions else None


def repair_original_dependency(
    stored_original: Mapping[str, Dep],
    current_original_variants: Mapping[str, Sequence[Dep]],
    old_required_dependencies: Mapping[str, Dep],
    old_customizable_dependencies: Mapping[str, Dep | list[Dep]],
    current_required_dependencies: Mapping[str, Dep],
    current_customizable_dependencies: Mapping[str, Dep | list[Dep]],
) -> RepairedDependency:
    _require_complete_role_metadata(
        stored_original,
        current_original_variants,
        old_required_dependencies,
        old_customizable_dependencies,
        current_required_dependencies,
        current_customizable_dependencies,
    )
    repaired: dict[str, Dep] = {}
    changed_actions: list[str] = []
    decode_cache: dict[
        tuple[
            CanonicalDependencyKey,
            CanonicalDependencyKey,
            tuple[CanonicalDependencyKey, ...],
        ],
        tuple[tuple[int, ...], ...],
    ] = {}
    for action, stored_dependency in stored_original.items():
        variants = current_original_variants[action]
        if not variants:
            raise DependencyRepairError(
                f"authored dependency repair is unavailable for action {action!r}"
            )
        old_units = _customizable_units(old_customizable_dependencies[action])
        old_matches = _decode_authored_role_selection(
            stored_dependency,
            old_required_dependencies[action],
            old_units,
            decode_cache,
        )
        if len(old_matches) != 1:
            raise DependencyRepairError(
                f"old dependency role metadata for action {action!r} yields "
                f"{len(old_matches)} authored matches"
            )

        current_units = _customizable_units(
            current_customizable_dependencies[action]
        )
        selected_current: set[int] = set()
        for old_index in old_matches[0]:
            current_matches = [
                index
                for index, unit in enumerate(current_units)
                if dependency_values_equal(old_units[old_index], unit)
            ]
            if len(current_matches) > 1:
                raise DependencyRepairError(
                    f"current dependency role metadata for action {action!r} "
                    "contains duplicate customizable units"
                )
            if current_matches:
                selected_current.add(current_matches[0])

        candidates: list[Dep] = []
        for variant in variants:
            role_matches = _decode_authored_role_selection(
                variant,
                current_required_dependencies[action],
                current_units,
                decode_cache,
            )
            if len(role_matches) != 1:
                raise DependencyRepairError(
                    f"current authored variant for action {action!r} has "
                    f"{len(role_matches)} role matches"
                )
            if set(role_matches[0]) == selected_current:
                candidates.append(variant)

        unique_candidates: list[Dep] = []
        for candidate in candidates:
            if not any(
                dependency_values_equal(candidate, seen)
                for seen in unique_candidates
            ):
                unique_candidates.append(candidate)
        if len(unique_candidates) != 1:
            raise DependencyRepairError(
                f"authored dependency repair for action {action!r} has "
                f"{len(unique_candidates)} current candidates"
            )
        repaired_dependency = unique_candidates[0]
        repaired[action] = copy.deepcopy(repaired_dependency)
        if not dependency_values_equal(repaired_dependency, stored_dependency):
            changed_actions.append(action)

    return RepairedDependency(repaired, tuple(sorted(changed_actions)))


def _require_complete_role_metadata(
    stored_original: Mapping[str, Dep],
    current_original_variants: Mapping[str, Sequence[Dep]],
    old_required_dependencies: Mapping[str, Dep],
    old_customizable_dependencies: Mapping[str, Dep | list[Dep]],
    current_required_dependencies: Mapping[str, Dep],
    current_customizable_dependencies: Mapping[str, Dep | list[Dep]],
) -> None:
    expected_actions = set(stored_original)
    metadata = {
        "current authored variants": set(current_original_variants),
        "old required dependencies": set(old_required_dependencies),
        "old customizable dependencies": set(old_customizable_dependencies),
        "current required dependencies": set(current_required_dependencies),
        "current customizable dependencies": set(current_customizable_dependencies),
    }
    incomplete = [
        label for label, actions in metadata.items() if actions != expected_actions
    ]
    if incomplete:
        raise DependencyRepairError(
            "dependency role metadata is incomplete or inconsistent: "
            + ", ".join(incomplete)
        )


def _canonical_dependency(dependency: Dep) -> Dep:
    return (
        dependency
        if is_emptyconstr(dependency)
        else dfsprune_dep_pro(dependency)
    )


def _canonical_dependency_key(dependency: Dep) -> CanonicalDependencyKey:
    canonical = _canonical_dependency(dependency)
    if not is_emptyconstr(canonical) and canonical[0] == "and":
        factor_keys = sorted(
            repr(hashable_dep(factor)) for factor in canonical[1]
        )
        return repr(("and_multiset", tuple(factor_keys)))
    return repr(hashable_dep(canonical))


def _positive_conjunction_factor_keys(
    dependency: Dep,
) -> set[CanonicalDependencyKey] | None:
    canonical = _canonical_dependency(dependency)
    if is_emptyconstr(canonical):
        return set()
    factors = canonical[1] if canonical[0] == "and" else [canonical]
    if any(
        is_emptyconstr(factor)
        or factor[0] != "single"
        or constraint_name_is_negated(factor[1])
        for factor in factors
    ):
        return None
    return {_canonical_dependency_key(factor) for factor in factors}


def _combine_authored_dependency(current: Dep, unit: Dep) -> Dep:
    if is_emptyconstr(current):
        return _canonical_dependency(unit)
    if is_emptyconstr(unit):
        return _canonical_dependency(current)
    return dfsprune_dep_pro(("and", [current, unit]))


def _decode_positive_conjunction_selection(
    target: Dep,
    required: Dep,
    customizable: list[Dep],
) -> tuple[tuple[int, ...], ...] | None:
    target_factors = _positive_conjunction_factor_keys(target)
    required_factors = _positive_conjunction_factor_keys(required)
    customizable_factors = [
        _positive_conjunction_factor_keys(unit) for unit in customizable
    ]
    if (
        target_factors is None
        or required_factors is None
        or any(factors is None for factors in customizable_factors)
    ):
        return None
    if not required_factors.issubset(target_factors):
        return ()

    states: dict[
        frozenset[CanonicalDependencyKey],
        tuple[tuple[int, ...], ...],
    ] = {frozenset(required_factors): ((),)}
    target_state = frozenset(target_factors)
    work = 0
    for index, unit_factors in enumerate(customizable_factors):
        if unit_factors is None:
            return None
        next_states: dict[
            frozenset[CanonicalDependencyKey],
            tuple[tuple[int, ...], ...],
        ] = {}
        for covered, selections in states.items():
            options = [(covered, selections)]
            selected = covered | unit_factors
            if selected.issubset(target_state):
                options.append(
                    (
                        frozenset(selected),
                        tuple((*selection, index) for selection in selections),
                    )
                )
            for option_state, option_selections in options:
                work += 1
                if work > ROLE_DECODE_WORK_LIMIT:
                    raise DependencyRepairError(
                        "authored dependency role decoding exceeded work limit"
                    )
                existing = next_states.get(option_state, ())
                next_states[option_state] = (*existing, *option_selections)[:2]
                if (
                    option_state == target_state
                    and len(next_states[option_state]) >= 2
                ):
                    return next_states[option_state]
        states = next_states
    return states.get(target_state, ())


def _decode_authored_role_selection(
    target: Dep,
    required: Dep,
    customizable: list[Dep],
    cache: dict[
        tuple[
            CanonicalDependencyKey,
            CanonicalDependencyKey,
            tuple[CanonicalDependencyKey, ...],
        ],
        tuple[tuple[int, ...], ...],
    ],
) -> tuple[tuple[int, ...], ...]:
    canonical_target = _canonical_dependency(target)
    canonical_required = _canonical_dependency(required)
    target_key = _canonical_dependency_key(canonical_target)
    required_key = _canonical_dependency_key(canonical_required)
    customizable_keys = tuple(
        _canonical_dependency_key(unit) for unit in customizable
    )
    cache_key = (target_key, required_key, customizable_keys)
    if cache_key in cache:
        return cache[cache_key]
    if len(customizable) > ROLE_DECODE_WORK_LIMIT:
        raise DependencyRepairError("authored dependency role decoding exceeded work limit")

    positive_result = _decode_positive_conjunction_selection(
        canonical_target,
        canonical_required,
        customizable,
    )
    if positive_result is not None:
        cache[cache_key] = positive_result
        return positive_result

    states: dict[
        CanonicalDependencyKey,
        tuple[Dep, tuple[tuple[int, ...], ...]],
    ] = {
        required_key: (canonical_required, ((),))
    }
    work = 0

    for index, unit in enumerate(customizable):
        next_states: dict[
            CanonicalDependencyKey,
            tuple[Dep, tuple[tuple[int, ...], ...]],
        ] = {}
        for state_dependency, selections in states.values():
            selected_dependency = _combine_authored_dependency(
                state_dependency, unit
            )
            options = [
                (state_dependency, selections),
                (
                    selected_dependency,
                    tuple((*selection, index) for selection in selections),
                ),
            ]
            for option_dependency, option_selections in options:
                work += 1
                if work > ROLE_DECODE_WORK_LIMIT:
                    raise DependencyRepairError(
                        "authored dependency role decoding exceeded work limit"
                    )
                option_state = _canonical_dependency_key(option_dependency)
                existing_dependency, existing_selections = next_states.get(
                    option_state, (option_dependency, ())
                )
                next_states[option_state] = (
                    existing_dependency,
                    (*existing_selections, *option_selections)[:2],
                )
                if (
                    option_state == target_key
                    and len(next_states[option_state][1]) >= 2
                ):
                    result = next_states[option_state][1]
                    cache[cache_key] = result
                    return result
        states = next_states

    result = states.get(target_key, (canonical_target, ()))[1]
    cache[cache_key] = result
    return result


def repair_expanded_dependency(
    original_dependencies: Mapping[str, Dep],
    stored_expanded_dependencies: Mapping[str, Dep],
    constraint_links: Mapping[str, tuple[str, dict[str, str]] | str],
    constraint_dependencies: Mapping[str, Dep],
    action_parameters: dict[str, set[str]],
) -> RepairedDependency:
    try:
        _validate_constraint_link_closure(
            original_dependencies,
            constraint_links,
            constraint_dependencies,
            action_parameters,
        )
        expanded = expand_action_dependencies_for_persistence(
            original_dependencies,
            constraint_links,
            constraint_dependencies,
            action_parameters,
        )
    except DependencyRepairError:
        raise
    except (KeyError, InvalidDependency, InvalidConstraintOption, RecursionError) as exc:
        raise DependencyRepairError(
            f"dependency expansion is unavailable: {exc}"
        ) from exc
    changed_actions = tuple(
        sorted(
            action
            for action in set(expanded) | set(stored_expanded_dependencies)
            if action not in expanded
            or action not in stored_expanded_dependencies
            or not dependency_values_equal(
                expanded[action], stored_expanded_dependencies[action]
            )
        )
    )
    return RepairedDependency(expanded, changed_actions)


def _validate_constraint_link_closure(
    original_dependencies: Mapping[str, Dep],
    constraint_links: Mapping[str, tuple[str, dict[str, str]] | str],
    constraint_dependencies: Mapping[str, Dep],
    action_parameters: dict[str, set[str]],
) -> None:
    completed_actions: set[tuple[str, ParameterMappingKey | None]] = set()
    completed_constraints: set[
        tuple[str, ParameterMappingKey | None, tuple[str, ...]]
    ] = set()
    active_actions: set[str] = set()
    active_constraints: set[str] = set()
    constr_str_seen: dict[str, dict[tuple, dict[str, str]]] = {}

    def mapping_key(params: dict[str, str] | None) -> ParameterMappingKey | None:
        return tuple(sorted(params.items())) if params is not None else None

    def validate_single_mapping(params: object, *, label: str) -> dict[str, str] | None:
        if params is None:
            return None
        if not isinstance(params, dict) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in params.items()
        ):
            raise DependencyRepairError(f"{label} has an invalid parameter mapping")
        return params

    def substitute_dependency(
        dependency: Dep,
        outer_params: dict[str, str] | None,
        *,
        label: str,
        consuming_action_parameters: set[str] | None = None,
    ) -> Dep:
        def validate_references(part: Dep) -> None:
            if is_emptyconstr(part):
                return
            if part[0] == "single":
                raw_params = validate_single_mapping(part[2], label=label)
                for value in raw_params.values() if raw_params else ():
                    if is_value_param_mapping(value) or is_optional_param_mapping(value):
                        continue
                    if (
                        (outer_params is None or value not in outer_params)
                        and (
                            consuming_action_parameters is None
                            or value not in consuming_action_parameters
                        )
                    ):
                        raise DependencyRepairError(
                            f"{label} contains unresolved parameter {value!r}"
                        )
                return
            if part[0] not in {"and", "or", "chain", "gate"}:
                raise DependencyRepairError(
                    f"{label} uses invalid dependency option {part[0]!r}"
                )
            for child in part[1]:
                validate_references(child)

        validate_references(dependency)
        return dfsplace_dep_param_names(dependency, outer_params)

    def visit_action(action: str, params: dict[str, str] | None = None) -> None:
        if action not in original_dependencies or action not in action_parameters:
            raise DependencyRepairError(
                f"constraint-link dependency closure is unavailable for action {action!r}"
            )
        action_visit = (action, mapping_key(params))
        if action in active_actions:
            raise DependencyRepairError(
                f"circular constraint-link dependency through action {action!r}"
            )
        if action_visit in completed_actions:
            return
        active_actions.add(action)
        try:
            dependency = original_dependencies[action]
            consuming_action_parameters = set(action_parameters[action])
            if params is not None:
                dependency = substitute_dependency(
                    dependency,
                    params,
                    label=f"linked action {action!r}",
                )
                consuming_action_parameters = set(params.values())
            visit_dependency(dependency, consuming_action_parameters)
        finally:
            active_actions.remove(action)
        completed_actions.add(action_visit)

    def visit_constraint(
        constraint: str,
        params: dict[str, str] | None,
        consuming_action_parameters: set[str],
    ) -> None:
        constraint_visit = (
            constraint,
            mapping_key(params),
            tuple(sorted(consuming_action_parameters)),
        )
        if constraint in active_constraints:
            raise DependencyRepairError(
                f"circular constraint dependency at {constraint!r}"
            )
        if constraint_visit in completed_constraints:
            return
        active_constraints.add(constraint)
        try:
            _visit_constraint_body(
                constraint,
                params,
                consuming_action_parameters,
            )
        finally:
            active_constraints.remove(constraint)
        completed_constraints.add(constraint_visit)

    def _visit_constraint_body(
        constraint: str,
        params: dict[str, str] | None,
        consuming_action_parameters: set[str],
    ) -> None:
        if constraint in constraint_links and constraint_links[constraint]:
            link = constraint_links[constraint]
            if isinstance(link, tuple):
                if (
                    len(link) != 2
                    or not isinstance(link[0], str)
                    or not isinstance(link[1], dict)
                    or any(
                        not isinstance(key, str) or not isinstance(value, str)
                        for key, value in link[1].items()
                    )
                ):
                    raise DependencyRepairError(
                        f"constraint link {constraint!r} has an invalid mapping"
                    )
                linked_action = link[0]
                link_mapping = link[1]
            elif isinstance(link, str):
                linked_action = link
                link_mapping = {}
            else:
                raise DependencyRepairError(
                    f"constraint link {constraint!r} has an invalid shape"
                )
            if linked_action not in original_dependencies or linked_action not in action_parameters:
                raise DependencyRepairError(
                    f"constraint-link dependency closure is unavailable for action {linked_action!r}"
                )
            linked_parameters = action_parameters[linked_action]
            if not set(link_mapping).issubset(linked_parameters):
                raise DependencyRepairError(
                    f"constraint link {constraint!r} maps unknown linked-action parameters"
                )
            for value in link_mapping.values():
                if params is None or value not in params:
                    raise DependencyRepairError(
                        f"constraint link {constraint!r} contains unresolved parameter {value!r}"
                    )
            linked_action_result, linked_mapping = get_cl_param_mapping(
                (constraint, params),
                constraint_links,
                action_parameters,
                constr_str_seen,
            )
            if (
                linked_action_result != linked_action
                or set(linked_mapping) != linked_parameters
                or any(not isinstance(value, str) for value in linked_mapping.values())
            ):
                raise DependencyRepairError(
                    f"constraint link {constraint!r} produced an invalid parameter mapping"
                )
            visit_action(linked_action, linked_mapping)
        elif constraint in constraint_dependencies and constraint_dependencies[constraint]:
            nested = substitute_dependency(
                constraint_dependencies[constraint],
                params,
                label=f"constraint dependency {constraint!r}",
                consuming_action_parameters=consuming_action_parameters,
            )
            visit_dependency(nested, consuming_action_parameters)

    def visit_dependency(
        dependency: Dep,
        consuming_action_parameters: set[str],
    ) -> None:
        if is_emptyconstr(dependency):
            return
        if dependency[0] == "single":
            params = validate_single_mapping(
                dependency[2], label=f"constraint {dependency[1]!r}"
            )
            visit_constraint(
                dependency[1].removeprefix("not "),
                params,
                consuming_action_parameters,
            )
            return
        if dependency[0] not in {"and", "or", "chain", "gate"}:
            raise DependencyRepairError(
                f"invalid dependency option {dependency[0]!r}"
            )
        for part in dependency[1]:
            visit_dependency(part, consuming_action_parameters)

    for action in original_dependencies:
        visit_action(action)


def _customizable_units(raw: Dep | list[Dep]) -> list[Dep]:
    if isinstance(raw, list):
        return [copy.deepcopy(unit) for unit in raw if not is_emptyconstr(unit)]
    if is_emptyconstr(raw):
        return []
    return [copy.deepcopy(raw)]
