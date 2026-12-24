"""Canonical sequence identity helpers for generation sampling."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal, TypeGuard, TypedDict

from env.helpers import (
    InvalidConstraintOption,
    is_emptyconstr,
)
from env.helpers.basic_operation import InvalidDependency
from env.helpers.dep_construction import (
    expand_action_dependencies_for_persistence,
    reconstruct_enriched_action_dependencies,
)
from env.helpers.types import Constr, Dep, HConstr
from env.variables import GEN_KEYS

ConstraintResult = Literal[0, 1]
CanonicalParams = tuple[str, ...] | None
CanonicalSingle = tuple[Literal["single"], str, CanonicalParams]
CanonicalDep = tuple[Any, ...] | None | bool


class SequenceIdentity(TypedDict):
    key: str
    step_keys: list[Any]
    constraint_results: list[dict[str, ConstraintResult]]


def admit_sequence_identity(sequence_identity: SequenceIdentity, seen_sequence_keys: set[str]) -> bool:
    key = sequence_identity["key"]
    if key in seen_sequence_keys:
        return False
    seen_sequence_keys.add(key)
    return True


def gather_seen_sequence_keys_from_tasks_info(tasks_info: dict[str, Any]) -> set[str]:
    seen_sequence_keys: set[str] = set()
    complete_identities: dict[str, SequenceIdentity] = {}
    for sequence_id, task_info in tasks_info.items():
        if not isinstance(task_info, dict):
            continue
        sequence_identity = task_info.get(GEN_KEYS.SEQUENCE_IDENTITY)
        if not isinstance(sequence_identity, dict):
            continue
        key = sequence_identity.get("key")
        if {
            "key",
            "step_keys",
            "constraint_results",
        }.issubset(sequence_identity):
            complete_identities[sequence_id] = canonicalize_sequence_identity(
                sequence_identity
            )
        elif isinstance(key, str):
            seen_sequence_keys.add(key)
    validate_unique_sequence_identities(complete_identities)
    seen_sequence_keys.update(
        identity["key"] for identity in complete_identities.values()
    )
    return seen_sequence_keys


def validate_unique_sequence_identities(
    sequence_identities: dict[str, SequenceIdentity],
) -> None:
    sequence_id_by_key: dict[str, str] = {}
    for sequence_id, identity in sequence_identities.items():
        key = canonicalize_sequence_identity(identity)["key"]
        previous_id = sequence_id_by_key.get(key)
        if previous_id is not None:
            raise ValueError(
                "duplicate sequence identity for sequence IDs "
                f"{previous_id!r} and {sequence_id!r}"
            )
        sequence_id_by_key[key] = sequence_id


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _canonical_parameter_mapping(items: Any) -> tuple[str, ...]:
    pairs: list[tuple[str, str]] = []
    for key, value in items:
        if type(key) is not str or type(value) is not str:
            raise ValueError(
                "single-constraint parameters require string key/value pairs"
            )
        pairs.append((key, value))
    pairs.sort(key=lambda item: repr(item[0]))
    keys = [key for key, _value in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate single-constraint parameter key")
    return tuple(part for pair in pairs for part in pair)


def canonical_single_parameters(params: dict | tuple | list | None) -> CanonicalParams:
    """Canonicalize only the no-binding representations of single constraints."""
    if params is None or params == () or params == []:
        return None
    if isinstance(params, dict):
        canonical = _canonical_parameter_mapping(params.items())
        return canonical if canonical else None
    if isinstance(params, (tuple, list)):
        if all(
            isinstance(pair, (tuple, list)) and len(pair) == 2
            for pair in params
        ):
            return _canonical_parameter_mapping(params)
        if len(params) % 2:
            raise ValueError(
                "flat single-constraint parameters must have even key/value arity"
            )
        return _canonical_parameter_mapping(
            zip(params[::2], params[1::2])
        )
    raise TypeError(f"invalid single-constraint parameters: {params!r}")


def constraint_name_is_negated(name: str) -> bool:
    return name.startswith("not ")


def _strip_not_prefix(name: str) -> str:
    return name[len("not "):] if constraint_name_is_negated(name) else name


def _single_constraint_identity(dep: Any) -> CanonicalSingle:
    return ("single", _strip_not_prefix(dep[1]), canonical_single_parameters(dep[2]))


def canonical_dependency_identity(dep: Any) -> CanonicalDep:
    if is_emptyconstr(dep):
        return dep
    if dep[0] == "single":
        return _single_constraint_identity(dep)
    if dep[0] in {"and", "or"}:
        children = tuple(
            sorted(
                (canonical_dependency_identity(child) for child in dep[1]),
                key=_stable_json,
            )
        )
        return (dep[0], children)
    if dep[0] in {"chain", "gate"}:
        return (dep[0], tuple(canonical_dependency_identity(child) for child in dep[1]))
    raise InvalidConstraintOption(f"invalid dependency option selected: {dep[0]}")


def _hash_single_constraint(dep: Constr) -> HConstr:
    return _single_constraint_identity(dep)


def _single_dep_truth_from_base_result(dep: Constr, base_result: int) -> bool:
    return (not constraint_name_is_negated(dep[1])) == bool(base_result)


def _single_base_result_from_truth(dep: Constr, truth: bool) -> int:
    return int(bool(truth) != constraint_name_is_negated(dep[1]))


def _force_display_results_for_subtree(
    dep: Dep,
    forced_truth: bool,
    display_results: dict,
    ignored_constraints: set,
    evaluated_constraints: set,
) -> None:
    if is_emptyconstr(dep):
        return
    match dep[0]:
        case "single":
            constr_tuple = _hash_single_constraint(dep)
            if constr_tuple in evaluated_constraints:
                return
            ignored_constraints.add(constr_tuple)
            display_results[constr_tuple] = _single_base_result_from_truth(dep, forced_truth)
        case "and" | "or" | "chain" | "gate":
            for ele in dep[1]:
                _force_display_results_for_subtree(
                    ele,
                    forced_truth,
                    display_results,
                    ignored_constraints,
                    evaluated_constraints,
                )
        case _:
            raise InvalidConstraintOption(f"invalid dependency option selected: {dep[0]}")


def _propagate_short_circuit_display_results_recur(
    dep: Dep,
    base_results: dict,
    display_results: dict,
    ignored_constraints: set,
    evaluated_constraints: set,
) -> bool:
    if is_emptyconstr(dep):
        return True
    match dep[0]:
        case "single":
            constr_tuple = _hash_single_constraint(dep)
            base_result = base_results[constr_tuple]
            evaluated_constraints.add(constr_tuple)
            ignored_constraints.discard(constr_tuple)
            display_results[constr_tuple] = base_result
            return _single_dep_truth_from_base_result(dep, base_result)
        case "and":
            res = True
            for ele in dep[1]:
                ele_res = _propagate_short_circuit_display_results_recur(
                    ele,
                    base_results,
                    display_results,
                    ignored_constraints,
                    evaluated_constraints,
                )
                if res and not ele_res:
                    res = False
            return res
        case "or":
            res = False
            for ele in dep[1]:
                ele_res = _propagate_short_circuit_display_results_recur(
                    ele,
                    base_results,
                    display_results,
                    ignored_constraints,
                    evaluated_constraints,
                )
                if not res and ele_res:
                    res = True
            return res
        case "chain" | "gate":
            short_circuit_truth = dep[0] == "gate"
            for i, ele in enumerate(dep[1]):
                ele_truth = _propagate_short_circuit_display_results_recur(
                    ele,
                    base_results,
                    display_results,
                    ignored_constraints,
                    evaluated_constraints,
                )
                if ele_truth == short_circuit_truth:
                    for rem_dep in dep[1][i + 1:]:
                        _force_display_results_for_subtree(
                            rem_dep,
                            short_circuit_truth,
                            display_results,
                            ignored_constraints,
                            evaluated_constraints,
                        )
                    return short_circuit_truth
            return not short_circuit_truth
        case _:
            raise InvalidConstraintOption(f"invalid dependency option selected: {dep[0]}")


def propagate_short_circuit_display_results(dep: Dep, base_results: dict) -> tuple[dict, set]:
    display_results = copy.deepcopy(base_results)
    ignored_constraints: set = set()
    evaluated_constraints: set = set()
    _propagate_short_circuit_display_results_recur(
        dep,
        base_results,
        display_results,
        ignored_constraints,
        evaluated_constraints,
    )
    return display_results, ignored_constraints


def dependency_truth(dep: Dep, base_results: dict) -> bool:
    display_results = copy.deepcopy(base_results)
    return _propagate_short_circuit_display_results_recur(
        dep,
        base_results,
        display_results,
        set(),
        set(),
    )


def _is_hconstr_key(key: object) -> TypeGuard[HConstr]:
    if not isinstance(key, tuple) or len(key) != 3:
        return False
    dep_type, dep_name, dep_params = key
    return (
        dep_type == "single"
        and isinstance(dep_name, str)
        and (
            dep_params is None
            or (
                isinstance(dep_params, tuple)
                and all(isinstance(param_part, str) for param_part in dep_params)
            )
        )
    )


def canonical_atomic_result(value: Any) -> ConstraintResult:
    if type(value) in {bool, int} and value in (0, 1):
        return 1 if value else 0
    raise ValueError(f"expected atomic constraint result 0 or 1, got {value!r}")


def canonical_live_constraint_result(value: Any) -> int:
    if type(value) not in {bool, int} or value not in (-1, 0, 1):
        raise ValueError(
            f"expected live constraint result -1, 0, or 1, got {value!r}"
        )
    if value == -1:
        return -1
    return 1 if value else 0


def canonical_hconstr_key(key: object) -> HConstr:
    try:
        canonical = canonical_dependency_identity(key)
    except (
        IndexError,
        KeyError,
        TypeError,
        ValueError,
        InvalidConstraintOption,
    ) as error:
        raise ValueError(f"invalid single-constraint result key: {key!r}") from error
    if not _is_hconstr_key(canonical):
        raise ValueError(f"invalid single-constraint result key: {key!r}")
    return canonical


def _canonical_atomic_leaf_keys(dependency: Any) -> set[HConstr]:
    canonical = canonical_dependency_identity(dependency)
    if canonical is None or canonical is True or canonical is False or canonical == ():
        return set()
    if canonical[0] == "single":
        return {canonical_hconstr_key(canonical)}
    if not isinstance(canonical, tuple) or len(canonical) != 2:
        raise ValueError(f"invalid canonical dependency: {canonical!r}")
    option, children = canonical
    if option not in {"and", "or", "chain", "gate"} or not isinstance(
        children, tuple
    ):
        raise ValueError(f"invalid canonical dependency: {canonical!r}")
    leaves: set[HConstr] = set()
    for child in children:
        leaves.update(_canonical_atomic_leaf_keys(child))
    return leaves


def _validate_step_vector_membership(
    dependency: Any,
    vector: Mapping[str, ConstraintResult],
) -> None:
    expected_keys = {
        _stable_json(key) for key in _canonical_atomic_leaf_keys(dependency)
    }
    if set(vector) != expected_keys:
        raise ValueError(
            "sequence identity constraint vector disagrees with dependency leaves"
        )


def canonicalize_constraint_result_mapping(
    task_single: Mapping[tuple, int],
) -> dict[tuple, int]:
    base_results: dict[tuple, int] = {}
    for key, value in task_single.items():
        canonical_key = canonical_hconstr_key(key)
        if canonical_key in base_results:
            raise ValueError(
                f"duplicate canonical constraint result key: {canonical_key!r}"
            )
        base_results[canonical_key] = canonical_live_constraint_result(value)
    return base_results


def build_constraint_result_vector(task_single: dict[tuple, int]) -> dict[str, ConstraintResult]:
    base_results = {
        key: canonical_atomic_result(value)
        for key, value in canonicalize_constraint_result_mapping(task_single).items()
    }
    return _stringify_result_vector(base_results)


def _stringify_result_vector(vector: dict[tuple, Any]) -> dict[str, Any]:
    return {
        _stable_json(key): value
        for key, value in sorted(vector.items(), key=lambda item: _stable_json(item[0]))
    }


def _canonicalize_stringified_result_vector(
    vector: dict[str, ConstraintResult],
) -> dict[str, ConstraintResult]:
    canonical: dict[str, ConstraintResult] = {}
    for raw_key, value in vector.items():
        parsed_key = json.loads(raw_key)
        canonical_key = canonical_hconstr_key(parsed_key)
        stringified_key = _stable_json(canonical_key)
        if stringified_key in canonical:
            raise ValueError(
                f"duplicate canonical constraint result key: {stringified_key!r}"
            )
        canonical[stringified_key] = canonical_atomic_result(value)
    return dict(sorted(canonical.items()))


def canonicalize_sequence_identity(
    sequence_identity: Mapping[str, Any],
) -> SequenceIdentity:
    """Normalize persisted no-binding aliases while preserving full identity structure."""
    raw_step_keys = sequence_identity["step_keys"]
    if sequence_identity["key"] != _stable_json(raw_step_keys):
        raise ValueError("sequence identity key disagrees with its step keys")

    canonical_vectors = [
        _canonicalize_stringified_result_vector(vector)
        for vector in sequence_identity["constraint_results"]
    ]
    canonical_step_keys: list[Any] = []
    canonical_step_vectors: list[dict[str, ConstraintResult]] = []
    for step_key in raw_step_keys:
        action, dependency, result, raw_vector_items = step_key
        canonical_dependency = canonical_dependency_identity(dependency)
        raw_step_vector = dict(raw_vector_items)
        if len(raw_step_vector) != len(raw_vector_items):
            raise ValueError("sequence identity step has duplicate constraint results")
        canonical_step_vector = _canonicalize_stringified_result_vector(
            raw_step_vector
        )
        _validate_step_vector_membership(
            canonical_dependency, canonical_step_vector
        )
        canonical_step_vectors.append(canonical_step_vector)
        canonical_step_keys.append(
            (
                action,
                canonical_dependency,
                canonical_atomic_result(result),
                tuple(canonical_step_vector.items()),
            )
        )

    if len(canonical_vectors) != len(canonical_step_vectors):
        raise ValueError(
            "sequence identity constraint result count disagrees with step keys"
        )
    for index, (canonical_vector, canonical_step_vector) in enumerate(
        zip(canonical_vectors, canonical_step_vectors)
    ):
        if canonical_vector != canonical_step_vector:
            raise ValueError(
                "sequence identity constraint results disagree at "
                f"step {index}"
            )

    return {
        "key": _stable_json(canonical_step_keys),
        "step_keys": canonical_step_keys,
        "constraint_results": canonical_vectors,
    }


def decode_constraint_result_vectors(
    constraint_vectors: Sequence[Mapping[str, ConstraintResult]],
) -> list[dict[tuple, int]]:
    decoded_vectors: list[dict[tuple, int]] = []
    for vector in constraint_vectors:
        canonical_vector = _canonicalize_stringified_result_vector(dict(vector))
        decoded_vector: dict[tuple, int] = {}
        for raw_key, value in canonical_vector.items():
            canonical_key = canonical_hconstr_key(json.loads(raw_key))
            decoded_vector[canonical_key] = canonical_atomic_result(value)
        decoded_vectors.append(decoded_vector)
    return decoded_vectors


def reconstruct_frozen_constraint_assignments(
    sequence_identity: Mapping[str, Any],
) -> tuple[tuple[tuple[HConstr, ConstraintResult], ...], ...]:
    """Return canonical per-step base truth assignments from persisted identity.

    Canonical constraint keys intentionally remove a ``not `` prefix while the
    stored result remains the underlying constraint's base truth.  Keeping the
    two together prevents targeted regeneration from accidentally converting a
    negated dependency's displayed truth into a new base assignment.
    """
    canonical = canonicalize_sequence_identity(sequence_identity)
    frozen_steps: list[tuple[tuple[HConstr, ConstraintResult], ...]] = []
    for decoded in decode_constraint_result_vectors(
        canonical["constraint_results"]
    ):
        assignments: list[tuple[HConstr, ConstraintResult]] = []
        for key, value in decoded.items():
            assignments.append(
                (canonical_hconstr_key(key), canonical_atomic_result(value))
            )
        frozen_steps.append(
            tuple(sorted(assignments, key=lambda item: _stable_json(item[0])))
        )
    return tuple(frozen_steps)


def build_sequence_identity(
    actions: list[str],
    expanded_dependencies_by_action: dict[str, Dep],
    action_task_perms: list[dict[tuple, int]],
    action_task_results: list[int],
) -> SequenceIdentity:
    if not (
        len(actions) == len(action_task_perms) == len(action_task_results)
    ):
        raise ValueError("sequence identity step data lengths disagree")

    step_keys: list[Any] = []
    constraint_result_vectors: list[dict[str, ConstraintResult]] = []
    selected_dep_by_action: dict[str, CanonicalDep] = {}

    for index, action in enumerate(actions):
        expanded_dependency = expanded_dependencies_by_action[action]
        dep_key = canonical_dependency_identity(expanded_dependency)
        if action in selected_dep_by_action and selected_dep_by_action[action] != dep_key:
            raise ValueError(f"action {action!r} has multiple dependencies within one sequence")
        selected_dep_by_action[action] = dep_key

        constraint_result_vector = build_constraint_result_vector(action_task_perms[index])
        _validate_step_vector_membership(dep_key, constraint_result_vector)
        step_key = (
            action,
            dep_key,
            canonical_atomic_result(action_task_results[index]),
            tuple(constraint_result_vector.items()),
        )
        step_keys.append(step_key)
        constraint_result_vectors.append(constraint_result_vector)

    key = _stable_json(step_keys)
    return {
        "key": key,
        "step_keys": step_keys,
        "constraint_results": constraint_result_vectors,
    }


def reconstruct_paired_sequence_identity(
    task: Any,
    task_info: Any,
    *,
    expected_action_keys: set[str],
    constraint_links: Mapping[str, Any],
    constraint_dependencies: Mapping[str, Dep],
    action_innate_dependencies: Mapping[str, Dep],
    action_parameters: Mapping[str, set[str]],
    prune_dep: bool,
) -> tuple[SequenceIdentity, dict[str, Dep]]:
    """Validate and reconstruct one complete persisted task/task-info identity."""
    try:
        if not isinstance(task, dict) or not isinstance(task_info, dict):
            raise ValueError("paired task entries must be objects")
        identity = task_info.get(GEN_KEYS.SEQUENCE_IDENTITY)
        if not isinstance(identity, dict) or not {
            "key",
            "step_keys",
            "constraint_results",
        }.issubset(identity):
            raise ValueError("paired task requires a complete sequence identity")
        stored_original = task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]
        stored_expanded = task[GEN_KEYS.ACTION_DEPENDENCIES]
        if not isinstance(stored_original, dict) or not isinstance(
            stored_expanded, dict
        ):
            raise ValueError("paired task dependency maps must be objects")
        if (
            set(stored_original) != expected_action_keys
            or set(stored_expanded) != expected_action_keys
        ):
            raise ValueError(
                "paired task dependency maps must cover the complete action set"
            )
        recomputed_expanded = expand_action_dependencies_for_persistence(
            stored_original,
            constraint_links,
            constraint_dependencies,
            dict(action_parameters),
            prune_dep=prune_dep,
        )
        for dependency in stored_expanded.values():
            canonical_dependency_identity(dependency)
        if any(
            not _dependency_values_equal_type_exact(
                recomputed_expanded[action], stored_expanded[action]
            )
            for action in expected_action_keys
        ):
            raise ValueError("paired task expanded dependency map is stale")
        canonical_identity = canonicalize_sequence_identity(identity)
        task_permutations = decode_constraint_result_vectors(
            canonical_identity["constraint_results"]
        )
        enriched_dependencies = reconstruct_enriched_action_dependencies(
            stored_original,
            constraint_links=constraint_links,
            action_innate_dependencies=action_innate_dependencies,
            constraint_dependencies=constraint_dependencies,
            action_parameters=action_parameters,
            prune_dep=prune_dep,
        )
        expected_identity = build_sequence_identity(
            actions=task[GEN_KEYS.USER_GOAL_LIST],
            expanded_dependencies_by_action=enriched_dependencies,
            action_task_perms=task_permutations,
            action_task_results=task[GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST],
        )
        if canonical_identity != expected_identity:
            raise ValueError("identity disagrees with its paired task")
        return canonical_identity, enriched_dependencies
    except (
        AttributeError,
        IndexError,
        InvalidConstraintOption,
        InvalidDependency,
        KeyError,
        RecursionError,
        TypeError,
        ValueError,
    ) as error:
        raise ValueError(
            f"paired sequence identity cannot be canonically reconstructed: {error}"
        ) from error


def _dependency_values_equal_type_exact(left: Any, right: Any) -> bool:
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        return (
            isinstance(left, (list, tuple))
            and isinstance(right, (list, tuple))
            and len(left) == len(right)
            and all(
                _dependency_values_equal_type_exact(left_part, right_part)
                for left_part, right_part in zip(left, right)
            )
        )
    if isinstance(left, dict) or isinstance(right, dict):
        if not isinstance(left, dict) or not isinstance(right, dict):
            return False
        if len(left) != len(right):
            return False
        unmatched_right_keys = list(right)
        for left_key, left_value in left.items():
            matched_index = next(
                (
                    index
                    for index, right_key in enumerate(unmatched_right_keys)
                    if type(left_key) is type(right_key) and left_key == right_key
                ),
                None,
            )
            if matched_index is None:
                return False
            right_key = unmatched_right_keys.pop(matched_index)
            if not _dependency_values_equal_type_exact(
                left_value, right[right_key]
            ):
                return False
        return True
    return type(left) is type(right) and left == right
