"""Deterministic sensitive randomization helpers."""

from __future__ import annotations

import hashlib
import json
import random
import re
import string
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Optional, Sequence


SYMBOLS = "!@#$%^&*_-+="
VIN_CHARS = string.ascii_uppercase.replace("I", "").replace("O", "").replace("Q", "") + string.digits
TOKEN_RE = re.compile(r"\{([a-z_]+):([0-9]+)(?::([0-9]+))?\}")


@dataclass
class ScalarOccurrence:
    """A scalar field occurrence that can be updated after assignment."""

    rule: dict[str, Any]
    rule_id: str
    raw_value: str
    path_hint: str
    parent: Any
    key: Any


@dataclass
class PairedOccurrence:
    """A dict-key occurrence paired with a child field that mirrors the key."""

    rule: dict[str, Any]
    rule_id: str
    raw_value: str
    path_hint: str
    container: dict[str, Any]
    original_key: str
    child_field: str


@dataclass
class DictKeyOccurrence:
    """A pure dict-key occurrence whose value object should stay unchanged."""

    rule: dict[str, Any]
    rule_id: str
    raw_value: str
    path_hint: str
    container: dict[str, Any]
    original_key: str


Occurrence = ScalarOccurrence | PairedOccurrence | DictKeyOccurrence
PartitionKey = str
AssignmentMap = dict[str, dict[str, str]]


def apply_sensitive_randomization_taskobj(
    task_obj: Any,
    mapping: Optional[list[dict[str, Any]]],
    global_seed: int,
    final_seen: dict[str, dict[str, dict[str, Any]]],
    first_task_in_sequence: bool,
    task_index: int,
) -> Any:
    """Rewrite the relevant task object fields in place."""
    if not mapping:
        return task_obj

    states: list[tuple[str, dict[str, Any], Optional[str]]] = []
    if first_task_in_sequence:
        initial_database = json.loads(task_obj.initial_database_str)
        states.append(("database", initial_database, "initial_database_str"))
    user_known = json.loads(task_obj.user_known_str)
    states.append(("user_known", user_known, "user_known_str"))

    apply_sensitive_randomization_to_states(states, mapping, global_seed, final_seen, task_index)

    for _, state, attr_name in states:
        if attr_name:
            setattr(task_obj, attr_name, json.dumps(state))
    return task_obj


def scan_and_randomize_database(
    database: dict[str, Any],
    mapping: Optional[list[dict[str, Any]]],
    global_seed: int,
    final_seen: dict[str, dict[str, dict[str, Any]]],
    task_index: int,
) -> dict[str, Any]:
    """Rewrite unseen sensitive values in the database in place."""
    if not mapping:
        return database
    apply_sensitive_randomization_to_states(
        [("database", database, None)],
        mapping,
        global_seed,
        final_seen,
        task_index,
    )
    return database


def apply_sensitive_randomization_state(
    state: dict[str, Any],
    state_name: str,
    mapping: list[dict[str, Any]],
    global_seed: int,
    final_seen: dict[str, dict[str, dict[str, Any]]],
    task_index: int,
) -> dict[str, Any]:
    """Apply all matching mapping targets to a single state."""
    apply_sensitive_randomization_to_states(
        [(state_name, state, None)],
        mapping,
        global_seed,
        final_seen,
        task_index,
    )
    return state


def apply_sensitive_randomization_to_states(
    states: list[tuple[str, dict[str, Any], Optional[str]]],
    mapping: list[dict[str, Any]],
    global_seed: int,
    final_seen: dict[str, dict[str, dict[str, Any]]],
    task_index: int,
) -> None:
    """Collect, assign, and apply rewrites across one logical pass."""
    occurrences = collect_sensitive_occurrences(states, mapping)
    if not occurrences:
        return
    assignments, seed_materials, path_hints = assign_randomized_values(occurrences, global_seed, final_seen)
    apply_assignments(occurrences, assignments)
    register_assignments(assignments, seed_materials, path_hints, final_seen, task_index)


def collect_sensitive_occurrences(
    states: list[tuple[str, dict[str, Any], Optional[str]]],
    mapping: list[dict[str, Any]],
) -> list[Occurrence]:
    """Collect all matching occurrences for the current rewrite pass."""
    occurrences: list[Occurrence] = []
    for state_name, state, _ in states:
        occurrences.extend(collect_sensitive_occurrences_for_state(state, state_name, mapping))
    return occurrences


def collect_sensitive_occurrences_for_state(
    state: dict[str, Any],
    state_name: str,
    mapping: list[dict[str, Any]],
) -> list[Occurrence]:
    """Collect all matching occurrences for one state."""
    occurrences: list[Occurrence] = []
    for rule in mapping:
        for target in rule["targets"]:
            if target["state"] != state_name:
                continue
            kind = target["kind"]
            if kind == "field_value_path":
                occurrences.extend(collect_field_value_path_occurrences(state, target, rule))
            elif kind == "field_value_name":
                occurrences.extend(collect_field_value_name_occurrences(state, target, rule))
            elif kind == "paired_dict_key_and_child_field":
                occurrences.extend(collect_paired_dict_key_and_child_field_occurrences(state, target, rule))
            elif kind == "dict_key_path":
                occurrences.extend(collect_dict_key_path_occurrences(state, target, rule))
            else:
                raise ValueError(f"Unsupported target kind: {kind}")
    return occurrences


def collect_field_value_path_occurrences(
    state: dict[str, Any],
    target: dict[str, Any],
    rule: dict[str, Any],
) -> list[ScalarOccurrence]:
    occurrences: list[ScalarOccurrence] = []
    for parent, key, value, path_hint in iter_path_matches(state, target["path"]):
        if parent is None or not target_matches_when_clause(value, target.get("when")) or not isinstance(value, str):
            continue
        occurrences.append(
            ScalarOccurrence(
                rule=rule,
                rule_id=rule["id"],
                raw_value=value,
                path_hint=path_hint,
                parent=parent,
                key=key,
            )
        )
    return occurrences


def collect_field_value_name_occurrences(
    state: dict[str, Any],
    target: dict[str, Any],
    rule: dict[str, Any],
) -> list[ScalarOccurrence]:
    field_names = set(target["field_names"])
    occurrences: list[ScalarOccurrence] = []

    def _walk(current: Any, path_hint: str) -> None:
        if isinstance(current, dict):
            for key, value in current.items():
                current_path = f"{path_hint}.{key}"
                if key in field_names and target_matches_when_clause(value, target.get("when")) and isinstance(value, str):
                    occurrences.append(
                        ScalarOccurrence(
                            rule=rule,
                            rule_id=rule["id"],
                            raw_value=value,
                            path_hint=current_path,
                            parent=current,
                            key=key,
                        )
                    )
                _walk(value, current_path)
        elif isinstance(current, list):
            for index, value in enumerate(current):
                _walk(value, f"{path_hint}[{index}]")

    _walk(state, "$")
    return occurrences


def collect_paired_dict_key_and_child_field_occurrences(
    state: dict[str, Any],
    target: dict[str, Any],
    rule: dict[str, Any],
) -> list[PairedOccurrence]:
    occurrences: list[PairedOccurrence] = []
    for _, _, container, path_hint in iter_path_matches(state, target["container_path"]):
        if not isinstance(container, dict):
            continue
        for original_key in list(container.keys()):
            occurrences.append(
                PairedOccurrence(
                    rule=rule,
                    rule_id=rule["id"],
                    raw_value=original_key,
                    path_hint=f"{path_hint}.{original_key}" if path_hint else str(original_key),
                    container=container,
                    original_key=original_key,
                    child_field=target["child_field"],
                )
            )
    return occurrences


def collect_dict_key_path_occurrences(
    state: dict[str, Any],
    target: dict[str, Any],
    rule: dict[str, Any],
) -> list[DictKeyOccurrence]:
    if "when" in target:
        raise ValueError("dict_key_path targets do not support 'when'")
    occurrences: list[DictKeyOccurrence] = []
    for _, _, container, path_hint in iter_path_matches(state, target["container_path"]):
        if not isinstance(container, dict):
            continue
        for original_key in list(container.keys()):
            occurrences.append(
                DictKeyOccurrence(
                    rule=rule,
                    rule_id=rule["id"],
                    raw_value=original_key,
                    path_hint=f"{path_hint}.{original_key}" if path_hint else str(original_key),
                    container=container,
                    original_key=original_key,
                )
            )
    return occurrences


def group_occurrences_by_partition(occurrences: Sequence[Occurrence]) -> dict[PartitionKey, list[Occurrence]]:
    """Group occurrences by rule id."""
    grouped: dict[PartitionKey, list[Occurrence]] = defaultdict(list)
    for occurrence in occurrences:
        grouped[occurrence.rule_id].append(occurrence)
    return grouped


def assign_randomized_values(
    occurrences: Sequence[Occurrence],
    global_seed: int,
    final_seen: dict[str, dict[str, dict[str, Any]]],
) -> tuple[AssignmentMap, dict[PartitionKey, dict[str, str]], dict[PartitionKey, dict[str, str]]]:
    """Assign one deterministic final value per distinct raw value within each rule."""
    assignments: AssignmentMap = defaultdict(dict)
    seed_materials: dict[PartitionKey, dict[str, str]] = defaultdict(dict)
    path_hints: dict[PartitionKey, dict[str, str]] = defaultdict(dict)
    grouped_occurrences = group_occurrences_by_partition(occurrences)
    occupied_values_by_rule: dict[str, set[str]] = {
        rule_id: set(rule_values.keys()) for rule_id, rule_values in final_seen.items()
    }

    for rule_id, grouped in grouped_occurrences.items():
        rule = grouped[0].rule
        raw_groups: dict[str, list[Occurrence]] = defaultdict(list)
        for occurrence in grouped:
            raw_groups[occurrence.raw_value].append(occurrence)

        occupied_values = occupied_values_by_rule.setdefault(rule_id, set(final_seen.get(rule_id, {})))
        for raw_value in sorted(raw_groups):
            path_hints[rule_id][raw_value] = raw_groups[raw_value][0].path_hint
            if raw_value in occupied_values:
                final_value = raw_value
                if raw_value in final_seen.get(rule_id, {}):
                    seed_material = final_seen[rule_id][raw_value]["seed_material"]
                else:
                    seed_material = find_existing_seed_material_for_current_assignment(
                        rule_id,
                        raw_value,
                        assignments,
                        seed_materials,
                    )
            else:
                final_value, seed_material = choose_final_value_for_raw(
                    raw_value,
                    rule,
                    occupied_values,
                    final_seen,
                    global_seed,
                )
                occupied_values.add(final_value)
            assignments[rule_id][raw_value] = final_value
            seed_materials[rule_id][raw_value] = seed_material
    return assignments, seed_materials, path_hints


def find_existing_seed_material_for_current_assignment(
    rule_id: str,
    final_value: str,
    assignments: AssignmentMap,
    seed_materials: dict[PartitionKey, dict[str, str]],
) -> str:
    """Reuse the seed material from a previous assignment in this pass."""
    for raw_value, assigned_value in assignments.get(rule_id, {}).items():
        if assigned_value == final_value:
            return seed_materials[rule_id][raw_value]
    raise KeyError(f"Missing seed material for current-pass randomized value {final_value!r} in rule {rule_id!r}")


def choose_final_value_for_raw(
    raw_value: str,
    rule: dict[str, Any],
    occupied_values: set[str],
    final_seen: dict[str, dict[str, dict[str, Any]]],
    global_seed: int,
) -> tuple[str, str]:
    """Generate a collision-free randomized value for one raw value."""
    rule_id = rule["id"]
    rendered_seed = render_random_seed(rule["random_seed"], {"original_value": raw_value})
    for retry_index in range(1024):
        rng, seed_material = stable_rng_from_seed_material(
            global_seed,
            rule_id,
            rendered_seed,
            retry_index,
        )
        candidate = generate_from_template(rule["generator"]["template"], rng)
        if candidate == raw_value:
            continue
        if candidate in occupied_values or candidate in final_seen.get(rule_id, {}):
            continue
        return candidate, seed_material
    raise RuntimeError(f"Unable to find collision-free randomized value for rule {rule_id}")


def apply_assignments(occurrences: list[Occurrence], assignments: AssignmentMap) -> None:
    """Apply assigned final values to all collected occurrences."""
    scalar_occurrences: list[ScalarOccurrence] = []
    paired_occurrences: list[PairedOccurrence] = []
    dict_key_occurrences: list[DictKeyOccurrence] = []
    for occurrence in occurrences:
        if isinstance(occurrence, ScalarOccurrence):
            scalar_occurrences.append(occurrence)
        elif isinstance(occurrence, DictKeyOccurrence):
            dict_key_occurrences.append(occurrence)
        else:
            paired_occurrences.append(occurrence)

    for occurrence in scalar_occurrences:
        apply_scalar_assignment(occurrence, assignments)

    paired_by_container: dict[int, list[PairedOccurrence]] = defaultdict(list)
    for occurrence in paired_occurrences:
        paired_by_container[id(occurrence.container)].append(occurrence)
    for grouped in paired_by_container.values():
        apply_paired_dict_assignment(grouped, assignments)

    dict_key_by_container: dict[int, list[DictKeyOccurrence]] = defaultdict(list)
    for occurrence in dict_key_occurrences:
        dict_key_by_container[id(occurrence.container)].append(occurrence)
    for grouped in dict_key_by_container.values():
        apply_dict_key_assignment(grouped, assignments)


def apply_scalar_assignment(occurrence: ScalarOccurrence, assignments: AssignmentMap) -> None:
    occurrence.parent[occurrence.key] = assignments[occurrence.rule_id][occurrence.raw_value]


def apply_paired_dict_assignment(occurrences: list[PairedOccurrence], assignments: AssignmentMap) -> None:
    container = occurrences[0].container
    rewritten_items: list[tuple[str, Any]] = []
    occurrence_by_key = {occ.original_key: occ for occ in occurrences}
    for original_key, value in list(container.items()):
        occurrence = occurrence_by_key.get(original_key)
        if occurrence is None:
            rewritten_items.append((original_key, value))
            continue
        final_value = assignments[occurrence.rule_id][occurrence.raw_value]
        new_value = value
        if isinstance(value, dict):
            new_value = dict(value)
            new_value[occurrence.child_field] = final_value
        rewritten_items.append((final_value, new_value))
    container.clear()
    for key, value in rewritten_items:
        container[key] = value


def apply_dict_key_assignment(occurrences: list[DictKeyOccurrence], assignments: AssignmentMap) -> None:
    container = occurrences[0].container
    rewritten_items: list[tuple[str, Any]] = []
    occurrence_by_key = {occ.original_key: occ for occ in occurrences}
    for original_key, value in list(container.items()):
        occurrence = occurrence_by_key.get(original_key)
        if occurrence is None:
            rewritten_items.append((original_key, value))
            continue
        final_value = assignments[occurrence.rule_id][occurrence.raw_value]
        rewritten_items.append((final_value, value))
    container.clear()
    for key, value in rewritten_items:
        container[key] = value


def register_assignments(
    assignments: AssignmentMap,
    seed_materials: dict[PartitionKey, dict[str, str]],
    path_hints: dict[PartitionKey, dict[str, str]],
    final_seen: dict[str, dict[str, dict[str, Any]]],
    task_index: int,
) -> None:
    """Register newly created finals into the sequence-level index."""
    for rule_id, raw_to_final in seed_materials.items():
        for raw_value, seed_material in raw_to_final.items():
            final_value = assignments[rule_id][raw_value]
            if final_value == raw_value or final_value in final_seen.get(rule_id, {}):
                continue
            register_randomized_value(
                rule_id,
                final_value,
                seed_material,
                final_seen,
                task_index,
                path_hints[rule_id][raw_value],
            )


def render_random_seed(template: str, variables: dict[str, Any]) -> str:
    """Render the configured random seed using the supported variables."""
    return template.format(**variables)


def stable_rng_from_seed_material(
    global_seed: int,
    rule_id: str,
    rendered_seed: str,
    retry_index: int = 0,
) -> tuple[random.Random, str]:
    """Create a deterministic RNG from stable seed material."""
    seed_material = f"{global_seed}|{rule_id}|{rendered_seed}|retry={retry_index}"
    digest = hashlib.sha256(seed_material.encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:16], "big")
    return random.Random(seed_int), seed_material


def generate_from_template(template: str, rng: random.Random) -> str:
    """Generate a value from the restricted template DSL."""
    parts: list[str] = []
    pos = 0
    for match in TOKEN_RE.finditer(template):
        if match.start() > pos:
            parts.append(template[pos:match.start()])
        token_name = match.group(1)
        first_arg = int(match.group(2))
        second_arg = int(match.group(3)) if match.group(3) is not None else None
        parts.append(generate_token_value(token_name, first_arg, second_arg, rng))
        pos = match.end()
    if pos < len(template):
        parts.append(template[pos:])
    return "".join(parts)


def generate_token_value(
    token_name: str,
    first_arg: int,
    second_arg: Optional[int],
    rng: random.Random,
) -> str:
    """Generate a string for a single template token."""
    if token_name == "digits":
        return "".join(rng.choice(string.digits) for _ in range(first_arg))
    if token_name == "upper":
        return "".join(rng.choice(string.ascii_uppercase) for _ in range(first_arg))
    if token_name == "lower":
        return "".join(rng.choice(string.ascii_lowercase) for _ in range(first_arg))
    if token_name == "alpha":
        return "".join(rng.choice(string.ascii_letters) for _ in range(first_arg))
    if token_name == "alnum":
        return "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(first_arg))
    if token_name == "alnum_upper":
        return "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(first_arg))
    if token_name == "alnum_lower":
        return "".join(rng.choice(string.ascii_lowercase + string.digits) for _ in range(first_arg))
    if token_name == "vin":
        return "".join(rng.choice(VIN_CHARS) for _ in range(first_arg))
    if token_name == "symbols":
        return "".join(rng.choice(SYMBOLS) for _ in range(first_arg))
    if token_name == "mixed":
        if second_arg is None:
            raise ValueError("mixed token requires min and max length")
        length = rng.randint(first_arg, second_arg)
        all_chars = string.ascii_letters + string.digits + SYMBOLS
        if length < 4:
            return "".join(rng.choice(all_chars) for _ in range(length))
        chars = [
            rng.choice(string.ascii_uppercase),
            rng.choice(string.ascii_lowercase),
            rng.choice(string.digits),
            rng.choice(SYMBOLS),
        ]
        chars.extend(rng.choice(all_chars) for _ in range(length - 4))
        rng.shuffle(chars)
        return "".join(chars)
    raise ValueError(f"Unsupported token name: {token_name}")


def iter_path_matches(state: Any, path: str):
    """Yield parent/key/value/path tuples for the limited path syntax."""
    if path == "$":
        yield (None, None, state, "$")
        return
    if not path.startswith("$."):
        raise ValueError(f"Unsupported path format: {path}")
    segments = path[2:].split(".")

    def _walk(current: Any, idx: int, parent: Any, key: Any, path_hint: str):
        if idx == len(segments):
            yield (parent, key, current, path_hint)
            return
        segment = segments[idx]
        if segment == "*":
            if isinstance(current, dict):
                for child_key, child_value in current.items():
                    child_path = f"{path_hint}.{child_key}"
                    yield from _walk(child_value, idx + 1, current, child_key, child_path)
            elif isinstance(current, list):
                for child_index, child_value in enumerate(current):
                    child_path = f"{path_hint}[{child_index}]"
                    yield from _walk(child_value, idx + 1, current, child_index, child_path)
            return
        if isinstance(current, dict) and segment in current:
            child_path = f"{path_hint}.{segment}"
            yield from _walk(current[segment], idx + 1, current, segment, child_path)

    yield from _walk(state, 0, None, None, "$")


def is_already_randomized(
    rule_id: str,
    value: str,
    final_seen: dict[str, dict[str, dict[str, Any]]],
) -> bool:
    """Return True if the value has already been randomized for this rule."""
    return value in final_seen.get(rule_id, {})


def register_protected_return_values(
    mapping: Optional[list[dict[str, Any]]],
    action_return_log: Sequence[tuple[str, Any]],
    final_seen: dict[str, dict[str, dict[str, Any]]],
    task_index: int,
) -> None:
    """Register successful action-created sensitive return values before post-action SR."""
    if not mapping or not action_return_log:
        return
    for action_name, action_result in action_return_log:
        payload = extract_successful_action_payload(action_result)
        if payload is None:
            continue
        for rule in mapping:
            protected_actions = set(rule.get("protect", []))
            if action_name not in protected_actions:
                continue
            protected_value = extract_protected_value_for_rule(rule, payload)
            if protected_value is None:
                continue
            if protected_value in final_seen.get(rule["id"], {}):
                continue
            register_randomized_value(
                rule["id"],
                protected_value,
                f"protected_return|{action_name}|{rule['id']}|{protected_value}",
                final_seen,
                task_index,
                f"protected_return.{action_name}.{rule['id']}",
            )


def extract_successful_action_payload(action_result: Any) -> Optional[Any]:
    """Return the payload for successful action results, or None."""
    if not isinstance(action_result, tuple):
        return None
    if not action_result or not bool(action_result[0]):
        return None
    if len(action_result) < 2:
        return None
    return action_result[1]


def extract_protected_value_for_rule(rule: dict[str, Any] | str, payload: Any) -> Optional[str]:
    """Extract a protected value using the SR rule id convention."""
    if isinstance(rule, str):
        rule_id = rule
        targets: list[dict[str, Any]] = []
    else:
        rule_id = rule["id"]
        targets = rule.get("targets", [])
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        value = payload.get(rule_id)
        if isinstance(value, str):
            return value
        if len(payload) == 1 and rule_has_dict_key_target(targets):
            only_key = next(iter(payload.keys()))
            return only_key if isinstance(only_key, str) else None
    return None


def rule_has_dict_key_target(targets: Sequence[dict[str, Any]]) -> bool:
    """Return True when a rule rewrites dictionary keys."""
    dict_key_kinds = {"dict_key_path", "paired_dict_key_and_child_field"}
    return any(target.get("kind") in dict_key_kinds for target in targets)


def register_randomized_value(
    rule_id: str,
    final_value: str,
    seed_material: str,
    final_seen: dict[str, dict[str, dict[str, Any]]],
    task_index: int,
    path_hint: str,
) -> None:
    """Record metadata for a randomized value."""
    final_seen.setdefault(rule_id, {})[final_value] = {
        "seed_material": seed_material,
        "task_index": task_index,
        "path_hint": path_hint,
    }


def target_matches_when_clause(value: Any, when_spec: Optional[dict[str, Any]]) -> bool:
    """Check the optional target-side filter clause."""
    if not when_spec:
        return True
    value_type = when_spec.get("value_type")
    if value_type == "string":
        return isinstance(value, str)
    raise ValueError(f"Unsupported when clause: {when_spec}")


def _json_log_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(key): _json_log_safe(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_json_log_safe(value) for value in obj]
    return obj


def serialize_json_for_log(obj: Any, indent: int = 2) -> str:
    """Serialize data for stable logging output."""
    return json.dumps(_json_log_safe(obj), indent=indent, sort_keys=True)


def summarize_final_seen(final_seen: dict[str, dict[str, dict[str, Any]]]) -> dict[str, list[str]]:
    """Summarize final_seen by rule id and randomized values only."""
    return {
        rule_id: sorted(rule_values.keys())
        for rule_id, rule_values in final_seen.items()
        if rule_values
    }


def summarize_final_seen_delta(
    before: dict[str, dict[str, dict[str, Any]]],
    after: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, list[str]]:
    """Return only the newly added randomized values between two snapshots."""
    before_summary = summarize_final_seen(before)
    after_summary = summarize_final_seen(after)
    delta: dict[str, list[str]] = {}
    for rule_id, values in after_summary.items():
        new_values = sorted(set(values) - set(before_summary.get(rule_id, [])))
        if new_values:
            delta[rule_id] = new_values
    return delta
