from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


EXPLICIT_RETURN_RESOURCE_PRODUCERS: dict[str, dict[str, tuple[str, ...]]] = {
    "hotel": {
        "process_guest_checkin": ("room_id",),
        "request_room_change": ("room_id",),
    },
}


@dataclass(frozen=True)
class CheckpointProducer:
    action: str
    produced_fields: tuple[str, ...]
    source: str


def user_known_field_names_from_rule(rule: Mapping[str, Any]) -> tuple[str, ...]:
    names: list[str] = []
    for target in rule.get("targets", []):
        if not isinstance(target, Mapping) or target.get("state") != "user_known":
            continue
        for field_name in target.get("field_names", []):
            if isinstance(field_name, str) and field_name not in names:
                names.append(field_name)
    return tuple(names)


def protected_resource_producers(
    sensitive_randomization_mapping: Sequence[Mapping[str, Any]] | None,
) -> dict[str, set[str]]:
    producers: dict[str, set[str]] = {}
    if not sensitive_randomization_mapping:
        return producers
    for rule in sensitive_randomization_mapping:
        fields = user_known_field_names_from_rule(rule)
        if not fields:
            continue
        for action in rule.get("protect", []):
            if isinstance(action, str):
                producers.setdefault(action, set()).update(fields)
    return producers


def checkpoint_producers_for_domain(
    *,
    domain_str: str,
    sensitive_randomization_mapping: Sequence[Mapping[str, Any]] | None,
) -> dict[str, CheckpointProducer]:
    producers: dict[str, CheckpointProducer] = {}
    for action, fields in protected_resource_producers(sensitive_randomization_mapping).items():
        producers[action] = CheckpointProducer(
            action=action,
            produced_fields=tuple(sorted(fields)),
            source="protect",
        )
    for action, fields in EXPLICIT_RETURN_RESOURCE_PRODUCERS.get(domain_str, {}).items():
        if action in producers:
            merged = tuple(sorted(set(producers[action].produced_fields) | set(fields)))
            producers[action] = CheckpointProducer(
                action=action,
                produced_fields=merged,
                source="protect+explicit",
            )
        else:
            producers[action] = CheckpointProducer(
                action=action,
                produced_fields=fields,
                source="explicit",
            )
    return producers


def contract_consumes_any_field(contract: Mapping[str, Any], produced_fields: Sequence[str]) -> bool:
    produced = set(produced_fields)
    if produced.intersection(contract.get("exact_keys") or []):
        return True
    for parameter in contract.get("parameters") or []:
        name = parameter.get("name") if isinstance(parameter, Mapping) else None
        if isinstance(name, str) and name in produced:
            return True
    return False


def later_contract_consumes_producer(
    *,
    action_index: int,
    start_index: int,
    producer: CheckpointProducer,
    step_user_known_contracts: Sequence[Mapping[str, Any]],
) -> bool:
    local_index = action_index - start_index
    return any(
        contract_consumes_any_field(contract, producer.produced_fields)
        for contract in step_user_known_contracts[local_index + 1 :]
    )


def compute_user_known_generation_span_end(
    *,
    domain_str: str,
    actions: Sequence[str],
    start_index: int,
    sequence_length: int,
    step_user_known_contracts: Sequence[Mapping[str, Any]],
    sensitive_randomization_mapping: Sequence[Mapping[str, Any]] | None,
) -> int:
    producers = checkpoint_producers_for_domain(
        domain_str=domain_str,
        sensitive_randomization_mapping=sensitive_randomization_mapping,
    )
    span_limit = min(sequence_length, len(actions))
    for action_index in range(start_index, span_limit):
        producer = producers.get(actions[action_index])
        if producer is None:
            continue
        if later_contract_consumes_producer(
            action_index=action_index,
            start_index=start_index,
            producer=producer,
            step_user_known_contracts=step_user_known_contracts,
        ):
            return action_index + 1
    return span_limit
