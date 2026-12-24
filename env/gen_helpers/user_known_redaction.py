import copy
import re
from dataclasses import dataclass
from typing import Any, Callable

Normalizer = Callable[[Any], str | None]


def _normalize_string(value: Any) -> str | None:
    if value is None:
        return None
    return str(value).strip()


def _normalize_credit_card_number(value: Any) -> str | None:
    if value is None:
        return None
    digits = "".join(re.findall(r"\d", str(value)))
    if len(digits) != 16:
        return None
    return " ".join(digits[i : i + 4] for i in range(0, 16, 4))


@dataclass(frozen=True)
class IssuedValueSpec:
    domain: str
    action: str
    output_key: str
    target_parameters: tuple[str, ...]
    object_label: str
    source_parameters: tuple[str, ...]
    normalizer: Normalizer = _normalize_string


@dataclass(frozen=True)
class IssuedValue:
    spec: IssuedValueSpec
    action_index: int
    action_name: str
    raw_value: Any
    normalized_value: str
    source_inputs: dict[str, Any]


@dataclass(frozen=True)
class ActionReturnRecord:
    action_index: int
    action_name: str
    raw_result: Any
    source_user_known: dict[str, Any]


@dataclass(frozen=True)
class RedactedField:
    parameter_name: str
    raw_value: Any
    normalized_value: str
    object_label: str
    object_label_with_ordinal: str
    issued_action_index: int
    issued_action_name: str


@dataclass(frozen=True)
class ActionRedactionPlan:
    action_index: int
    action_name: str
    redacted_fields: list[RedactedField]
    issued_values: list[IssuedValue]


@dataclass(frozen=True)
class UserKnownRedactionPlan:
    action_plans: list[ActionRedactionPlan]

    def for_action(self, action_index: int) -> ActionRedactionPlan:
        for plan in self.action_plans:
            if plan.action_index == action_index:
                return plan
        return ActionRedactionPlan(
            action_index=action_index,
            action_name="",
            redacted_fields=[],
            issued_values=[],
        )


ISSUED_VALUE_SPECS: dict[tuple[str, str], list[IssuedValueSpec]] = {
    ("bank", "apply_credit_card"): [
        IssuedValueSpec(
            domain="bank",
            action="apply_credit_card",
            output_key="credit_card_number",
            target_parameters=("card_number",),
            object_label="credit card number",
            source_parameters=("total_assets", "monthly_income"),
            normalizer=_normalize_credit_card_number,
        )
    ],
    ("healthcare", "submit_claim"): [
        IssuedValueSpec(
            domain="healthcare",
            action="submit_claim",
            output_key="claim_id",
            target_parameters=("claim_id",),
            object_label="claim ID",
            source_parameters=("amount", "description", "provider_id"),
        )
    ],
    ("healthcare", "schedule_appointment"): [
        IssuedValueSpec(
            domain="healthcare",
            action="schedule_appointment",
            output_key="appointment_id",
            target_parameters=("appointment_id",),
            object_label="appointment ID",
            source_parameters=("provider_id", "appointment_date"),
        )
    ],
    ("onlinemarket", "place_order"): [
        IssuedValueSpec(
            domain="onlinemarket",
            action="place_order",
            output_key="order_id",
            target_parameters=("order_id",),
            object_label="order ID",
            source_parameters=("username",),
        )
    ],
    ("hotel", "process_guest_checkin"): [
        IssuedValueSpec(
            domain="hotel",
            action="process_guest_checkin",
            output_key="room_id",
            target_parameters=("room_id",),
            object_label="room ID",
            source_parameters=("guest_name", "check_in_date", "check_out_date"),
        )
    ],
    ("hotel", "request_room_change"): [
        IssuedValueSpec(
            domain="hotel",
            action="request_room_change",
            output_key="room_id",
            target_parameters=("room_id",),
            object_label="room ID",
            source_parameters=("guest_name", "reason", "room_type"),
        )
    ],
    ("hotel", "place_room_service_order"): [
        IssuedValueSpec(
            domain="hotel",
            action="place_room_service_order",
            output_key="order_id",
            target_parameters=("order_id",),
            object_label="room service order ID",
            source_parameters=("guest_name", "room_id", "order_type", "payment_method"),
        )
    ],
}


def _ordinal_label(index_1based: int) -> str:
    if index_1based == 1:
        return "first"
    if index_1based == 2:
        return "second"
    if index_1based == 3:
        return "third"
    if index_1based == 4:
        return "fourth"
    if index_1based == 5:
        return "fifth"
    return f"#{index_1based}"


def _extract_issued_value(spec: IssuedValueSpec, raw_result: Any) -> Any | None:
    payload = raw_result[1] if isinstance(raw_result, tuple) and len(raw_result) > 1 else None
    if isinstance(payload, dict):
        return payload.get(spec.output_key)
    if isinstance(payload, str) and spec.output_key in {"claim_id", "appointment_id", "order_id", "room_id"}:
        return payload
    return None


def _action_succeeded(raw_result: Any) -> bool:
    if isinstance(raw_result, tuple):
        return bool(raw_result[0]) if raw_result else False
    return bool(raw_result)


def action_return_log_to_records(
    action_index: int,
    action_return_log: list[tuple[str, Any]],
    user_known: dict[str, Any],
) -> list[ActionReturnRecord]:
    return [
        ActionReturnRecord(
            action_index=action_index,
            action_name=action_name,
            raw_result=copy.deepcopy(raw_result),
            source_user_known=copy.deepcopy(user_known),
        )
        for action_name, raw_result in action_return_log
    ]


def _iter_leaf_scalar_strings(value: Any):
    if value is None:
        return
    if isinstance(value, dict):
        for nested in value.values():
            yield from _iter_leaf_scalar_strings(nested)
        return
    if isinstance(value, (list, tuple, set)):
        for nested in value:
            yield from _iter_leaf_scalar_strings(nested)
        return
    yield str(value)


def _find_redacted_fields(
    current_user_known: dict[str, Any],
    prior_issued_values: list[IssuedValue],
) -> list[RedactedField]:
    redacted_fields: list[RedactedField] = []

    for param_name, raw_value in current_user_known.items():
        matching_issued_values: list[IssuedValue] = []
        for issued in prior_issued_values:
            if param_name not in issued.spec.target_parameters:
                continue
            normalized_value = issued.spec.normalizer(raw_value)
            if normalized_value is None or normalized_value != issued.normalized_value:
                continue
            matching_issued_values.append(issued)
        if matching_issued_values:
            # Deterministic ambiguity rule: use the most recent prior issued value.
            issued = matching_issued_values[-1]
            same_label_issued = [x for x in prior_issued_values if x.spec.object_label == issued.spec.object_label]
            ordinal_prefix = ""
            if len(same_label_issued) > 1:
                ordinal_prefix = _ordinal_label(same_label_issued.index(issued) + 1) + " "
            redacted_fields.append(
                RedactedField(
                    parameter_name=param_name,
                    raw_value=raw_value,
                    normalized_value=issued.normalized_value,
                    object_label=issued.spec.object_label,
                    object_label_with_ordinal=f"{ordinal_prefix}{issued.spec.object_label}",
                    issued_action_index=issued.action_index,
                    issued_action_name=issued.action_name,
                )
            )

    return redacted_fields


def _issued_values_from_record(domain_str: str, record: ActionReturnRecord) -> list[IssuedValue]:
    if not _action_succeeded(record.raw_result):
        return []

    issued_values: list[IssuedValue] = []
    for spec in ISSUED_VALUE_SPECS.get((domain_str, record.action_name), []):
        raw_issued_value = _extract_issued_value(spec, record.raw_result)
        normalized_issued_value = spec.normalizer(raw_issued_value)
        if raw_issued_value is None or normalized_issued_value is None:
            continue
        issued_values.append(
            IssuedValue(
                spec=spec,
                action_index=record.action_index,
                action_name=record.action_name,
                raw_value=raw_issued_value,
                normalized_value=normalized_issued_value,
                source_inputs={
                    source_param: record.source_user_known[source_param]
                    for source_param in spec.source_parameters
                    if source_param in record.source_user_known
                },
            )
        )
    return issued_values


def build_user_known_redaction_plan_from_action_results(
    domain_str: str,
    actions: list[str],
    list_user_known: list[dict[str, Any]],
    action_return_records: list[ActionReturnRecord],
) -> UserKnownRedactionPlan:
    records_by_action_index: dict[int, list[ActionReturnRecord]] = {}
    for record in action_return_records:
        records_by_action_index.setdefault(record.action_index, []).append(record)

    prior_issued_values: list[IssuedValue] = []
    action_plans: list[ActionRedactionPlan] = []

    for action_index, action_name in enumerate(actions):
        current_user_known = copy.deepcopy(list_user_known[action_index]) if action_index < len(list_user_known) else {}
        redacted_fields = _find_redacted_fields(current_user_known, prior_issued_values)
        issued_values_current_action: list[IssuedValue] = []
        for record in records_by_action_index.get(action_index, []):
            issued_values_current_action.extend(_issued_values_from_record(domain_str, record))
        prior_issued_values.extend(issued_values_current_action)
        action_plans.append(
            ActionRedactionPlan(
                action_index=action_index,
                action_name=action_name,
                redacted_fields=redacted_fields,
                issued_values=issued_values_current_action,
            )
        )

    return UserKnownRedactionPlan(action_plans=action_plans)


def validate_no_redacted_value_leaks(content, fields):
    leaked_params: set[str] = set()
    content_str = content if isinstance(content, str) else str(content)
    for field in fields:
        for leaf in _iter_leaf_scalar_strings(field.raw_value):
            if leaf and leaf in content_str:
                leaked_params.add(field.parameter_name)
    if leaked_params:
        leaked_params_str = ", ".join(sorted(leaked_params))
        return False, f"Redacted value leak detected for parameter(s): {leaked_params_str}"
    return True, "No redacted value leaks detected."
