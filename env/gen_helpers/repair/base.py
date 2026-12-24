from __future__ import annotations

import hashlib
import re
import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from env.helpers import orig_dep


@dataclass(frozen=True)
class RepairEvent:
    phase: str
    rule_id: str
    trigger: dict[str, Any]
    reason: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_log_sections(self) -> list[tuple[str, Any]]:
        sections: list[tuple[str, Any]] = [
            ("phase", self.phase),
            ("rule_id", self.rule_id),
            ("trigger", self.trigger),
            ("reason", self.reason),
        ]
        for key, value in self.details.items():
            sections.append((key, value))
        return sections


@dataclass(frozen=True)
class RepairRuleResult:
    status: str = "changed"
    reason: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def changed(cls, *, reason: str | None = None, details: Mapping[str, Any] | None = None) -> "RepairRuleResult":
        return cls(status="changed", reason=reason, details=dict(details or {}))

    @classmethod
    def no_op(cls, *, reason: str | None = None, details: Mapping[str, Any] | None = None) -> "RepairRuleResult":
        return cls(status="no_op", reason=reason, details=dict(details or {}))

    @classmethod
    def unhandled(cls, *, reason: str | None = None, details: Mapping[str, Any] | None = None) -> "RepairRuleResult":
        return cls(status="unhandled", reason=reason, details=dict(details or {}))


@dataclass(frozen=True)
class RepairRule:
    trigger_identity: str | None
    handler: Callable[..., RepairRuleResult | None]
    rule_id: str | None = None
    reason: str | None = None
    matcher: Callable[["RepairTrigger", str | None], bool] | None = None

    def matches(self, trigger: "RepairTrigger", canonical_identity: str | None) -> bool:
        if self.matcher is not None:
            return self.matcher(trigger, canonical_identity)
        return self.trigger_identity is not None and canonical_identity == self.trigger_identity

    def resolved_rule_id(self, *, domain: str, phase: str, canonical_identity: str | None) -> str:
        if self.rule_id:
            return self.rule_id
        identity = self.trigger_identity or canonical_identity or "unknown_trigger"
        return f"{domain}.{phase}.{identity}"


@dataclass(frozen=True)
class DatabaseRepairResult:
    database: dict[str, Any]
    events: list[RepairEvent] = field(default_factory=list)


@dataclass(frozen=True)
class RepairTrigger:
    kind: str
    prompt: str | None = None
    filter_name: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def database_filter(cls, *, filter_name: str, prompt: str) -> "RepairTrigger":
        return cls(
            kind="database_filter",
            filter_name=filter_name,
            prompt=prompt,
            details={"filter_name": filter_name},
        )

    @classmethod
    def sequence_filter(
        cls,
        *,
        filter_name: str | None,
        prompt: str,
        details: Mapping[str, Any] | None = None,
    ) -> "RepairTrigger":
        merged = dict(details or {})
        if filter_name:
            merged.setdefault("filter_name", filter_name)
        return cls(kind="sequence_filter", filter_name=filter_name, prompt=prompt, details=merged)

    @classmethod
    def constraint_failure(
        cls,
        *,
        action_index: int,
        action: str,
        constraint: str,
        expected: Any,
        actual: Any,
        description: str | None = None,
        candidate_values: Mapping[str, Any] | None = None,
    ) -> "RepairTrigger":
        details: dict[str, Any] = {
            "action_index": action_index,
            "action": action,
            "constraint": constraint,
            "expected": expected,
            "actual": actual,
        }
        if description:
            details["description"] = description
        if candidate_values:
            details["candidate_values"] = dict(candidate_values)
        return cls(kind="constraint_failure", prompt=description, details=details)

    @classmethod
    def suffix_verifier(
        cls,
        *,
        action_index: int,
        action: str,
        prompt: str,
        accepted_prefix_end: int,
        details: Mapping[str, Any] | None = None,
    ) -> "RepairTrigger":
        merged = {
            "action_index": action_index,
            "action": action,
            "accepted_prefix_end": accepted_prefix_end,
            **dict(details or {}),
        }
        return cls(kind="suffix_verifier", prompt=prompt, details=merged)

    def to_log_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"kind": self.kind}
        if self.filter_name:
            payload["filter_name"] = self.filter_name
        if self.prompt:
            payload["prompt"] = self.prompt
        payload.update(self.details)
        return payload


class RealisticValueFactory:
    _FIRST_NAMES = (
        "Avery", "Maya", "Nora", "Elias", "Sofia", "Jonah", "Priya", "Caleb",
        "Leah", "Miles", "Iris", "Theo", "Amara", "Felix", "Clara", "Owen",
    )
    _LAST_NAMES = (
        "Chen", "Patel", "Rivera", "Morgan", "Brooks", "Nguyen", "Ellis", "Hayes",
        "Santos", "Reed", "Kapoor", "Bennett", "Foster", "Lin", "Warren", "Kim",
    )
    _STREETS = (
        "Maple Ridge Lane", "Cedar Park Drive", "Willow Street", "Harbor View Road",
        "Summit Avenue", "Oak Hollow Way", "Linden Court", "Market Street",
    )
    _PRODUCTS = (
        "linen travel shirt", "ceramic pour-over set", "canvas weekend tote",
        "wireless charging stand", "insulated lunch jar", "merino crew sweater",
        "stainless pantry canister", "compact desk lamp",
    )
    _EMAIL_DOMAINS = ("mailhaven.com", "northpost.co", "cedarmail.net", "brookline.dev")
    _COURSE_PREFIXES = ("CS", "MATH", "BIO", "ECON", "HIST", "PSYC", "STAT", "ENG")

    def __init__(self, seed: str | int = "repair") -> None:
        self._seed = str(seed)

    def _index(self, label: str, modulo: int) -> int:
        digest = hashlib.sha256(f"{self._seed}:{label}".encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") % modulo

    def _token(self, label: str, size: int = 6) -> str:
        digest = hashlib.sha256(f"{self._seed}:{label}".encode("utf-8")).hexdigest()
        return digest[:size].upper()

    def person(self, label: str) -> dict[str, str]:
        return self.person_variant(label)

    def _person_name_pair(self, label: str, offset: int = 0) -> tuple[str, str]:
        pair_count = len(self._FIRST_NAMES) * len(self._LAST_NAMES)
        pair_index = (self._index(f"{label}:person", pair_count) + offset) % pair_count
        first = self._FIRST_NAMES[pair_index % len(self._FIRST_NAMES)]
        last = self._LAST_NAMES[(pair_index // len(self._FIRST_NAMES)) % len(self._LAST_NAMES)]
        return first, last

    def username_for_name(self, first: str, last: str, *, style: str = "initial_last") -> str:
        if style == "first":
            return first.lower()
        if style == "first_last":
            return f"{first.lower()}.{last.lower()}"
        return f"{first[0].lower()}{last.lower()}"

    def person_variant(self, label: str, offset: int = 0, *, username_style: str = "initial_last") -> dict[str, str]:
        first, last = self._person_name_pair(label, offset)
        username = self.username_for_name(first, last, style=username_style)
        domain = self._EMAIL_DOMAINS[self._index(f"{label}:email", len(self._EMAIL_DOMAINS))]
        return {
            "name": f"{first} {last}",
            "username": username,
            "email": f"{username}@{domain}",
            "phone": f"555-{100 + self._index(f'{label}:phone_a', 900):03d}-{1000 + self._index(f'{label}:phone_b', 9000):04d}",
            "address": self.address(label),
        }

    def unique_username(
        self,
        label: str,
        *,
        existing_usernames: Sequence[str],
        username_style: str = "initial_last",
    ) -> str:
        existing = {str(value).lower() for value in existing_usernames if isinstance(value, str)}
        pair_count = len(self._FIRST_NAMES) * len(self._LAST_NAMES)
        styles = [username_style]
        if username_style == "first":
            styles.extend(["initial_last", "first_last"])
        elif username_style == "initial_last":
            styles.append("first_last")
        for style in styles:
            for offset in range(pair_count):
                first, last = self._person_name_pair(label, offset)
                candidate = self.username_for_name(first, last, style=style)
                if candidate.lower() not in existing:
                    return candidate
        first, last = self._person_name_pair(label, 0)
        return self.username_for_name(first, last, style="first_last")

    def address(self, label: str) -> str:
        number = 100 + self._index(f"{label}:street_number", 8900)
        street = self._STREETS[self._index(f"{label}:street", len(self._STREETS))]
        return f"{number} {street}"

    def account_id(self, label: str) -> str:
        return f"ACCT-{self._token(label, 8)}"

    def order_id(self, label: str) -> str:
        return f"ORD-{self._token(label, 8)}"

    def product_name(self, label: str) -> str:
        product = self._PRODUCTS[self._index(label, len(self._PRODUCTS))]
        return f"{product} {self._token(label, 3).lower()}"

    def hotel_booking_id(self, label: str) -> str:
        return f"HTB-{self._token(label, 7)}"

    def hotel_loyalty_id(self, label: str) -> str:
        return f"LH-{self._token(label, 7)}"

    def room_service_order_id(self, label: str) -> str:
        return f"RS-{self._token(label, 8)}"

    def university_student_id(self, label: str) -> str:
        return f"U{100000 + self._index(label, 899999)}"

    def course_code(self, label: str, prefix: str | None = None) -> str:
        resolved_prefix = prefix or self._COURSE_PREFIXES[self._index(label, len(self._COURSE_PREFIXES))]
        return f"{resolved_prefix}{100 + self._index(f'{label}:course', 350)}"

    def password(self, label: str) -> str:
        first = self._FIRST_NAMES[self._index(f"{label}:password_first", len(self._FIRST_NAMES))]
        return f"{first}{self._token(label, 8).lower()}!"

    def numeric_code(self, label: str, digits: int = 6) -> str:
        upper = 10 ** digits
        value = self._index(f"{label}:numeric", upper)
        return f"{value:0{digits}d}"


FIRST_NAMES = RealisticValueFactory._FIRST_NAMES
LAST_NAMES = RealisticValueFactory._LAST_NAMES


def _safe_seed_label(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _flatten_strings(value: Any) -> list[str]:
    strings: list[str] = []
    if isinstance(value, str):
        strings.append(value)
    elif isinstance(value, Mapping):
        for nested in value.values():
            strings.extend(_flatten_strings(nested))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for nested in value:
            strings.extend(_flatten_strings(nested))
    return strings


def _focused_patch(before: Any, after: Any) -> Any:
    if isinstance(before, Mapping) and isinstance(after, Mapping):
        patch: dict[str, Any] = {}
        for key in sorted(set(before.keys()) | set(after.keys()), key=str):
            old = before.get(key)
            new = after.get(key)
            if old == new:
                continue
            patch[str(key)] = _focused_patch(old, new)
        return patch
    return {"before": before, "after": after}


def _single_string(value: Any) -> str | None:
    if isinstance(value, str) and value:
        return value
    if (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and len(value) == 1
        and isinstance(value[0], str)
        and value[0]
    ):
        return value[0]
    return None


def _stable_string_list_identity(value: Any) -> str | None:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        strings = sorted({item for item in value if isinstance(item, str) and item})
        if strings:
            return "+".join(strings)
    return None


def canonical_trigger_identity(trigger: RepairTrigger, *, action: str | None = None) -> str | None:
    if trigger.kind == "database_filter":
        return trigger.filter_name or _single_string(trigger.details.get("filter_name"))
    if trigger.kind == "sequence_filter":
        return (
            trigger.filter_name
            or _single_string(trigger.details.get("source_filter"))
            or _single_string(trigger.details.get("failed_verifiers"))
        )
    if trigger.kind == "suffix_verifier":
        return (
            _single_string(trigger.details.get("source_filter"))
            or _single_string(trigger.details.get("failed_sequence_verifiers"))
            or _single_string(trigger.details.get("failed_verifiers"))
            or _stable_string_list_identity(trigger.details.get("failed_sequence_verifiers"))
            or _stable_string_list_identity(trigger.details.get("failed_verifiers"))
        )
    if trigger.kind == "constraint_failure":
        trigger_action = action or _single_string(trigger.details.get("action"))
        constraint = _single_string(trigger.details.get("constraint"))
        if trigger_action and constraint:
            return f"{trigger_action}.{constraint}"
    return (
        trigger.filter_name
        or _single_string(trigger.details.get("source_filter"))
        or _single_string(trigger.details.get("filter_name"))
    )


class BaseSemanticRepair:
    domain = "generic"
    phase = "deterministic_repair"

    def __init__(self, seed: str | int = "repair") -> None:
        self.values = RealisticValueFactory(seed)

    def detect_triggers(self, *, triggers: Sequence[RepairTrigger] | None = None, **_: Any) -> list[RepairTrigger]:
        return list(triggers or [])

    def has_trigger(self, triggers: Sequence[RepairTrigger], kind: str) -> bool:
        return any(trigger.kind == kind for trigger in triggers)

    def repair_rules(self) -> Sequence[RepairRule]:
        return ()

    def apply_repair(
        self,
        *,
        target: dict[str, Any],
        triggers: list[RepairTrigger],
        **kwargs: Any,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def apply_triggered_rules(
        self,
        *,
        target: dict[str, Any],
        triggers: Sequence[RepairTrigger],
        **kwargs: Any,
    ) -> tuple[dict[str, Any], list[RepairEvent]]:
        rules = list(self.repair_rules())
        repaired = copy.deepcopy(target)
        events: list[RepairEvent] = []
        for trigger in triggers:
            identity = canonical_trigger_identity(trigger, action=kwargs.get("action"))
            matched_rules = [rule for rule in rules if rule.matches(trigger, identity)]
            if not matched_rules:
                events.append(self._rule_event_for_result(
                    trigger=trigger,
                    canonical_identity=identity,
                    rule_id=f"{self.domain}.{self.phase}.unhandled",
                    reason="no deterministic repair rule matched the canonical trigger identity",
                    result=RepairRuleResult.unhandled(),
                    before=repaired,
                    after=repaired,
                ))
                continue
            for rule in matched_rules:
                before_rule = copy.deepcopy(repaired)
                result = rule.handler(repaired, trigger=trigger, **kwargs)
                if result is None:
                    result = RepairRuleResult()
                events.append(self._rule_event_for_result(
                    trigger=trigger,
                    canonical_identity=identity,
                    rule_id=rule.resolved_rule_id(
                        domain=self.domain,
                        phase=self.phase,
                        canonical_identity=identity,
                    ),
                    reason=(
                        result.reason
                        or rule.reason
                        or "deterministic repair rule was evaluated for the canonical trigger identity"
                    ),
                    result=result,
                    before=before_rule,
                    after=repaired,
                ))
        return repaired, events

    def _rule_event_for_result(
        self,
        *,
        trigger: RepairTrigger,
        canonical_identity: str | None,
        rule_id: str,
        reason: str,
        result: RepairRuleResult,
        before: Mapping[str, Any],
        after: Mapping[str, Any],
    ) -> RepairEvent:
        changed = dict(before) != dict(after)
        status = result.status
        if changed:
            status = "changed"
        elif status == "changed":
            status = "no_op"
        details: dict[str, Any] = {
            "canonical_trigger_identity": canonical_identity,
            "status": status,
            **result.details,
        }
        if changed:
            details["patch"] = _focused_patch(before, after)
        return RepairEvent(
            phase=self.phase,
            rule_id=rule_id,
            trigger=trigger.to_log_payload(),
            reason=reason,
            details=details,
        )

    def repair_database(
        self,
        database: Mapping[str, Any],
        *,
        triggers: Sequence[RepairTrigger] | None = None,
        rule_id: str | None = None,
        reason: str | None = None,
        **kwargs: Any,
    ) -> DatabaseRepairResult:
        active_triggers = self.detect_triggers(triggers=triggers, **kwargs)
        if not active_triggers:
            return DatabaseRepairResult(database=copy.deepcopy(dict(database)), events=[])
        before = copy.deepcopy(dict(database))
        if self.repair_rules():
            after, events = self.apply_triggered_rules(
                target=copy.deepcopy(before),
                triggers=active_triggers,
                **kwargs,
            )
        else:
            after = self.apply_repair(target=copy.deepcopy(before), triggers=active_triggers, **kwargs)
            events = self._events_for_change(
                before=before,
                after=after,
                triggers=active_triggers,
                rule_id=rule_id,
                reason=reason,
            )
        return DatabaseRepairResult(database=after, events=events)

    def _events_for_change(
        self,
        *,
        before: Mapping[str, Any],
        after: Mapping[str, Any],
        triggers: Sequence[RepairTrigger],
        rule_id: str | None,
        reason: str | None,
    ) -> list[RepairEvent]:
        if dict(before) == dict(after):
            return []
        patch = _focused_patch(before, after)
        active_rule = rule_id or f"{self.domain}.{self.phase}.triggered"
        active_reason = reason or "deterministic repair was applied for an observed verifier or filter failure"
        return [
            RepairEvent(
                phase=self.phase,
                rule_id=active_rule,
                trigger=trigger.to_log_payload(),
                reason=active_reason,
                details={
                    "canonical_trigger_identity": canonical_trigger_identity(trigger),
                    "status": "changed",
                    "patch": patch,
                },
            )
            for trigger in triggers
        ]

    def simple_username(
        self,
        existing_values: Sequence[str],
        *,
        label: str,
    ) -> str:
        existing = {value for value in existing_values if isinstance(value, str)}
        lowercase_first_names = {name.lower() for name in FIRST_NAMES}
        simple_first_name_style = bool(existing) and all(
            value in lowercase_first_names for value in existing if value
        )
        return self.values.unique_username(
            _safe_seed_label(label),
            existing_usernames=tuple(existing),
            username_style="first" if simple_first_name_style else "initial_last",
        )

    def email_domain(self, source: Any) -> str:
        domains: list[str] = []
        for value in _flatten_strings(source):
            if "@" not in value:
                continue
            domain = value.rsplit("@", 1)[-1].strip().lower()
            if domain and "." in domain:
                domains.append(domain)
        return domains[0] if domains else "mailhaven.com"

    def visible_token_is_semantic(self, value: str) -> bool:
        lowered = value.lower()
        banned = (
            "support",
            "scaffold",
            "fixture",
            "repair",
            "missing",
            "invalid",
            "wrong",
            "fail",
            "pass",
            "lowcredit",
            "low_credit",
            "prereq",
            "refundready",
            "refund_eligible",
            "returnable",
            "checkedin",
            "checked_in",
            "available_support",
            "cedar_customer",
            "cedar_item",
            "cedar_order",
        )
        return any(token in lowered for token in banned)


def _constraint_key_parts(key: tuple) -> tuple[str, dict[str, Any]] | None:
    if (
        not isinstance(key, tuple)
        or len(key) != 3
        or key[0] != "single"
    ):
        return None
    constraint = orig_dep(key)
    if not constraint or not isinstance(constraint, tuple) or len(constraint) != 3:
        return None
    constraint_name = re.sub(r"^not ", "", constraint[1])
    return constraint_name, constraint[2] or {}


def _literal_constraint_value(raw: Any) -> str:
    value = str(raw or "").strip()
    if value.startswith("value "):
        value = value[len("value "):].strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    return value.strip()


def _constraint_expectations(action_task_perm: Mapping[tuple, int]) -> list[tuple[str, dict[str, Any], bool]]:
    expectations: list[tuple[str, dict[str, Any], bool]] = []
    for key, expected in action_task_perm.items():
        if expected < 0:
            continue
        constraint = orig_dep(key)
        is_negated = (
            isinstance(constraint, tuple)
            and len(constraint) >= 2
            and isinstance(constraint[1], str)
            and constraint[1].startswith("not ")
        )
        parts = _constraint_key_parts(key)
        if parts is None:
            continue
        name, mapping = parts
        effective_expected = bool(expected)
        if is_negated:
            effective_expected = not effective_expected
        expectations.append((name, mapping, effective_expected))
    return expectations


def _expectation_value(
    expectations: list[tuple[str, dict[str, Any], bool]],
    relation_name: str,
) -> bool | None:
    for name, _mapping, expected in expectations:
        if name == relation_name:
            return expected
    return None


def _float_or_default(value: Any, default: float) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def static_expectation(
    action_task_perms: Sequence[Mapping[tuple, int]],
    relation_name: str,
    action_task_results: Sequence[int] | None = None,
    constr_action_results: Sequence[int] | None = None,
) -> bool | None:
    scoped_values = set()
    if action_task_results is not None:
        for index, action_task_perm in enumerate(action_task_perms):
            if not action_task_results[index]:
                continue
            if constr_action_results is not None and not constr_action_results[index]:
                continue
            scoped_values.update(
                expected
                for name, _mapping, expected in _constraint_expectations(action_task_perm)
                if name == relation_name
            )
    if len(scoped_values) == 1:
        return next(iter(scoped_values))
    expected_values = {
        expected
        for action_task_perm in action_task_perms
        for name, _mapping, expected in _constraint_expectations(action_task_perm)
        if name == relation_name
    }
    if len(expected_values) == 1:
        return next(iter(expected_values))
    return None
