"""Shared argparse helpers for command-line entrypoints."""

import copy
from argparse import ArgumentTypeError, Namespace
from collections.abc import Mapping, Sequence
from typing import Any


MULTI_VALUE_STRATEGIES = ("first", "last")


def split_comma_values(value: str) -> tuple[str, ...]:
    """Split CLI multi-values, which should be supplied as comma-separated values."""
    return tuple(part.strip() for part in value.split(",") if part.strip())

def expand_multi_value_arg(value: Any) -> tuple[Any, ...]:
    """Return one or more concrete values from a scalar or multi-value argument."""
    if isinstance(value, str):
        return split_comma_values(value) if "," in value else (value,)
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(value)
    return (value,)

def comma_separated_choice_type(choices: list[str]):
    """Return an argparse type that accepts one choice or comma-separated choices."""
    choices_set = set(choices)
    def parse(value: str) -> str:
        parts = split_comma_values(value)
        invalid_parts = [part for part in parts if part not in choices_set]
        if invalid_parts:
            choices_str = ", ".join(repr(choice) for choice in choices)
            invalid_str = ", ".join(repr(part) for part in invalid_parts)
            raise ArgumentTypeError(f"invalid choice(s): {invalid_str} (choose from {choices_str})")
        return value
    return parse

def choose_multi_value(value: object, strategy: str = "first") -> object:
    """Choose one value from a CLI multi-value using the requested strategy."""
    if strategy not in MULTI_VALUE_STRATEGIES:
        raise ValueError(f"invalid multi-value strategy: {strategy}")
    values: Sequence[object]
    if isinstance(value, str):
        if "," not in value:
            return value
        values = split_comma_values(value)
    elif isinstance(value, (list, tuple)):
        if len(value) <= 1:
            return value[0] if value else value
        values = value
    else:
        return value
    return values[0] if strategy == "first" else values[-1]

def collapse_multi_value_args(args: Namespace, keys: Sequence[str], strategy: str = "first") -> Namespace:
    """Return a deep copy of args with multi-value fields resolved by strategy."""
    resolved_args = copy.deepcopy(args)
    for key in keys:
        if hasattr(resolved_args, key):
            setattr(resolved_args, key, choose_multi_value(getattr(resolved_args, key), strategy))
    return resolved_args

def resolve_multi_value_args(
    args: Namespace,
    keys: Sequence[str],
    stored_args: Mapping[str, Any] | None,
    strategy: str = "first",
) -> None:
    """Resolve multi-value args in place using stored run args or the requested strategy."""
    for key in keys:
        if stored_args and key in stored_args:
            setattr(args, key, stored_args[key])
        elif hasattr(args, key):
            setattr(args, key, choose_multi_value(getattr(args, key), strategy))
