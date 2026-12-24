"""Utility file containing various code useful for each stage of the pipeline."""

from typing import Any, Final


"""Types"""

class InvalidOption(Exception):
    """Exception thrown when an invalid option is selected. Will have an error message."""
    pass

class EmptyType:
    def __bool__(self) -> bool:
        return False
EMPTY: Final[EmptyType] = EmptyType()

DirectFilename = str | EmptyType


"""Data manipulation"""

def json_data_equal(left: Any, right: Any) -> bool:
    """Compare JSON-compatible values while treating tuples like JSON lists."""
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys(): return False
        return all(json_data_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right): return False
        return all(json_data_equal(left_item, right_item) for left_item, right_item in zip(left, right))
    return left == right

def get_and_assign(
    data: dict,
    key: str,
    default_value: Any | None = None,
    expected_type: type | tuple[type, ...] | None = None
) -> Any:
    """
    Assigns a default value (`dict`) if the key does not exist, returns the element at that key.
    With any (nested) structures containing output data, we cautiously check for existing data.
    For (nested) structures with only input data or output data past the deepest existence checking, we override every run.
    """
    if default_value is None: default_value = {}
    if key not in data or (expected_type is not None and not isinstance(data[key], expected_type)):
        data[key] = default_value
    return data[key]
