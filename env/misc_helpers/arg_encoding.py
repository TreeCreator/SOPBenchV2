"""For each run, we attempt to encode these arguments based on the available choices."""

from env.variables import KEYS, GEN_KEYS, EVAL_KEYS
from env.misc_helpers.logs_and_metrics import get_logger
from env.helpers.display_info import get_dict_diff_str

import argparse
import logging
import re
from argparse import ArgumentParser, Namespace
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

class OldRunExtraArguments(ValueError): pass

class OldRunMissingArgumentNoDefault(ValueError): pass


"""argument value ordering"""

def append_unique_arg_value(items: list[Any], value: Any):
    """Append an argument value once while preserving first-seen collection semantics."""
    if value not in items: items.append(value)

def sort_arg_values(values: list[Any]) -> list[Any]:
    """Sort argument values into the canonical order used for numeric filename encodings."""
    non_none = [value for value in values if value is not None]
    has_only_ints = all(isinstance(value, int) and not isinstance(value, bool) for value in non_none)
    has_only_numbers = all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in non_none)
    if has_only_ints:
        return sorted(values, key=lambda value: (value is None, 0 if value is None else value))
    if has_only_numbers:
        return sorted(values, key=lambda value: (value is None, 0.0 if value is None else float(value)))
    return sorted(values, key=lambda value: (value is None, str(value)))

def add_arg_values_to_ordering(
    ordered_values_by_key: dict[str, list[Any]],
    args_dict: dict[str, Any],
):
    """Add argument values into a per-key value collection before canonical sorting."""
    for key, value in args_dict.items():
        ordered_values_by_key.setdefault(key, [])
        append_unique_arg_value(ordered_values_by_key[key], value)

def collect_arg_value_ordering(args_dicts: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """Collect and sort all observed argument values by key."""
    ordered_values_by_key: dict[str, list[Any]] = {}
    for args_dict in args_dicts:
        add_arg_values_to_ordering(ordered_values_by_key, args_dict)
    return {
        key: sort_arg_values(values)
        for key, values in ordered_values_by_key.items()
    }


"""argument encoding - dataclasses"""

_MISSING = object()
_SAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._=-]+")

@dataclass(frozen=True)
class FieldSchema:
    name: str
    default: Any
    type_: type[Any] | None
    choices: list[Any] | None

@dataclass
class LoadedRun:
    path: Path
    document: dict[str, Any]
    args: dict[str, Any]
    run_type: str | None = None

@dataclass
class MigrationPlan:
    source_path: Path
    dest_path: Path
    updated_document: dict[str, Any]
    new_encoding: str
    backfilled_keys: list[str]
    run_type: str | None = None

@dataclass
class MigrationPlanFailure:
    source_path: Path
    error_type: str
    message: str

@dataclass
class MigrationDiagnostics:
    duplicate_encodings: dict[str, list[Path]]
    duplicate_dest_paths: dict[Path, list[Path]]
    preexisting_dest_paths: dict[Path, list[Path]]
    current_encoding_matches: list[Path]

@dataclass
class MigrationAnalysis:
    current_encoding: str
    plans: list[MigrationPlan]
    failures: list[MigrationPlanFailure]
    unchanged_paths: list[Path]
    diagnostics: MigrationDiagnostics


"""argument encoding - helper functions"""

def default_filename_builder(encoding: str, source_path: Path) -> Path:
    """By default, the filename becomes '<encoding><same_suffix>'."""
    return source_path.with_name(f"{encoding}{source_path.suffix}")

def infer_known_run_type_from_path(source_path: Path) -> str | None:
    """Infer the current run-type suffix from a known split-run filename."""
    stem = source_path.stem
    for run_type in (
        GEN_KEYS.RUN_TYPE_TASKS_INFO,
        GEN_KEYS.RUN_TYPE_TASKS,
        EVAL_KEYS.RUN_TYPE_DEV,
        EVAL_KEYS.RUN_TYPE_EVAL,
    ):
        if stem.endswith(f"_{run_type}"):
            return run_type
    return None

def namespace_to_ordered_args_dict(args: Namespace, schema: Sequence[FieldSchema]) -> dict[str, Any]:
    raw = vars(args)
    return {field.name: raw[field.name] for field in schema}

def collect_observed_values_by_key(loaded_runs: Sequence[LoadedRun]) -> dict[str, list[Any]]:
    """
    Build first-seen vocabularies from prior runs.
    Files are loaded in sorted path order, and values are appended the first time
    they are seen. The final encoding order is normalized by the argument value
    ordering helpers when choices are resolved.
    """
    observed: dict[str, list[Any]] = {}
    for loaded in loaded_runs:
        for key, value in loaded.args.items():
            observed.setdefault(key, [])
            append_unique_arg_value(observed[key], value)
    return observed

def filter_schema(
    schema: Sequence[FieldSchema],
    arg_keys: Sequence[str] | None,
    exclude_arg_keys: bool = True,
) -> list[FieldSchema]:
    arg_key_set = set(arg_keys) if arg_keys else set()
    return [
        field for field in schema
        if (field.name in arg_key_set) != exclude_arg_keys
    ] if arg_key_set else list(schema)

def filter_args_dict_by_schema(
    args_dict: Mapping[str, Any],
    schema: Sequence[FieldSchema],
) -> dict[str, Any]:
    """Return a schema-ordered mapping that only includes keys present in `schema`."""
    return {field.name: args_dict[field.name] for field in schema if field.name in args_dict}


"""argument encoding - schema"""

def infer_field_type(*, action: Any, value: Any, default: Any) -> type[Any] | None:
    if action is not None and getattr(action, "type", None) is not None: return action.type
    if isinstance(value, bool) or isinstance(default, bool): return bool
    if value is not None: return type(value)
    if default is not _MISSING and default is not None: return type(default)
    return None

def build_schema_from_current_args(
    parser: ArgumentParser,
    current_args: Namespace
) -> list[FieldSchema]:
    """
    Build the canonical schema in the current Namespace order.
    Uses parser._actions to look up choices/type metadata for each dest.
    """
    action_by_dest: dict[str, Any] = {}
    for action in parser._actions:  # practical, but argparse-internal
        dest = getattr(action, "dest", None)
        if dest in (None, argparse.SUPPRESS, "help"): continue
        action_by_dest[dest] = action
    schema: list[FieldSchema] = []
    for name, value in vars(current_args).items():
        action = action_by_dest.get(name)
        default = parser.get_default(name)
        if default is argparse.SUPPRESS: default = _MISSING
        choices = None
        if action is not None and getattr(action, "choices", None) is not None: choices = list(action.choices)
        type_ = infer_field_type(action=action, value=value, default=default)
        schema.append(FieldSchema(name=name, default=default, type_=type_, choices=choices))
    return schema


"""argument encoding - choice resolution"""

def validate_observed_values_match_field(
    *,
    field: FieldSchema,
    observed_values: Sequence[Any],
):
    """
    Raise if previously observed values are incompatible with the current field.
    """
    if not observed_values: return
    # Explicit parser choices: every observed value must be one of them.
    if field.choices is not None:
        invalid = [v for v in observed_values if v not in field.choices]
        if invalid:
            raise ValueError(
                f"Observed values for '{field.name}' do not match explicit parser choices. "
                f"invalid={invalid!r}, choices={list(field.choices)!r}"
            )
        return
    type_ = field.type_
    # Check if the types between the new values and the old types
    if type_ is None: return
    def matches_type(v: Any) -> bool:
        if v is None:
            return True
        if type_ is bool:
            return isinstance(v, bool)
        if type_ is int:
            return isinstance(v, int) and not isinstance(v, bool)
        if type_ is float:
            return isinstance(v, float)
        if type_ is str:
            return isinstance(v, str)
        return isinstance(v, type_)
    invalid = [v for v in observed_values if not matches_type(v)]
    if invalid:
        raise ValueError(
            f"Observed values for '{field.name}' do not match field type "
            f"{getattr(type_, '__name__', repr(type_))}. invalid={invalid!r}"
        )

def resolve_choices_for_field(
    *,
    field: FieldSchema,
    value: Any,
    observed_values: Sequence[Any],
) -> list[Any]:
    """
    Resolve the finite choice set for a field.

    Priority:
    1) explicit parser choices
    2) bool -> [False, True]
    3) int -> observed values, then default/current if unseen
    4) str -> observed values, then default/current if unseen
    5) float -> observed values, then default/current if unseen
    6) fallback -> [default] or [default, value]
    """
    validate_observed_values_match_field(field=field, observed_values=observed_values,)
    # explicit choices are sorted so numeric filename encodings do not depend on parser declaration order
    if field.choices is not None: return sort_arg_values(list(field.choices))
    # choices are inferred
    default = field.default
    type_ = field.type_
    # boolean type
    if type_ is bool or isinstance(value, bool) or isinstance(default, bool): return [False, True]
    # int type
    if (
        type_ is int
        or (isinstance(value, int) and not isinstance(value, bool))
        or (isinstance(default, int) and not isinstance(default, bool))
    ):
        choices: list[Any] = []
        for candidate in observed_values:
            if isinstance(candidate, int) and not isinstance(candidate, bool):
                append_unique_arg_value(choices, candidate)
        if default is not _MISSING and default is not None:
            append_unique_arg_value(choices, default)
        if value is not None:
            append_unique_arg_value(choices, value)
        if not choices:
            return [None]
        return sort_arg_values(choices)
    # str type
    if type_ is str or isinstance(value, str) or isinstance(default, str):
        choices: list[Any] = []
        for candidate in observed_values:
            append_unique_arg_value(choices, candidate)
        if default is not _MISSING and default is not None:
            append_unique_arg_value(choices, default)
        if value is not None:
            append_unique_arg_value(choices, value)
        if not choices:
            return [None]
        return sort_arg_values(choices)
    # float type
    if type_ is float or isinstance(value, float) or isinstance(default, float):
        choices: list[Any] = []
        for candidate in observed_values:
            append_unique_arg_value(choices, candidate)
        if default is not _MISSING and default is not None:
            append_unique_arg_value(choices, default)
        if value is not None:
            append_unique_arg_value(choices, value)
        if not choices:
            return [None]
        return sort_arg_values(choices)
    # other types
    if default is not _MISSING and default is not None:
        choices = [default] if value == default else [default, value]
        return sort_arg_values(choices)
    if value is not None:
        return sort_arg_values([value])
    return [None]


"""argument encoding"""

def hex_width_for_choices(num_choices: int) -> int:
    max_index = num_choices - 1
    return max(1, (max_index.bit_length() + 3) // 4)

def safe_filename_part(value: Any) -> str:
    text = "None" if value is None else str(value)
    text = text.replace("/", "-").replace("\\", "-").strip()
    text = _SAFE_FILENAME_CHARS.sub("-", text).strip("-.")
    return text or "empty"

def encode_args_from_mapping(
    *,
    args_dict: dict[str, Any],
    schema: Sequence[FieldSchema],
    observed_values_by_key: dict[str, list[Any]],
    exposed_arg_keys: Sequence[str] | None = None,
    logger: logging.Logger | None = None,
) -> str:
    """
    Produces a string encoding of the arguments using current schema order.
    Args not part of the schema will be left out of the encoding.

    The key idea is to convert each non-exposed argument into a fixed-width
    hexadecimal chunk based on the index of its value within that field's
    resolved choices. Exposed arguments are written directly into the output
    string in a filename-safe form. Hidden arguments are omitted entirely.
    
    For each scenario of the incoming arguments, the existing run arguments can be resolved.
    Incoming arguments are always correct. This table illustrates argument resolution between
    incoming and existing arguments.
    | incoming args | incoming value | result |
    |-|-|-|
    | new key | * | new key is propagated |
    | missing key | * | error, needs manual operations |
    | existing key | new value | new choice for the arguments |

    Example
    -------
    ```python
    inputt = {
        "args_dict": {
            "arg1": "foo1",
            "arg2": "bar2",
            "arg3": "foo3",
            "arg4": "foo4",
        },
        "schema": [
            FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo1", "bar1"]),
            FieldSchema(name="arg2", default=None, type_=str, choices=[None, "foo2", "bar2"]),
            FieldSchema(name="arg3", default=None, type_=str, choices=[None, "foo3", "bar3"]),
            FieldSchema(name="arg4", default=None, type_=str, choices=[None, "foo4", "bar4"]),
        ],
        "hidden_arg_keys": ["arg3"],
        "exposed_arg_keys": ["arg1"],
        "observed_values_by_key": {},
        "logger": some_logger,
    }
    output = "foo1_01"
    ```

    In this example:
    - `arg1` is exposed, so its value appears directly as `"foo1"`
    - `arg3` is hidden, so it is omitted
    - `arg2` has value `"bar2"`, which is index `0` in `["bar2", "foo2", None]`
    - `arg4` has value `"foo4"`, which is index `1` in `["bar4", "foo4", None]`
    - the encoded suffix is therefore `"01"`

    Notes
    -----
    - Arguments are processed in the order given by `schema`.
    - Explicit field choices are sorted into canonical argument value order.
    - If a field has no explicit choices, its choices are inferred using
      `resolve_choices_for_field(...)`, which may use previously observed values.
    - The width of each hexadecimal chunk depends on the number of resolved
      choices for that field.
    - The output remains decodable only if the same schema ordering and
      choice-resolution logic are used later.

    Args:
        args_dict (dict[str, Any]):
            Mapping from argument names to their current values.
        schema (Sequence[FieldSchema]):
            Ordered schema describing each argument field. The schema order
            determines the encoding order.
        observed_values_by_key (dict[str, list[Any]]):
            Previously observed values for each argument key. Used when resolving
            inferred choices for fields without explicit enumerated choices.
        logger (logging.Logger):
            Logger used to report non-fatal issues.
        exposed_arg_keys (Sequence[str] | None):
            Argument keys whose values should appear directly in the encoded
            string in filename-safe form, rather than as hexadecimal indices.

    Raises:
        ValueError:
            If a field from the schema is missing from `args_dict`, or if a
            field's value is not present in its resolved choices.

    Returns:
        str:
            Encoded argument string, ordered by schema. This may contain a
            visible prefix for exposed arguments and a hexadecimal suffix for
            encoded arguments.
    """
    if logger is None: logger = get_logger()
    exposed_arg_set = set(exposed_arg_keys) if exposed_arg_keys else set()
    # checking for extra arguments that are not in the schema
    extra_arg_set = set(args_dict.keys()) - set(field.name for field in schema)
    if extra_arg_set:
        extra_arg_set_str = '\n'.join(extra_arg_set)
        logger.debug(
            "Extra arguments that are not in the schema."
            f" These will not be encoded.\n{extra_arg_set_str}"
        )
    # finding the encoding
    visible_dict: dict[str, str] = {}
    encoded_chunks: list[str] = []
    for field in schema:
        if field.name not in args_dict:
            raise ValueError(
                f"Missing value for '{field.name}' while encoding."
                " Manual operations will need to be done to remove or migrate the extra key."
            )
        value = args_dict[field.name]
        # exposed key
        if field.name in exposed_arg_set:
            visible_dict[field.name] = safe_filename_part(value)
            continue
        # encoded key - find the choices
        choices = resolve_choices_for_field(
            field=field,
            value=value,
            observed_values=observed_values_by_key.get(field.name, []),
        )
        try: idx = choices.index(value)
        except ValueError as exc:
            raise ValueError(
                f"Value for '{field.name}' is not in its resolved choices."
                f" value={value!r}, choices={choices!r}."
            ) from exc
        width = hex_width_for_choices(len(choices))
        encoded_chunks.append(f"{idx:0{width}x}")
    # sorting the visible parts
    visible_parts = [visible_dict[k] for k in exposed_arg_keys if k in visible_dict] if exposed_arg_keys else []
    # joining the parts for the encoded string
    hex_blob = "".join(encoded_chunks)
    if visible_parts and hex_blob:
        return "_".join([*visible_parts, hex_blob])
    if visible_parts:
        return "_".join(visible_parts)
    return hex_blob


"""argument decoding"""

_HEX_RE = re.compile(r"^[0-9a-f]*$")

def resolve_choices_for_field_for_decode(
    *,
    field: FieldSchema,
    observed_values: Sequence[Any],
) -> list[Any]:
    """
    Resolve choices for decoding.

    This mirrors the encoder logic as closely as possible, except decoding does
    not know the current value in advance.
    """
    validate_observed_values_match_field(
        field=field,
        observed_values=observed_values,
    )
    if field.choices is not None:
        return sort_arg_values(list(field.choices))
    default = field.default
    type_ = field.type_
    if type_ is bool or isinstance(default, bool):
        return [False, True]
    if type_ is int or (isinstance(default, int) and not isinstance(default, bool)):
        choices: list[Any] = []
        for candidate in observed_values:
            if isinstance(candidate, int) and not isinstance(candidate, bool):
                append_unique_arg_value(choices, candidate)
        if default is not _MISSING and default is not None:
            append_unique_arg_value(choices, default)
        if not choices:
            return [None]
        return sort_arg_values(choices)
    if type_ is str or isinstance(default, str):
        choices: list[Any] = []
        for candidate in observed_values:
            append_unique_arg_value(choices, candidate)
        if default is not _MISSING and default is not None:
            append_unique_arg_value(choices, default)
        if not choices:
            return [None]
        return sort_arg_values(choices)
    if type_ is float or isinstance(default, float):
        choices: list[Any] = []
        for candidate in observed_values:
            append_unique_arg_value(choices, candidate)
        if default is not _MISSING and default is not None:
            append_unique_arg_value(choices, default)
        if not choices:
            return [None]
        return sort_arg_values(choices)
    if default is not _MISSING and default is not None:
        return sort_arg_values([default])
    return [None]

def _decode_hex_blob(
    *,
    hex_blob: str,
    encoded_fields: Sequence[FieldSchema],
    resolved_choices_by_field: dict[str, list[Any]],
    widths_by_field: dict[str, int],
) -> dict[str, Any]:
    decoded: dict[str, Any] = {}
    pos = 0
    for field in encoded_fields:
        width = widths_by_field[field.name]
        chunk = hex_blob[pos:pos + width]
        if len(chunk) != width:
            raise ValueError(
                f"Malformed hex chunk for '{field.name}': expected {width}, got {chunk!r}"
            )
        idx = int(chunk, 16)
        choices = resolved_choices_by_field[field.name]
        if idx >= len(choices):
            raise ValueError(
                f"Decoded index out of range for '{field.name}': idx={idx}, choices={choices!r}"
            )
        decoded[field.name] = choices[idx]
        pos += width
    if pos != len(hex_blob):
        raise ValueError(f"Unused hex payload remains: {hex_blob[pos:]!r}")
    return decoded

def _match_visible_prefix(
    *,
    remaining: str,
    token_maps: Sequence[tuple[FieldSchema, dict[str, Any]]],
    index: int,
    partial: dict[str, Any],
) -> list[dict[str, Any]]:
    if index == len(token_maps):
        return [partial.copy()] if remaining == "" else []
    field, token_to_value = token_maps[index]
    is_last = index == len(token_maps) - 1
    matches: list[dict[str, Any]] = []
    for token, value in token_to_value.items():
        if is_last:
            if remaining == token:
                new_partial = partial.copy()
                new_partial[field.name] = value
                matches.append(new_partial)
            continue
        prefix = token + "_"
        if remaining.startswith(prefix):
            new_partial = partial.copy()
            new_partial[field.name] = value
            matches.extend(
                _match_visible_prefix(
                    remaining=remaining[len(prefix):],
                    token_maps=token_maps,
                    index=index + 1,
                    partial=new_partial,
                )
            )
    return matches

def _decode_exposed_prefix(
    *,
    visible_prefix: str,
    exposed_fields: Sequence[FieldSchema],
    resolved_choices_by_field: dict[str, list[Any]],
) -> dict[str, Any]:
    if not exposed_fields:
        if visible_prefix != "":
            raise ValueError(f"Unexpected visible prefix: {visible_prefix!r}")
        return {}
    token_maps: list[tuple[FieldSchema, dict[str, Any]]] = []
    for field in exposed_fields:
        token_to_value: dict[str, Any] = {}
        collisions: dict[str, list[Any]] = {}
        for choice in resolved_choices_by_field[field.name]:
            token = safe_filename_part(choice)
            if token in token_to_value and token_to_value[token] != choice:
                collisions.setdefault(token, [token_to_value[token]])
                collisions[token].append(choice)
            else:
                token_to_value[token] = choice
        if collisions:
            raise ValueError(
                f"Field '{field.name}' has ambiguous safe filename representations: {collisions!r}"
            )
        token_maps.append((field, token_to_value))
    matches = _match_visible_prefix(
        remaining=visible_prefix,
        token_maps=token_maps,
        index=0,
        partial={},
    )
    if not matches:
        raise ValueError(f"Could not decode visible prefix {visible_prefix!r}")
    if len(matches) > 1:
        raise ValueError(f"Ambiguous visible prefix {visible_prefix!r}: {matches!r}")
    return matches[0]

def _decode_candidates_from_schema_prefix(
    *,
    encoded_args: str,
    schema: Sequence[FieldSchema],
    resolved_choices_by_field: dict[str, list[Any]],
    widths_by_field: dict[str, int],
) -> list[tuple[list[str], dict[str, Any]]]:
    """
    Try all possible prefix lengths:
    - first k schema fields are exposed
    - remaining fields are hex-encoded
    """
    matches: list[tuple[list[str], dict[str, Any]]] = []

    for num_exposed in range(len(schema) + 1):
        exposed_fields = list(schema[:num_exposed])
        encoded_fields = list(schema[num_exposed:])
        total_hex_len = sum(widths_by_field[field.name] for field in encoded_fields)
        if len(encoded_args) < total_hex_len: continue
        hex_blob = encoded_args[-total_hex_len:] if total_hex_len > 0 else ""
        visible_prefix_part = encoded_args[:-total_hex_len] if total_hex_len > 0 else encoded_args
        if total_hex_len > 0 and not _HEX_RE.fullmatch(hex_blob): continue
        if exposed_fields:
            if not visible_prefix_part.endswith("_"): continue
            visible_prefix = visible_prefix_part[:-1]
        else:
            if visible_prefix_part != "": continue
            visible_prefix = ""
        try:
            decoded_visible = _decode_exposed_prefix(
                visible_prefix=visible_prefix,
                exposed_fields=exposed_fields,
                resolved_choices_by_field=resolved_choices_by_field,
            )
            decoded_encoded = _decode_hex_blob(
                hex_blob=hex_blob,
                encoded_fields=encoded_fields,
                resolved_choices_by_field=resolved_choices_by_field,
                widths_by_field=widths_by_field,
            )
        except ValueError: continue
        args_dict = {}
        args_dict.update(decoded_visible)
        args_dict.update(decoded_encoded)
        # keep schema order
        ordered_args_dict = {field.name: args_dict[field.name] for field in schema}
        matches.append(([field.name for field in exposed_fields], ordered_args_dict))
    return matches

def decode_args_from_encoding(
    *,
    encoded_args: str,
    schema: Sequence[FieldSchema],  # persisted schema
    observed_values_by_key: dict[str, list[Any]],
    encoded_arg_keys: Sequence[str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """
    Decode an encoded argument string.

    Inputs
    ------
    encoded_args:
        The string produced by `encode_args_from_mapping(...)`.
    schema:
        Ordered field schema.
    observed_values_by_key:
        Previously observed values used to rebuild inferred choices.

    Outputs
    -------
    exposed_args_keys:
        The field names that were exposed in the encoding.
    args_dict:
        Decoded argument mapping in schema order.

    Notes
    -----
    This infers the exposed fields from the prefix of the encoded string.
    It assumes:
    - exposed fields appear first, in schema order
    - encoded fields follow as one concatenated hex blob
    
    Take note that fields not encoded in `encoded_args` will be ignored.
    """
    if not isinstance(encoded_args, str):
        raise TypeError(f"`encoded_args` must be a string, got {type(encoded_args).__name__}")
    encoded_arg_key_set = set(encoded_arg_keys) if encoded_arg_keys else set()
    encoding_schema = [
        field for field in schema
        if field.name in encoded_arg_key_set
    ] if encoded_arg_key_set else list(schema)
    resolved_choices_by_field: dict[str, list[Any]] = {}
    widths_by_field: dict[str, int] = {}
    for field in encoding_schema:
        choices = resolve_choices_for_field_for_decode(
            field=field,
            observed_values=observed_values_by_key.get(field.name, []),
        )
        resolved_choices_by_field[field.name] = choices
        widths_by_field[field.name] = hex_width_for_choices(len(choices))
    matches = _decode_candidates_from_schema_prefix(
        encoded_args=encoded_args,
        schema=encoding_schema,
        resolved_choices_by_field=resolved_choices_by_field,
        widths_by_field=widths_by_field,
    )
    if not matches:
        raise ValueError(f"Could not decode encoded args: {encoded_args!r}")
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous encoded args {encoded_args!r}; multiple decodings are possible: {matches!r}"
        )
    exposed_args_keys, args_dict = matches[0]
    return exposed_args_keys, args_dict


"""argument encoding - migration planning"""

def rename_arg_keys(
    args_dict: Mapping[str, Any],
    renamed_arg_keys: Mapping[str, str] | None,
) -> dict[str, Any]:
    """Return args with legacy aliases moved to their canonical keys."""
    normalized_args = dict(args_dict)
    for old_key, new_key in (renamed_arg_keys or {}).items():
        if old_key in normalized_args and (
            new_key not in normalized_args or normalized_args[new_key] is None
        ):
            normalized_args[new_key] = normalized_args[old_key]
        normalized_args.pop(old_key, None)
    return normalized_args

def migrate_args_dict_to_current_schema(
    *,
    old_args: dict[str, Any],
    schema: Sequence[FieldSchema],
    hidden_arg_keys: Sequence[str] | None = None,
    renamed_arg_keys: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """
    Removed keys are errored on.
    Backfill newly added keys from current defaults.
    Raise on keys that existed before but are no longer in the schema.
    Old arguments that are newly classified as hidden will be wiped.
    """
    normalized_old_args = rename_arg_keys(old_args, renamed_arg_keys)
    hidden_key_set = set(hidden_arg_keys) if hidden_arg_keys else set()
    visible_old_args = {
        key: value for key, value in normalized_old_args.items()
        if key not in hidden_key_set
    }
    # check for removed keys
    schema_name_set = {field.name for field in schema}
    removed_keys = sorted(set(visible_old_args) - schema_name_set)
    if removed_keys:
        raise OldRunExtraArguments(
            f"Old run contains keys that do not exist in the current schema: {removed_keys}."
            " Old keys will need to be removed, moved, or replaced with manual operation \"edit_data_args\"."
        )
    # check for new keys
    migrated: dict[str, Any] = {}
    backfilled_keys: list[str] = []
    for field in schema:
        if field.name in hidden_key_set: continue
        if field.name in visible_old_args:
            migrated[field.name] = visible_old_args[field.name]
            continue
        if field.default is _MISSING:
            raise OldRunMissingArgumentNoDefault(
                f"New key '{field.name}' is missing from an old run, but the current parser has no default for it."
                " A default needs to be set (or we can possibly set None as default)."
            )
        migrated[field.name] = field.default
        backfilled_keys.append(field.name)
    return migrated, backfilled_keys

def build_migration_plans(
    *,
    loaded_runs: Sequence[LoadedRun],
    schema: Sequence[FieldSchema],
    observed_values_by_key: dict[str, list[Any]],
    filename_builder: Callable[[str, Path], Path],
    encoded_arg_keys: Sequence[str] | None = None,
    hidden_arg_keys: Sequence[str] | None = None,
    renamed_arg_keys: Mapping[str, str] | None = None,
    exposed_arg_keys: Sequence[str] | None = None,
    logger: logging.Logger | None = None,
    analysis_mode: bool = False
) -> tuple[list[MigrationPlan], list[MigrationPlanFailure], list[Path]]:
    if logger is None: logger = get_logger()
    plans: list[MigrationPlan] = []
    failures: list[MigrationPlanFailure] = []
    unchanged_paths: list[Path] = []
    encoded_arg_key_set = set(encoded_arg_keys) if encoded_arg_keys else set()
    encoding_schema = (
        [field for field in schema if field.name in encoded_arg_key_set]
        if encoded_arg_key_set
        else list(schema)
    )
    for loaded in loaded_runs:
        try:
            # construct the migrated argumets
            migrated_args, backfilled_keys = migrate_args_dict_to_current_schema(
                old_args=loaded.args,
                schema=schema,
                hidden_arg_keys=hidden_arg_keys,
                renamed_arg_keys=renamed_arg_keys,
            )
            updated_document = dict(loaded.document)
            updated_document[KEYS.ARGS] = migrated_args
            has_args_change = loaded.args != migrated_args
            if has_args_change:
                logger.info(
                    f"Args are changing at this path: {loaded.path}\n"
                    f"{get_dict_diff_str(loaded.args, migrated_args)}"
                )
            # construct the new path
            new_encoding = encode_args_from_mapping(
                args_dict=filter_args_dict_by_schema(migrated_args, encoding_schema),
                schema=encoding_schema,
                exposed_arg_keys=exposed_arg_keys,
                observed_values_by_key=observed_values_by_key,
                logger=logger,
            )
            if filename_builder is default_filename_builder and loaded.run_type:
                dest_path = loaded.path.with_name(f"{new_encoding}_{loaded.run_type}{loaded.path.suffix}")
            else:
                dest_path = filename_builder(new_encoding, loaded.path)
            has_path_change = loaded.path != dest_path
            # check if the file is actually updated
            if has_args_change or has_path_change:
                plans.append(
                    MigrationPlan(
                        source_path=loaded.path,
                        dest_path=dest_path,
                        updated_document=updated_document,
                        new_encoding=new_encoding,
                        backfilled_keys=backfilled_keys,
                        run_type=loaded.run_type,
                    )
                )
            else: unchanged_paths.append(loaded.path)
        except Exception as exc:
            if analysis_mode:
                failures.append(MigrationPlanFailure(
                    source_path=loaded.path,
                    error_type=type(exc).__name__,
                    message=str(exc)
                ))
            else: raise
    return plans, failures, unchanged_paths

def validate_migration_analysis(analysis: MigrationAnalysis) -> None:
    """
    Raise if the analyzed migration would produce invalid destination-path conflicts.

    This enforces the diagnostics produced by `analyze_migrate_and_encode_run_jsons`
    for execution-time safety. It raises when:
    - multiple source runs would map to the same destination path
    - a destination path already exists on disk and is not part of the migration
    """
    # checking for duplicate destination paths
    duplicate_dest_paths = analysis.diagnostics.duplicate_dest_paths
    if duplicate_dest_paths:
        duplicate_lines = [
            f"{dest_path}: {source_paths}"
            for dest_path, source_paths in sorted(duplicate_dest_paths.items(), key=lambda x: str(x[0]))
        ]
        duplicate_str = "\n".join(duplicate_lines)
        raise FileExistsError(
            "Multiple runs would map to the same destination paths:\n"
            f"{duplicate_str}"
        )
    # destination path already has an unaccounted file
    preexisting_dest_paths = analysis.diagnostics.preexisting_dest_paths
    if preexisting_dest_paths:
        preexisting_lines = [
            f"{dest_path}: {source_paths}"
            for dest_path, source_paths in sorted(preexisting_dest_paths.items(), key=lambda x: str(x[0]))
        ]
        preexisting_str = "\n".join(preexisting_lines)
        raise FileExistsError(
            "Destination paths already exist and are not part of this migration:\n"
            f"{preexisting_str}"
        )


"""argument encoding - analysis"""

def find_duplicate_encodings(plans: Sequence[MigrationPlan]) -> dict[str, list[Path]]:
    encoding_to_paths: dict[str, list[Path]] = defaultdict(list)
    for plan in plans:
        encoding_key = f"{plan.run_type}:{plan.new_encoding}" if plan.run_type else plan.new_encoding
        encoding_to_paths[encoding_key].append(plan.source_path)
    return {
        encoding: paths
        for encoding, paths in encoding_to_paths.items()
        if len(paths) > 1
    }

def find_duplicate_dest_paths(plans: Sequence[MigrationPlan]) -> dict[Path, list[Path]]:
    dest_to_sources: dict[Path, list[Path]] = defaultdict(list)
    for plan in plans:
        dest_to_sources[plan.dest_path].append(plan.source_path)
    return {
        dest_path: source_paths
        for dest_path, source_paths in dest_to_sources.items()
        if len(source_paths) > 1
    }

def find_preexisting_dest_paths(plans: Sequence[MigrationPlan]) -> dict[Path, list[Path]]:
    source_paths = {plan.source_path for plan in plans}
    conflicts: dict[Path, list[Path]] = defaultdict(list)
    for plan in plans:
        if (
            plan.dest_path.exists()
            and plan.dest_path not in source_paths
            and plan.dest_path != plan.source_path
        ):
            conflicts[plan.dest_path].append(plan.source_path)
    return dict(conflicts)

def find_current_encoding_matches(
    current_encoding: str,
    plans: Sequence[MigrationPlan],
) -> list[Path]:
    return [plan.source_path for plan in plans if plan.new_encoding == current_encoding]

def analyze_migrate_and_encode_run_jsons(
    parser: ArgumentParser,
    current_args: Namespace,
    loaded_runs: Sequence[LoadedRun],
    *,
    encoded_arg_keys: Sequence[str] | None = None,
    hidden_arg_keys: Sequence[str] | None = None,
    renamed_arg_keys: Mapping[str, str] | None = None,
    exposed_arg_keys: Sequence[str] | None = None,
    filename_builder: Callable[[str, Path], Path] | None = None,
    logger: logging.Logger | None = None,
    analysis_mode: bool = False,
) -> MigrationAnalysis:
    """
    Analyze how existing loaded runs would migrate under the current argument schema.
    Analyze all runs, but only emit migration plans for runs that would actually change.

    This function performs the full migration-planning analysis without applying
    any filesystem changes. It derives the current schema from `parser` and
    `current_args`, filters hidden fields from the persisted schema, computes the
    current encoding, builds migration plans for all `loaded_runs`, and reports
    any detected conflicts.

    The returned analysis includes:
    - the encoding for the current arguments
    - the migration plan for each loaded run
    - duplicate encodings across loaded runs
    - duplicate destination paths across loaded runs
    - destination paths that already exist on disk but are not part of the migration
    - loaded runs whose new encoding matches the current encoding

    Notes
    -----
    - `hidden_arg_keys` are removed from the persisted schema before migration
      and encoding analysis.
    - `encoded_arg_keys`, when provided, restrict which persisted fields
      participate in the filename encoding.
    - `exposed_arg_keys` control which encoded fields are emitted visibly in the
      filename rather than as hexadecimal chunks.
    - This function may still raise if migration or encoding is not semantically
      possible, such as when an old run contains removed keys or a new schema
      field has no default.

    Returns:
        MigrationAnalysis:
            The computed current encoding, migration plans, and diagnostics for
            the provided loaded runs.
    """
    if logger is None: logger = get_logger()
    filename_builder = filename_builder or default_filename_builder
    # organize and load the args
    schema = build_schema_from_current_args(parser, current_args)
    persisted_schema = filter_schema(schema, hidden_arg_keys)
    observed_values_by_key = collect_observed_values_by_key(loaded_runs)
    for loaded in loaded_runs:
        for old_key, new_key in (renamed_arg_keys or {}).items():
            if old_key in loaded.args and (
                new_key not in loaded.args or loaded.args[new_key] is None
            ):
                add_arg_values_to_ordering(observed_values_by_key, {new_key: loaded.args[old_key]})
    current_args_dict = namespace_to_ordered_args_dict(current_args, persisted_schema)
    add_arg_values_to_ordering(observed_values_by_key, current_args_dict)
    # encode the arguments
    encoding_schema = filter_schema(persisted_schema, encoded_arg_keys, False)
    current_encoding = encode_args_from_mapping(
        args_dict=filter_args_dict_by_schema(current_args_dict, encoding_schema),
        schema=encoding_schema,
        observed_values_by_key=observed_values_by_key,
        exposed_arg_keys=exposed_arg_keys,
        logger=logger,
    )
    # build the migration plans
    plans, failures, unchanged_paths = build_migration_plans(
        loaded_runs=loaded_runs,
        schema=persisted_schema,
        observed_values_by_key=observed_values_by_key,
        filename_builder=filename_builder,
        encoded_arg_keys=encoded_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        renamed_arg_keys=renamed_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        logger=logger,
        analysis_mode=analysis_mode,
    )
    # analyze the migration plans
    diagnostics = MigrationDiagnostics(
        duplicate_encodings=find_duplicate_encodings(plans),
        duplicate_dest_paths=find_duplicate_dest_paths(plans),
        preexisting_dest_paths=find_preexisting_dest_paths(plans),
        current_encoding_matches=find_current_encoding_matches(current_encoding, plans),
    )
    return MigrationAnalysis(
        current_encoding=current_encoding,
        plans=plans,
        failures=failures,
        unchanged_paths=unchanged_paths,
        diagnostics=diagnostics,
    )


"""argument encoding - executing"""

def unwrap_stored_arg_value(value: Any) -> Any:
    """Supports either plain stored values or dict-style records with a 'value' key."""
    if isinstance(value, dict) and "value" in value: return value["value"]
    return value

def plan_migrate_and_encode_run_jsons(
    parser: ArgumentParser,
    current_args: Namespace,
    loaded_runs: Sequence[LoadedRun],
    *,
    encoded_arg_keys: Sequence[str] | None = None,
    hidden_arg_keys: Sequence[str] | None = None,
    renamed_arg_keys: Mapping[str, str] | None = None,
    exposed_arg_keys: Sequence[str] | None = None,
    filename_builder: Callable[[str, Path], Path] | None = None,
    logger: logging.Logger | None = None,
) -> tuple[str, list[MigrationPlan]]:
    """
    Wrap `analyze_migrate_and_encode_run_jsons` and enforce execution-time validation.

    This function performs the migration analysis, logs non-fatal encoding collisions,
    raises on invalid destination-path conflicts, and returns the current encoding
    together with the validated migration plans.
    """
    if logger is None: logger = get_logger()
    analysis = analyze_migrate_and_encode_run_jsons(
        parser=parser,
        current_args=current_args,
        loaded_runs=loaded_runs,
        encoded_arg_keys=encoded_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        renamed_arg_keys=renamed_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        filename_builder=filename_builder,
        logger=logger,
    )
    if analysis.failures:
        first_failure = analysis.failures[0]
        raise RuntimeError(
            "Migration analysis found runs that cannot be migrated.\n"
            f"Source path: {first_failure.source_path}\n"
            f"{first_failure.error_type}: {first_failure.message}"
        )
    for encoding, paths in analysis.diagnostics.duplicate_encodings.items():
        logger.warning(
            "Multiple old loaded runs map to the same encoding. "
            f"Encoding: {encoding}. Paths: {paths}."
        )
    if analysis.diagnostics.current_encoding_matches:
        logger.info("Current args encoding found in loaded runs. Will be overriding")
    validate_migration_analysis(analysis)
    return analysis.current_encoding, analysis.plans


"""argument encoding - selection function"""

FilterArgValue = str | list[Any] | tuple[Any, ...] | set[Any] | frozenset[Any]

def normalize_filter_arg_value(value: FilterArgValue) -> set[Any]:
    """Convert filter values into a set for OR matching."""
    if isinstance(value, str):
        if "," not in value:
            return {value}
        return {part.strip() for part in value.split(",") if part.strip()}
    return set(value)

def _arg_value_matches(read_value: Any, target_value: Any) -> bool:
    if isinstance(target_value, (str, list, tuple, set, frozenset)):
        return read_value in normalize_filter_arg_value(target_value)
    return read_value == target_value

def select_file_with_args(content: Any, *, run_type: str | None = None, **target_kwargs) -> bool:
    """
    Selection function for the encoded arguments files.
    Determines if the args of each seen file matches the target args keys and values.
    Supports multiple target values. Multiple values should never be written to the arguments.
    """
    if not isinstance(content, dict): return False
    # check the args
    args_satisfied = True
    if target_kwargs:
        if KEYS.ARGS not in content: return False
        args = content[KEYS.ARGS]
        if not isinstance(args, dict): return False
        args_satisfied = all(k in args and _arg_value_matches(args[k], target_kwargs[k]) for k in target_kwargs)
    # check the run type
    run_type_satisfied = True
    if run_type:
        if KEYS.INFO not in content: return False
        info = content[KEYS.INFO]
        if not isinstance(info, dict): return False
        if KEYS.RUN_TYPE not in info: return False
        read_run_type = info[KEYS.RUN_TYPE]
        run_type_satisfied = read_run_type == run_type # input first
    return args_satisfied and run_type_satisfied
