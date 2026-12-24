"""
Tests the explicit-choice functionality of `encode_args_from_mapping`.
"""

from env.misc_helpers.logs_and_metrics import setup_logger, set_logger
from env.misc_helpers.arg_encoding import (
    FieldSchema,
    decode_args_from_encoding,
)

import pytest


"""Initialization"""


@pytest.fixture(autouse=True)
def logger():
    """Sets the logger for each test."""
    logger, _ = setup_logger(enable_file_logging=False)
    set_logger(logger)
    yield logger
    set_logger(None)


"""Argument decoding tests"""


@pytest.mark.parametrize(
    "encoded_args, schema, observed_values_by_key, ans_exposed_args_keys, ans_args_dict",
    [
        (
            "foo1_011",
            [
                FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo1", "bar1"]),
                FieldSchema(name="arg2", default=None, type_=str, choices=[None, "foo2", "bar2"]),
                FieldSchema(name="arg3", default=None, type_=str, choices=[None, "foo3", "bar3"]),
                FieldSchema(name="arg4", default=None, type_=str, choices=[None, "foo4", "bar4"]),
            ],
            {},
            ["arg1"],
            {
                "arg1": "foo1",
                "arg2": "bar2",
                "arg3": "foo3",
                "arg4": "foo4",
            },
        ),
        (
            "1011",
            [
                FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo1", "bar1"]),
                FieldSchema(name="arg2", default=None, type_=str, choices=[None, "foo2", "bar2"]),
                FieldSchema(name="arg3", default=None, type_=str, choices=[None, "foo3", "bar3"]),
                FieldSchema(name="arg4", default=None, type_=str, choices=[None, "foo4", "bar4"]),
            ],
            {},
            [],
            {
                "arg1": "foo1",
                "arg2": "bar2",
                "arg3": "foo3",
                "arg4": "foo4",
            },
        ),
    ],
)
def test_decodeargsfromencoding_success_explicit(
    encoded_args: str,
    schema: list[FieldSchema],
    observed_values_by_key: dict[str, list],
    ans_exposed_args_keys: list[str],
    ans_args_dict: dict,
):
    exposed_args_keys, args_dict = decode_args_from_encoding(
        encoded_args=encoded_args,
        schema=schema,
        observed_values_by_key=observed_values_by_key,
    )
    assert exposed_args_keys == ans_exposed_args_keys
    assert args_dict == ans_args_dict

@pytest.mark.parametrize(
    "encoded_args, schema, observed_values_by_key, err_type, err_match",
    [
        (
            123,
            [
                FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo1", "bar1"]),
            ],
            {},
            TypeError,
            r"`encoded_args` must be a string",
        ),
        (
            "foo1_2f1",
            [
                FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo1", "bar1"]),
                FieldSchema(name="arg2", default=None, type_=str, choices=[None, "foo2", "bar2"]),
                FieldSchema(name="arg3", default=None, type_=str, choices=[None, "foo3", "bar3"]),
                FieldSchema(name="arg4", default=None, type_=str, choices=[None, "foo4", "bar4"]),
            ],
            {},
            ValueError,
            r"Could not decode encoded args",
        ),
        (
            "foo1_211",
            [
                FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo1", "bar1"]),
                FieldSchema(name="arg2", default=None, type_=str, choices=[None, "foo2", "bar2"]),
                FieldSchema(name="arg3", default=None, type_=str, choices=[None, "foo3", "bar3"]),
                FieldSchema(name="arg4", default=None, type_=str, choices=[None, "foo4", "bar4"]),
            ],
            {"arg2": ["not-a-valid-choice"]},
            ValueError,
            r"Observed values for 'arg2' do not match explicit parser choices",
        ),
        (
            "0",
            [
                FieldSchema(name="arg1", default=5, type_=int, choices=None),
            ],
            {"arg1": ["not-an-int"]},
            ValueError,
            r"Observed values for 'arg1' do not match field type int",
        ),
    ],
)
def test_decodeargsfromencoding_failure_explicit(
    encoded_args,
    schema: list[FieldSchema],
    observed_values_by_key: dict[str, list],
    err_type: type[Exception],
    err_match: str,
):
    with pytest.raises(err_type, match=err_match):
        decode_args_from_encoding(
            encoded_args=encoded_args,
            schema=schema,
            observed_values_by_key=observed_values_by_key,
        )

@pytest.mark.parametrize(
    "encoded_args, schema, encoded_arg_keys, observed_values_by_key, ans_exposed_args_keys, ans_args_dict",
    [
        (
            # full persisted schema is present, but only arg1 and arg3 are part of the filename encoding
            "foo1_1",
            [
                FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo1", "bar1"]),
                FieldSchema(name="arg2", default=None, type_=str, choices=[None, "foo2", "bar2"]),
                FieldSchema(name="arg3", default=None, type_=str, choices=[None, "foo3", "bar3"]),
            ],
            ["arg1", "arg3"],
            {},
            ["arg1"],
            {
                "arg1": "foo1",
                "arg3": "foo3",
            },
        ),
        (
            # only arg2 and arg4 are encoded, with no exposed keys
            "01",
            [
                FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo1", "bar1"]),
                FieldSchema(name="arg2", default=None, type_=str, choices=[None, "foo2", "bar2"]),
                FieldSchema(name="arg3", default=None, type_=str, choices=[None, "foo3", "bar3"]),
                FieldSchema(name="arg4", default=None, type_=str, choices=[None, "foo4", "bar4"]),
            ],
            ["arg2", "arg4"],
            {},
            [],
            {
                "arg2": "bar2",
                "arg4": "foo4",
            },
        ),
        (
            # if encoded_arg_keys is empty/None, behavior should remain the original full-schema decode
            "1011",
            [
                FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo1", "bar1"]),
                FieldSchema(name="arg2", default=None, type_=str, choices=[None, "foo2", "bar2"]),
                FieldSchema(name="arg3", default=None, type_=str, choices=[None, "foo3", "bar3"]),
                FieldSchema(name="arg4", default=None, type_=str, choices=[None, "foo4", "bar4"]),
            ],
            None,
            {},
            [],
            {
                "arg1": "foo1",
                "arg2": "bar2",
                "arg3": "foo3",
                "arg4": "foo4",
            },
        ),
    ],
)
def test_decodeargsfromencoding_success_encodedargkeys(
    encoded_args: str,
    schema: list[FieldSchema],
    encoded_arg_keys: list[str] | None,
    observed_values_by_key: dict[str, list],
    ans_exposed_args_keys: list[str],
    ans_args_dict: dict,
):
    exposed_args_keys, args_dict = decode_args_from_encoding(
        encoded_args=encoded_args,
        schema=schema,
        observed_values_by_key=observed_values_by_key,
        encoded_arg_keys=encoded_arg_keys,
    )
    assert exposed_args_keys == ans_exposed_args_keys
    assert args_dict == ans_args_dict

@pytest.mark.parametrize(
    "encoded_args, schema, encoded_arg_keys, observed_values_by_key, err_type, err_match",
    [
        (
            # this string is valid for the subset [arg1, arg3], but not for the full persisted schema
            # without encoded_arg_keys support this would be misinterpreted
            "foo1_1x",
            [
                FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo1", "bar1"]),
                FieldSchema(name="arg2", default=None, type_=str, choices=[None, "foo2", "bar2"]),
                FieldSchema(name="arg3", default=None, type_=str, choices=[None, "foo3", "bar3"]),
            ],
            ["arg1", "arg3"],
            {},
            ValueError,
            r"Could not decode encoded args",
        ),
        (
            # observed values are checked only for fields actually participating in decode
            "foo1_1",
            [
                FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo1", "bar1"]),
                FieldSchema(name="arg2", default=None, type_=str, choices=[None, "foo2", "bar2"]),
                FieldSchema(name="arg3", default=None, type_=str, choices=[None, "foo3", "bar3"]),
            ],
            ["arg1", "arg3"],
            {"arg3": ["not-a-valid-choice"]},
            ValueError,
            r"Observed values for 'arg3' do not match explicit parser choices",
        ),
    ],
)
def test_decodeargsfromencoding_failure_encodedargkeys(
    encoded_args,
    schema: list[FieldSchema],
    encoded_arg_keys: list[str] | None,
    observed_values_by_key: dict[str, list],
    err_type: type[Exception],
    err_match: str,
):
    with pytest.raises(err_type, match=err_match):
        decode_args_from_encoding(
            encoded_args=encoded_args,
            schema=schema,
            observed_values_by_key=observed_values_by_key,
            encoded_arg_keys=encoded_arg_keys,
        )

def test_decodeargsfromencoding_encodedargkeys_ignores_nonencoded_persisted_fields():
    """
    Persisted-schema fields outside encoded_arg_keys should not be returned,
    because the filename does not contain enough information to reconstruct them.
    """
    schema = [
        FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo1", "bar1"]),
        FieldSchema(name="arg2", default=None, type_=str, choices=[None, "foo2", "bar2"]),
        FieldSchema(name="arg3", default=None, type_=str, choices=[None, "foo3", "bar3"]),
        FieldSchema(name="arg4", default=None, type_=str, choices=[None, "foo4", "bar4"]),
    ]
    exposed_args_keys, args_dict = decode_args_from_encoding(
        encoded_args="foo1_1",
        schema=schema,
        observed_values_by_key={},
        encoded_arg_keys=["arg1", "arg3"],
    )
    assert exposed_args_keys == ["arg1"]
    assert args_dict == {
        "arg1": "foo1",
        "arg3": "foo3",
    }
    assert "arg2" not in args_dict
    assert "arg4" not in args_dict

def test_decodeargsfromencoding_encodedargkeys_can_decode_single_subset_field():
    schema = [
        FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo1", "bar1"]),
        FieldSchema(name="arg2", default=None, type_=str, choices=[None, "foo2", "bar2"]),
        FieldSchema(name="arg3", default=None, type_=str, choices=[None, "foo3", "bar3"]),
    ]
    exposed_args_keys, args_dict = decode_args_from_encoding(
        encoded_args="0",
        schema=schema,
        observed_values_by_key={},
        encoded_arg_keys=["arg2"],
    )
    assert exposed_args_keys == []
    assert args_dict == {"arg2": "bar2"}
