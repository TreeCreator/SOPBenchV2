"""
Tests the explicit-choice functionality of `encode_args_from_mapping`.
"""

from env.variables import KEYS, EVAL_KEYS
from env.misc_helpers.basic_read_and_write import read_data_file, write_data_file
from env.misc_helpers.data_read_and_write import (
    load_run_json_files,
    read_run,
    write_run as write_encoded_run,
)
from env.misc_helpers.lock_manager import own_lock_invocation
from env.misc_helpers.logs_and_metrics import setup_logger, set_logger
from env.misc_helpers.arg_encoding import (
    _MISSING,
    FieldSchema,
    LoadedRun,
    resolve_choices_for_field,
    encode_args_from_mapping,
    migrate_args_dict_to_current_schema,
    normalize_filter_arg_value,
    analyze_migrate_and_encode_run_jsons,
    plan_migrate_and_encode_run_jsons,
    select_file_with_args
)

import pytest
import io
import logging

from argparse import ArgumentParser
from pathlib import Path
from typing import Any


"""Initialization"""


@pytest.fixture(autouse=True)
def logger():
    """Sets the logger for each test."""
    logger, _ = setup_logger(enable_file_logging=False)
    set_logger(logger)
    yield logger
    set_logger(None)


def test_normalizefilterargvalue_returns_set_for_supported_inputs():
    assert normalize_filter_arg_value("bank,dmv") == {"bank", "dmv"}
    assert normalize_filter_arg_value("bank") == {"bank"}
    assert normalize_filter_arg_value(["bank", "dmv"]) == {"bank", "dmv"}
    assert normalize_filter_arg_value(("bank", "dmv")) == {"bank", "dmv"}
    assert normalize_filter_arg_value({"bank", "dmv"}) == {"bank", "dmv"}
    assert normalize_filter_arg_value(frozenset({"bank", "dmv"})) == {"bank", "dmv"}


def test_selectfilewithargs_comma_separated_string_target_values_are_or():
    content = {KEYS.ARGS: {"domain": "dmv", "assistant_model": "qwen3.7-plus"}}

    assert select_file_with_args(
        content,
        domain="bank,dmv",
        assistant_model={"qwen3.6-plus", "qwen3.7-plus"},
    )


def test_readrun_still_raises_on_multiple_matches_by_default(tmp_path):
    write_data_file({KEYS.ARGS: {"domain": "bank"}}, tmp_path, "bank.json")
    write_data_file({KEYS.ARGS: {"domain": "dmv"}}, tmp_path, "dmv.json")

    with pytest.raises(Exception, match="more than one matches"):
        read_run(tmp_path, lambda content: select_file_with_args(content, domain="bank,dmv"))


"""Argument choice resolution tests"""

@pytest.mark.parametrize(
    "field, value, observed_values, ans",
    [
        # bool: always resolves to [False, True]
        (
            FieldSchema(name="flag", default=False, type_=bool, choices=None),
            True,
            [False, True, None],
            [False, True],
        ),
        # int: observed values + default + current value, then sorted
        (
            FieldSchema(name="max_num_retries", default=5, type_=int, choices=None),
            7,
            [3, 1, 5],
            [1, 3, 5, 7],
        ),
        # int: if everything is empty, falls back to [None]
        (
            FieldSchema(name="count", default=None, type_=int, choices=None),
            None,
            [],
            [None],
        ),
        # str: observed values + default + current value, then sorted lexicographically
        (
            FieldSchema(name="domain", default="bank", type_=str, choices=None),
            "travel",
            ["zebra", "apple", "bank"],
            ["apple", "bank", "travel", "zebra"],
        ),
        # str: empty case
        (
            FieldSchema(name="label", default=None, type_=str, choices=None),
            None,
            [],
            [None],
        ),
        # float: observed values + default + current value, then sorted numerically
        (
            FieldSchema(name="temperature", default=0.5, type_=float, choices=None),
            0.2,
            [0.9, 0.1, 0.5],
            [0.1, 0.2, 0.5, 0.9],
        ),
        # float: empty case
        (
            FieldSchema(name="scale", default=None, type_=float, choices=None),
            None,
            [],
            [None],
        ),
        # other type: default and value
        (
            FieldSchema(name="path_arg", default=Path("b.txt"), type_=Path, choices=None),
            Path("a.txt"),
            [],
            [Path("a.txt"), Path("b.txt")],
        ),
        # other type: only current value
        (
            FieldSchema(name="path_arg", default=None, type_=Path, choices=None),
            Path("c.txt"),
            [],
            [Path("c.txt")],
        ),
        # other type: nothing available
        (
            FieldSchema(name="path_arg", default=None, type_=Path, choices=None),
            None,
            [],
            [None],
        ),
    ],
)
def test_resolvechoicesforfield_success(
    field: FieldSchema,
    value,
    observed_values: list,
    ans: list,
):
    choices = resolve_choices_for_field(
        field=field,
        value=value,
        observed_values=observed_values,
    )
    assert choices == ans

@pytest.mark.parametrize(
    "field, value, observed_values, err_match",
    [
        # bool field cannot have int/string observed values
        (
            FieldSchema(name="flag", default=False, type_=bool, choices=None),
            True,
            [0, 1, "True"],
            r"Observed values for 'flag' do not match field type bool",
        ),
        # int field cannot have bool/string/float observed values
        (
            FieldSchema(name="max_num_retries", default=5, type_=int, choices=None),
            7,
            [1, True, "3", 2.5],
            r"Observed values for 'max_num_retries' do not match field type int",
        ),
        # str field cannot have numeric observed values
        (
            FieldSchema(name="domain", default="bank", type_=str, choices=None),
            "travel",
            ["bank", 3, 2.5],
            r"Observed values for 'domain' do not match field type str",
        ),
        # float field cannot have int/string/bool observed values
        (
            FieldSchema(name="temperature", default=0.5, type_=float, choices=None),
            0.2,
            [0.1, 1, "0.5", True],
            r"Observed values for 'temperature' do not match field type float",
        ),
        # custom type mismatch
        (
            FieldSchema(name="path_arg", default=Path("a.txt"), type_=Path, choices=None),
            Path("b.txt"),
            [Path("c.txt"), "not-a-path"],
            r"Observed values for 'path_arg' do not match field type Path",
        ),
        # explicit choices: observed values must be within explicit choices
        (
            FieldSchema(name="mode", default="a", type_=str, choices=["a", "b", "c"]),
            "a",
            ["a", "d"],
            r"Observed values for 'mode' do not match explicit parser choices",
        ),
    ],
)
def test_resolvechoicesforfield_failure(
    field: FieldSchema,
    value,
    observed_values: list,
    err_match: str,
):
    with pytest.raises(ValueError, match=err_match):
        resolve_choices_for_field(
            field=field,
            value=value,
            observed_values=observed_values,
        )

@pytest.mark.parametrize(
    "field, value, observed_values, ans",
    [
        # explicit choices should be sorted into canonical filename order
        (
            FieldSchema(name="mode", default="b", type_=str, choices=["c", "a", "b"]),
            "b",
            ["a", "b"],
            ["a", "b", "c"],
        ),
    ],
)
def test_resolvechoicesforfield_success_explicitchoices(
    field: FieldSchema,
    value,
    observed_values: list,
    ans: list,
):
    choices = resolve_choices_for_field(
        field=field,
        value=value,
        observed_values=observed_values,
    )
    assert choices == ans


"""Argument encoding tests"""

@pytest.mark.parametrize(
    "args_dict, schema, hidden_arg_keys, exposed_arg_keys, observed_values_by_key, ans",
    [
        (
            {
                "arg1": "foo1",
                "arg2": "bar2",
                "arg3": "foo3",
                "arg4": "foo4",
            },
            [
                FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo1", "bar1"]),
                FieldSchema(name="arg2", default=None, type_=str, choices=[None, "foo2", "bar2"]),
                FieldSchema(name="arg3", default=None, type_=str, choices=[None, "foo3", "bar3"]),
                FieldSchema(name="arg4", default=None, type_=str, choices=[None, "foo4", "bar4"]),
            ],
            ["arg3"],
            ["arg1"],
            {},
            "foo1_01",
        ),
    ],
)
def test_encodeargsfrommapping_success_explicit(
    logger,
    args_dict: dict,
    schema: list[FieldSchema],
    hidden_arg_keys: list[str],
    exposed_arg_keys: list[str],
    observed_values_by_key: dict[str, list],
    ans: str,
):
    persisted_schema = [field for field in schema
        if not hidden_arg_keys or field.name not in set(hidden_arg_keys)]
    encoded = encode_args_from_mapping(
        args_dict=args_dict,
        schema=persisted_schema,
        observed_values_by_key=observed_values_by_key,
        logger=logger,
        exposed_arg_keys=exposed_arg_keys,
    )
    assert encoded == ans

@pytest.mark.parametrize(
    "args_dict, schema, err_match",
    [
        (
            # value not present in explicit choices
            {
                "arg1": "not-a-valid-choice",
                "arg2": "bar2",
            },
            [
                FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo1", "bar1"]),
                FieldSchema(name="arg2", default=None, type_=str, choices=[None, "foo2", "bar2"]),
            ],
            r"Value for 'arg1' is not in its resolved choices",
        ),
        (
            # wrong type relative to explicit choices: int value vs str choices
            {
                "arg1": 1,
                "arg2": "bar2",
            },
            [
                FieldSchema(name="arg1", default=None, type_=str, choices=[None, "1", "2"]),
                FieldSchema(name="arg2", default=None, type_=str, choices=[None, "foo2", "bar2"]),
            ],
            r"Value for 'arg1' is not in its resolved choices",
        ),
        (
            # wrong type relative to explicit choices: str value vs int choices
            {
                "arg1": "1",
                "arg2": 2,
            },
            [
                FieldSchema(name="arg1", default=None, type_=int, choices=[None, 1, 2]),
                FieldSchema(name="arg2", default=None, type_=int, choices=[None, 1, 2]),
            ],
            r"Value for 'arg1' is not in its resolved choices",
        ),
        (
            # missing required key in args_dict
            {
                "arg1": "foo1",
            },
            [
                FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo1", "bar1"]),
                FieldSchema(name="arg2", default=None, type_=str, choices=[None, "foo2", "bar2"]),
            ],
            r"Missing value for 'arg2' while encoding",
        ),
    ],
)
def test_encodeargsfrommapping_failure_explicitchoices(
    logger,
    args_dict: dict,
    schema: list[FieldSchema],
    err_match: str,
):
    with pytest.raises(ValueError, match=err_match):
        encode_args_from_mapping(
            args_dict=args_dict,
            schema=schema,
            observed_values_by_key={},
            logger=logger,
            exposed_arg_keys=[],
        )

def test_encodeargsfrommapping_explicitchoiceshiddenwinsoverexposed(logger):
    """
    If a key appears in both hidden_arg_keys and exposed_arg_keys,
    it should be treated as hidden.
    """
    args_dict = {
        "arg1": "foo1",
        "arg2": "bar2",
        "arg3": "foo3",
    }
    schema = [
        FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo1", "bar1"]),
        FieldSchema(name="arg2", default=None, type_=str, choices=[None, "foo2", "bar2"]),
        FieldSchema(name="arg3", default=None, type_=str, choices=[None, "foo3", "bar3"]),
    ]
    hidden_arg_keys = ["arg1"]
    persisted_schema = [field for field in schema
        if not hidden_arg_keys or field.name not in set(hidden_arg_keys)]
    encoded = encode_args_from_mapping(
        args_dict=args_dict,
        schema=persisted_schema,
        observed_values_by_key={},
        logger=logger,
        exposed_arg_keys=["arg1"],
    )
    # arg1 hidden, arg2 index=0, arg3 index=1 => "01"
    assert encoded == "01"

@pytest.mark.parametrize(
    "args_dict, schema_old, schema_new, observed_values_by_key, ans_old, ans_new",
    [
        (
            # Case 1: same explicit choices, different declaration order
            {"arg1": "foo"},
            [FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo", "bar"])],
            [FieldSchema(name="arg1", default=None, type_=str, choices=[None, "bar", "foo"])],
            {},
            "1",  # "foo" index in ["bar", "foo", None]
            "1",  # "foo" index remains stable after sorting
        ),
        (
            # Case 2: new explicit option inserted before the chosen value
            {"arg1": "bar"},
            [FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo", "bar"])],
            [FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo", "baz", "bar"])],
            {},
            "0",  # "bar" index in ["bar", "foo", None]
            "0",  # "bar" index remains stable after sorting
        ),
    ],
)
def test_encodeargsfrommapping_explicitchoiceorderdoesnotchangeencoding(
    logger,
    args_dict: dict,
    schema_old: list[FieldSchema],
    schema_new: list[FieldSchema],
    observed_values_by_key: dict[str, list],
    ans_old: str,
    ans_new: str,
):
    encoded_old = encode_args_from_mapping(
        args_dict=args_dict,
        schema=schema_old,
        observed_values_by_key=observed_values_by_key,
        logger=logger,
        exposed_arg_keys=[],
    )
    encoded_new = encode_args_from_mapping(
        args_dict=args_dict,
        schema=schema_new,
        observed_values_by_key=observed_values_by_key,
        logger=logger,
        exposed_arg_keys=[],
    )
    assert encoded_old == ans_old
    assert encoded_new == ans_new
    assert encoded_old == encoded_new

@pytest.mark.parametrize(
    "args_dict, schema, exposed_arg_keys_old, exposed_arg_keys_new, observed_values_by_key, ans_old, ans_new",
    [
        (
            {
                "arg1": "foo1",
                "arg2": "bar2",
                "arg3": "foo3",
            },
            [
                FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo1", "bar1"]),
                FieldSchema(name="arg2", default=None, type_=str, choices=[None, "foo2", "bar2"]),
                FieldSchema(name="arg3", default=None, type_=str, choices=[None, "foo3", "bar3"]),
            ],
            ["arg1", "arg2"],
            ["arg2", "arg1"],
            {},
            "foo1_bar2_1",
            "bar2_foo1_1",
        ),
    ],
)
def test_encodeargsfrommapping_exposedkeyorderchangesvisibleprefix(
    logger,
    args_dict: dict,
    schema: list[FieldSchema],
    exposed_arg_keys_old: list[str],
    exposed_arg_keys_new: list[str],
    observed_values_by_key: dict[str, list],
    ans_old: str,
    ans_new: str,
):
    encoded_old = encode_args_from_mapping(
        args_dict=args_dict,
        schema=schema,
        observed_values_by_key=observed_values_by_key,
        logger=logger,
        exposed_arg_keys=exposed_arg_keys_old,
    )
    encoded_new = encode_args_from_mapping(
        args_dict=args_dict,
        schema=schema,
        observed_values_by_key=observed_values_by_key,
        logger=logger,
        exposed_arg_keys=exposed_arg_keys_new,
    )
    assert encoded_old == ans_old
    assert encoded_new == ans_new
    assert encoded_old != encoded_new

@pytest.mark.parametrize(
    "hidden_arg_keys_old, exposed_arg_keys_old, hidden_arg_keys_new, exposed_arg_keys_new, ans_old, ans_new",
    [
        # encoded -> exposed
        ([], [], [], ["arg1"], "101", "foo1_01"),
        # exposed -> encoded
        ([], ["arg1"], [], [], "foo1_01", "101"),
        # hidden -> exposed
        (["arg1"], [], [], ["arg1"], "01", "foo1_01"),
        # exposed -> hidden
        ([], ["arg1"], ["arg1"], [], "foo1_01", "01"),
    ],
)
def test_encodeargsfrommapping_keyvisibilitytransitions(
    logger,
    hidden_arg_keys_old: list[str],
    exposed_arg_keys_old: list[str],
    hidden_arg_keys_new: list[str],
    exposed_arg_keys_new: list[str],
    ans_old: str,
    ans_new: str,
):
    args_dict = {
        "arg1": "foo1",
        "arg2": "bar2",
        "arg3": "foo3",
    }
    schema = [
        FieldSchema(name="arg1", default=None, type_=str, choices=[None, "foo1", "bar1"]),
        FieldSchema(name="arg2", default=None, type_=str, choices=[None, "foo2", "bar2"]),
        FieldSchema(name="arg3", default=None, type_=str, choices=[None, "foo3", "bar3"]),
    ]
    persisted_schema_old = [field for field in schema
        if not hidden_arg_keys_old or field.name not in set(hidden_arg_keys_old)]
    encoded_old = encode_args_from_mapping(
        args_dict=args_dict,
        schema=persisted_schema_old,
        observed_values_by_key={},
        logger=logger,
        exposed_arg_keys=exposed_arg_keys_old,
    )
    persisted_schema_new = [field for field in schema
        if not hidden_arg_keys_new or field.name not in set(hidden_arg_keys_new)]
    encoded_new = encode_args_from_mapping(
        args_dict=args_dict,
        schema=persisted_schema_new,
        observed_values_by_key={},
        logger=logger,
        exposed_arg_keys=exposed_arg_keys_new,
    )
    assert encoded_old == ans_old
    assert encoded_new == ans_new
    assert encoded_old != encoded_new


"""Argument encoding schema migration tests"""

@pytest.mark.parametrize(
    "old_args, schema, err_match",
    [
        (
            # old args contain a key that no longer exists in the schema
            {
                "arg1": "foo1",
                "arg2": "bar2",
                "removed_arg": "stale_value",
            },
            [
                FieldSchema(name="arg1", default=None, type_=str, choices=["foo1", "bar1"]),
                FieldSchema(name="arg2", default=None, type_=str, choices=["foo2", "bar2"]),
            ],
            r"Old run contains keys that do not exist in the current schema: \['removed_arg'\]\. "
            r"Old keys will need to be removed, moved, or replaced with manual operation \"edit_data_args\"."
        ),
        (
            # new schema key is missing from old args and has no default
            {
                "arg1": "foo1",
                "arg2": "bar2",
            },
            [
                FieldSchema(name="arg1", default=None, type_=str, choices=["foo1", "bar1"]),
                FieldSchema(name="arg2", default=None, type_=str, choices=["foo2", "bar2"]),
                FieldSchema(name="arg3", default=_MISSING, type_=str, choices=["foo3", "bar3"]),
            ],
            r"New key 'arg3' is missing from an old run, but the current parser has no default for it\. "
            r"A default needs to be set \(or we can possibly set None as default\)\.",
        ),
    ],
)
def test_migrateargsdicttocurrentschema_failures(
    old_args: dict[str, Any],
    schema: list[FieldSchema],
    err_match: str,
):
    with pytest.raises(ValueError, match=err_match):
        migrate_args_dict_to_current_schema(
            old_args=old_args,
            schema=schema,
        )


def test_migrateargsdicttocurrentschema_renames_legacy_alias_before_hiding_it():
    migrated, backfilled = migrate_args_dict_to_current_schema(
        old_args={
            "gpt_model": "deepseek-v4-pro",
            "generation_model": None,
            "domain": "dmv",
        },
        schema=[
            FieldSchema(name="generation_model", default=None, type_=str, choices=None),
            FieldSchema(name="gpt_model", default="gpt-5-mini", type_=str, choices=None),
            FieldSchema(name="domain", default="bank", type_=str, choices=None),
        ],
        hidden_arg_keys=["gpt_model"],
        renamed_arg_keys={"gpt_model": "generation_model"},
    )

    assert migrated == {
        "generation_model": "deepseek-v4-pro",
        "domain": "dmv",
    }
    assert backfilled == []


def test_migration_analysis_orders_legacy_alias_when_canonical_value_is_null(tmp_path):
    parser = ArgumentParser()
    parser.add_argument("--generation_model", default=None)
    parser.add_argument("--gpt_model", default="gpt-5-mini")
    parser.add_argument("--domain", default="bank")
    current_args = parser.parse_args(
        ["--generation_model", "deepseek-v4-pro", "--gpt_model", "deepseek-v4-pro", "--domain", "dmv"]
    )
    loaded = LoadedRun(
        path=tmp_path / "old.json",
        document={
            KEYS.ARGS: {
                "generation_model": None,
                "gpt_model": "gpt-5.4-nano",
                "domain": "bank",
            }
        },
        args={
            "generation_model": None,
            "gpt_model": "gpt-5.4-nano",
            "domain": "bank",
        },
    )

    analysis = analyze_migrate_and_encode_run_jsons(
        parser,
        current_args,
        [loaded],
        encoded_arg_keys=["generation_model"],
        hidden_arg_keys=["gpt_model"],
        renamed_arg_keys={"gpt_model": "generation_model"},
    )

    assert analysis.plans[0].updated_document[KEYS.ARGS]["generation_model"] == "gpt-5.4-nano"


"""Argument encoding file read and writing tests"""


def _make_loaded_run(path: Path, args: dict, *, run_type: str | None = None) -> LoadedRun:
    document = {KEYS.ARGS: args.copy()}
    if run_type is not None:
        document[KEYS.INFO] = {KEYS.RUN_TYPE: run_type}
    return LoadedRun(
        path=path,
        document=document,
        args=args.copy(),
        run_type=run_type,
    )

def test_planmigrateandencoderunjsons_success_preserves_run_type_suffixes(
    tmp_path: Path,
    logger,
):
    run_dir = tmp_path / "runs"
    loaded_runs = [
        _make_loaded_run(
            run_dir / "bank_1t1s_tasks.json",
            {"domain": "bank", "num_tasks_in_single_sequence": 1, "num_sequences": 1},
            run_type="tasks",
        ),
        _make_loaded_run(
            run_dir / "bank_1t1s_tasks_info.json",
            {"domain": "bank", "num_tasks_in_single_sequence": 1, "num_sequences": 1},
            run_type="tasks_info",
        ),
    ]
    parser = ArgumentParser()
    parser.add_argument("--domain", choices=["bank"], default="bank")
    parser.add_argument("--num_tasks_in_single_sequence", type=int, default=1)
    parser.add_argument("--num_sequences", type=int, default=1)
    current_args = parser.parse_args([])
    current_encoding, plans = plan_migrate_and_encode_run_jsons(
        parser=parser,
        current_args=current_args,
        loaded_runs=loaded_runs,
        encoded_arg_keys=["domain", "num_tasks_in_single_sequence", "num_sequences"],
        exposed_arg_keys=["domain", "num_tasks_in_single_sequence", "num_sequences"],
        logger=logger,
    )
    assert current_encoding == "bank_1_1"
    assert len(plans) == 2
    assert {plan.dest_path.name for plan in plans} == {
        "bank_1_1_tasks.json",
        "bank_1_1_tasks_info.json",
    }

def test_planmigrateandencoderunjsons_groups_duplicate_encodings_by_eval_run_type(
    tmp_path: Path,
    logger,
):
    run_dir = tmp_path / "runs"
    write_data_file(
        {KEYS.ARGS: {"tag": "alpha"}},
        run_dir / f"legacy_{EVAL_KEYS.RUN_TYPE_DEV}.json",
    )
    write_data_file(
        {KEYS.ARGS: {"tag": "alpha"}},
        run_dir / f"legacy_{EVAL_KEYS.RUN_TYPE_EVAL}.json",
    )
    loaded_runs = load_run_json_files(run_dir)
    parser = ArgumentParser()
    parser.add_argument("--tag", default=None)
    current_args = parser.parse_args(["--tag", "alpha"])
    analysis = analyze_migrate_and_encode_run_jsons(
        parser=parser,
        current_args=current_args,
        loaded_runs=loaded_runs,
        encoded_arg_keys=["tag"],
        logger=logger,
    )
    assert len(analysis.plans) == 2
    assert analysis.diagnostics.duplicate_encodings == {}
    assert analysis.diagnostics.duplicate_dest_paths == {}
    assert {plan.run_type for plan in analysis.plans} == {
        EVAL_KEYS.RUN_TYPE_DEV,
        EVAL_KEYS.RUN_TYPE_EVAL,
    }
    assert {plan.dest_path.name for plan in analysis.plans} == {
        f"0_{EVAL_KEYS.RUN_TYPE_DEV}.json",
        f"0_{EVAL_KEYS.RUN_TYPE_EVAL}.json",
    }

def test_planmigrateandencoderunjsons_does_not_log_subset_fields_as_extra_args(
    tmp_path: Path,
    logger,
):
    run_dir = tmp_path / "runs"
    loaded_runs = [
        _make_loaded_run(
            run_dir / "run1_tasks.json",
            {"arg1": "foo1", "arg2": "foo2", "arg3": "foo3"},
            run_type="tasks",
        ),
        _make_loaded_run(
            run_dir / "run1_tasks_info.json",
            {"arg1": "foo1", "arg2": "foo2", "arg3": "foo3"},
            run_type="tasks_info",
        ),
    ]
    parser = ArgumentParser()
    parser.add_argument("--arg1", choices=["foo1", "bar1"], default="foo1")
    parser.add_argument("--arg2", choices=["foo2", "bar2"], default="foo2")
    parser.add_argument("--arg3", choices=["foo3", "bar3"], default="foo3")
    current_args = parser.parse_args(["--arg1", "foo1", "--arg2", "foo2", "--arg3", "foo3"])
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    try:
        _current_encoding, _plans = plan_migrate_and_encode_run_jsons(
            parser=parser,
            current_args=current_args,
            loaded_runs=loaded_runs,
            encoded_arg_keys=["arg1"],
            exposed_arg_keys=["arg1"],
            logger=logger,
        )
    finally:
        logger.removeHandler(handler)
    assert "Extra arguments that are not in the schema." not in stream.getvalue()

def test_planmigrateandencoderunjsons_success_newkeybackfilledhiddenandexposed(
    tmp_path: Path,
    logger,
):
    # inputs
    run_dir = tmp_path / "runs"
    loaded_runs = [
        _make_loaded_run(
            run_dir / "old_run_1.json",
            {
                "arg1": "foo1",
                "arg2": "foo2",
                "arg3": "foo3",
            },
        ),
        _make_loaded_run(
            run_dir / "old_run_2.json",
            {
                "arg1": "bar1",
                "arg2": "bar2",
                "arg3": "bar3",
            },
        ),
    ]
    parser = ArgumentParser()
    parser.add_argument("--arg1", choices=["foo1", "bar1"], default="foo1")
    parser.add_argument("--arg2", choices=["foo2", "bar2"], default="foo2")
    parser.add_argument("--arg3", choices=["foo3", "bar3"], default="foo3")
    parser.add_argument("--arg4", choices=["foo4", "bar4"], default="foo4")  # new key
    current_args = parser.parse_args(
        ["--arg1", "foo1", "--arg2", "bar2", "--arg3", "foo3", "--arg4", "foo4"]
    )
    # encode the arguments
    current_encoding, plans = plan_migrate_and_encode_run_jsons(
        parser=parser,
        current_args=current_args,
        loaded_runs=loaded_runs,
        logger=logger,
        hidden_arg_keys=["arg3"],
        exposed_arg_keys=["arg1"],
    )
    # Current encoding:
    # arg1 exposed -> "foo1"
    # arg2 "bar2" -> index 0
    # arg3 hidden
    # arg4 "foo4" -> index 1
    assert current_encoding == "foo1_01"
    assert len(plans) == 2
    plan1, plan2 = plans
    assert plan1.source_path == run_dir / "old_run_1.json"
    assert plan1.dest_path == run_dir / "foo1_11.json"
    assert plan1.new_encoding == "foo1_11"
    assert plan1.backfilled_keys == ["arg4"]
    assert plan1.updated_document[KEYS.ARGS] == {
        "arg1": "foo1",
        "arg2": "foo2",
        # "arg3": "foo3", # this key is hidden
        "arg4": "foo4",
    }
    assert plan2.source_path == run_dir / "old_run_2.json"
    assert plan2.dest_path == run_dir / "bar1_01.json"
    assert plan2.new_encoding == "bar1_01"
    assert plan2.backfilled_keys == ["arg4"]
    assert plan2.updated_document[KEYS.ARGS] == {
        "arg1": "bar1",
        "arg2": "bar2",
        "arg4": "foo4",
    }

def test_planmigrateandencoderunjsons_success_infersstringchoicesfromseenvalues(
    tmp_path: Path,
    logger,
):
    # inputs
    run_dir = tmp_path / "runs"
    loaded_runs = [
        _make_loaded_run(run_dir / "run_beta.json", {"tag": "beta"}),
        _make_loaded_run(run_dir / "run_alpha.json", {"tag": "alpha"}),
    ]
    parser = ArgumentParser()
    parser.add_argument("--tag", default=None)
    current_args = parser.parse_args(["--tag", "gamma"])
    # encode the arguments
    current_encoding, plans = plan_migrate_and_encode_run_jsons(
        parser=parser,
        current_args=current_args,
        loaded_runs=loaded_runs,
        logger=logger,
        hidden_arg_keys=[],
        exposed_arg_keys=[],
    )
    # observed: beta, alpha
    # resolved + sorted: alpha, beta, gamma
    # gamma -> index 2
    assert current_encoding == "2"
    assert len(plans) == 2
    assert plans[0].source_path == run_dir / "run_beta.json"
    assert plans[0].dest_path == run_dir / "1.json"
    assert plans[0].new_encoding == "1"
    assert plans[1].source_path == run_dir / "run_alpha.json"
    assert plans[1].dest_path == run_dir / "0.json"
    assert plans[1].new_encoding == "0"

def test_writerun_renames_existing_file_when_sorted_order_changes(
    tmp_path: Path,
    logger,
):
    run_dir = tmp_path / "runs"
    write_data_file(
        {
            KEYS.ARGS: {"tag": "zeta"},
            "payload": "existing",
        },
        run_dir / "0.json",
    )
    parser = ArgumentParser()
    parser.add_argument("--tag", default=None)
    args = parser.parse_args(["--tag", "alpha"])
    with own_lock_invocation("test-write-run", project_root=tmp_path) as lock_owner:
        output_path = write_encoded_run(
            {
                KEYS.ARGS: {"tag": "alpha"},
                "payload": "current",
            },
            run_dir,
            parser=parser,
            args=args,
            encoded_arg_keys=["tag"],
            hidden_arg_keys=[],
            exposed_arg_keys=[],
            indent_amount=2,
            logger=logger,
            lock_session=lock_owner.session,
        )
    assert Path(output_path).name == "0.json"
    assert read_data_file(run_dir / "0.json")[KEYS.ARGS]["tag"] == "alpha"
    assert read_data_file(run_dir / "1.json")[KEYS.ARGS]["tag"] == "zeta"

def test_planmigrateandencoderunjsons_failure_removedkeyinoldrun(
    tmp_path: Path,
    logger,
):
    # inputs
    run_dir = tmp_path / "runs"
    loaded_runs = [
        _make_loaded_run(
            run_dir / "old_run.json",
            {
                "arg1": "foo1",
                "arg2": "foo2",
                "removed_arg": "stale_value",
            },
        ),
    ]
    parser = ArgumentParser()
    parser.add_argument("--arg1", choices=["foo1", "bar1"], default="foo1")
    parser.add_argument("--arg2", choices=["foo2", "bar2"], default="foo2")
    current_args = parser.parse_args(["--arg1", "foo1", "--arg2", "foo2"])
    # testing failures
    with pytest.raises(
        ValueError,
        match=r"Old run contains keys that do not exist in the current schema: \['removed_arg'\]",
    ):
        plan_migrate_and_encode_run_jsons(
            parser=parser,
            current_args=current_args,
            loaded_runs=loaded_runs,
            logger=logger,
            hidden_arg_keys=[],
            exposed_arg_keys=[],
        )

def test_planmigrateandencoderunjsons_success_oldkeynewlyhidden(
    tmp_path: Path,
    logger,
):
    # inputs
    run_dir = tmp_path / "runs"
    loaded_runs = [
        _make_loaded_run(
            run_dir / "old_run_1.json",
            {
                "arg1": "foo1",
                "arg2": "foo2",
                "arg3": "foo3",
            },
        ),
        _make_loaded_run(
            run_dir / "old_run_2.json",
            {
                "arg1": "bar1",
                "arg2": "bar2",
                "arg3": "bar3",
            },
        ),
    ]
    parser = ArgumentParser()
    parser.add_argument("--arg1", choices=["foo1", "bar1"], default="foo1")
    parser.add_argument("--arg2", choices=["foo2", "bar2"], default="foo2")
    parser.add_argument("--arg3", choices=["foo3", "bar3"], default="foo3")
    current_args = parser.parse_args(
        ["--arg1", "foo1", "--arg2", "bar2", "--arg3", "foo3"]
    )
    # encode the arguments
    current_encoding, plans = plan_migrate_and_encode_run_jsons(
        parser=parser,
        current_args=current_args,
        loaded_runs=loaded_runs,
        logger=logger,
        hidden_arg_keys=["arg3"],
        exposed_arg_keys=["arg1"],
    )
    # Current encoding:
    # arg1 exposed -> "foo1"
    # arg2 "bar2" -> index 0
    # arg3 hidden
    assert current_encoding == "foo1_0"
    assert len(plans) == 2
    plan1, plan2 = plans
    assert plan1.source_path == run_dir / "old_run_1.json"
    assert plan1.dest_path == run_dir / "foo1_1.json"
    assert plan1.new_encoding == "foo1_1"
    assert plan1.backfilled_keys == []
    assert plan1.updated_document[KEYS.ARGS] == {
        "arg1": "foo1",
        "arg2": "foo2",
    }
    assert plan2.source_path == run_dir / "old_run_2.json"
    assert plan2.dest_path == run_dir / "bar1_0.json"
    assert plan2.new_encoding == "bar1_0"
    assert plan2.backfilled_keys == []
    assert plan2.updated_document[KEYS.ARGS] == {
        "arg1": "bar1",
        "arg2": "bar2",
    }

def test_planmigrateandencoderunjsons_failure_duplicatedestination(
    tmp_path: Path,
    logger,
):
    run_dir = tmp_path / "runs"
    loaded_runs = [
        _make_loaded_run(
            run_dir / "old_run_1.json",
            {
                "arg1": "foo1",
                "arg2": "foo2",
            },
        ),
        _make_loaded_run(
            run_dir / "old_run_2.json",
            {
                "arg1": "foo1",
                "arg2": "foo2",
            },
        ),
    ]
    parser = ArgumentParser()
    parser.add_argument("--arg1", choices=["foo1", "bar1"], default="foo1")
    parser.add_argument("--arg2", choices=["foo2", "bar2"], default="foo2")
    current_args = parser.parse_args(["--arg1", "foo1", "--arg2", "foo2"])
    with pytest.raises(
        FileExistsError,
        match=r"Multiple runs would map to the same destination paths:",
    ):
        plan_migrate_and_encode_run_jsons(
            parser=parser,
            current_args=current_args,
            loaded_runs=loaded_runs,
            logger=logger,
            hidden_arg_keys=[],
            exposed_arg_keys=[],
        )

def test_planmigrateandencoderunjsons_success_customfilenamebuilder(
    tmp_path: Path,
    logger,
):
    run_dir = tmp_path / "runs"
    loaded_runs = [
        _make_loaded_run(
            run_dir / "old_run.json",
            {
                "arg1": "foo1",
                "arg2": "bar2",
            },
        ),
    ]
    parser = ArgumentParser()
    parser.add_argument("--arg1", choices=["foo1", "bar1"], default="foo1")
    parser.add_argument("--arg2", choices=["foo2", "bar2"], default="foo2")
    current_args = parser.parse_args(["--arg1", "foo1", "--arg2", "bar2"])
    def filename_builder(encoding: str, source_path: Path) -> Path:
        return source_path.with_name(f"renamed__{encoding}.json")
    current_encoding, plans = plan_migrate_and_encode_run_jsons(
        parser=parser,
        current_args=current_args,
        loaded_runs=loaded_runs,
        logger=logger,
        hidden_arg_keys=[],
        exposed_arg_keys=["arg1"],
        filename_builder=filename_builder,
    )
    assert current_encoding == "foo1_0"
    assert len(plans) == 1
    assert plans[0].dest_path == run_dir / "renamed__foo1_0.json"
    assert plans[0].new_encoding == "foo1_0"


"""Arguments encoding tests with encoding keys"""


def test_analyzemigrateandencoderunjsons_success_sameencoding_differentpaths_detected(
    tmp_path: Path,
    logger,
):
    loaded_runs = [
        _make_loaded_run(
            tmp_path / "group_a" / "old_run.json",
            {"arg1": "foo1", "arg2": "foo2"},
        ),
        _make_loaded_run(
            tmp_path / "group_b" / "old_run.json",
            {"arg1": "foo1", "arg2": "foo2"},
        ),
    ]
    parser = ArgumentParser()
    parser.add_argument("--arg1", choices=["foo1", "bar1"], default="foo1")
    parser.add_argument("--arg2", choices=["foo2", "bar2"], default="foo2")
    current_args = parser.parse_args(["--arg1", "foo1", "--arg2", "foo2"])
    analysis = analyze_migrate_and_encode_run_jsons(
        parser=parser,
        current_args=current_args,
        loaded_runs=loaded_runs,
        filename_builder=lambda encoding, source_path: source_path.with_name(f"{encoding}.json"),
        logger=logger,
    )
    assert len(analysis.plans) == 2
    assert analysis.diagnostics.duplicate_encodings == {
        "11": [
            tmp_path / "group_a" / "old_run.json",
            tmp_path / "group_b" / "old_run.json",
        ]
    }
    assert analysis.diagnostics.duplicate_dest_paths == {}

def test_analyzemigrateandencoderunjsons_failure_sameencoding_samedestination_defaultbuilder_detected(
    tmp_path: Path,
    logger,
):
    loaded_runs = [
        _make_loaded_run(
            tmp_path / "runs" / "old_run_1.json",
            {"arg1": "foo1", "arg2": "foo2"},
        ),
        _make_loaded_run(
            tmp_path / "runs" / "old_run_2.json",
            {"arg1": "foo1", "arg2": "foo2"},
        ),
    ]
    parser = ArgumentParser()
    parser.add_argument("--arg1", choices=["foo1", "bar1"], default="foo1")
    parser.add_argument("--arg2", choices=["foo2", "bar2"], default="foo2")
    current_args = parser.parse_args(["--arg1", "foo1", "--arg2", "foo2"])
    analysis = analyze_migrate_and_encode_run_jsons(
        parser=parser,
        current_args=current_args,
        loaded_runs=loaded_runs,
        filename_builder=lambda encoding, source_path: source_path.with_name(f"{encoding}.json"),
        logger=logger,
    )
    assert analysis.diagnostics.duplicate_encodings == {
        "11": [
            tmp_path / "runs" / "old_run_1.json",
            tmp_path / "runs" / "old_run_2.json",
        ]
    }
    assert analysis.diagnostics.duplicate_dest_paths == {
        tmp_path / "runs" / "11.json": [
            tmp_path / "runs" / "old_run_1.json",
            tmp_path / "runs" / "old_run_2.json",
        ]
    }

def test_planmigrateandencoderunjsons_failure_sameencoding_samedestination_custombuilder(
    tmp_path: Path,
    logger,
):
    loaded_runs = [
        _make_loaded_run(
            tmp_path / "runs" / "old_run_1.json",
            {"arg1": "foo1", "arg2": "foo2"},
        ),
        _make_loaded_run(
            tmp_path / "runs" / "old_run_2.json",
            {"arg1": "foo1", "arg2": "foo2"},
        ),
    ]
    parser = ArgumentParser()
    parser.add_argument("--arg1", choices=["foo1", "bar1"], default="foo1")
    parser.add_argument("--arg2", choices=["foo2", "bar2"], default="foo2")
    current_args = parser.parse_args(["--arg1", "foo1", "--arg2", "foo2"])
    def filename_builder(_: str, __: Path) -> Path:
        return tmp_path / "runs" / "constant.json"
    with pytest.raises(
        FileExistsError,
        match=r"Multiple runs would map to the same destination paths:",
    ):
        plan_migrate_and_encode_run_jsons(
            parser=parser,
            current_args=current_args,
            loaded_runs=loaded_runs,
            filename_builder=filename_builder,
            logger=logger,
        )

def test_analyzemigrateandencoderunjsons_success_encodedargkeys_limits_encoding_uniqueness(
    tmp_path: Path,
    logger,
):
    loaded_runs = [
        _make_loaded_run(
            tmp_path / "group_a" / "run.json",
            {"arg1": "foo1", "arg2": "foo2"},
        ),
        _make_loaded_run(
            tmp_path / "group_b" / "run.json",
            {"arg1": "foo1", "arg2": "bar2"},
        ),
    ]
    parser = ArgumentParser()
    parser.add_argument("--arg1", choices=["foo1", "bar1"], default="foo1")
    parser.add_argument("--arg2", choices=["foo2", "bar2"], default="foo2")
    current_args = parser.parse_args(["--arg1", "foo1", "--arg2", "foo2"])
    analysis = analyze_migrate_and_encode_run_jsons(
        parser=parser,
        current_args=current_args,
        loaded_runs=loaded_runs,
        encoded_arg_keys=["arg1"],
        filename_builder=lambda encoding, source_path: source_path.with_name(f"{encoding}.json"),
        logger=logger,
    )
    assert len(analysis.plans) == 2
    assert analysis.plans[0].new_encoding == "1"
    assert analysis.plans[1].new_encoding == "1"
    assert analysis.plans[0].dest_path == tmp_path / "group_a" / "1.json"
    assert analysis.plans[1].dest_path == tmp_path / "group_b" / "1.json"
    assert analysis.diagnostics.duplicate_encodings == {
        "1": [
            tmp_path / "group_a" / "run.json",
            tmp_path / "group_b" / "run.json",
        ]
    }
    assert analysis.diagnostics.duplicate_dest_paths == {}
