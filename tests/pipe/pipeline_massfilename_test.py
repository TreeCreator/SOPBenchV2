from argparse import ArgumentParser, Namespace
from pathlib import Path

import pytest

from env.misc_helpers.basic_read_and_write import read_data_file, write_data_file
from env.variables import KEYS
from run_pipeline import (
    DirectFileAccessSpec,
    DirectRenamePlan,
    RunArgContext,
    append_planned_run_context,
    apply_direct_file_access,
    apply_direct_rename_plans,
    context_direct_filename,
    derive_direct_filenames,
    direct_filename,
    get_matching_context,
    get_planned_direct_filename,
    load_run_arg_contexts,
    namespace_attrs,
    observed_values_from_contexts,
    run_arg_context_matches,
    stem_from_run_path,
    validate_direct_rename_plans,
)

def write_run(path: Path, args: dict, *, run_type: str | None = None, payload: dict | None = None) -> Path:
    document = {
        KEYS.ARGS: args,
        "payload": payload or {"small": True},
    }
    if run_type is not None:
        document[KEYS.INFO] = {KEYS.RUN_TYPE: run_type}
    write_data_file(document, path)
    return path

def make_parser() -> ArgumentParser:
    parser = ArgumentParser()
    parser.add_argument("--domain", choices=["bank", "dmv"], default="bank")
    parser.add_argument("--model", choices=["small", "large"], default="small")
    parser.add_argument("--hidden", choices=["h0", "h1"], default="h0")
    return parser

def make_args(**overrides) -> Namespace:
    data = {"domain": "bank", "model": "small", "hidden": "h0"}
    data.update(overrides)
    return Namespace(**data)

ARG_GROUPS = (
    ["domain", "model", "hidden"],
    ["hidden"],
    ["domain"],
)

def test_directfilenamehelpers_return_expected_stems():
    assert stem_from_run_path(Path("runs") / "abc_dev.json") == "abc_dev"
    assert direct_filename("abc") == "abc"
    assert direct_filename("abc", "dev") == "abc_dev"
    assert namespace_attrs(Namespace(a=1, b=2), ["b", "a"]) == {"b": 2, "a": 1}

def test_loadrunargcontexts_loads_args_and_run_type(tmp_path: Path):
    run_dir = tmp_path / "runs"
    write_run(run_dir / "bank_tasks.json", {"domain": "bank"}, run_type="tasks")
    write_data_file(["not", "a", "dict"], run_dir / "ignored.json")
    (run_dir / "notes.txt").write_text("not json", encoding="utf-8")
    contexts = load_run_arg_contexts(run_dir)
    assert len(contexts) == 1
    assert contexts[0].path == run_dir / "bank_tasks.json"
    assert contexts[0].args == {"domain": "bank"}
    assert contexts[0].run_type == "tasks"

def test_loadrunargcontexts_can_raise_on_invalid_files(tmp_path: Path):
    run_dir = tmp_path / "runs"
    write_data_file(["not", "a", "dict"], run_dir / "bad.json")
    with pytest.raises(ValueError, match="run file must contain a JSON object"):
        load_run_arg_contexts(run_dir, ignore_invalid=False)

def test_runargcontextmatches_checks_target_args_and_run_type():
    context = RunArgContext(Path("run.json"), {"domain": "bank", "model": "small"}, run_type="dev")
    assert run_arg_context_matches(context, {"domain": "bank"}, run_type="dev")
    assert not run_arg_context_matches(context, {"domain": "dmv"}, run_type="dev")
    assert not run_arg_context_matches(context, {"missing": "value"}, run_type="dev")
    assert not run_arg_context_matches(context, {"domain": "bank"}, run_type="eval")

def test_getmatchingcontext_returns_none_unique_and_duplicate_errors():
    contexts = [
        RunArgContext(Path("a.json"), {"domain": "bank"}),
        RunArgContext(Path("b.json"), {"domain": "dmv"}),
    ]
    assert get_matching_context(contexts, {"domain": "library"}) is None
    assert get_matching_context(contexts, {"domain": "bank"}) == contexts[0]
    duplicate_contexts = [
        RunArgContext(Path("a.json"), {"domain": "bank"}),
        RunArgContext(Path("b.json"), {"domain": "bank"}),
    ]
    with pytest.raises(FileExistsError, match="Multiple run contexts match"):
        get_matching_context(duplicate_contexts, {"domain": "bank"})

def test_contextdirectfilename_can_strip_run_type_suffix():
    context = RunArgContext(Path("encoded_dev.json"), {"domain": "bank"}, run_type="dev")
    assert context_direct_filename(context, run_type="dev") == "encoded_dev"
    assert context_direct_filename(context, run_type="dev", strip_run_type_suffix=True) == "encoded"

def test_observedvaluesfromcontexts_preserves_first_seen_order():
    contexts = [
        RunArgContext(Path("a.json"), {"domain": "bank", "model": "small"}),
        RunArgContext(Path("b.json"), {"domain": "dmv", "model": "small"}),
        RunArgContext(Path("c.json"), {"domain": "bank", "model": "large"}),
    ]
    assert observed_values_from_contexts(contexts) == {
        "domain": ["bank", "dmv"],
        "model": ["small", "large"],
    }

def test_getplanneddirectfilename_uses_current_schema_and_hidden_keys():
    parser = make_parser()
    current_args = make_args(domain="bank", model="large", hidden="h1")
    contexts = [RunArgContext(Path("old.json"), {"domain": "bank", "model": "small", "hidden": "h0"})]
    filename = get_planned_direct_filename(parser, current_args, contexts, ARG_GROUPS)
    assert filename == "bank_0"

def test_appendplannedruncontext_adds_run_type_path_and_current_args(tmp_path: Path):
    contexts: list[RunArgContext] = []
    current_args = make_args(model="large")
    append_planned_run_context(contexts, tmp_path, "bank_0", current_args, run_type="dev")
    assert contexts == [
        RunArgContext(
            path=tmp_path / "bank_0_dev.json",
            args=vars(current_args),
            run_type="dev",
        )
    ]

def test_derivedirectfilenames_returns_existing_filename(tmp_path: Path):
    run_dir = tmp_path / "runs"
    write_run(run_dir / "legacy_name.json", {"domain": "bank", "model": "small", "hidden": "h0"})
    items = [make_args()]
    filenames = derive_direct_filenames(
        items,
        run_dir,
        lambda item: {"domain": item.domain, "model": item.model},
    )
    assert filenames == ["legacy_name"]

def test_derivedirectfilenames_raises_when_missing_and_planning_disabled(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Could not derive direct filename"):
        derive_direct_filenames(
            [make_args()],
            tmp_path / "runs",
            lambda item: {"domain": item.domain},
        )

def test_derivedirectfilenames_requires_schema_for_planning(tmp_path: Path):
    with pytest.raises(ValueError, match="allow_planned=True requires parser and arg_groups"):
        derive_direct_filenames(
            [make_args()],
            tmp_path / "runs",
            lambda item: {"domain": item.domain},
            allow_planned=True,
        )

def test_derivedirectfilenames_plans_missing_filenames_in_order(tmp_path: Path):
    run_dir = tmp_path / "runs"
    parser = make_parser()
    items = [
        make_args(domain="bank", model="small"),
        make_args(domain="dmv", model="small"),
    ]
    filenames = derive_direct_filenames(
        items,
        run_dir,
        lambda item: {"domain": item.domain, "model": item.model},
        parser=parser,
        arg_groups=ARG_GROUPS,
        allow_planned=True,
    )
    assert filenames == ["bank_1", "dmv_1"]
    assert not list(run_dir.glob("*.json"))

def test_derivedirectfilenames_renames_existing_file_when_sorted_order_changes(tmp_path: Path):
    run_dir = tmp_path / "runs"
    write_run(run_dir / "0.json", {"tag": "zeta"})
    parser = ArgumentParser()
    parser.add_argument("--tag", default=None)
    items = [
        Namespace(tag="alpha"),
        Namespace(tag="zeta"),
    ]
    filenames = derive_direct_filenames(
        items,
        run_dir,
        lambda item: {"tag": item.tag},
        parser=parser,
        arg_groups=(["tag"], [], []),
        allow_planned=True,
        rename_existing=True,
    )
    assert filenames == ["0", "1"]
    assert not (run_dir / "0.json").exists()
    assert read_data_file(run_dir / "1.json")[KEYS.ARGS]["tag"] == "zeta"

def test_derivedirectfilenames_renames_existing_file_to_current_filename(tmp_path: Path):
    run_dir = tmp_path / "runs"
    old_path = write_run(run_dir / "legacy.json", {"domain": "bank", "model": "large", "hidden": "h0"})
    filenames = derive_direct_filenames(
        [make_args(model="large")],
        run_dir,
        lambda item: {"domain": item.domain, "model": item.model},
        parser=make_parser(),
        arg_groups=ARG_GROUPS,
        allow_planned=True,
        rename_existing=True,
    )
    assert filenames == ["bank_0"]
    assert not old_path.exists()
    assert read_data_file(run_dir / "bank_0.json")[KEYS.ARGS]["model"] == "large"

def test_derivedirectfilenames_preserves_existing_file_when_dryrun_disables_rename(tmp_path: Path):
    run_dir = tmp_path / "runs"
    old_path = write_run(run_dir / "legacy.json", {"domain": "bank", "model": "large", "hidden": "h0"})
    filenames = derive_direct_filenames(
        [make_args(model="large")],
        run_dir,
        lambda item: {"domain": item.domain, "model": item.model},
        parser=make_parser(),
        arg_groups=ARG_GROUPS,
        allow_planned=True,
        rename_existing=False,
    )
    assert filenames == ["legacy"]
    assert old_path.exists()
    assert not (run_dir / "bank_0.json").exists()

def test_derivedirectfilenames_renames_run_type_file_and_returns_base_stem(tmp_path: Path):
    run_dir = tmp_path / "runs"
    old_path = write_run(run_dir / "legacy_dev.json", {"domain": "bank", "model": "large", "hidden": "h0"}, run_type="dev")
    filenames = derive_direct_filenames(
        [make_args(model="large")],
        run_dir,
        lambda item: {"domain": item.domain, "model": item.model},
        parser=make_parser(),
        arg_groups=ARG_GROUPS,
        run_type="dev",
        strip_run_type_suffix=True,
        allow_planned=True,
        rename_existing=True,
    )
    assert filenames == ["bank_0"]
    assert not old_path.exists()
    assert (run_dir / "bank_0_dev.json").exists()

def test_validatedirectrenameplans_rejects_duplicate_destination(tmp_path: Path):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    dest = tmp_path / "dest.json"
    with pytest.raises(FileExistsError, match="same destination"):
        validate_direct_rename_plans([
            DirectRenamePlan(first, dest),
            DirectRenamePlan(second, dest),
        ])

def test_validatedirectrenameplans_rejects_preexisting_non_source_destination(tmp_path: Path):
    source = tmp_path / "source.json"
    dest = tmp_path / "dest.json"
    write_data_file({"source": True}, source)
    write_data_file({"dest": True}, dest)
    with pytest.raises(FileExistsError, match="destination already exists"):
        validate_direct_rename_plans([DirectRenamePlan(source, dest)])

def test_applydirectrenameplans_supports_swapped_filenames(tmp_path: Path):
    a_path = tmp_path / "a.json"
    b_path = tmp_path / "b.json"
    write_data_file({"name": "a"}, a_path)
    write_data_file({"name": "b"}, b_path)
    apply_direct_rename_plans([
        DirectRenamePlan(a_path, b_path),
        DirectRenamePlan(b_path, a_path),
    ])
    assert read_data_file(a_path) == {"name": "b"}
    assert read_data_file(b_path) == {"name": "a"}

def test_applydirectfileaccess_groups_by_stage_dir_and_sets_verify(tmp_path: Path):
    parser = make_parser()
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    write_run(first_dir / "first_old.json", {"domain": "bank", "model": "small", "hidden": "h0"})
    write_run(second_dir / "second_old.json", {"domain": "dmv", "model": "small", "hidden": "h0"})
    items = [
        Namespace(run_dir=first_dir, domain="bank", model="small", hidden="h0"),
        Namespace(run_dir=second_dir, domain="dmv", model="small", hidden="h0"),
    ]
    specs = [
        DirectFileAccessSpec(
            target_attr="direct_output_filename",
            stage_dir_fn=lambda item: item.run_dir,
            target_args_fn=lambda item: {"domain": item.domain, "model": item.model},
            enable_verify=True,
        )
    ]
    result = apply_direct_file_access(items, specs, parser, ARG_GROUPS)
    assert result is items
    assert [item.direct_output_filename for item in items] == ["first_old", "second_old"]
    assert [item.verify_direct_file for item in items] == [True, True]
