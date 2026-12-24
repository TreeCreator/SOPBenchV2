import asyncio
import re
from argparse import ArgumentTypeError, Namespace
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import pytest

import run_pipeline
from env.gen_helpers import generation_dry_run
from env.gen_helpers.generation_directory_handles import GenerationDirectoryHandles
from env.gen_helpers.generation_jobs import build_generation_run_identities
from env.misc_helpers.lock_manager import RuntimeLayout
from env.misc_helpers.pipeline_progress_display import ProgressReport
from run_pipeline import (
    evaluation_orchestration,
    filter_list_args_by_run_indicies,
    generation_orchestration,
    get_evaluation_list_args,
    get_pipeline_progress_reports,
    get_stage_list_args,
    get_simulation_list_args,
    parse_args,
    pipeline_handler,
    run_stage,
    simulation_orchestration,
)


def make_pipeline_args(**overrides) -> Namespace:
    args = Namespace(new_run=False, dry_run=True, display_progress=False, run_indicies=run_pipeline.EMPTY, multi_value_strategy="first")
    for key, value in overrides.items():
        setattr(args, key, value)
    return args

def make_stage_args(**overrides) -> Namespace:
    args = Namespace(
        domain="bank",
        assistant_model="assistant",
        user_model="user",
        num_tasks_in_single_sequence=3,
        num_sequences=2,
        conversation_mode="one-round",
        user_prompting_mode="separate-tasks",
        tool_list="full",
        new_run=False,
        dry_run=False,
        display_progress=False,
        display_dry_run_report=True,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args

def make_report(status: str = "pending") -> ProgressReport:
    return ProgressReport(
        "Stage progress report",
        "Stage",
        {},
        ["stage output: stage.json"],
        ["pending work"],
        status,
        {"interactions": 1} if status == "pending" else {},
    )

def dryrun_stage_handler(stage_args: Namespace, result, *, run_id: int | None = None):
    return result

def failing_stage_handler(stage_args: Namespace, *, run_id: int | None = None):
    raise RuntimeError("stage failed")

def test_parseargs_accepts_pipeline_dryrun_for_sim_and_eval():
    sim_args = parse_args(["sim", "--dry_run", "--experiment", "test_cheap"])
    eval_args = parse_args(["eval", "--dry_run", "--evaluation_set", "test_cheap"])
    assert sim_args.dry_run
    assert eval_args.dry_run

def test_parseargs_uses_direct_file_access_by_default():
    sim_args = parse_args(["sim", "--dry_run", "--experiment", "test_cheap"])
    eval_args = parse_args(["eval", "--dry_run", "--evaluation_set", "test_cheap"])
    assert sim_args.direct_file_access is True
    assert eval_args.direct_file_access is True

def test_parseargs_accepts_disable_direct_file_access():
    sim_args = parse_args(["sim", "--dry_run", "--experiment", "test_cheap", "--disable_direct_file_access"])
    eval_args = parse_args(["eval", "--dry_run", "--evaluation_set", "test_cheap", "--disable_direct_file_access"])
    assert sim_args.direct_file_access is False
    assert eval_args.direct_file_access is False

def test_parseargs_accepts_common_pipeline_run_indicies():
    sim_args = parse_args(["sim", "--dry_run", "--experiment", "test_cheap", "--run_indicies", "0,2"])
    eval_args = parse_args(["eval", "--dry_run", "--evaluation_set", "test_cheap", "--run_indicies", "1,3"])
    assert sim_args.run_indicies == "0,2"
    assert eval_args.run_indicies == "1,3"

def test_parseargs_accepts_pipeline_multi_value_strategy():
    sim_args = parse_args(["sim", "--dry_run", "--experiment", "test_cheap", "--multi_value_strategy", "last"])
    eval_args = parse_args(["eval", "--dry_run", "--evaluation_set", "test_cheap", "--multi_value_strategy", "last"])
    assert sim_args.multi_value_strategy == "last"
    assert eval_args.multi_value_strategy == "last"

def test_parseargs_accepts_generation_dryrun_and_run_indicies_without_provider_key():
    args = parse_args(["gen", "--dry_run", "--generation_set", "val", "--run_indicies", "1"])

    assert args.dry_run is True
    assert args.run_indicies == "1"


def test_pipeline_generation_dryrun_defaults_model_execution_authorization_off():
    args = parse_args(["gen", "--dry_run", "--generation_set", "val"])

    jobs = generation_orchestration(args)

    assert args.allow_model_execution is False
    assert all(job[0].allow_model_execution is False for job in jobs)

def test_generation_dryrun_filters_the_expanded_plan_and_preserves_original_run_ids():
    args = parse_args(["gen", "--dry_run", "--generation_set", "val", "--run_indicies", "1"])

    jobs = generation_orchestration(args)

    assert len(jobs) == 1
    generation_args = jobs[0][0]
    assert generation_args.generation_type == "interactive"
    assert generation_args.dry_run is True
    assert generation_args.display_dry_run_report is False
    assert generation_args._pipeline_run_id == 1

@pytest.mark.parametrize(
    ("generation_set", "run_indicies", "expected_count", "expected_run_ids"),
    [
        ("full", None, 32, set(range(32))),
        ("val", None, 3, {0, 1, 2}),
        ("val", "0,2", 2, {0, 2}),
    ],
)
def test_pipeline_generation_dryrun_executes_only_the_selected_expanded_jobs(
    monkeypatch,
    capsys,
    tmp_path,
    generation_set,
    run_indicies,
    expected_count,
    expected_run_ids,
):
    cli_args = [
        "gen",
        "--dry_run",
        "--generation_set",
        generation_set,
        "--data_dir",
        str(tmp_path),
    ]
    if run_indicies is not None:
        cli_args.extend(["--run_indicies", run_indicies])
    args = parse_args(cli_args)
    planned_jobs = generation_orchestration(args)
    planned_identities = build_generation_run_identities(planned_jobs)
    for identity in planned_identities:
        identity.run_dir.mkdir(parents=True, exist_ok=True)
    planned_digests = {identity.identity.digest for identity in planned_identities}
    committed_index_entries = {
        **{digest: "planned" for digest in planned_digests},
        "unplanned-committed-sibling": "must-not-be-inspected",
    }
    inspected_digests = []

    def fake_resolve_index_entry(_run_dir, identity, *, require_files):
        assert require_files is False
        assert identity.digest in planned_digests
        inspected_digests.append(identity.digest)
        raise FileNotFoundError(committed_index_entries[identity.digest])

    def open_test_handles(data_dir, data_stage, data_header):
        data_path = Path(data_dir).absolute()
        return nullcontext(GenerationDirectoryHandles(
            data_path=data_path,
            gen_path=data_path / data_stage,
            run_path=data_path / data_stage / data_header,
            data_fd=-1,
            gen_fd=-1,
            run_fd=-1,
        ))

    class ForbiddenRenderer:
        def __init__(self, _jobs):
            raise AssertionError("dry-run must not construct the live bulk renderer")

    def forbidden_stage(*_args, **_kwargs):
        raise AssertionError("generation dry-run must not cascade to sim/eval")

    monkeypatch.setattr(
        generation_dry_run,
        "_resolve_generation_run_index_entry_locked",
        fake_resolve_index_entry,
    )
    monkeypatch.setattr(
        generation_dry_run,
        "dir_lock",
        partial(generation_dry_run.dir_lock, project_root=tmp_path),
    )
    monkeypatch.setattr(
        generation_dry_run,
        "generation_pair_transaction_has_pending_evidence",
        lambda _run_access: False,
    )
    monkeypatch.setattr(
        GenerationDirectoryHandles,
        "open",
        staticmethod(open_test_handles),
    )
    monkeypatch.setattr(run_pipeline, "GenerationBulkProgressRenderer", ForbiddenRenderer)
    monkeypatch.setattr(run_pipeline, "simulation_orchestration", forbidden_stage)
    monkeypatch.setattr(run_pipeline, "evaluation_orchestration", forbidden_stage)

    exit_code = asyncio.run(pipeline_handler(args, project_root=tmp_path))

    assert exit_code == 0
    assert len(inspected_digests) == expected_count
    assert set(inspected_digests) == planned_digests
    assert "unplanned-committed-sibling" not in inspected_digests
    output = capsys.readouterr().out
    aggregate_run_ids = {
        int(match.group(1))
        for match in re.finditer(r"^\s*(\d+) \|", output, flags=re.MULTILINE)
    }
    assert aggregate_run_ids == expected_run_ids
    layout = RuntimeLayout.for_project(tmp_path)
    assert layout.registry_mutex_path.is_file()
    assert not tuple(layout.invocations_dir.glob("*.json"))
    assert not tuple(layout.sessions_dir.glob("*.json"))
    assert not tuple(layout.resources_dir.rglob("lock.json"))
    assert not tuple(tmp_path.rglob(".runs.lock"))


def test_pipeline_generation_dryrun_never_uses_targeted_batch_controller(
    monkeypatch: pytest.MonkeyPatch,
):
    args = parse_args(["gen", "--dry_run", "--generation_set", "val"])

    async def forbidden_batch(*_args, **_kwargs):
        raise AssertionError("pipeline dry-run must not enter targeted regeneration")

    async def fake_stage(rows, _handler, **_kwargs):
        return run_pipeline.StageRunResults([None for _row in rows], 0)

    monkeypatch.setattr(
        run_pipeline,
        "async_dispatch_generation_batch_handlers",
        forbidden_batch,
        raising=False,
    )
    monkeypatch.setattr(run_pipeline, "run_stage", fake_stage)

    results = asyncio.run(
        run_pipeline.run_generation_stage(
            generation_orchestration(args),
            args,
        )
    )

    assert results.exit_code == 0

def test_filterlistargsbyrunindicies_keeps_matching_positions_only():
    assert filter_list_args_by_run_indicies(["a", "b", "c"], "0,97,2") == ["a", "c"]

def test_filterlistargsbyrunindicies_errors_when_no_positions_match():
    with pytest.raises(ArgumentTypeError):
        filter_list_args_by_run_indicies(["a"], "2,3")

def test_pipeline_dryrun_disables_individual_stage_dryrun_reports():
    sim_args = parse_args(["sim", "--dry_run", "--disable_direct_file_access", "--experiment", "test_cheap"])
    eval_args = parse_args(["eval", "--dry_run", "--disable_direct_file_access", "--evaluation_set", "test_cheap", "--use_experiment"])
    sim_jobs, sim_run_indicies = simulation_orchestration(sim_args)
    eval_jobs, eval_run_indicies = evaluation_orchestration(eval_args)
    assert sim_jobs
    assert eval_jobs
    assert sim_run_indicies is None
    assert eval_run_indicies is None
    assert all(args.display_dry_run_report is False for args, _, _, _ in sim_jobs)
    assert all(args.display_dry_run_report is False for args, _ in eval_jobs)

def test_getsimulationlistargs_threads_pipeline_dryrun():
    list_args = get_simulation_list_args(
        make_pipeline_args(new_run=True, display_progress=True, multi_value_strategy="last"),
        make_stage_args(),
        {"domain": ["bank", "dmv"]},
    )
    assert [args.domain for args in list_args] == ["bank", "dmv"]
    assert all(args.new_run for args in list_args)
    assert all(args.dry_run for args in list_args)
    assert all(args.display_progress for args in list_args)
    assert all(args.multi_value_strategy == "last" for args in list_args)

def test_getsimulationlistargs_expands_tuple_specs_as_grouped_assignments():
    list_args = get_simulation_list_args(
        make_pipeline_args(),
        make_stage_args(),
        {
            ("domain", "assistant_model"): [
                ("bank", "assistant-b"),
                ("dmv", "assistant-a"),
            ],
        },
    )
    assert [(args.domain, args.assistant_model) for args in list_args] == [
        ("bank", "assistant-b"),
        ("dmv", "assistant-a"),
    ]

def test_getstagelistargs_combines_normal_and_tuple_specs():
    list_args = get_stage_list_args(
        make_stage_args(),
        {
            "user_model": ["user-a", "user-b"],
            ("domain", "assistant_model"): [
                ("bank", "assistant-b"),
                ("dmv", "assistant-a"),
            ],
        },
    )
    assert [(args.user_model, args.domain, args.assistant_model) for args in list_args] == [
        ("user-a", "bank", "assistant-b"),
        ("user-a", "dmv", "assistant-a"),
        ("user-b", "bank", "assistant-b"),
        ("user-b", "dmv", "assistant-a"),
    ]

def test_getstagelistargs_rejects_tuple_spec_values_with_wrong_arity():
    with pytest.raises(ValueError, match="match the spec key length"):
        get_stage_list_args(
            make_stage_args(),
            {
                ("domain", "assistant_model"): [("bank",)],
            },
        )

def test_getevaluationlistargs_threads_pipeline_dryrun():
    list_args = get_evaluation_list_args(
        make_pipeline_args(new_run=True, display_progress=True, multi_value_strategy="last"),
        make_stage_args(),
        {"assistant_model": ["assistant-a", "assistant-b"]},
    )
    assert [args.assistant_model for args in list_args] == ["assistant-a", "assistant-b"]
    assert all(args.new_run for args in list_args)
    assert all(args.dry_run for args in list_args)
    assert all(args.display_progress for args in list_args)
    assert all(args.multi_value_strategy == "last" for args in list_args)

def test_getevaluationlistargs_does_not_filter_pipeline_run_indicies():
    list_args = get_evaluation_list_args(
        make_pipeline_args(run_indicies="1,99"),
        make_stage_args(),
        {"assistant_model": ["assistant-a", "assistant-b", "assistant-c"]},
    )
    assert [args.assistant_model for args in list_args] == ["assistant-a", "assistant-b", "assistant-c"]

def test_evaluationorchestration_filters_pipeline_run_indicies():
    args = parse_args([
        "eval",
        "--dry_run",
        "--disable_direct_file_access",
        "--evaluation_set",
        "test_cheap",
        "--use_experiment",
        "--run_indicies",
        "1,99",
    ])
    eval_jobs, run_indicies = evaluation_orchestration(args)
    assert run_indicies == [1]
    assert len(eval_jobs) == 1

def test_getpipelineprogressreports_filters_non_reports():
    report = make_report()
    list_args = [
        (make_stage_args(domain="bank"), "arg-groups"),
        (make_stage_args(domain="dmv"), "arg-groups"),
        ("not-stage-args", "arg-groups"),
    ]
    results = [report, None, make_report()]
    assert get_pipeline_progress_reports(list_args, results) == [(list_args[0][0], report)]

def test_runstage_prints_pipeline_dryrun_summary(capsys):
    stage_args = make_stage_args()
    results = asyncio.run(run_stage(
        [(stage_args, make_report())],
        dryrun_stage_handler,
        stage="sim",
        max_concurrent=1,
        summarize_progress_reports=True,
    ))
    captured = capsys.readouterr()
    assert isinstance(results[0], ProgressReport)
    assert "Pipeline progress report" in captured.out
    assert "Files checked: 1" in captured.out
    assert "Pending files: 1" in captured.out

def test_runstage_prints_one_pipeline_summary_after_collecting_reports(capsys):
    results = asyncio.run(run_stage(
        [(make_stage_args(domain="bank"), make_report()), (make_stage_args(domain="dmv"), make_report())],
        dryrun_stage_handler,
        stage="sim",
        max_concurrent=2,
        summarize_progress_reports=True,
    ))
    captured = capsys.readouterr()
    assert all(isinstance(result, ProgressReport) for result in results)
    assert captured.out.count("Pipeline progress report") == 1
    assert "Files checked: 2" in captured.out

def test_runstage_skips_pipeline_summary_when_handlers_return_no_reports(capsys):
    asyncio.run(run_stage(
        [(make_stage_args(), None)],
        dryrun_stage_handler,
        stage="sim",
        max_concurrent=1,
        summarize_progress_reports=True,
    ))
    captured = capsys.readouterr()
    assert "Pipeline progress report" not in captured.out

def test_runstage_collects_errors_as_pipeline_progress_reports(capsys):
    results = asyncio.run(run_stage(
        [make_stage_args()],
        failing_stage_handler,
        stage="sim",
        max_concurrent=1,
        summarize_progress_reports=True,
    ))
    captured = capsys.readouterr()
    assert results == [None]
    assert "Pipeline progress report" in captured.out
    assert "error |" in captured.out
    assert "Error files: 1" in captured.out

def test_pipelinehandler_skips_eval_overarching_in_dryrun(monkeypatch: pytest.MonkeyPatch):
    run_stage_calls = []
    async def fake_run_stage(list_args, stage_handler, **kwargs):
        run_stage_calls.append((list_args, stage_handler, kwargs))
        return run_pipeline.StageRunResults([], 0)
    def fail_overarching(*args, **kwargs):
        raise AssertionError("overarching evaluation should be skipped during dryrun")
    monkeypatch.setattr(run_pipeline, "evaluation_orchestration", lambda args: (["eval-job"], [5]))
    monkeypatch.setattr(run_pipeline, "run_stage", fake_run_stage)
    monkeypatch.setattr(run_pipeline, "evaluation_overarching_handler", fail_overarching)
    args = Namespace(
        stage="eval",
        options_chosen=3,
        dry_run=True,
        display_progress=False,
        max_concurrent=1,
    )
    assert asyncio.run(pipeline_handler(args)) == 0
    assert len(run_stage_calls) == 1
    assert run_stage_calls[0][2]["summarize_progress_reports"] is True
    assert run_stage_calls[0][2]["run_indicies"] == [5]
