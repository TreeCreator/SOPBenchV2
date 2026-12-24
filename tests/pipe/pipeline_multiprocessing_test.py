from pathlib import Path

import asyncio
from argparse import Namespace
import pytest

import run_pipeline
from env.misc_helpers.lock_manager import (
    InvocationOwner,
    ProcessSession,
    own_lock_invocation,
)
from env.misc_helpers.pipeline_progress_display import ProgressReport
from env.job_runner import JobSpec, run_jobs
from run_pipeline import run_stage

async def async_record_job(value: int, *, offset: int, output: list[int]) -> int:
    await asyncio.sleep(0)
    result = value + offset
    output.append(result)
    return result

def sync_record_job(value: int, *, offset: int, output: list[int]) -> int:
    result = value + offset
    output.append(result)
    return result

def failing_job() -> None:
    raise RuntimeError("job failed")

def process_write_job(value: str, *, output_dir: str, suffix: str) -> str:
    Path(output_dir, f"{value}{suffix}.txt").write_text(value)
    return f"{value}{suffix}"

def process_stage_handler(value: str, output_dir: str, *, run_id: int | None = None) -> None:
    Path(output_dir, f"{run_id}_{value}.txt").write_text(str(run_id))

def process_progress_stage_handler(stage_args: Namespace, *, run_id: int | None = None) -> ProgressReport:
    return ProgressReport(
        "Stage progress report",
        "Stage",
        {"run_id": run_id},
        [f"stage output: {stage_args.direct_output_filename}.json"],
        [],
        "pending",
        {"interactions": 1},
    )

def process_lock_session_handler(
    value: str,
    *,
    lock_session: ProcessSession,
    run_id: int | None = None,
) -> dict[str, str | int | None]:
    return {
        "value": value,
        "run_id": run_id,
        "invocation_id": lock_session.ref.invocation_id,
        "session_id": lock_session.ref.session_id,
        "parent_session_id": lock_session.record.parent_session_id,
    }

def test_run_jobs_passes_dynamic_kwargs_to_async_jobs():
    output: list[int] = []
    jobs = [
        JobSpec(async_record_job, (1,), {"offset": 10, "output": output}, job_id="a"),
        JobSpec(async_record_job, (2,), {"offset": 20, "output": output}, job_id="b"),
    ]
    results = asyncio.run(run_jobs(jobs, name="test", max_concurrent=2))
    assert results == [11, 22]
    assert sorted(output) == [11, 22]

def test_run_jobs_supports_threaded_jobs_with_dynamic_kwargs():
    output: list[int] = []
    jobs = [
        JobSpec(sync_record_job, (1,), {"offset": 3, "output": output}, job_id=0),
        JobSpec(sync_record_job, (2,), {"offset": 4, "output": output}, job_id=1),
    ]
    results = asyncio.run(run_jobs(jobs, name="threaded", max_concurrent=2, threaded=True))
    assert results == [4, 6]
    assert sorted(output) == [4, 6]

def test_run_jobs_aggregates_errors_without_stopping_remaining_jobs(capsys):
    output: list[int] = []
    jobs = [
        JobSpec(failing_job, job_id=0, error_input="bad"),
        JobSpec(sync_record_job, (2,), {"offset": 4, "output": output}, job_id=1),
    ]
    results = asyncio.run(run_jobs(jobs, name="errors", max_concurrent=2))
    captured = capsys.readouterr()
    assert results == [None, 6]
    assert output == [6]
    assert "Error Rate: 1/2" in captured.out
    assert "job failed" in captured.out


def test_run_jobs_redacts_credentials_from_error_input(capsys):
    secret = "super-secret-provider-key"
    jobs = [
        JobSpec(
            failing_job,
            job_id=0,
            error_input=Namespace(
                openai_api_key=secret,
                api_keys={"OPENAI_API_KEY": secret},
                domain="bank",
            ),
        )
    ]

    asyncio.run(run_jobs(jobs, name="errors", max_concurrent=1))
    captured = capsys.readouterr()

    assert secret not in captured.out
    assert "<redacted>" in captured.out
    assert "bank" in captured.out


def test_run_jobs_handles_cyclic_error_input(capsys):
    error_input = Namespace(domain="bank")
    error_input.self = error_input

    asyncio.run(
        run_jobs(
            [JobSpec(failing_job, job_id=0, error_input=error_input)],
            name="errors",
            max_concurrent=1,
        )
    )
    captured = capsys.readouterr()

    assert "job failed" in captured.out
    assert "<cycle>" in captured.out

def test_run_jobs_rejects_invalid_concurrency():
    with pytest.raises(ValueError, match="max_concurrent must be positive"):
        asyncio.run(run_jobs([], name="bad", max_concurrent=0))

def test_run_jobs_returns_empty_results_for_empty_jobs():
    results = asyncio.run(run_jobs([], name="empty", max_concurrent=1))
    assert results == []

def test_run_jobs_supports_process_jobs_with_dynamic_kwargs(tmp_path):
    jobs = [
        JobSpec(process_write_job, ("a",), {"output_dir": str(tmp_path), "suffix": "_done"}, job_id=0),
        JobSpec(process_write_job, ("b",), {"output_dir": str(tmp_path), "suffix": "_done"}, job_id=1),
    ]
    results = asyncio.run(run_jobs(jobs, name="process", max_concurrent=2, process=True))
    assert results == ["a_done", "b_done"]
    assert (tmp_path / "a_done.txt").read_text() == "a"
    assert (tmp_path / "b_done.txt").read_text() == "b"

def test_run_stage_wraps_stage_handler_and_passes_run_id(tmp_path):
    list_args = [
        ("a", str(tmp_path)),
        ("b", str(tmp_path)),
    ]
    asyncio.run(run_stage(
        list_args,
        process_stage_handler,
        stage="stage",
        max_concurrent=2,
        process_handlers=True,
    ))
    assert (tmp_path / "0_a.txt").read_text() == "0"
    assert (tmp_path / "1_b.txt").read_text() == "1"

def test_run_stage_process_jobs_join_one_pipeline_invocation(tmp_path):
    with own_lock_invocation(
        "pipeline",
        role="pipeline-handler",
        project_root=tmp_path,
    ) as lock_owner:
        results = asyncio.run(run_stage(
            ["a", "b"],
            process_lock_session_handler,
            stage="sim",
            max_concurrent=2,
            process_handlers=True,
            lock_owner=lock_owner,
        ))
        dict_results = [result for result in results if isinstance(result, dict)]
        assert len(dict_results) == 2
        assert {result["invocation_id"] for result in dict_results} == {
            lock_owner.ref.invocation_id
        }
        assert {result["parent_session_id"] for result in dict_results} == {
            lock_owner.session_ref.session_id
        }
        assert len({result["session_id"] for result in dict_results}) == 2
        assert {
            path.stem for path in lock_owner.store.layout.sessions_dir.glob("*.json")
        } == {lock_owner.session_ref.session_id}
    assert not tuple(lock_owner.store.layout.invocations_dir.glob("*.json"))
    assert not tuple(lock_owner.store.layout.sessions_dir.glob("*.json"))

def test_pipeline_handler_owns_and_finalizes_one_simulation_invocation(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    observed_owners: list[InvocationOwner] = []
    observed_paths: list[Path] = []

    async def fake_run_stage(list_args, stage_handler, **kwargs):
        lock_owner = kwargs["lock_owner"]
        invocation_path = lock_owner.store.layout.get_invocation_record_path(
            lock_owner.ref.invocation_id
        )
        observed_owners.append(lock_owner)
        observed_paths.append(invocation_path)
        assert invocation_path.is_file()
        assert list_args == ["simulation-job"]
        assert stage_handler is run_pipeline.simulation_process_handler
        return run_pipeline.StageRunResults([], 0)

    monkeypatch.setattr(
        run_pipeline,
        "simulation_orchestration",
        lambda _args: (["simulation-job"], [7]),
    )
    monkeypatch.setattr(run_pipeline, "run_stage", fake_run_stage)
    args = Namespace(stage="sim", max_concurrent=1)

    assert asyncio.run(run_pipeline.pipeline_handler(args, project_root=tmp_path)) == 0
    lock_owner = observed_owners[0]
    assert lock_owner.is_closed
    assert lock_owner.session.is_closed
    assert not observed_paths[0].exists()

def test_evaluation_process_handler_forwards_lock_session(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    observed = {}

    async def handle_evaluation(args, arg_groups, parser, *, run_id=None, lock_session=None):
        observed.update(
            args=args,
            arg_groups=arg_groups,
            parser=parser,
            run_id=run_id,
            lock_session=lock_session,
        )
        return "complete"

    parser = object()
    monkeypatch.setattr(run_pipeline, "evaluation_parse_args", lambda _args: (None, None, parser))
    monkeypatch.setattr(run_pipeline, "evaluation_handler", handle_evaluation)
    args = Namespace(dry_run=False)
    arg_groups = (["domain"], ["dry_run"], [])
    with own_lock_invocation("pipeline", project_root=tmp_path) as lock_owner:
        result = asyncio.run(
            run_pipeline.evaluation_process_handler(
                args,
                arg_groups,
                run_id=7,
                lock_session=lock_owner.session,
            )
        )

        assert result == "complete"
        assert observed == {
            "args": args,
            "arg_groups": arg_groups,
            "parser": parser,
            "run_id": 7,
            "lock_session": lock_owner.session,
        }

def test_pipeline_handler_passes_one_invocation_to_evaluation_stage(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    observed_owners: list[InvocationOwner] = []

    async def fake_run_stage(list_args, stage_handler, **kwargs):
        observed_owners.append(kwargs["lock_owner"])
        assert list_args == ["evaluation-job"]
        assert stage_handler is run_pipeline.evaluation_process_handler
        return run_pipeline.StageRunResults([], 0)

    monkeypatch.setattr(
        run_pipeline,
        "evaluation_orchestration",
        lambda _args: (["evaluation-job"], [7]),
    )
    monkeypatch.setattr(run_pipeline, "run_stage", fake_run_stage)
    monkeypatch.setattr(run_pipeline, "check_options", lambda _options, index: index == 0)
    args = Namespace(
        stage="eval",
        max_concurrent=1,
        options_chosen=object(),
        display_progress=False,
        dry_run=True,
    )

    assert asyncio.run(run_pipeline.pipeline_handler(args, project_root=tmp_path)) == 0
    lock_owner = observed_owners[0]
    assert lock_owner.is_closed
    assert lock_owner.session.is_closed

def test_run_stage_returns_progress_reports_from_process_handlers(capsys):
    stage_args = Namespace(
        domain="bank",
        assistant_model="assistant",
        user_model="user",
        num_tasks_in_single_sequence=3,
        num_sequences=2,
        conversation_mode="one-round",
        user_prompting_mode="separate-tasks",
        tool_list="full",
        direct_output_filename="bank_sim",
    )
    results = asyncio.run(run_stage(
        [stage_args],
        process_progress_stage_handler,
        stage="sim",
        max_concurrent=1,
        process_handlers=True,
        summarize_progress_reports=True,
    ))
    captured = capsys.readouterr()
    report = results[0]
    assert isinstance(report, ProgressReport)
    assert report.important_args == {"run_id": 0}
    assert "Pipeline progress report" in captured.out
    assert "Files checked: 1" in captured.out
