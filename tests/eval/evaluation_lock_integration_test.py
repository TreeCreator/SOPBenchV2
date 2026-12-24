"""End-to-end acceptance tests for evaluation lock-session integration."""

import asyncio
import json
from argparse import Namespace
from pathlib import Path

import pytest

import run_pipeline
from env.misc_helpers.lock_manager import ProcessSession, RuntimeLayout, async_dir_lock

async def process_evaluation_lock_handler(
    resource_dir: str,
    *,
    lock_session: ProcessSession,
    run_id: int | None = None,
) -> dict[str, str | int | None]:
    resource = Path(resource_dir)
    payload = {
        "invocation_id": lock_session.ref.invocation_id,
        "session_id": lock_session.ref.session_id,
        "parent_session_id": lock_session.record.parent_session_id,
        "role": lock_session.record.role,
        "run_id": run_id,
    }
    async with async_dir_lock(resource, session=lock_session):
        (resource / "worker-session.json").write_text(
            json.dumps(payload),
            encoding="utf-8",
        )
        await asyncio.sleep(0)
    return payload

async def failing_process_evaluation_lock_handler(
    resource_dir: str,
    *,
    lock_session: ProcessSession,
    run_id: int | None = None,
) -> None:
    resource = Path(resource_dir)
    async with async_dir_lock(resource, session=lock_session):
        (resource / "worker-entered.txt").write_text(str(run_id), encoding="utf-8")
        raise RuntimeError("evaluation worker failed")

def test_pipeline_evaluation_cleans_worker_parent_and_resource_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    worker_resource = tmp_path / "data" / "eval" / "worker"
    overarching_resource = tmp_path / "data" / "eval_all"
    observed = {}

    async def handle_overarching(*_args, list_args, lock_session):
        observed.update(
            invocation_id=lock_session.ref.invocation_id,
            session_id=lock_session.ref.session_id,
            role=lock_session.record.role,
            session=lock_session,
            child_sessions={
                path.stem for path in lock_session.store.layout.sessions_dir.glob("*.json")
            },
            list_args=list_args,
        )
        async with async_dir_lock(overarching_resource, session=lock_session):
            (overarching_resource / "parent-session.txt").write_text(
                lock_session.ref.session_id,
                encoding="utf-8",
            )

    monkeypatch.setattr(run_pipeline, "evaluation_process_handler", process_evaluation_lock_handler)
    monkeypatch.setattr(
        run_pipeline,
        "evaluation_orchestration",
        lambda _args: ([str(worker_resource)], [7]),
    )
    monkeypatch.setattr(
        run_pipeline,
        "evaluation_overarching_orchestration",
        lambda _args: (object(), object(), object()),
    )
    monkeypatch.setattr(run_pipeline, "evaluation_overarching_handler", handle_overarching)
    monkeypatch.setattr(run_pipeline, "check_options", lambda _options, _index: True)
    args = Namespace(
        stage="eval",
        max_concurrent=1,
        options_chosen=object(),
        display_progress=False,
        dry_run=False,
    )

    assert asyncio.run(run_pipeline.pipeline_handler(args, project_root=tmp_path)) == 0
    worker_payload = json.loads(
        (worker_resource / "worker-session.json").read_text(encoding="utf-8")
    )
    layout = RuntimeLayout.for_project(tmp_path)

    assert worker_payload["invocation_id"] == observed["invocation_id"]
    assert worker_payload["session_id"] != observed["session_id"]
    assert worker_payload["parent_session_id"] == observed["session_id"]
    assert worker_payload["role"] == "pipeline-eval-worker"
    assert worker_payload["run_id"] == 7
    assert observed["role"] == "pipeline-handler"
    assert observed["child_sessions"] == {observed["session_id"]}
    assert observed["list_args"] == [str(worker_resource)]
    assert observed["session"].is_closed
    assert layout.registry_mutex_path.is_file()
    assert not tuple(layout.invocations_dir.glob("*.json"))
    assert not tuple(layout.sessions_dir.glob("*.json"))
    assert not tuple(layout.resources_dir.rglob("lock.json"))
    assert not tuple(tmp_path.rglob(".runs.lock"))

def test_pipeline_evaluation_cleans_records_after_worker_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    worker_resource = tmp_path / "data" / "eval" / "failing-worker"
    monkeypatch.setattr(
        run_pipeline,
        "evaluation_process_handler",
        failing_process_evaluation_lock_handler,
    )
    monkeypatch.setattr(
        run_pipeline,
        "evaluation_orchestration",
        lambda _args: ([str(worker_resource)], [9]),
    )
    monkeypatch.setattr(run_pipeline, "check_options", lambda _options, index: index == 0)
    args = Namespace(
        stage="eval",
        max_concurrent=1,
        options_chosen=object(),
        display_progress=False,
        dry_run=False,
    )

    assert asyncio.run(run_pipeline.pipeline_handler(args, project_root=tmp_path)) == 1
    layout = RuntimeLayout.for_project(tmp_path)

    assert (worker_resource / "worker-entered.txt").read_text(encoding="utf-8") == "9"
    assert layout.registry_mutex_path.is_file()
    assert not tuple(layout.invocations_dir.glob("*.json"))
    assert not tuple(layout.sessions_dir.glob("*.json"))
    assert not tuple(layout.resources_dir.rglob("lock.json"))
    assert not tuple(tmp_path.rglob(".runs.lock"))
