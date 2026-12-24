"""Tests for overarching evaluation lock-session reuse."""

import asyncio
from argparse import ArgumentParser, Namespace
from pathlib import Path

import pytest

import env.evaluation_overarching as overarching_module
import run_pipeline
from env.misc_helpers.lock_manager import RuntimeLayout, own_lock_invocation
from env.variables import EVAL_KEYS


class FakeLogger:
    def info(self, _message: str) -> None:
        return None

def test_evaluation_overarching_reuses_session_for_both_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    write_calls = []

    async def record_write(*_args, run_type, lock_session, **_kwargs):
        write_calls.append((run_type, lock_session))
        return "evaluation.json"

    monkeypatch.setattr(
        overarching_module,
        "setup_logger",
        lambda *_args, **_kwargs: (FakeLogger(), "evaluation.log"),
    )
    monkeypatch.setattr(overarching_module, "set_logger", lambda _logger: object())
    monkeypatch.setattr(overarching_module, "reset_logger", lambda _token: None)
    monkeypatch.setattr(
        overarching_module,
        "read_evaluation_run",
        lambda *_args, **_kwargs: ({}, None),
    )
    monkeypatch.setattr(overarching_module, "aggregate_overarching", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        overarching_module,
        "aggregate_overarching_custom",
        lambda *_args, **_kwargs: {},
    )
    monkeypatch.setattr(overarching_module, "domain_evaluation", lambda _args: {})
    monkeypatch.setattr(overarching_module, "write_evaluation_run", record_write)
    args = Namespace(
        display_progress=False,
        diagnostics_dir=str(tmp_path / "diagnostics"),
        logs_dir="logs",
        domain="bank",
        data_dir=str(tmp_path),
        input_data_stage="eval",
        output_data_stage="eval_all",
        direct_output_filename="",
        verify_direct_file=False,
        new_run=True,
        evaluation_set="test",
    )
    arg_groups = (["evaluation_set"], ["new_run"], [])

    with own_lock_invocation("pipeline", project_root=tmp_path) as lock_owner:
        asyncio.run(
            overarching_module.evaluation_overarching_handler(
                args,
                arg_groups,
                ArgumentParser(),
                [],
                lock_session=lock_owner.session,
            )
        )

        assert write_calls == [
            (EVAL_KEYS.RUN_TYPE_DEV, lock_owner.session),
            (EVAL_KEYS.RUN_TYPE_EVAL, lock_owner.session),
        ]

    layout = RuntimeLayout.for_project(tmp_path)
    assert not tuple(layout.invocations_dir.glob("*.json"))
    assert not tuple(layout.sessions_dir.glob("*.json"))

def test_pipeline_passes_parent_session_to_overarching_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    observed = {}

    async def handle_overarching(*handler_args, list_args, lock_session):
        observed.update(
            handler_args=handler_args,
            list_args=list_args,
            lock_session=lock_session,
            session_open=not lock_session.is_closed,
        )

    overarching_args = object(), object(), object()
    monkeypatch.setattr(run_pipeline, "evaluation_orchestration", lambda _args: (["eval-job"], [7]))
    monkeypatch.setattr(
        run_pipeline,
        "evaluation_overarching_orchestration",
        lambda _args: overarching_args,
    )
    monkeypatch.setattr(run_pipeline, "evaluation_overarching_handler", handle_overarching)
    monkeypatch.setattr(run_pipeline, "check_options", lambda _options, index: index == 1)
    args = Namespace(
        stage="eval",
        max_concurrent=1,
        options_chosen=object(),
        display_progress=False,
        dry_run=False,
    )

    assert asyncio.run(run_pipeline.pipeline_handler(args, project_root=tmp_path)) == 0
    assert observed["handler_args"] == overarching_args
    assert observed["list_args"] == ["eval-job"]
    assert observed["session_open"] is True
    assert observed["lock_session"].is_closed
