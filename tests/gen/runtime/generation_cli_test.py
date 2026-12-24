import asyncio
import copy
import threading
from argparse import ArgumentParser, Namespace
from collections.abc import Mapping
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_generation
from env.gen_helpers.generation_diagnostics import build_generation_args_snapshot
from env.gen_helpers.generation_dry_run import (
    GenerationValidationIssue,
    GenerationValidationPlan,
)
from env.gen_helpers.generation_model_policy import (
    MODEL_REGENERATION_CAPABILITIES,
    ModelExecutionDisabled,
)
from env.gen_helpers.generation_repair import (
    GenerationRunRepairResult,
    RepairClassification,
)
from env.misc_helpers.pipeline_progress_display import ProgressReport
from env.variables import GEN_KEYS, REPLAY_EVIDENCE_SCHEMA_VERSION
from run_generation import build_auto_data_header, parse_generation_args


def test_normal_controller_and_run_reasons_use_diagnostic_issue_code_policy():
    import env.generation as generation_module
    from env.gen_helpers import generation_diagnostics

    assert (
        generation_module.DETERMINISTIC_REPAIR_ISSUE_CODES
        is generation_diagnostics.DETERMINISTIC_REPAIR_ISSUE_CODES
    )
    assert (
        run_generation._GENERATION_RUN_UNAVAILABLE_REASON
        == generation_diagnostics.GENERATION_RUN_UNAVAILABLE_REASON
    )
    assert (
        run_generation._GENERATION_RECOVERY_REQUIRED_REASON
        == generation_diagnostics.GENERATION_RECOVERY_REQUIRED_REASON
    )


@pytest.mark.asyncio
async def test_cancelled_generation_maintenance_waits_for_worker_resource_closure(
    monkeypatch: pytest.MonkeyPatch,
):
    """Cancellation retains the wrapper until its synchronous worker is safe."""
    import env.generation as generation_module
    from env.gen_helpers.generation_maintenance import run_generation_maintenance_pass

    worker_started = threading.Event()
    release_worker = threading.Event()
    resource_closed = threading.Event()

    def blocking_maintenance_body(*_args, **_kwargs):
        worker_started.set()
        try:
            if not release_worker.wait(timeout=1):
                raise AssertionError("test must explicitly release maintenance worker")
        finally:
            resource_closed.set()
        return None

    monkeypatch.setattr(
        generation_module,
        "run_generation_maintenance_pass_sync",
        blocking_maintenance_body,
    )
    task = asyncio.create_task(
        run_generation_maintenance_pass(
            Namespace(),
            ArgumentParser(),
            ([], [], []),
        )
    )
    assert await asyncio.to_thread(worker_started.wait, 1)

    try:
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        assert not resource_closed.is_set()
    finally:
        release_worker.set()
        assert await asyncio.to_thread(resource_closed.wait, 1)

    with pytest.raises(asyncio.CancelledError):
        await task
    assert resource_closed.is_set()


def _parse(extra_args: list[str]):
    return parse_generation_args(
        [
            "--openai_api_key",
            "test-key",
            *extra_args,
        ]
    )[0]


def _parse_without_default_openai(extra_args: list[str]):
    return parse_generation_args(extra_args)[0]


def _add_sequence_issue(
    plan: GenerationValidationPlan,
    scope_id: str,
    sequence_id: str,
    code: str,
    explanation: str,
) -> None:
    issue = GenerationValidationIssue(code, explanation)
    plan.sequence_results[sequence_id] = issue.render()
    plan.sequence_diagnostics[sequence_id] = issue.to_dict()
    plan.add_pending_sequence(scope_id, int(sequence_id, 16), issue.render())


def _patch_model_construction_sentinels(monkeypatch: pytest.MonkeyPatch) -> None:
    import env.generation as generation_module
    import env.generation_interactive as generation_interactive_module

    def forbidden(*_args, **_kwargs):
        raise AssertionError("model execution is disabled")

    for name in (
        "setup_generation_diagnostics",
        "build_generation_llm_handler",
        "setup_generation_cost_tracking",
        "_get_interactive_runtime_if_available",
        "async_plan_sequence_admission",
        "async_generate_task_sequence_planned",
        "async_generate_task_sequence",
    ):
        monkeypatch.setattr(generation_module, name, forbidden)
    monkeypatch.setattr(generation_interactive_module, "InteractiveEventLogger", forbidden)
    monkeypatch.setattr(generation_interactive_module, "InteractiveRuntime", forbidden)


def test_generation_type_legacy_normalizes_internal_routing_fields():
    args = _parse(["--generation_type", "legacy", "--failure_mode", "0"])

    assert args.generation_type == "legacy"
    assert args.failure_mode == 0
    assert not hasattr(args, "planning_mode")
    assert not hasattr(args, "interactive_verifier")


def test_model_execution_authorization_defaults_false_and_is_runtime_only():
    args, _parser, (encoded, hidden, _exposed), _sensitive = parse_generation_args(
        ["--openai_api_key", "test-key"]
    )

    assert args.allow_model_execution is False
    assert MODEL_REGENERATION_CAPABILITIES == frozenset({"future_aware"})
    assert "allow_model_execution" not in encoded
    assert "allow_model_execution" in hidden


def test_model_execution_authorization_can_be_explicitly_enabled():
    args = _parse(["--allow_model_execution"])

    assert args.allow_model_execution is True


def test_model_execution_disabled_direct_cli_parses_without_provider_credentials(
    monkeypatch: pytest.MonkeyPatch,
):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("disabled direct maintenance must not inspect credentials")

    monkeypatch.setattr(run_generation, "read_keys", forbidden)
    monkeypatch.setattr(run_generation, "get_model_spec", forbidden)

    args, *_ = parse_generation_args(
        [
            "--data_dir",
            "data",
            "--num_tasks_in_single_sequence",
            "1",
            "--num_sequences",
            "10",
        ]
    )

    assert args.allow_model_execution is False
    assert args.api_keys == {}


def test_authorized_model_execution_still_requires_provider_credentials():
    with pytest.raises(SystemExit):
        parse_generation_args(
            [
                "--allow_model_execution",
                "--data_dir",
                "data",
                "--num_tasks_in_single_sequence",
                "1",
                "--num_sequences",
                "10",
            ]
        )


def test_generation_type_future_aware_defaults_planner_and_critic_to_gpt_model():
    args = _parse(
        [
            "--generation_type",
            "future_aware",
            "--gpt_model",
            "gpt-5-nano",
        ]
    )

    assert args.generation_type == "future_aware"
    assert not hasattr(args, "planning_mode")
    assert not hasattr(args, "interactive_verifier")
    assert args.planner_model == "gpt-5-nano"
    assert args.critic_model == "gpt-5-nano"


def test_generation_model_is_canonical_and_gpt_model_is_compatibility_alias():
    args = _parse(["--generation_model", "claude-sonnet-4-6"])

    assert args.generation_model == "claude-sonnet-4-6"
    assert args.gpt_model == "claude-sonnet-4-6"

    args = _parse(["--gpt_model", "gpt-5-nano"])

    assert args.generation_model == "gpt-5-nano"
    assert args.gpt_model == "gpt-5-nano"


def test_non_openai_generation_model_does_not_require_openai_key():
    args = _parse_without_default_openai(
        [
            "--allow_model_execution",
            "--generation_model",
            "claude-sonnet-4-6",
            "--anthropic_api_key",
            "anthropic-test-key",
        ]
    )

    assert args.generation_model == "claude-sonnet-4-6"
    assert args.openai_api_key == "EMPTY"
    assert args.api_keys == {"ANTHROPIC_API_KEY": "anthropic-test-key"}


def test_registry_non_openai_gpt_prefixed_model_does_not_require_openai_key(monkeypatch):
    monkeypatch.setattr(
        run_generation,
        "get_model_spec",
        lambda model: SimpleNamespace(provider="fireworks") if model == "gpt-fireworks-test-model" else SimpleNamespace(provider="openai"),
    )

    args = _parse_without_default_openai(
        [
            "--allow_model_execution",
            "--generation_model",
            "gpt-fireworks-test-model",
            "--fireworks_api_key",
            "fireworks-test-key",
        ]
    )

    assert args.generation_model == "gpt-fireworks-test-model"
    assert args.openai_api_key == "EMPTY"
    assert args.api_keys == {"FIREWORKS_API_KEY": "fireworks-test-key"}


def test_provider_key_files_load_into_api_keys(monkeypatch):
    monkeypatch.setattr(
        run_generation,
        "read_keys",
        lambda _path: {
            "openai_key": "openai-loaded",
            "anthropic_key": "anthropic-loaded",
            "gemini_key": "gemini-loaded",
            "fireworks_key": "fireworks-loaded",
            "aws_access_key": "aws-access-loaded",
            "aws_secret_key": "aws-secret-loaded",
        },
    )

    args = _parse_without_default_openai(
        [
            "--allow_model_execution",
            "--generation_model",
            "claude-sonnet-4-6",
            "--openai_key_file",
            "openai_key",
            "--anthropic_key_file",
            "anthropic_key",
            "--gemini_key_file",
            "gemini_key",
            "--fireworks_key_file",
            "fireworks_key",
            "--aws_access_key_file",
            "aws_access_key",
            "--aws_secret_key_file",
            "aws_secret_key",
            "--aws_region",
            "us-west-2",
        ]
    )

    assert args.api_keys == {
        "OPENAI_API_KEY": "openai-loaded",
        "ANTHROPIC_API_KEY": "anthropic-loaded",
        "GEMINI_API_KEY": "gemini-loaded",
        "FIREWORKS_API_KEY": "fireworks-loaded",
        "BEDROCK_API_KEY": {
            "aws_access_key": "aws-access-loaded",
            "aws_secret_key": "aws-secret-loaded",
            "aws_region": "us-west-2",
        },
    }


def test_sensitive_provider_key_fields_are_hidden():
    _args, _parser, (_encoded, hidden, _exposed), sensitive = parse_generation_args(
        [
            "--openai_api_key",
            "test-key",
            "--anthropic_api_key",
            "anthropic-test-key",
        ]
    )

    assert "generation_model" in _encoded
    assert "gpt_model" not in _encoded
    assert "anthropic_api_key" in hidden
    assert "anthropic_api_key" in sensitive
    assert "api_keys" in hidden
    assert "api_keys" not in build_generation_args_snapshot(_args, hidden, sensitive)


def test_removed_generation_runtime_fields_are_hidden_for_old_run_migration():
    _encoded, hidden, _exposed = run_generation.get_generation_arg_groups()

    assert {
        "interactive_verifier",
        "planning_mode",
        "progress_event_output",
    }.issubset(hidden)


def test_key_file_is_required_only_without_direct_api_key(monkeypatch):
    args = _parse(["--generation_type", "legacy"])
    assert args.openai_api_key == "test-key"
    assert args.key_file is None

    args, *_ = parse_generation_args(["--generation_type", "legacy"])
    assert args.api_keys == {}

    with pytest.raises(SystemExit):
        parse_generation_args(
            ["--allow_model_execution", "--generation_type", "legacy"]
        )

    monkeypatch.setattr(run_generation, "read_keys", lambda _path: {"key_todsafety": "loaded-key"})
    args, *_ = parse_generation_args(
        [
            "--allow_model_execution",
            "--generation_type",
            "legacy",
            "--key_file",
            "key_todsafety",
        ]
    )
    assert args.openai_api_key == "loaded-key"


def test_dry_run_parses_without_loading_or_requiring_provider_keys(monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("dry-run must not inspect provider credentials")

    monkeypatch.setattr(run_generation, "read_keys", forbidden)
    monkeypatch.setattr(run_generation, "get_model_spec", forbidden)

    args = _parse_without_default_openai(["--dry-run"])

    assert args.dry_run is True
    assert args.display_dry_run_report is True
    assert args.api_keys == {}


def test_dry_run_report_display_can_be_disabled():
    args = _parse_without_default_openai(
        ["--dry-run", "--disable-display-dry-run-report"]
    )

    assert args.display_dry_run_report is False


def test_normal_run_preserves_credential_failure_before_planner_option_validation():
    with pytest.raises(SystemExit):
        _parse_without_default_openai(
            [
                "--allow_model_execution",
                "--generation_type",
                "legacy",
                "--planner_model",
                "gpt-5-mini",
            ]
        )


def test_dry_run_skips_credentials_but_still_validates_planner_options(monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("dry-run must not inspect provider credentials")

    monkeypatch.setattr(run_generation, "read_keys", forbidden)
    monkeypatch.setattr(run_generation, "get_model_spec", forbidden)

    with pytest.raises(ValueError, match="future_aware"):
        _parse_without_default_openai(
            ["--dry-run", "--generation_type", "legacy", "--planner_model", "gpt-5-mini"]
        )


def test_unknown_key_file_fails_at_parse_time(monkeypatch):
    monkeypatch.setattr(run_generation, "read_keys", lambda _path: {"key_todsafety": "loaded-key"})

    with pytest.raises(SystemExit):
        parse_generation_args(
            [
                "--allow_model_execution",
                "--generation_type",
                "legacy",
                "--key_file",
                "missing",
            ]
        )


@pytest.mark.asyncio
async def test_generation_type_interactive_routes_to_interactive_handler(monkeypatch):
    called = {"base": 0, "interactive": 0}

    async def _base(_args, _parser, _arg_groups, _sensitive):
        called["base"] += 1

    async def _interactive(_args, _parser, _arg_groups, _sensitive):
        called["interactive"] += 1

    monkeypatch.setattr(run_generation, "async_generation_handler", _base)
    monkeypatch.setattr(run_generation, "async_generation_handler_interactive", _interactive)

    args = _parse(["--allow_model_execution", "--generation_type", "interactive"])
    await run_generation.async_dispatch_generation_handler(args, ArgumentParser(), ([], [], []), [])

    assert not hasattr(args, "planning_mode")
    assert not hasattr(args, "interactive_verifier")
    assert called == {"base": 0, "interactive": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("report", "expected_reason"),
    [
        (
            ProgressReport(
                "Generation progress report",
                "Generation",
                {},
                ["tasks: selected_tasks.json", "task info: selected_tasks_info.json"],
                ["0: EXPANDED_DEPENDENCY_DRIFT: inspect repaired sequence"],
                "pending",
            ),
            None,
        ),
        (
            ProgressReport(
                "Generation progress report",
                "Generation",
                {},
                ["tasks: selected_tasks.json", "task info: selected_tasks_info.json"],
                ["0: USER_KNOWN_FILTER_REJECTED: scenario repair is unavailable"],
                "unavailable",
                summary_reason="REPAIR_UNAVAILABLE",
            ),
            "REPAIR_UNAVAILABLE",
        ),
    ],
)
async def test_completed_model_execution_maintenance_stops_before_all_constructors(
    monkeypatch: pytest.MonkeyPatch,
    report: ProgressReport,
    expected_reason: str | None,
):
    _patch_model_construction_sentinels(monkeypatch)

    async def forbidden_handler(*_args, **_kwargs):
        raise AssertionError("completed maintenance must not use ordinary generation")

    monkeypatch.setattr(
        run_generation, "run_generation_repair_pass", lambda *_args: report
    )
    monkeypatch.setattr(run_generation, "async_generation_handler", forbidden_handler)
    monkeypatch.setattr(
        run_generation, "async_generation_handler_interactive", forbidden_handler
    )
    args = _parse(["--generation_type", "future_aware"])

    result = await run_generation.async_dispatch_generation_handler(
        args, ArgumentParser(), ([], [], []), []
    )

    assert result is report
    assert isinstance(result, ProgressReport)
    assert result.summary_reason == expected_reason


def test_completed_missing_sequence_routes_real_controller_to_repair_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    import env.generation as generation_module

    _patch_model_construction_sentinels(monkeypatch)
    run_dir = tmp_path / "gen" / "l10-n10"
    run_dir.mkdir(parents=True)
    snapshot = SimpleNamespace(
        pair=SimpleNamespace(
            task_path=run_dir / "selected_tasks.json",
            task_info_path=run_dir / "selected_tasks_info.json",
            scope_id="scope",
        ),
        tasks_run=SimpleNamespace(document={GEN_KEYS.INFO: {"status": "completed"}}),
        tasks_info_run=SimpleNamespace(
            document={GEN_KEYS.INFO: {"status": "completed"}}
        ),
    )
    plan = GenerationValidationPlan()
    _add_sequence_issue(
        plan,
        "scope",
        "9",
        "MISSING_SEQUENCE",
        "completed run has no frozen blueprint for sequence 9",
    )
    monkeypatch.setattr(
        generation_module,
        "_load_generation_snapshot_with_recovery",
        lambda *_args, **_kwargs: snapshot,
    )
    monkeypatch.setattr(
        generation_module, "build_generation_dry_run_plan", lambda *_args: plan
    )
    args = Namespace(
        new_run=False,
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="l10-n10",
        num_sequences=10,
        domain="bank",
        display_dry_run_report=False,
    )

    report = generation_module.run_deterministic_generation_repair_pass(
        args, ArgumentParser(), (["domain", "num_sequences"], [], [])
    )

    assert report is not None
    assert report.status == "unavailable"
    assert "REPAIR_UNAVAILABLE" in (report.summary_reason or "")
    assert report.diagnostic_counts == {"MISSING_SEQUENCE": 1}
    assert any("MISSING_SEQUENCE" in line for line in report.body_lines)


@pytest.mark.asyncio
async def test_direct_interactive_handler_guards_before_runtime_construction(
    monkeypatch: pytest.MonkeyPatch,
):
    import env.generation as generation_module
    import env.generation_interactive as generation_interactive_module

    def forbidden(*_args, **_kwargs):
        raise AssertionError("interactive runtime construction crossed authorization")

    async def forbidden_generation(*_args, **_kwargs):
        raise AssertionError("interactive handler reached ordinary generation")

    monkeypatch.setattr(generation_interactive_module, "InteractiveEventLogger", forbidden)
    monkeypatch.setattr(generation_interactive_module, "InteractiveRuntime", forbidden)
    monkeypatch.setattr(generation_module, "async_generation_handler", forbidden_generation)
    args, parser, arg_groups, sensitive = parse_generation_args(
        ["--openai_api_key", "test-key", "--generation_type", "interactive"]
    )

    with pytest.raises(ModelExecutionDisabled, match="MODEL_EXECUTION_DISABLED"):
        await generation_interactive_module.async_generation_handler_interactive(
            args, parser, arg_groups, sensitive
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("run_state", "data_header", "num_sequences"),
    [
        ("running_missing_sequence_9", "l10-n10", 10),
        ("absent_selected_run", "l1-n1", 1),
    ],
)
async def test_model_execution_disabled_for_incomplete_or_absent_generation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    run_state: str,
    data_header: str,
    num_sequences: int,
):
    _patch_model_construction_sentinels(monkeypatch)

    async def forbidden_handler(*_args, **_kwargs):
        raise AssertionError(f"{run_state} must not use ordinary generation")

    monkeypatch.setattr(
        run_generation, "run_generation_repair_pass", lambda *_args: None
    )
    monkeypatch.setattr(run_generation, "async_generation_handler", forbidden_handler)
    monkeypatch.setattr(
        run_generation, "async_generation_handler_interactive", forbidden_handler
    )
    run_dir = tmp_path / "gen" / data_header
    if run_state == "running_missing_sequence_9":
        run_dir.mkdir(parents=True)
        (run_dir / "running-sentinel.json").write_text(
            '{"completed_sequences": 9, "missing_sequence": "9"}',
            encoding="utf-8",
        )
    before = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    args = _parse(
        [
            "--data_dir",
            str(tmp_path),
            "--data_header",
            data_header,
            "--manual_data_header",
            "--num_tasks_in_single_sequence",
            data_header.split("-", 1)[0][1:],
            "--num_sequences",
            str(num_sequences),
        ]
    )

    result = await run_generation.async_dispatch_generation_handler(
        args, ArgumentParser(), (["domain", "num_sequences"], [], []), []
    )

    assert isinstance(result, ProgressReport)
    assert result.status == "unavailable"
    assert result.summary_reason == (
        "MODEL_EXECUTION_DISABLED: ordinary generation requires explicit authorization"
    )
    assert result.body_lines == [result.summary_reason]
    after = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    assert after == before
    assert run_dir.exists() is (run_state == "running_missing_sequence_9")


@pytest.mark.asyncio
async def test_explicit_model_execution_authorization_reaches_fake_ordinary_handler(
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_model_construction_sentinels(monkeypatch)
    marker = object()
    calls = []

    async def fake_handler(args, parser, arg_groups, sensitive):
        calls.append((args, parser, arg_groups, sensitive))
        return marker

    monkeypatch.setattr(
        run_generation, "run_generation_repair_pass", lambda *_args: None
    )
    monkeypatch.setattr(run_generation, "async_generation_handler", fake_handler)
    args = _parse(["--allow_model_execution", "--generation_type", "legacy"])
    parser = ArgumentParser()
    arg_groups = (["domain"], [], [])
    sensitive = ["openai_api_key"]

    result = await run_generation.async_dispatch_generation_handler(
        args, parser, arg_groups, sensitive
    )

    assert result is marker
    assert calls == [(args, parser, arg_groups, sensitive)]


@pytest.mark.asyncio
async def test_authorized_future_aware_normal_pass_dispatches_targeted_regeneration_before_ordinary(
    monkeypatch: pytest.MonkeyPatch,
):
    marker = ProgressReport(
        "Generation progress report",
        "Generation",
        {},
        ["selected_tasks.json", "selected_tasks_info.json"],
        ["Task 2: PASS"],
        "complete",
    )
    calls: list[tuple[Namespace, int]] = []

    async def targeted_pass(args, parser, arg_groups, *, max_concurrent):
        del parser, arg_groups
        calls.append((args, max_concurrent))
        return marker

    async def forbidden_ordinary(*_args, **_kwargs):
        raise AssertionError("completed targeted maintenance must not continue ordinary generation")

    monkeypatch.setattr(
        run_generation,
        "run_generation_targeted_regeneration_pass",
        targeted_pass,
        raising=False,
    )
    monkeypatch.setattr(run_generation, "async_generation_handler", forbidden_ordinary)
    args = _parse(
        [
            "--allow_model_execution",
            "--generation_type",
            "future_aware",
            "--max_concurrent",
            "3",
        ]
    )

    result = await run_generation.async_dispatch_generation_handler(
        args, ArgumentParser(), ([], [], []), []
    )

    assert result is marker
    assert calls == [(args, 3)]


@pytest.mark.asyncio
async def test_dry_run_never_dispatches_targeted_regeneration(
    monkeypatch: pytest.MonkeyPatch,
):
    marker = object()

    def dry_run(*_args, **_kwargs):
        return marker

    async def forbidden_targeted(*_args, **_kwargs):
        raise AssertionError("dry-run must not enter targeted regeneration")

    monkeypatch.setattr(run_generation, "run_generation_dry_run", dry_run)
    monkeypatch.setattr(
        run_generation,
        "run_generation_targeted_regeneration_pass",
        forbidden_targeted,
        raising=False,
    )
    args = _parse(["--dry_run", "--generation_type", "future_aware"])

    result = await run_generation.async_dispatch_generation_handler(
        args, ArgumentParser(), ([], [], []), []
    )

    assert result is marker


@pytest.mark.asyncio
async def test_cancelled_targeted_normal_pass_cancels_async_work_before_worker_closes(
    monkeypatch: pytest.MonkeyPatch,
):
    import env.generation as generation_module

    started = asyncio.Event()
    cleaned = asyncio.Event()
    release = asyncio.Event()
    cancelled = False

    async def fake_batch(_rows, *, max_concurrent, operation_id, limiter):
        nonlocal cancelled
        assert max_concurrent == 1
        assert operation_id.startswith("targeted-")
        assert isinstance(limiter, asyncio.Semaphore)
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            cleaned.set()

    monkeypatch.setattr(
        generation_module,
        "run_generation_targeted_regeneration_batch",
        fake_batch,
    )
    args = Namespace(
        allow_model_execution=True,
        generation_type="future_aware",
    )
    task = asyncio.create_task(
        run_generation.run_generation_targeted_regeneration_pass(
            args,
            ArgumentParser(),
            ([], [], []),
            max_concurrent=1,
        )
    )
    await started.wait()

    task.cancel()
    asyncio.get_running_loop().call_later(0.05, release.set)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1)

    assert cancelled is True
    assert cleaned.is_set()


def test_run_generation_dispatch_uses_async_handler(monkeypatch):
    import asyncio

    called = {"base": 0, "interactive": 0}

    async def _base(_args, _parser, _arg_groups, _sensitive):
        called["base"] += 1

    async def _interactive(_args, _parser, _arg_groups, _sensitive):
        called["interactive"] += 1

    monkeypatch.setattr(run_generation, "async_generation_handler", _base)
    monkeypatch.setattr(run_generation, "async_generation_handler_interactive", _interactive)

    args, parser, arg_groups, sensitive = run_generation.parse_generation_args(
        [
            "--openai_api_key",
            "test-key",
            "--allow_model_execution",
            "--domain",
            "bank",
            "--num_sequences",
            "1",
        ]
    )

    asyncio.run(run_generation.async_dispatch_generation_handler(args, parser, arg_groups, sensitive))

    assert called == {"base": 1, "interactive": 0}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "generation_type", ["legacy", "interactive", "future_aware"]
)
async def test_actual_generation_repair_stops_before_every_model_handler(
    monkeypatch: pytest.MonkeyPatch,
    generation_type: str,
):
    report = ProgressReport(
        "Generation progress report",
        "Generation",
        {"generation_type": generation_type},
        ["tasks: selected_tasks.json", "task info: selected_tasks_info.json"],
        ["0: SEMANTIC_REPLAY_MISMATCH: inspect repaired sequence"],
        "pending",
        {"task sequences": 1},
    )
    repair_calls = []

    def repair_pass(args, parser, arg_groups):
        repair_calls.append((args, parser, arg_groups))
        return report

    async def forbidden(*_args, **_kwargs):
        raise AssertionError("inspection-gated repair must not construct a model handler")

    monkeypatch.setattr(
        run_generation,
        "run_generation_repair_pass",
        repair_pass,
        raising=False,
    )
    monkeypatch.setattr(run_generation, "async_generation_handler", forbidden)
    monkeypatch.setattr(
        run_generation, "async_generation_handler_interactive", forbidden
    )
    args = _parse(["--generation_type", generation_type])
    parser = ArgumentParser()
    arg_groups = ([], [], [])

    result = await run_generation.async_dispatch_generation_handler(
        args, parser, arg_groups, []
    )

    assert result is report
    assert repair_calls == [(args, parser, arg_groups)]


@pytest.mark.asyncio
async def test_actual_generation_unavailable_repair_preserves_full_report(
    monkeypatch: pytest.MonkeyPatch,
):
    report = ProgressReport(
        "Generation progress report",
        "Generation",
        {},
        [],
        ["REPAIR_UNAVAILABLE: authoritative metadata is unavailable"],
        "unavailable",
        summary_reason="REPAIR_UNAVAILABLE",
    )
    monkeypatch.setattr(
        run_generation, "run_generation_repair_pass", lambda *_args: report
    )
    monkeypatch.setattr(
        run_generation,
        "async_generation_handler",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("unavailable repair must not enter model generation")
        ),
    )
    args = _parse(["--generation_type", "legacy"])

    result = await run_generation.async_dispatch_generation_handler(
        args, ArgumentParser(), ([], [], []), []
    )

    assert result is report
    assert run_generation.generation_result_exit_code(result) == 1


def test_terminal_repair_unavailable_issues_stop_before_repair_context_or_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import env.generation as generation_module

    run_dir = tmp_path / "gen" / "l1-n3"
    run_dir.mkdir(parents=True)
    snapshot = SimpleNamespace(
        pair=SimpleNamespace(
            task_path=run_dir / "tasks.json",
            task_info_path=run_dir / "tasks_info.json",
            scope_id="scope",
        ),
        tasks_info_run=SimpleNamespace(
            document={GEN_KEYS.INFO: {"status": "completed"}}
        ),
    )
    plan = GenerationValidationPlan()
    terminal_codes = [
        "DEPENDENCY_GROUP_INCOMPATIBLE",
        "SEQUENCE_STATE_FILTER_REJECTED",
    ]
    for sequence_index, code in enumerate(terminal_codes):
        _add_sequence_issue(
            plan,
            "scope",
            f"{sequence_index:X}",
            code,
            "terminal diagnostic must be preserved",
        )
    original_results = copy.deepcopy(plan.sequence_results)

    def forbidden(*_args, **_kwargs):
        raise AssertionError(
            "terminal repair-unavailable issues must not construct repair or model context"
        )

    monkeypatch.setattr(
        generation_module,
        "_load_generation_snapshot_with_recovery",
        lambda *_args, **_kwargs: snapshot,
    )
    monkeypatch.setattr(
        generation_module, "build_generation_dry_run_plan", lambda *_args: plan
    )
    monkeypatch.setattr(
        generation_module, "_repair_generation_pair_snapshot", forbidden
    )
    monkeypatch.setattr(generation_module, "build_generation_llm_handler", forbidden)
    args = Namespace(
        new_run=False,
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="l1-n3",
        num_sequences=3,
        domain="bank",
        display_dry_run_report=False,
    )

    report = generation_module.run_deterministic_generation_repair_pass(
        args, ArgumentParser(), (["domain", "num_sequences"], [], [])
    )

    assert report is not None
    assert report.status == "unavailable"
    assert run_generation.generation_result_exit_code(report) == 1
    assert plan.sequence_results == original_results
    assert report.diagnostic_counts == {code: 1 for code in terminal_codes}
    assert any(
        "Run: FAIL — REGENERATION_UNAVAILABLE" in line
        for line in report.body_lines
    )
    assert all(any(code in line for line in report.body_lines) for code in terminal_codes)
    assert sum(
        "terminal diagnostic must be preserved" in line for line in report.body_lines
    ) == len(terminal_codes)


@pytest.mark.parametrize(
    "terminal_code",
    [
        "DEPENDENCY_GROUP_INCOMPATIBLE",
        "SEQUENCE_STATE_FILTER_REJECTED",
    ],
)
def test_mixed_deterministic_and_terminal_repair_unavailable_preserves_diagnostic(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, terminal_code: str
):
    import env.generation as generation_module

    run_dir = tmp_path / "gen" / "l1-n2"
    run_dir.mkdir(parents=True)
    source_tasks = {
        "0": {"version": "old"},
        "1": {"version": "terminal-preserved"},
    }
    source_tasks_info = {
        "0": {"version": "old-info"},
        "1": {"version": "terminal-info-preserved"},
    }
    snapshot = SimpleNamespace(
        pair=SimpleNamespace(
            task_path=run_dir / "tasks.json",
            task_info_path=run_dir / "tasks_info.json",
            scope_id="scope",
        ),
        tasks_run=SimpleNamespace(
            document={
                GEN_KEYS.INFO: {"status": "completed"},
                GEN_KEYS.TASKS: source_tasks,
            }
        ),
        tasks_info_run=SimpleNamespace(
            document={
                GEN_KEYS.INFO: {"status": "completed"},
                GEN_KEYS.TASKS_INFO: source_tasks_info,
            }
        ),
    )
    source_plan = GenerationValidationPlan()
    _add_sequence_issue(
        source_plan,
        "scope",
        "0",
        "TASK_INFO_DRIFT",
        "deterministic metadata drift",
    )
    exact_terminal_result = (
        f"{terminal_code}: exact terminal diagnostic must remain visible"
    )
    _add_sequence_issue(
        source_plan,
        "scope",
        "1",
        terminal_code,
        "exact terminal diagnostic must remain visible",
    )
    repaired_tasks = copy.deepcopy(source_tasks)
    repaired_tasks_info = copy.deepcopy(source_tasks_info)
    repaired_tasks["0"] = {"version": "repaired"}
    repaired_tasks_info["0"] = {"version": "repaired-info"}
    repaired = GenerationRunRepairResult(
        tasks=repaired_tasks,
        tasks_info=repaired_tasks_info,
        classifications={
            "0": RepairClassification.REPAIRED,
            "1": RepairClassification.REPAIR_UNAVAILABLE,
        },
        post_repair_issues={},
    )
    candidate_plan = GenerationValidationPlan()
    candidate_plan.sequence_results = {
        "0": "PASS",
        "1": exact_terminal_result,
    }
    candidate_plan.sequence_diagnostics = {
        "1": GenerationValidationIssue(
            terminal_code,
            "exact terminal diagnostic must remain visible",
        ).to_dict()
    }
    candidate_plan.add_pending_sequence(
        "scope", 1, exact_terminal_result
    )
    plans = iter(
        (
            source_plan,
            candidate_plan,
            copy.deepcopy(candidate_plan),
            copy.deepcopy(candidate_plan),
            copy.deepcopy(candidate_plan),
        )
    )
    candidate_view = SimpleNamespace(scope_id="scope")

    def forbidden_model(*_args, **_kwargs):
        raise AssertionError("mixed deterministic repair must not construct a model")

    def persist_candidate(
        _snapshot,
        tasks,
        tasks_info,
        *,
        repair_outcome,
        complete_validator,
        precommit_decision,
    ):
        assert tasks["1"] == source_tasks["1"]
        assert tasks_info["1"] == source_tasks_info["1"]
        assert precommit_decision.accepted is True
        return candidate_plan

    monkeypatch.setattr(
        generation_module,
        "_load_generation_snapshot_with_recovery",
        lambda *_args, **_kwargs: snapshot,
    )
    monkeypatch.setattr(
        generation_module,
        "build_generation_dry_run_plan",
        lambda *_args: next(plans),
    )
    monkeypatch.setattr(
        generation_module,
        "_repair_generation_pair_snapshot",
        lambda *_args, **_kwargs: repaired,
    )
    monkeypatch.setattr(
        generation_module,
        "build_repaired_generation_pair_view",
        lambda *_args, **_kwargs: candidate_view,
    )
    monkeypatch.setattr(
        generation_module,
        "generation_pair_snapshot_from_committed_view",
        lambda _view: SimpleNamespace(),
    )
    monkeypatch.setattr(
        generation_module,
        "evaluate_repaired_generation_pair",
        lambda **kwargs: SimpleNamespace(
            accepted=True,
            artifact=kwargs["candidate_plan"],
            reason=None,
        ),
    )
    monkeypatch.setattr(
        generation_module,
        "persist_repaired_generation_pair_snapshot",
        persist_candidate,
    )
    monkeypatch.setattr(
        generation_module, "build_generation_llm_handler", forbidden_model
    )
    args = Namespace(
        new_run=False,
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="l1-n2",
        num_sequences=2,
        domain="bank",
        display_dry_run_report=False,
    )

    report = generation_module.run_deterministic_generation_repair_pass(
        args, ArgumentParser(), (["domain", "num_sequences"], [], [])
    )

    assert report is not None
    assert report.status == "unavailable"
    assert run_generation.generation_result_exit_code(report) == 1
    assert candidate_plan.sequence_results["1"] == exact_terminal_result
    expected_disposition = (
        "REGENERATION_UNAVAILABLE"
        if terminal_code == "SEQUENCE_STATE_FILTER_REJECTED"
        else "REPAIR_UNAVAILABLE"
    )
    assert any(
        f"Run: FAIL — {expected_disposition}" in line
        for line in report.body_lines
    )
    assert any(terminal_code in line for line in report.body_lines)
    assert any(
        "exact terminal diagnostic must remain visible" in line
        for line in report.body_lines
    )


def test_actual_generation_pass_repairs_persists_and_returns_reinspection_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    import env.generation as generation_module

    run_dir = tmp_path / "gen" / "l1-n1"
    run_dir.mkdir(parents=True)
    task_path = run_dir / "selected_tasks.json"
    task_info_path = run_dir / "selected_tasks_info.json"
    original_tasks = {"0": {"version": "old"}}
    original_tasks_info = {"0": {"version": "old-info"}}
    snapshot = SimpleNamespace(
        pair=SimpleNamespace(
            task_path=task_path,
            task_info_path=task_info_path,
            scope_id="selected-scope",
        ),
        tasks_run=SimpleNamespace(
            document={
                GEN_KEYS.ARGS: {"domain": "bank"},
                GEN_KEYS.INFO: {
                    GEN_KEYS.RUN_TYPE: GEN_KEYS.RUN_TYPE_TASKS,
                    "status": "completed",
                    "tasks-wrapper-sentinel": "preserve",
                },
                GEN_KEYS.TASKS: original_tasks,
            }
        ),
        tasks_info_run=SimpleNamespace(
            document={
                GEN_KEYS.ARGS: {"domain": "bank"},
                GEN_KEYS.INFO: {
                    GEN_KEYS.RUN_TYPE: GEN_KEYS.RUN_TYPE_TASKS_INFO,
                    "status": "completed",
                    "info-wrapper-sentinel": "preserve",
                },
                GEN_KEYS.TASKS_INFO: original_tasks_info,
            }
        ),
    )
    repaired_tasks = {"0": {"version": "repaired"}}
    repaired_tasks_info = {"0": {"version": "repaired-info"}}
    repaired = GenerationRunRepairResult(
        repaired_tasks,
        repaired_tasks_info,
        {"0": RepairClassification.REPAIRED},
        {"0": "SEMANTIC_REPLAY_MISMATCH"},
    )
    before = GenerationValidationPlan()
    _add_sequence_issue(
        before,
        "selected-scope",
        "0",
        "EXPANDED_DEPENDENCY_DRIFT",
        "dependency expansion changed",
    )
    after = GenerationValidationPlan()
    _add_sequence_issue(
        after,
        "selected-scope",
        "0",
        "SEMANTIC_REPLAY_MISMATCH",
        "inspect the repaired sequence",
    )
    candidate_view = SimpleNamespace(scope_id="selected-scope")
    candidate_snapshot = SimpleNamespace(pair=snapshot.pair)
    snapshots = iter([snapshot, snapshot])
    plans = iter([before, after, after, after, after])
    persisted = []

    monkeypatch.setattr(
        generation_module,
        "load_generation_run_pair_snapshot",
        lambda *_args: next(snapshots),
        raising=False,
    )
    monkeypatch.setattr(
        generation_module,
        "build_generation_dry_run_plan",
        lambda *_args: next(plans),
        raising=False,
    )
    monkeypatch.setattr(
        generation_module,
        "_repair_generation_pair_snapshot",
        lambda *_args, **_kwargs: repaired,
        raising=False,
    )
    monkeypatch.setattr(
        generation_module,
        "build_repaired_generation_pair_view",
        lambda *_args, **_kwargs: candidate_view,
        raising=False,
    )
    monkeypatch.setattr(
        generation_module,
        "generation_pair_snapshot_from_committed_view",
        lambda view: candidate_snapshot if view is candidate_view else None,
        raising=False,
    )
    monkeypatch.setattr(
        generation_module,
        "evaluate_repaired_generation_pair",
        lambda **kwargs: SimpleNamespace(
            accepted=True,
            artifact=kwargs["candidate_plan"],
            reason=None,
        ),
        raising=False,
    )

    def persist_with_validation(
        selected_snapshot,
        tasks,
        tasks_info,
        *,
        repair_outcome,
        complete_validator,
        precommit_decision,
    ):
        persisted.append(
            (selected_snapshot, tasks, tasks_info, repair_outcome)
        )
        assert precommit_decision.artifact is after
        return complete_validator(candidate_view).artifact

    monkeypatch.setattr(
        generation_module,
        "persist_repaired_generation_pair_snapshot",
        persist_with_validation,
        raising=False,
    )
    args = Namespace(
        new_run=False,
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="l1-n1",
        num_sequences=1,
        domain="bank",
    )

    report = generation_module.run_deterministic_generation_repair_pass(
        args, ArgumentParser(), (["domain", "num_sequences"], [], [])
    )

    assert persisted == [
        (
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            {
                GEN_KEYS.SCHEMA_VERSION: 1,
                GEN_KEYS.OVERALL_STATUS: "mixed",
                GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION: {
                    RepairClassification.REPAIRED.value: ["0"],
                    RepairClassification.REPAIR_UNAVAILABLE.value: [],
                    RepairClassification.UNSATISFIABLE_BLUEPRINT.value: [],
                    RepairClassification.REGENERATION_REQUIRED.value: [],
                    RepairClassification.UNCHANGED.value: [],
                },
                GEN_KEYS.POST_REPAIR_ISSUE_CODES: {
                    "0": "SEMANTIC_REPLAY_MISMATCH"
                },
            },
        )
    ]
    assert report is not None
    assert report.status == "pending"
    assert any("SEMANTIC_REPLAY_MISMATCH" in line for line in report.body_lines)


@pytest.mark.parametrize(
    ("call_kwargs", "expected_sequence_ids"),
    [
        ({}, frozenset()),
        (
            {
                "accepted_historical_original_drift_sequence_ids": frozenset(
                    {"accepted-sequence"}
                )
            },
            frozenset({"accepted-sequence"}),
        ),
    ],
)
def test_actual_generation_pass_propagates_explicit_historical_authority(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    call_kwargs,
    expected_sequence_ids,
):
    import env.generation as generation_module

    run_dir = tmp_path / "gen" / "l1-n1"
    run_dir.mkdir(parents=True)
    snapshot = SimpleNamespace(
        pair=SimpleNamespace(
            task_path=run_dir / "tasks.json",
            task_info_path=run_dir / "tasks_info.json",
            scope_id="scope",
        ),
        tasks_run=SimpleNamespace(
            document={
                GEN_KEYS.INFO: {"status": "completed"},
                GEN_KEYS.TASKS: {},
            }
        ),
        tasks_info_run=SimpleNamespace(
            document={
                GEN_KEYS.INFO: {"status": "completed"},
                GEN_KEYS.TASKS_INFO: {},
            }
        ),
    )
    plan = GenerationValidationPlan()
    _add_sequence_issue(
        plan,
        "scope",
        "0",
        "ORIGINAL_DEPENDENCY_DRIFT",
        "dependency source changed",
    )
    repaired = GenerationRunRepairResult(
        {},
        {},
        {"0": RepairClassification.REPAIR_UNAVAILABLE},
        {},
    )
    propagated = []
    propagated_domains = []

    monkeypatch.setattr(
        generation_module,
        "load_generation_run_pair_snapshot",
        lambda *_args: snapshot,
    )
    monkeypatch.setattr(
        generation_module,
        "build_generation_dry_run_plan",
        lambda *_args: plan,
    )

    monkeypatch.setattr(
        generation_module,
        "gather_domain_assistant_info",
        lambda _domain: ({}, {}, {}, {}, {}, {}),
    )
    monkeypatch.setattr(
        generation_module,
        "gather_dependency_original_permutations",
        lambda *_args: {},
    )
    monkeypatch.setattr(
        generation_module,
        "_build_validation_context",
        lambda _args: SimpleNamespace(action_parameters={}),
    )

    def capture_authority(**kwargs):
        propagated.append(
            kwargs["accepted_historical_original_drift_sequence_ids"]
        )
        propagated_domains.append(kwargs["original_drift_migration_domain"])
        return repaired

    monkeypatch.setattr(
        generation_module,
        "repair_generation_run",
        capture_authority,
    )
    args = Namespace(
        new_run=False,
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="l1-n1",
        num_sequences=1,
        domain="bank",
        dependency_option=0,
        display_dry_run_report=False,
    )

    generation_module.run_deterministic_generation_repair_pass(
        args,
        ArgumentParser(),
        (["domain", "num_sequences"], [], []),
        **call_kwargs,
    )

    assert propagated == [expected_sequence_ids]
    assert propagated_domains == ["bank"]


def test_post_migration_controller_reconciles_candidate_diagnostics_independently_of_replay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import env.generation as generation_module

    run_dir = tmp_path / "gen" / "l1-n10"
    run_dir.mkdir(parents=True)
    sequence_ids = [f"{index:X}" for index in range(10)]
    source_tasks = {sequence_id: {"version": "old"} for sequence_id in sequence_ids}
    source_info = {
        sequence_id: {"version": "old-info"} for sequence_id in sequence_ids
    }
    repaired_tasks = {
        sequence_id: {"version": "repaired"} for sequence_id in sequence_ids
    }
    snapshot = SimpleNamespace(
        pair=SimpleNamespace(
            task_path=run_dir / "abcd_1_10_tasks.json",
            task_info_path=run_dir / "abcd_1_10_tasks_info.json",
            scope_id="abcd-l1-n10",
        ),
        tasks_run=SimpleNamespace(
            document={GEN_KEYS.INFO: {"status": "completed"}, GEN_KEYS.TASKS: source_tasks}
        ),
        tasks_info_run=SimpleNamespace(
            document={GEN_KEYS.INFO: {"status": "completed"}, GEN_KEYS.TASKS_INFO: source_info}
        ),
    )
    source_plan = GenerationValidationPlan()
    source_plan.sequence_results = {
        sequence_id: "TASK_INFO_DRIFT: historical dependency migration required"
        for sequence_id in sequence_ids
    }
    candidate_plan = GenerationValidationPlan()
    candidate_plan.sequence_results = {sequence_id: "PASS" for sequence_id in sequence_ids}
    _add_sequence_issue(
        candidate_plan,
        "abcd-l1-n10",
        "0",
        "SEQUENCE_STATE_FILTER_REJECTED",
        "exact progressive state-filter rejection",
    )
    _add_sequence_issue(
        candidate_plan,
        "abcd-l1-n10",
        "2",
        "SEMANTIC_REPLAY_MISMATCH",
        "exact semantic replay issue",
    )
    repaired = GenerationRunRepairResult(
        tasks=repaired_tasks,
        tasks_info=copy.deepcopy(source_info),
        classifications={
            sequence_id: RepairClassification.REPAIRED for sequence_id in sequence_ids
        },
        # Callback evidence is provisional and must not veto the candidate plan.
        post_repair_issues={"0": "SEMANTIC_REPLAY_ERROR"},
    )
    candidate_view = SimpleNamespace(scope_id="abcd-l1-n10")
    candidate_snapshot = SimpleNamespace(pair=snapshot.pair)
    plan_calls = 0
    persisted = []

    monkeypatch.setattr(
        generation_module,
        "_load_generation_snapshot_with_recovery",
        lambda *_args, **_kwargs: snapshot,
    )

    def build_plan(*_args):
        nonlocal plan_calls
        plan_calls += 1
        return source_plan if plan_calls == 1 else candidate_plan

    monkeypatch.setattr(generation_module, "build_generation_dry_run_plan", build_plan)
    monkeypatch.setattr(
        generation_module, "_repair_generation_pair_snapshot", lambda *_args, **_kwargs: repaired
    )
    monkeypatch.setattr(
        generation_module,
        "build_repaired_generation_pair_view",
        lambda *_args, **_kwargs: candidate_view,
    )
    monkeypatch.setattr(
        generation_module,
        "generation_pair_snapshot_from_committed_view",
        lambda _view: candidate_snapshot,
    )

    expected_issues = {
        "0": "SEQUENCE_STATE_FILTER_REJECTED",
        "2": "SEMANTIC_REPLAY_MISMATCH",
    }

    def evaluate(**kwargs):
        accepted = (
            kwargs["repair_result"].post_repair_issues == expected_issues
            and kwargs["expected_repair_outcome"][GEN_KEYS.POST_REPAIR_ISSUE_CODES]
            == expected_issues
        )
        return SimpleNamespace(
            accepted=accepted,
            artifact=kwargs["candidate_plan"],
            reason=None if accepted else "candidate diagnostics were not reconciled",
        )

    monkeypatch.setattr(generation_module, "evaluate_repaired_generation_pair", evaluate)

    def persist(
        _snapshot,
        _tasks,
        _tasks_info,
        *,
        repair_outcome,
        complete_validator,
        precommit_decision,
    ):
        persisted.append(copy.deepcopy(repair_outcome))
        assert precommit_decision.accepted is True
        return complete_validator(candidate_view).artifact

    monkeypatch.setattr(
        generation_module, "persist_repaired_generation_pair_snapshot", persist
    )
    args = Namespace(
        new_run=False,
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="l1-n10",
        num_sequences=10,
        domain="abcd",
        display_dry_run_report=False,
    )

    report = generation_module.run_deterministic_generation_repair_pass(
        args, ArgumentParser(), (["domain", "num_sequences"], [], [])
    )

    assert report is not None
    assert persisted[0][GEN_KEYS.POST_REPAIR_ISSUE_CODES] == expected_issues
    assert candidate_plan.sequence_results == {
        "0": "SEQUENCE_STATE_FILTER_REJECTED: exact progressive state-filter rejection",
        "1": "PASS",
        "2": "SEMANTIC_REPLAY_MISMATCH: exact semantic replay issue",
        "3": "PASS",
        "4": "PASS",
        "5": "PASS",
        "6": "PASS",
        "7": "PASS",
        "8": "PASS",
        "9": "PASS",
    }


def test_terminal_second_pass_preserves_early_termination_unreached_metadata_and_builds_no_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import env.generation as generation_module

    run_dir = tmp_path / "gen" / "l1-n10"
    run_dir.mkdir(parents=True)
    repair_outcome = {
        GEN_KEYS.SCHEMA_VERSION: 1,
        GEN_KEYS.OVERALL_STATUS: "mixed",
        GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION: {
            RepairClassification.REPAIRED.value: ["0"],
            RepairClassification.REPAIR_UNAVAILABLE.value: [],
            RepairClassification.UNSATISFIABLE_BLUEPRINT.value: [],
            RepairClassification.REGENERATION_REQUIRED.value: [],
            RepairClassification.UNCHANGED.value: [],
        },
        GEN_KEYS.POST_REPAIR_ISSUE_CODES: {"0": "SEQUENCE_STATE_FILTER_REJECTED"},
    }
    tasks_document = {
        GEN_KEYS.INFO: {"status": "completed", GEN_KEYS.REPAIR_OUTCOME: repair_outcome},
        GEN_KEYS.TASKS: {"0": {"version": "repaired"}},
    }
    info_document = {
        GEN_KEYS.INFO: {"status": "completed", GEN_KEYS.REPAIR_OUTCOME: repair_outcome},
        GEN_KEYS.TASKS_INFO: {
            "0": {
                GEN_KEYS.VERIFICATION_RESULTS_LIST: [
                    "no issue",
                    {
                        GEN_KEYS.REPLAY_UNREACHED: {
                            GEN_KEYS.TERMINAL_STEP_INDEX: 0,
                            GEN_KEYS.TERMINAL_ISSUE_CODE: "SEQUENCE_STATE_FILTER_REJECTED",
                        }
                    },
                ]
            }
        },
    }
    snapshot = SimpleNamespace(
        pair=SimpleNamespace(
            task_path=run_dir / "abcd_1_10_tasks.json",
            task_info_path=run_dir / "abcd_1_10_tasks_info.json",
            scope_id="abcd-l1-n10",
        ),
        tasks_run=SimpleNamespace(document=tasks_document),
        tasks_info_run=SimpleNamespace(document=info_document),
    )
    plan = GenerationValidationPlan()
    _add_sequence_issue(
        plan,
        "abcd-l1-n10",
        "0",
        "SEQUENCE_STATE_FILTER_REJECTED",
        "exact progressive state-filter rejection remains",
    )
    before_tasks = copy.deepcopy(tasks_document)
    before_info = copy.deepcopy(info_document)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("terminal second pass must not repair, persist, or build a model")

    monkeypatch.setattr(
        generation_module,
        "_load_generation_snapshot_with_recovery",
        lambda *_args, **_kwargs: snapshot,
    )
    monkeypatch.setattr(generation_module, "build_generation_dry_run_plan", lambda *_args: plan)
    monkeypatch.setattr(generation_module, "_repair_generation_pair_snapshot", forbidden)
    monkeypatch.setattr(generation_module, "persist_repaired_generation_pair_snapshot", forbidden)
    monkeypatch.setattr(generation_module, "build_generation_llm_handler", forbidden)
    args = Namespace(
        new_run=False,
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="l1-n10",
        num_sequences=10,
        domain="abcd",
        display_dry_run_report=False,
    )

    report = generation_module.run_deterministic_generation_repair_pass(
        args, ArgumentParser(), (["domain", "num_sequences"], [], [])
    )

    assert report is not None
    assert report.status == "unavailable"
    assert any(
        "Run: FAIL — REGENERATION_UNAVAILABLE" in line
        for line in report.body_lines
    )
    assert tasks_document == before_tasks
    assert info_document == before_info


def test_repaired_snapshot_persistence_preserves_both_wrapper_metadata_maps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    from env.gen_helpers import generation_persistence as persistence_module

    run_dir = tmp_path / "gen" / "l1-n1"
    run_dir.mkdir(parents=True)
    task_path = run_dir / "selected_tasks.json"
    task_info_path = run_dir / "selected_tasks_info.json"
    tasks_document = {
        GEN_KEYS.ARGS: {"domain": "bank"},
        GEN_KEYS.INFO: {
            GEN_KEYS.RUN_TYPE: GEN_KEYS.RUN_TYPE_TASKS,
            "tasks-wrapper-sentinel": "preserve",
        },
        GEN_KEYS.TASKS: {"0": {"version": "old"}},
    }
    tasks_info_document = {
        GEN_KEYS.ARGS: {"domain": "bank"},
        GEN_KEYS.INFO: {
            GEN_KEYS.RUN_TYPE: GEN_KEYS.RUN_TYPE_TASKS_INFO,
            "info-wrapper-sentinel": "preserve",
        },
        GEN_KEYS.TASKS_INFO: {"0": {"version": "old-info"}},
    }
    task_path.write_text(json.dumps(tasks_document), encoding="utf-8")
    task_info_path.write_text(json.dumps(tasks_info_document), encoding="utf-8")
    identity = SimpleNamespace(digest="digest", canonical_json="{}")
    entry = SimpleNamespace(
        identity=identity,
        tasks_filename=task_path.name,
        tasks_info_filename=task_info_path.name,
    )
    snapshot = SimpleNamespace(
        pair=SimpleNamespace(
            task_path=task_path,
            task_info_path=task_info_path,
            scope_id="selected-scope",
        ),
        tasks_run=SimpleNamespace(document=tasks_document, args={"domain": "bank"}),
        tasks_info_run=SimpleNamespace(
            document=tasks_info_document, args={"domain": "bank"}
        ),
    )
    captured = {}
    repair_outcome = {
        GEN_KEYS.SCHEMA_VERSION: 1,
        GEN_KEYS.OVERALL_STATUS: "complete",
        GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION: {
            RepairClassification.REPAIRED.value: ["0"],
            RepairClassification.REPAIR_UNAVAILABLE.value: [],
            RepairClassification.UNSATISFIABLE_BLUEPRINT.value: [],
            RepairClassification.REGENERATION_REQUIRED.value: [],
            RepairClassification.UNCHANGED.value: [],
        },
        GEN_KEYS.POST_REPAIR_ISSUE_CODES: {},
    }

    monkeypatch.setattr(
        persistence_module,
        "build_generation_run_identity_key",
        lambda _args: identity,
    )
    monkeypatch.setattr(
        persistence_module,
        "read_generation_run_index",
        lambda _run_dir, *, require_files: (
            [entry] if require_files is False else []
        ),
    )
    monkeypatch.setattr(
        persistence_module,
        "generation_run_index_bytes",
        lambda _run_dir, _entries, require_files: b"index",
    )
    monkeypatch.setattr(
        persistence_module,
        "_persist_pair_transaction_locked",
        lambda **kwargs: (captured.update(kwargs), object())[1],
    )

    accepted_plan = GenerationValidationPlan()
    accepted_plan.sequence_results["0"] = "PASS"
    accepted_decision = persistence_module.CompleteValidationDecision(
        True, accepted_plan
    )

    persistence_module.persist_repaired_generation_pair_snapshot(
        snapshot,
        {"0": {"version": "repaired"}},
        {"0": {"version": "repaired-info"}},
        repair_outcome=repair_outcome,
        complete_validator=lambda _view: accepted_decision,
        precommit_decision=accepted_decision,
    )

    persisted_tasks = json.loads(captured["tasks_bytes"])
    persisted_info = json.loads(captured["tasks_info_bytes"])
    assert persisted_tasks[GEN_KEYS.INFO] == {
        **tasks_document[GEN_KEYS.INFO],
        GEN_KEYS.REPAIR_OUTCOME: repair_outcome,
    }
    assert persisted_info[GEN_KEYS.INFO] == {
        **tasks_info_document[GEN_KEYS.INFO],
        GEN_KEYS.REPAIR_OUTCOME: repair_outcome,
    }
    assert (
        persisted_tasks[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME]
        == persisted_info[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME]
    )
    assert persisted_tasks[GEN_KEYS.ARGS] == tasks_document[GEN_KEYS.ARGS]
    assert persisted_info[GEN_KEYS.ARGS] == tasks_info_document[GEN_KEYS.ARGS]
    assert persisted_tasks[GEN_KEYS.TASKS] == {
        "0": {"version": "repaired"}
    }
    assert persisted_info[GEN_KEYS.TASKS_INFO] == {
        "0": {"version": "repaired-info"}
    }


def test_actual_generation_pass_continues_only_absent_or_validated_incomplete_runs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    import env.generation as generation_module

    args = Namespace(
        new_run=False,
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="l1-n1",
        num_sequences=1,
        domain="bank",
    )
    parser = ArgumentParser()
    arg_groups = (["domain", "num_sequences"], [], [])

    assert (
        generation_module.run_deterministic_generation_repair_pass(
            args, parser, arg_groups
        )
        is None
    )

    run_dir = tmp_path / "gen" / "l1-n1"
    run_dir.mkdir(parents=True)
    snapshot = SimpleNamespace(
        pair=SimpleNamespace(
            task_path=run_dir / "tasks.json",
            task_info_path=run_dir / "tasks_info.json",
            scope_id="scope",
        ),
        tasks_run=SimpleNamespace(document={GEN_KEYS.INFO: {"status": "running"}}),
        tasks_info_run=SimpleNamespace(
            document={GEN_KEYS.INFO: {"status": "running"}}
        ),
    )
    incomplete = GenerationValidationPlan()
    incomplete.sequence_results["0"] = "MISSING_SEQUENCE: expected sequence is absent"
    incomplete.add_pending_sequence("scope", 0, incomplete.sequence_results["0"])
    monkeypatch.setattr(
        generation_module,
        "load_generation_run_pair_snapshot",
        lambda *_args: snapshot,
    )
    monkeypatch.setattr(
        generation_module,
        "build_generation_dry_run_plan",
        lambda *_args: incomplete,
    )

    assert (
        generation_module.run_deterministic_generation_repair_pass(
            args, parser, arg_groups
        )
        is None
    )


def test_actual_generation_pass_reports_corrupt_index_without_model_fallthrough(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    import env.generation as generation_module

    (tmp_path / "gen" / "l1-n1").mkdir(parents=True)
    monkeypatch.setattr(
        generation_module,
        "load_generation_run_pair_snapshot",
        lambda *_args: (_ for _ in ()).throw(ValueError("corrupt index")),
    )
    args = Namespace(
        new_run=False,
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="l1-n1",
        num_sequences=1,
        domain="bank",
        display_dry_run_report=False,
    )

    report = generation_module.run_deterministic_generation_repair_pass(
        args, ArgumentParser(), (["domain", "num_sequences"], [], [])
    )

    assert report is not None
    assert report.status == "unavailable"


def test_actual_generation_pass_recovers_before_snapshot_loading(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    import env.generation as generation_module

    run_dir = tmp_path / "gen" / "l1-n1"
    run_dir.mkdir(parents=True)
    calls = []
    snapshot = SimpleNamespace(
        pair=SimpleNamespace(
            task_path=run_dir / "tasks.json",
            task_info_path=run_dir / "tasks_info.json",
            scope_id="scope",
        ),
        tasks_run=SimpleNamespace(document={GEN_KEYS.INFO: {"status": "completed"}}),
        tasks_info_run=SimpleNamespace(
            document={GEN_KEYS.INFO: {"status": "completed"}}
        ),
    )
    plan = GenerationValidationPlan()
    plan.sequence_results["0"] = "PASS"
    monkeypatch.setattr(
        generation_module,
        "recover_generation_pair_transaction",
        lambda path: calls.append(("recover", Path(path))),
        raising=False,
    )
    monkeypatch.setattr(
        generation_module,
        "load_generation_run_pair_snapshot",
        lambda *_args: calls.append(("load", run_dir)) or snapshot,
    )
    monkeypatch.setattr(
        generation_module,
        "build_generation_dry_run_plan",
        lambda *_args: plan,
    )
    args = Namespace(
        new_run=False,
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="l1-n1",
        num_sequences=1,
        domain="bank",
        display_dry_run_report=False,
    )

    generation_module.run_deterministic_generation_repair_pass(
        args, ArgumentParser(), (["domain", "num_sequences"], [], [])
    )

    assert calls == [("recover", run_dir), ("load", run_dir)]


def test_actual_generation_pass_retries_recovery_when_manifest_wins_read_race(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    import env.generation as generation_module

    class SimulatedRecoveryRequired(RuntimeError):
        pass

    run_dir = tmp_path / "gen" / "l1-n1"
    run_dir.mkdir(parents=True)
    calls = []
    snapshot = SimpleNamespace(
        pair=SimpleNamespace(
            task_path=run_dir / "tasks.json",
            task_info_path=run_dir / "tasks_info.json",
            scope_id="scope",
        ),
        tasks_run=SimpleNamespace(document={GEN_KEYS.INFO: {"status": "completed"}}),
        tasks_info_run=SimpleNamespace(
            document={GEN_KEYS.INFO: {"status": "completed"}}
        ),
    )
    plan = GenerationValidationPlan()
    plan.sequence_results["0"] = "PASS"
    loads = iter([SimulatedRecoveryRequired("race"), snapshot])
    monkeypatch.setattr(
        generation_module,
        "GenerationRecoveryRequired",
        SimulatedRecoveryRequired,
    )
    monkeypatch.setattr(
        generation_module,
        "recover_generation_pair_transaction",
        lambda path: calls.append(("recover", Path(path))),
    )

    def load(*_args):
        calls.append(("load", run_dir))
        result = next(loads)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(generation_module, "load_generation_run_pair_snapshot", load)
    monkeypatch.setattr(
        generation_module,
        "build_generation_dry_run_plan",
        lambda *_args: plan,
    )
    args = Namespace(
        new_run=False,
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="l1-n1",
        num_sequences=1,
        domain="bank",
        display_dry_run_report=False,
    )

    generation_module.run_deterministic_generation_repair_pass(
        args, ArgumentParser(), (["domain", "num_sequences"], [], [])
    )

    assert calls == [
        ("recover", run_dir),
        ("load", run_dir),
        ("recover", run_dir),
        ("load", run_dir),
    ]


def test_run_level_issue_stops_before_deterministic_sequence_repair(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    import env.generation as generation_module

    run_dir = tmp_path / "gen" / "l1-n1"
    run_dir.mkdir(parents=True)
    snapshot = SimpleNamespace(
        pair=SimpleNamespace(
            task_path=run_dir / "tasks.json",
            task_info_path=run_dir / "tasks_info.json",
            scope_id="scope",
        ),
        tasks_run=SimpleNamespace(document={GEN_KEYS.INFO: {"status": "completed"}}),
        tasks_info_run=SimpleNamespace(
            document={GEN_KEYS.INFO: {"status": "completed"}}
        ),
    )
    plan = GenerationValidationPlan()
    plan.run_issues.append(
        generation_module.GenerationValidationIssue(
            "INVALID_RUN_FILE", "authoritative run metadata is corrupt"
        )
    )
    _add_sequence_issue(
        plan,
        "scope",
        "0",
        "EXPANDED_DEPENDENCY_DRIFT",
        "dependency expansion changed",
    )
    monkeypatch.setattr(
        generation_module,
        "load_generation_run_pair_snapshot",
        lambda *_args: snapshot,
    )
    monkeypatch.setattr(
        generation_module,
        "build_generation_dry_run_plan",
        lambda *_args: plan,
    )
    monkeypatch.setattr(
        generation_module,
        "_repair_generation_pair_snapshot",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("run-level corruption must stop before repair")
        ),
    )
    monkeypatch.setattr(
        generation_module,
        "persist_repaired_generation_pair_snapshot",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("run-level corruption must preserve the pair")
        ),
    )
    args = Namespace(
        new_run=False,
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="l1-n1",
        num_sequences=1,
        domain="bank",
        display_dry_run_report=False,
    )

    report = generation_module.run_deterministic_generation_repair_pass(
        args, ArgumentParser(), (["domain", "num_sequences"], [], [])
    )

    assert report is not None
    assert report.status == "unavailable"
    assert any("EXPANDED_DEPENDENCY_DRIFT" in line for line in report.body_lines)


@pytest.mark.parametrize("failure_phase", ["validation_plan", "repair_context"])
def test_pre_persistence_inspection_failures_return_unavailable_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    failure_phase: str,
):
    import env.generation as generation_module

    run_dir = tmp_path / "gen" / "l1-n1"
    run_dir.mkdir(parents=True)
    snapshot = SimpleNamespace(
        pair=SimpleNamespace(
            task_path=run_dir / "tasks.json",
            task_info_path=run_dir / "tasks_info.json",
            scope_id="scope",
        ),
        tasks_run=SimpleNamespace(document={GEN_KEYS.INFO: {"status": "completed"}}),
        tasks_info_run=SimpleNamespace(
            document={GEN_KEYS.INFO: {"status": "completed"}}
        ),
    )
    plan = GenerationValidationPlan()
    plan.sequence_results["0"] = (
        "EXPANDED_DEPENDENCY_DRIFT: dependency expansion changed"
    )
    plan.add_pending_sequence("scope", 0, plan.sequence_results["0"])
    monkeypatch.setattr(
        generation_module,
        "load_generation_run_pair_snapshot",
        lambda *_args: snapshot,
    )
    monkeypatch.setattr(
        generation_module,
        "build_generation_dry_run_plan",
        (
            (lambda *_args: (_ for _ in ()).throw(RuntimeError("plan failed")))
            if failure_phase == "validation_plan"
            else (lambda *_args: plan)
        ),
    )
    monkeypatch.setattr(
        generation_module,
        "_repair_generation_pair_snapshot",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("context failed")
        ),
    )
    monkeypatch.setattr(
        generation_module,
        "persist_repaired_generation_pair_snapshot",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("inspection failure must stop before persistence")
        ),
    )
    args = Namespace(
        new_run=False,
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="l1-n1",
        num_sequences=1,
        domain="bank",
        display_dry_run_report=False,
    )

    report = generation_module.run_deterministic_generation_repair_pass(
        args, ArgumentParser(), (["domain", "num_sequences"], [], [])
    )

    assert report is not None
    assert report.status == "unavailable"


def test_in_transaction_complete_validation_rejection_returns_unavailable_without_reload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    import env.generation as generation_module

    run_dir = tmp_path / "gen" / "l1-n1"
    run_dir.mkdir(parents=True)
    tasks = {"0": {"version": "repaired"}}
    tasks_info = {"0": {"version": "repaired-info"}}
    snapshot = SimpleNamespace(
        pair=SimpleNamespace(
            task_path=run_dir / "tasks.json",
            task_info_path=run_dir / "tasks_info.json",
            scope_id="scope",
        ),
        tasks_run=SimpleNamespace(document={GEN_KEYS.INFO: {"status": "completed"}}),
        tasks_info_run=SimpleNamespace(
            document={GEN_KEYS.INFO: {"status": "completed"}}
        ),
    )
    source_plan = GenerationValidationPlan()
    source_plan.sequence_results["0"] = (
        "EXPANDED_DEPENDENCY_DRIFT: dependency expansion changed"
    )
    source_plan.add_pending_sequence("scope", 0, source_plan.sequence_results["0"])
    candidate_plan = GenerationValidationPlan()
    candidate_plan.sequence_results["0"] = "PASS"
    repaired = GenerationRunRepairResult(
        tasks,
        tasks_info,
        {"0": RepairClassification.REPAIRED},
        {},
    )
    loads = []

    def load_snapshot(*_args):
        loads.append(True)
        return snapshot

    persisted = []
    monkeypatch.setattr(
        generation_module, "load_generation_run_pair_snapshot", load_snapshot
    )
    plan_calls = 0

    def build_plan(*_args):
        nonlocal plan_calls
        plan_calls += 1
        return source_plan if plan_calls == 1 else candidate_plan

    monkeypatch.setattr(generation_module, "build_generation_dry_run_plan", build_plan)
    monkeypatch.setattr(
        generation_module,
        "_repair_generation_pair_snapshot",
        lambda *_args, **_kwargs: repaired,
    )
    candidate_view = SimpleNamespace(scope_id="scope")
    monkeypatch.setattr(
        generation_module,
        "build_repaired_generation_pair_view",
        lambda *_args, **_kwargs: candidate_view,
    )
    monkeypatch.setattr(
        generation_module,
        "generation_pair_snapshot_from_committed_view",
        lambda _view: snapshot,
    )
    monkeypatch.setattr(
        generation_module,
        "evaluate_repaired_generation_pair",
        lambda **kwargs: SimpleNamespace(
            accepted=True,
            artifact=kwargs["candidate_plan"],
            reason=None,
        ),
    )

    def reject_inside_transaction(*_args, **_kwargs):
        persisted.append(True)
        raise generation_module.CompletePairValidationRejected(
            "committed validator rejected the pair"
        )

    monkeypatch.setattr(
        generation_module,
        "persist_repaired_generation_pair_snapshot",
        reject_inside_transaction,
    )
    args = Namespace(
        new_run=False,
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="l1-n1",
        num_sequences=1,
        domain="bank",
        display_dry_run_report=False,
    )

    report = generation_module.run_deterministic_generation_repair_pass(
        args, ArgumentParser(), (["domain", "num_sequences"], [], [])
    )

    assert persisted == [True]
    assert loads == [True]
    assert report is not None
    assert report.status == "unavailable"


@pytest.mark.parametrize(
    ("candidate_code", "expected_persisted_code"),
    [
        ("USER_KNOWN_FORMAT_INVALID", "USER_KNOWN_FORMAT_INVALID"),
        ("VALIDATION_LAYER_ERROR", None),
    ],
)
def test_post_migration_candidate_plan_controls_persistence_regardless_of_callback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    candidate_code: str,
    expected_persisted_code: str | None,
):
    import env.generation as generation_module

    run_dir = tmp_path / "gen" / "l1-n1"
    run_dir.mkdir(parents=True)
    task_path = run_dir / "tasks.json"
    task_info_path = run_dir / "tasks_info.json"
    source_tasks = {"0": {"version": "old"}}
    source_tasks_info = {"0": {"version": "old-info"}}
    source_snapshot = SimpleNamespace(
        pair=SimpleNamespace(
            task_path=task_path,
            task_info_path=task_info_path,
            scope_id="scope",
        ),
        tasks_run=SimpleNamespace(
            document={
                GEN_KEYS.INFO: {"status": "completed"},
                GEN_KEYS.TASKS: source_tasks,
            }
        ),
        tasks_info_run=SimpleNamespace(
            document={
                GEN_KEYS.INFO: {"status": "completed"},
                GEN_KEYS.TASKS_INFO: source_tasks_info,
            }
        ),
    )
    source_plan = GenerationValidationPlan()
    _add_sequence_issue(
        source_plan,
        "scope",
        "0",
        "TASK_INFO_DRIFT",
        "task info changed",
    )
    candidate_plan = GenerationValidationPlan()
    _add_sequence_issue(
        candidate_plan,
        "scope",
        "0",
        candidate_code,
        "full validation exposed the candidate's first issue",
    )
    repaired = GenerationRunRepairResult(
        {"0": {"version": "old"}},
        {
            "0": {
                GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION: REPLAY_EVIDENCE_SCHEMA_VERSION,
                "version": "repaired-info",
            }
        },
        {"0": RepairClassification.REPAIRED},
        {},
    )
    candidate_views = []
    persistence_calls = []

    monkeypatch.setattr(
        generation_module,
        "load_generation_run_pair_snapshot",
        lambda *_args: source_snapshot,
    )
    plans = iter(
        (
            source_plan,
            candidate_plan,
            copy.deepcopy(candidate_plan),
            copy.deepcopy(candidate_plan),
        )
    )
    monkeypatch.setattr(
        generation_module,
        "build_generation_dry_run_plan",
        lambda *_args: next(plans),
    )
    monkeypatch.setattr(
        generation_module,
        "_repair_generation_pair_snapshot",
        lambda *_args, **_kwargs: repaired,
    )

    def build_candidate_view(
        _snapshot, tasks, tasks_info, *, repair_outcome
    ):
        view = SimpleNamespace(
            pair=source_snapshot.pair,
            tasks_run=SimpleNamespace(
                document={
                    GEN_KEYS.INFO: {
                        "status": "completed",
                        GEN_KEYS.REPAIR_OUTCOME: copy.deepcopy(repair_outcome),
                    },
                    GEN_KEYS.TASKS: copy.deepcopy(tasks),
                }
            ),
            tasks_info_run=SimpleNamespace(
                document={
                    GEN_KEYS.INFO: {
                        "status": "completed",
                        GEN_KEYS.REPAIR_OUTCOME: copy.deepcopy(repair_outcome),
                    },
                    GEN_KEYS.TASKS_INFO: copy.deepcopy(tasks_info),
                }
            ),
        )
        candidate_views.append(view)
        return view

    monkeypatch.setattr(
        generation_module,
        "build_repaired_generation_pair_view",
        build_candidate_view,
    )
    monkeypatch.setattr(
        generation_module,
        "generation_pair_snapshot_from_committed_view",
        lambda view: view,
    )

    def capture_persistence(*_args, **kwargs):
        persistence_calls.append(copy.deepcopy(kwargs["repair_outcome"]))
        return kwargs["precommit_decision"].artifact

    monkeypatch.setattr(
        generation_module,
        "persist_repaired_generation_pair_snapshot",
        capture_persistence,
    )
    args = Namespace(
        new_run=False,
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="l1-n1",
        num_sequences=1,
        domain="bank",
        display_dry_run_report=False,
    )

    report = generation_module.run_deterministic_generation_repair_pass(
        args, ArgumentParser(), (["domain", "num_sequences"], [], [])
    )

    assert report is not None
    if expected_persisted_code is None:
        assert len(candidate_views) == 1
        assert persistence_calls == []
        assert report.status == "unavailable"
    else:
        assert len(candidate_views) == 2
        assert persistence_calls[0][GEN_KEYS.POST_REPAIR_ISSUE_CODES] == {
            "0": expected_persisted_code
        }
        assert report.status == "pending"
    assert GEN_KEYS.REPAIR_OUTCOME not in source_snapshot.tasks_run.document[
        GEN_KEYS.INFO
    ]
    assert GEN_KEYS.REPAIR_OUTCOME not in source_snapshot.tasks_info_run.document[
        GEN_KEYS.INFO
    ]


@pytest.mark.parametrize(
    ("bank_identity", "num_tasks_in_single_sequence"),
    [
        ("0d554ae3152117547e233ad154cd89d4df4fd6ac253dedd41e20c91245fa4841", 1),
        ("d784a6183c0bcf5d16d776b12d5332d40a35f4eb5dc2b402fe268d41f4ebb624", 3),
    ],
    ids=["bank-l1-original-drift", "bank-l3-original-drift"],
)
def test_bank_original_drift_controller_accepts_json_round_trip_candidate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bank_identity: str,
    num_tasks_in_single_sequence: int,
):
    import logging

    import env.generation as generation_module
    from env.gen_helpers import generation_persistence as persistence_module
    from env.gen_helpers.generation_repair import build_repair_outcome_metadata
    from env.gen_helpers.generation_run_index import (
        build_generation_run_identity_key,
        read_generation_run_index,
    )
    from run_generation import build_generation_parser, get_generation_arg_groups

    args = _parse(
        [
            "--domain",
            "bank",
            "--num_tasks_in_single_sequence",
            str(num_tasks_in_single_sequence),
            "--num_sequences",
            "10",
            "--min_taskseq_gensuccprop",
            "0.5",
            "--data_dir",
            str(tmp_path),
            "--data_stage",
            "gen",
            "--data_header",
            f"l{num_tasks_in_single_sequence}-n10",
            "--manual_data_header",
        ]
    )
    args.display_dry_run_report = False
    run_dir = tmp_path / "gen" / args.data_header
    run_dir.mkdir(parents=True)
    parser = build_generation_parser()
    arg_groups = get_generation_arg_groups()
    encoded_arg_keys, hidden_arg_keys, exposed_arg_keys = arg_groups
    source_tasks = {"0": {"dependency": ["authored", "old"]}}
    source_tasks_info = {"0": {"task_info": ["authored", "old"]}}
    selected_paths = persistence_module.persist_generation_state(
        write_output_bool=True,
        data_dir=str(run_dir),
        parser=parser,
        args=args,
        encoded_arg_keys=encoded_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        args_dict={
            key: value
            for key, value in vars(args).items()
            if key not in set(hidden_arg_keys)
        },
        generation_run_info={"status": "completed"},
        task_counter=10,
        requested_task_sequences=10,
        seen_sequence_keys=set(),
        tasks=source_tasks,
        tasks_info=source_tasks_info,
        prev_tasks_path_str=None,
        prev_tasks_info_path_str=None,
        logger=logging.getLogger(__name__),
    )
    task_path_str, task_info_path_str = selected_paths
    assert task_path_str is not None
    assert task_info_path_str is not None
    task_path = Path(task_path_str)
    task_info_path = Path(task_info_path_str)
    index_path = run_dir / "generation_run_index.json"
    index_before = index_path.read_bytes()
    identity = build_generation_run_identity_key(args)
    assert identity.digest == bank_identity
    repaired = GenerationRunRepairResult(
        tasks={
            "0": {
                "dependency": (
                    "single",
                    "logged_in_user",
                    {"keys": ("username", "account_id")},
                )
            }
        },
        tasks_info={
            "0": {
                GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION: REPLAY_EVIDENCE_SCHEMA_VERSION,
                "task_info": (
                    "authored",
                    {"fields": ("username", "account_id")},
                )
            }
        },
        classifications={"0": RepairClassification.REPAIRED},
        post_repair_issues={},
    )
    source_plan = GenerationValidationPlan()
    _add_sequence_issue(
        source_plan,
        bank_identity,
        "0",
        "ORIGINAL_DEPENDENCY_DRIFT",
        "stored authored dependency is no longer allowed",
    )
    candidate_plan = GenerationValidationPlan()
    candidate_plan.sequence_results["0"] = "PASS"

    plan_calls = 0

    def build_plan(*_args):
        nonlocal plan_calls
        plan_calls += 1
        return source_plan if plan_calls == 1 else candidate_plan

    monkeypatch.setattr(generation_module, "build_generation_dry_run_plan", build_plan)
    monkeypatch.setattr(
        generation_module,
        "_repair_generation_pair_snapshot",
        lambda *_args, **_kwargs: repaired,
    )
    real_load = generation_module._load_generation_snapshot_with_recovery
    real_persist = generation_module.persist_repaired_generation_pair_snapshot
    controller_handles = []
    original_run = run_dir.with_name(f"{run_dir.name}-original")

    def load_then_replace_selected_run(*load_args, directory_handles, **load_kwargs):
        snapshot = real_load(
            *load_args, directory_handles=directory_handles, **load_kwargs
        )
        controller_handles.append(directory_handles)
        if len(controller_handles) == 1:
            run_dir.rename(original_run)
            run_dir.mkdir()
        return snapshot

    def persist_through_controller_scope(
        snapshot,
        tasks,
        tasks_info,
        *,
        repair_outcome,
        complete_validator,
        precommit_decision,
        directory_handles,
    ):
        assert directory_handles is controller_handles[0]
        return real_persist(
            snapshot,
            tasks,
            tasks_info,
            repair_outcome=repair_outcome,
            complete_validator=complete_validator,
            precommit_decision=precommit_decision,
            directory_handles=directory_handles,
        )

    monkeypatch.setattr(
        generation_module,
        "_load_generation_snapshot_with_recovery",
        load_then_replace_selected_run,
    )
    monkeypatch.setattr(
        generation_module,
        "persist_repaired_generation_pair_snapshot",
        persist_through_controller_scope,
    )

    report = generation_module.run_deterministic_generation_repair_pass(
        args, parser, arg_groups
    )

    assert report is not None
    assert report.status == "complete"
    assert plan_calls == 5
    committed_tasks = json.loads(
        (original_run / task_path.name).read_text(encoding="utf-8")
    )
    committed_tasks_info = json.loads(
        (original_run / task_info_path.name).read_text(encoding="utf-8")
    )
    expected_tasks = json.loads(json.dumps(repaired.tasks, allow_nan=False))
    expected_tasks_info = json.loads(
        json.dumps(repaired.tasks_info, allow_nan=False)
    )
    expected_metadata = build_repair_outcome_metadata(repaired)
    assert committed_tasks[GEN_KEYS.TASKS] == expected_tasks
    assert committed_tasks_info[GEN_KEYS.TASKS_INFO] == expected_tasks_info
    assert committed_tasks[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME] == (
        expected_metadata
    )
    assert committed_tasks_info[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME] == (
        expected_metadata
    )
    assert (original_run / index_path.name).read_bytes() == index_before
    [entry] = read_generation_run_index(original_run)
    assert entry.identity == identity
    assert entry.tasks_filename == task_path.name
    assert entry.tasks_info_filename == task_info_path.name
    assert not (
        original_run / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
    ).exists()
    assert not list(original_run.glob(".generation-pair-*.tmp"))
    assert not any(run_dir.iterdir())
    backup_root = tmp_path / ".generation_pair_backups"
    assert not backup_root.exists() or not list(backup_root.iterdir())


@pytest.mark.parametrize(
    ("classification", "expected_status"),
    [
        (RepairClassification.REPAIR_UNAVAILABLE, "unavailable"),
        (RepairClassification.UNSATISFIABLE_BLUEPRINT, "unavailable"),
        (RepairClassification.REGENERATION_REQUIRED, "pending"),
    ],
)
def test_actual_generation_pass_with_no_repaired_sequence_is_report_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    classification: RepairClassification,
    expected_status: str,
):
    import env.generation as generation_module

    run_dir = tmp_path / "gen" / "l1-n1"
    run_dir.mkdir(parents=True)
    task = {"0": {"preserved": True}}
    task_info = {"0": {"preserved": True}}
    snapshot = SimpleNamespace(
        pair=SimpleNamespace(
            task_path=run_dir / "tasks.json",
            task_info_path=run_dir / "tasks_info.json",
            scope_id="scope",
        ),
        tasks_run=SimpleNamespace(
            document={GEN_KEYS.INFO: {"status": "completed"}, GEN_KEYS.TASKS: task}
        ),
        tasks_info_run=SimpleNamespace(
            document={
                GEN_KEYS.INFO: {"status": "completed"},
                GEN_KEYS.TASKS_INFO: task_info,
            }
        ),
    )
    plan = GenerationValidationPlan()
    _add_sequence_issue(
        plan,
        "scope",
        "0",
        "ORIGINAL_DEPENDENCY_DRIFT",
        "authored dependency changed",
    )
    repaired = GenerationRunRepairResult(
        task,
        task_info,
        {"0": classification},
        {},
    )
    monkeypatch.setattr(
        generation_module,
        "load_generation_run_pair_snapshot",
        lambda *_args: snapshot,
    )
    monkeypatch.setattr(
        generation_module,
        "build_generation_dry_run_plan",
        lambda *_args: plan,
    )
    monkeypatch.setattr(
        generation_module,
        "_repair_generation_pair_snapshot",
        lambda *_args, **_kwargs: repaired,
    )
    monkeypatch.setattr(
        generation_module,
        "persist_repaired_generation_pair_snapshot",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("terminal repair must preserve the indexed pair")
        ),
    )
    monkeypatch.setattr(
        generation_module,
        "build_repair_outcome_metadata",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("terminal repair must not build write metadata")
        ),
    )
    args = Namespace(
        new_run=False,
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="l1-n1",
        num_sequences=1,
        domain="bank",
        display_dry_run_report=False,
    )

    report = generation_module.run_deterministic_generation_repair_pass(
        args, ArgumentParser(), (["domain", "num_sequences"], [], [])
    )

    assert report is not None
    assert report.status == expected_status
    if classification is not RepairClassification.REGENERATION_REQUIRED:
        assert any(classification.value in line for line in report.body_lines)

def test_async_interactive_dispatch_awaits_env_handler(monkeypatch):
    import asyncio
    import env.generation_interactive as generation_interactive_module

    called = []

    async def _interactive(*args, **kwargs):
        called.append((args, kwargs))

    monkeypatch.setattr(generation_interactive_module, "async_generation_handler_interactive", _interactive)
    args = _parse(["--allow_model_execution", "--generation_type", "interactive"])

    asyncio.run(
        run_generation.async_generation_handler_interactive(
            args,
            ArgumentParser(),
            ([], [], []),
            [],
        )
    )

    assert len(called) == 1


def test_planner_and_critic_options_are_invalid_outside_future_aware():
    with pytest.raises(ValueError, match="future_aware"):
        _parse(["--generation_type", "legacy", "--planner_model", "gpt-5-mini"])

    with pytest.raises(ValueError, match="future_aware"):
        _parse(["--generation_type", "interactive", "--critic_model", "gpt-5-mini"])

    with pytest.raises(ValueError, match="future_aware"):
        _parse(["--generation_type", "legacy", "--planner_max_retries", "1"])


def test_removed_generation_cli_flags_are_rejected():
    for removed_flag in [
        "--generation_mode",
        "--incremental",
        "--planning_mode",
        "--interactive_verifier",
    ]:
        with pytest.raises(SystemExit):
            _parse([removed_flag, "legacy"] if removed_flag == "--planning_mode" else [removed_flag])


def test_auto_data_header_defaults():
    args = _parse(["--num_tasks_in_single_sequence", "7", "--num_sequences", "13"])
    assert args.data_header == build_auto_data_header(7, 13)
    assert args.manual_data_header is False


def test_explicit_data_header_without_manual_opt_out_warns_and_ignores(capsys):
    args = _parse(
        [
            "--num_tasks_in_single_sequence",
            "5",
            "--num_sequences",
            "10",
            "--data_header",
            "custom",
        ]
    )
    captured = capsys.readouterr()
    assert captured.err.count("--data_header was provided but automatic data headers are enabled") == 1
    assert "--data_header='custom'" in captured.err
    assert "using 'l5-n10'" in captured.err
    assert "Pass --manual_data_header to use an explicit header." in captured.err
    assert args.data_header == "l5-n10"


def test_manual_data_header_requires_explicit_value():
    with pytest.raises(ValueError, match="requires an explicit --data_header"):
        _parse(["--manual_data_header"])


def test_manual_data_header_uses_explicit_value():
    args = _parse(["--manual_data_header", "--data_header", "custom_header"])
    assert args.data_header == "custom_header"
    assert args.manual_data_header is True


@pytest.mark.asyncio
@pytest.mark.parametrize("use_fake_regenerator", [False, True])
async def test_mixed_generation_maintenance_freezes_scenario_selection_and_reports_dispositions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    use_fake_regenerator: bool,
):
    import env.generation as generation_module
    from env.gen_helpers.generation_maintenance import (
        GenerationMaintenanceProgressReport,
        run_generation_maintenance_pass,
    )

    run_dir = tmp_path / "gen" / "l1-n5"
    run_dir.mkdir(parents=True)
    source_tasks = {
        sequence_id: {"version": f"source-{sequence_id}"}
        for sequence_id in ("0", "1", "2", "3", "4")
    }
    source_info: dict[str, dict[str, object]] = {
        sequence_id: {"version": f"source-info-{sequence_id}"}
        for sequence_id in source_tasks
    }
    deterministic_tasks = copy.deepcopy(source_tasks)
    deterministic_info = copy.deepcopy(source_info)
    deterministic_tasks["0"] = {"version": "deterministically-repaired"}
    deterministic_info["0"] = {"version": "deterministically-repaired-info"}
    regenerated_tasks = copy.deepcopy(deterministic_tasks)
    regenerated_info = copy.deepcopy(deterministic_info)
    for sequence_id in ("1", "2"):
        regenerated_tasks[sequence_id] = {"version": f"regenerated-{sequence_id}"}
        regenerated_info[sequence_id] = {
            "version": f"regenerated-info-{sequence_id}",
            GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION: REPLAY_EVIDENCE_SCHEMA_VERSION,
        }

    def snapshot(
        name: str,
        tasks: Mapping[str, object],
        info: Mapping[str, object],
    ):
        return SimpleNamespace(
            name=name,
            pair=SimpleNamespace(
                task_path=run_dir / "selected_tasks.json",
                task_info_path=run_dir / "selected_tasks_info.json",
                scope_id="mixed-scope",
            ),
            tasks_run=SimpleNamespace(
                document={GEN_KEYS.INFO: {"status": "completed"}, GEN_KEYS.TASKS: tasks}
            ),
            tasks_info_run=SimpleNamespace(
                document={
                    GEN_KEYS.INFO: {"status": "completed"},
                    GEN_KEYS.TASKS_INFO: info,
                }
            ),
        )

    source_snapshot = snapshot("source", source_tasks, source_info)
    deterministic_snapshot = snapshot(
        "deterministic", deterministic_tasks, deterministic_info
    )
    regenerated_snapshot = snapshot("regenerated", regenerated_tasks, regenerated_info)

    source_plan = GenerationValidationPlan()
    _add_sequence_issue(
        source_plan, "mixed-scope", "0", "TASK_INFO_DRIFT", "exact source drift"
    )
    _add_sequence_issue(
        source_plan,
        "mixed-scope",
        "1",
        "USER_KNOWN_FILTER_REJECTED",
        "exact source user-known rejection",
    )
    _add_sequence_issue(
        source_plan,
        "mixed-scope",
        "2",
        "SEMANTIC_REPLAY_MISMATCH",
        "exact source semantic mismatch",
    )
    _add_sequence_issue(
        source_plan,
        "mixed-scope",
        "3",
        "DEPENDENCY_GROUP_INCOMPATIBLE",
        "exact source terminal incompatibility",
    )
    source_plan.sequence_results["4"] = "PASS"

    deterministic_plan = copy.deepcopy(source_plan)
    _add_sequence_issue(
        deterministic_plan,
        "mixed-scope",
        "0",
        "SEMANTIC_REPLAY_MISMATCH",
        "newly exposed deeper issue",
    )
    regenerated_plan = copy.deepcopy(deterministic_plan)
    for sequence_id in ("1", "2"):
        regenerated_plan.sequence_results[sequence_id] = "PASS"
        regenerated_plan.sequence_diagnostics.pop(sequence_id)

    deterministic_result = GenerationRunRepairResult(
        tasks=deterministic_tasks,
        tasks_info=deterministic_info,
        classifications={
            "0": RepairClassification.REPAIRED,
            "1": RepairClassification.REGENERATION_REQUIRED,
            "2": RepairClassification.REGENERATION_REQUIRED,
            "3": RepairClassification.REPAIR_UNAVAILABLE,
            "4": RepairClassification.UNCHANGED,
        },
        post_repair_issues={"0": "SEMANTIC_REPLAY_MISMATCH"},
    )
    current_snapshot = source_snapshot
    committed_waves: list[tuple[str, frozenset[str]]] = []
    scenario_results: list[GenerationRunRepairResult] = []

    class FakeHandles:
        run_path = run_dir

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    monkeypatch.setattr(
        generation_module.GenerationDirectoryHandles,
        "open",
        lambda *_args, **_kwargs: FakeHandles(),
    )
    monkeypatch.setattr(
        generation_module,
        "_load_generation_snapshot_with_recovery",
        lambda *_args, **_kwargs: current_snapshot,
    )

    def build_plan(_args, actual_snapshot):
        if actual_snapshot.name == "source":
            return copy.deepcopy(source_plan)
        if actual_snapshot.name == "deterministic":
            return copy.deepcopy(deterministic_plan)
        return copy.deepcopy(regenerated_plan)

    monkeypatch.setattr(generation_module, "build_generation_dry_run_plan", build_plan)
    monkeypatch.setattr(
        generation_module,
        "_repair_generation_pair_snapshot",
        lambda *_args, **_kwargs: deterministic_result,
    )

    def commit_wave(
        _args,
        _source_snapshot,
        _source_plan,
        repair_result,
        *,
        authorized_sequence_ids,
        directory_handles,
    ):
        nonlocal current_snapshot
        del directory_handles
        committed_waves.append(
            (_source_snapshot.name, frozenset(authorized_sequence_ids))
        )
        if repair_result is deterministic_result:
            current_snapshot = deterministic_snapshot
            return copy.deepcopy(deterministic_plan)
        assert repair_result is scenario_results[-1]
        current_snapshot = regenerated_snapshot
        return copy.deepcopy(regenerated_plan)

    monkeypatch.setattr(
        generation_module, "_commit_generation_maintenance_wave", commit_wave
    )

    selected: list[tuple[str, frozenset[str], GenerationValidationPlan]] = []

    def fake_regenerator(*, args, source_snapshot, source_plan, sequence_ids):
        del args
        selected.append((source_snapshot.name, sequence_ids, source_plan))
        assert source_plan.sequence_results["0"] == (
            "SEMANTIC_REPLAY_MISMATCH: newly exposed deeper issue"
        )
        assert sequence_ids == frozenset({"1", "2"})
        result_tasks = copy.deepcopy(
            source_snapshot.tasks_run.document[GEN_KEYS.TASKS]
        )
        result_info = copy.deepcopy(
            source_snapshot.tasks_info_run.document[GEN_KEYS.TASKS_INFO]
        )
        for sequence_id in sequence_ids:
            assert source_plan.sequence_results[sequence_id] != "PASS"
            result_tasks[sequence_id] = copy.deepcopy(
                regenerated_tasks[sequence_id]
            )
            result_info[sequence_id] = copy.deepcopy(
                regenerated_info[sequence_id]
            )
        result = GenerationRunRepairResult(
            tasks=result_tasks,
            tasks_info=result_info,
            classifications={
                sequence_id: (
                    RepairClassification.REPAIRED
                    if sequence_id in sequence_ids
                    else RepairClassification.UNCHANGED
                )
                for sequence_id in result_tasks
            },
            post_repair_issues={},
        )
        scenario_results.append(result)
        return result

    def forbidden_model(*_args, **_kwargs):
        raise AssertionError("maintenance must not construct a model")

    monkeypatch.setattr(generation_module, "build_generation_llm_handler", forbidden_model)
    args = Namespace(
        new_run=False,
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="l1-n5",
        num_sequences=5,
        domain="bank",
        display_dry_run_report=False,
    )

    report = await run_generation_maintenance_pass(
        args,
        ArgumentParser(),
        (["domain", "num_sequences"], [], []),
        scenario_regenerator=fake_regenerator if use_fake_regenerator else None,
    )

    assert report is not None
    assert isinstance(report, GenerationMaintenanceProgressReport)
    assert committed_waves[0] == ("source", frozenset({"0"}))
    if use_fake_regenerator:
        assert selected == [
            ("deterministic", frozenset({"1", "2"}), deterministic_plan)
        ]
        assert committed_waves == [
            ("source", frozenset({"0"})),
            ("deterministic", frozenset({"1", "2"})),
        ]
        assert report.sequence_dispositions == {"3": "REPAIR_UNAVAILABLE"}
        assert report.diagnostic_counts == {
            "PASS": 3,
            "SEMANTIC_REPLAY_MISMATCH": 1,
            "DEPENDENCY_GROUP_INCOMPATIBLE": 1,
        }
    else:
        assert selected == []
        assert committed_waves == [("source", frozenset({"0"}))]
        assert report.sequence_dispositions == {
            "1": "REGENERATION_UNAVAILABLE",
            "2": "REGENERATION_UNAVAILABLE",
            "3": "REPAIR_UNAVAILABLE",
        }
        assert any(
            "USER_KNOWN_FILTER_REJECTED" in line for line in report.body_lines
        )
        assert any(
            "SEMANTIC_REPLAY_MISMATCH" in line for line in report.body_lines
        )
        assert report.body_lines.count("Disposition: REGENERATION_UNAVAILABLE") == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allow_model_execution", "fresh_missing_ids", "expect_continuation"),
    [
        (False, frozenset({"1", "2"}), False),
        (True, frozenset({"1", "2"}), True),
        (True, frozenset({"1"}), False),
        (True, frozenset(), False),
    ],
)
async def test_mixed_incomplete_maintenance_routes_missing_work_after_deterministic_commit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    allow_model_execution: bool,
    fresh_missing_ids: frozenset[str],
    expect_continuation: bool,
):
    import env.generation as generation_module
    from env.gen_helpers.generation_maintenance import (
        GenerationMaintenanceProgressReport,
    )

    _patch_model_construction_sentinels(monkeypatch)
    run_dir = tmp_path / "gen" / "l1-n3"
    run_dir.mkdir(parents=True)
    source_snapshot = SimpleNamespace(
        name="source",
        pair=SimpleNamespace(
            task_path=run_dir / "selected_tasks.json",
            task_info_path=run_dir / "selected_tasks_info.json",
            scope_id="mixed-incomplete-scope",
        ),
        tasks_run=SimpleNamespace(
            document={
                GEN_KEYS.INFO: {"status": "running"},
                GEN_KEYS.TASKS: {"0": {"version": "source"}},
            }
        ),
        tasks_info_run=SimpleNamespace(
            document={
                GEN_KEYS.INFO: {"status": "running"},
                GEN_KEYS.TASKS_INFO: {"0": {"version": "source-info"}},
            }
        ),
    )
    committed_snapshot = copy.deepcopy(source_snapshot)
    committed_snapshot.name = "committed"
    committed_snapshot.tasks_run.document[GEN_KEYS.TASKS]["0"] = {
        "version": "deterministically-repaired"
    }
    committed_snapshot.tasks_info_run.document[GEN_KEYS.TASKS_INFO]["0"] = {
        "version": "deterministically-repaired-info"
    }
    source_plan = GenerationValidationPlan()
    _add_sequence_issue(
        source_plan,
        "mixed-incomplete-scope",
        "0",
        "TASK_INFO_DRIFT",
        "exact deterministic source issue",
    )
    for sequence_id in ("1", "2"):
        _add_sequence_issue(
            source_plan,
            "mixed-incomplete-scope",
            sequence_id,
            "MISSING_SEQUENCE",
            f"exact incomplete missing-sequence diagnostic {sequence_id}",
        )
    committed_plan = GenerationValidationPlan()
    committed_plan.sequence_results["0"] = "PASS"
    for sequence_id in ("1", "2"):
        if sequence_id in fresh_missing_ids:
            _add_sequence_issue(
                committed_plan,
                "mixed-incomplete-scope",
                sequence_id,
                "MISSING_SEQUENCE",
                f"exact incomplete missing-sequence diagnostic {sequence_id}",
            )
        else:
            committed_plan.sequence_results[sequence_id] = "PASS"
    repaired = GenerationRunRepairResult(
        tasks=copy.deepcopy(committed_snapshot.tasks_run.document[GEN_KEYS.TASKS]),
        tasks_info=copy.deepcopy(
            committed_snapshot.tasks_info_run.document[GEN_KEYS.TASKS_INFO]
        ),
        classifications={"0": RepairClassification.REPAIRED},
        post_repair_issues={},
    )
    current_snapshot = source_snapshot
    committed: list[frozenset[str]] = []

    class FakeHandles:
        run_path = run_dir

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    monkeypatch.setattr(
        generation_module.GenerationDirectoryHandles,
        "open",
        lambda *_args, **_kwargs: FakeHandles(),
    )
    monkeypatch.setattr(
        generation_module,
        "_load_generation_snapshot_with_recovery",
        lambda *_args, **_kwargs: current_snapshot,
    )
    monkeypatch.setattr(
        generation_module,
        "build_generation_dry_run_plan",
        lambda _args, snapshot: copy.deepcopy(
            source_plan if snapshot.name == "source" else committed_plan
        ),
    )
    monkeypatch.setattr(
        generation_module,
        "_repair_generation_pair_snapshot",
        lambda *_args, **_kwargs: repaired,
    )

    def commit_wave(
        _args,
        _source_snapshot,
        _source_plan,
        _repair_result,
        *,
        authorized_sequence_ids,
        directory_handles,
    ):
        nonlocal current_snapshot
        del directory_handles
        committed.append(frozenset(authorized_sequence_ids))
        current_snapshot = committed_snapshot
        return copy.deepcopy(committed_plan)

    monkeypatch.setattr(
        generation_module, "_commit_generation_maintenance_wave", commit_wave
    )
    ordinary_calls: list[str] = []

    async def ordinary_handler(*_args, **_kwargs):
        ordinary_calls.append(current_snapshot.name)
        return "ordinary-continuation"

    async def forbidden_ordinary(*_args, **_kwargs):
        raise AssertionError("unauthorized mixed missing work dispatched generation")

    monkeypatch.setattr(
        run_generation,
        "async_generation_handler",
        ordinary_handler if allow_model_execution else forbidden_ordinary,
    )
    monkeypatch.setattr(
        run_generation, "async_generation_handler_interactive", forbidden_ordinary
    )
    args = Namespace(
        new_run=False,
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="l1-n3",
        num_sequences=3,
        domain="bank",
        generation_type="legacy",
        allow_model_execution=allow_model_execution,
        display_dry_run_report=False,
        dry_run=False,
    )

    result = await run_generation.async_dispatch_generation_handler(
        args,
        ArgumentParser(),
        (["domain", "num_sequences"], [], []),
        [],
    )

    assert committed == [frozenset({"0"})]
    assert current_snapshot.name == "committed"
    if expect_continuation:
        assert result == "ordinary-continuation"
        assert ordinary_calls == ["committed"]
    elif not allow_model_execution:
        assert isinstance(result, GenerationMaintenanceProgressReport)
        assert result.diagnostic_counts == {"PASS": 1, "MISSING_SEQUENCE": 2}
        assert result.sequence_dispositions == {
            "1": "MODEL_EXECUTION_DISABLED",
            "2": "MODEL_EXECUTION_DISABLED",
        }
        assert any(
            "MISSING_SEQUENCE" in line
            and "MODEL_EXECUTION_DISABLED" not in line
            for line in result.body_lines
        )
        assert result.body_lines.count("Disposition: MODEL_EXECUTION_DISABLED") == 2
        assert ordinary_calls == []
    else:
        assert isinstance(result, GenerationMaintenanceProgressReport)
        assert result.diagnostic_counts == {
            "PASS": 3 - len(fresh_missing_ids),
            **(
                {"MISSING_SEQUENCE": len(fresh_missing_ids)}
                if fresh_missing_ids
                else {}
            ),
        }
        assert ordinary_calls == []
