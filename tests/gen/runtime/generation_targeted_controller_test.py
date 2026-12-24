import asyncio
import json
import logging
import threading
from argparse import ArgumentParser, Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from env.gen_helpers.targeted_regeneration import RegenerationStatus


def _row(label: str):
    return (
        Namespace(
            label=label,
            generation_type="future_aware",
            generation_model="primary",
            planner_model="planner",
            critic_model="critic",
            diagnostics_dir="diagnostics",
            display_dry_run_report=False,
        ),
        ArgumentParser(),
        ([], [], []),
    )


def _source(label: str, sequence_ids: tuple[str, ...]):
    return SimpleNamespace(
        source_id=label,
        sequence_ids=sequence_ids,
        args=_row(label)[0],
        report=f"{label}-report",
        settlement_error=None,
    )


def _outcome(sequence_id: str, status: str = "REGENERATED", usage=()):
    return SimpleNamespace(
        status=status,
        target=SimpleNamespace(sequence_id=sequence_id),
        attempts=tuple(usage),
    )


def _real_finalization_source(
    tmp_path,
    label: str,
    sequence_id: str,
    *,
    generation_model: str | None = None,
):
    import env.generation as generation
    import run_generation
    from env.gen_helpers.generation_dry_run import GenerationValidationPlan
    from env.gen_helpers.generation_run_index import (
        build_generation_run_identity_key,
    )
    from env.gen_helpers.targeted_regeneration import FrozenBlueprintTarget

    cli_args = [
        "--generation_type",
        "future_aware",
        "--num_tasks_in_single_sequence",
        str(1 + len(label)),
        "--diagnostics_dir",
        str(tmp_path),
        "--disable_display_dry_run_report",
    ]
    if generation_model is not None:
        cli_args.extend(
            [
                "--generation_model",
                generation_model,
                "--planner_model",
                "gpt-5.4-mini",
                "--critic_model",
                "gpt-5.4-mini",
            ]
        )
    args, parser, arg_groups, _sensitive = (
        run_generation.parse_generation_args(cli_args)
    )
    target = FrozenBlueprintTarget(
        build_generation_run_identity_key(args),
        sequence_id,
        label,
    )
    snapshot = SimpleNamespace(
        pair=SimpleNamespace(
            task_path=tmp_path / f"{label}-tasks.json",
            task_info_path=tmp_path / f"{label}-tasks-info.json",
        )
    )
    return generation._TargetedRegenerationSource(
        args=args,
        parser=parser,
        arg_groups=arg_groups,
        directory_handles=None,
        source_snapshot=snapshot,
        source_plan=GenerationValidationPlan(
            sequence_results={sequence_id: "TARGETED_REGENERATION_REQUIRED"}
        ),
        sequence_ids=(sequence_id,),
        targets=(target,),
        report=f"{label}-fallback",
    )


def _canonical_usage(model: str, prompt_tokens: int):
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )

    return _normalize_generation_usage_semantics(
        SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=1,
            total_tokens=prompt_tokens + 1,
        ),
        {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 1,
            "total_tokens": prompt_tokens + 1,
        },
        model=model,
        provider="test-provider",
    )


def test_targeted_sequence_logging_creates_redacted_linkable_logs_and_resets(
    tmp_path,
):
    import env.generation as generation
    from env.gen_helpers.generation_logging import (
        _log_future_aware_generation_failure,
        log_transform_event,
    )
    from env.misc_helpers.logs_and_metrics import (
        get_logger,
        get_transform_logger,
        reset_logger,
        reset_transform_logger,
        set_logger,
        set_transform_logger,
    )

    source = _real_finalization_source(tmp_path, "logging", "A")
    source.operation_id = "targeted-log-scope"
    source.sensitive_information = ("openai_api_key",)
    source.args.openai_api_key = "sk-direct-secret"
    source.args.api_keys = {"openai": "sk-nested-secret"}
    prior_logger = logging.getLogger("targeted-prior-logger")
    logger_token = set_logger(prior_logger)
    transform_token = set_transform_logger(None)
    try:
        with generation._targeted_generation_logging_scope(
            source, "A"
        ) as logging_context:
            assert get_logger() is logging_context.generation_logger
            assert get_transform_logger() is logging_context.transform_logger
            get_logger().info(
                "candidate_user_known key_personal sk-direct-secret "
                "sk-nested-secret"
            )
            log_transform_event(
                "raw_initial_database",
                {"record": "sequence-A"},
                0,
                "initial_state",
                2,
            )
            _log_future_aware_generation_failure(
                get_logger(),
                indent_amount=2,
                sections=[
                    ("candidate_initial_database", {"record": "db-value"}),
                    ("candidate_dependency_parameters", {"account": "dep-value"}),
                    ("candidate_user_known", {"account": "user-known-value"}),
                    ("accepted_prefix_checkpoint", {"next_action_index": 2}),
                    ("post_action_database_history", [{"record": "post-value"}]),
                    ("verification_result", {"constraint": [-1, 0]}),
                    ("ignored_constraints", ["constraint"]),
                    ("failed_constraint_identity", "constraint"),
                    ("verifier_code", "DEPENDENCY_MISMATCH"),
                    ("verifier_reason", "expected and actual differ"),
                ],
            )
        assert get_logger() is prior_logger
        with pytest.raises(RuntimeError, match="not initialized"):
            get_transform_logger()
    finally:
        reset_transform_logger(transform_token)
        reset_logger(logger_token)

    generation_text = logging_context.generation_log_path.read_text()
    transform_text = logging_context.transform_log_path.read_text()
    assert "candidate_user_known" in generation_text
    for detail in (
        "db-value",
        "dep-value",
        "user-known-value",
        "accepted_prefix_checkpoint",
        "post-value",
        "ignored_constraints",
        "failed_constraint_identity",
        "DEPENDENCY_MISMATCH",
        "expected and actual differ",
    ):
        assert detail in generation_text
    assert "raw_initial_database" in transform_text
    assert "sequence-A" in transform_text
    assert "key_personal" not in generation_text
    assert "sk-direct-secret" not in generation_text
    assert "sk-nested-secret" not in generation_text
    assert not logging_context.generation_logger.handlers
    assert not logging_context.transform_logger.handlers


@pytest.mark.asyncio
async def test_targeted_sequence_execution_links_log_paths_without_metrics_owner(
    monkeypatch,
    tmp_path,
):
    import env.generation as generation
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintRegenerationResult,
        RegenerationAttemptEvidence,
        build_regeneration_run_diagnostics,
    )
    from env.misc_helpers.logs_and_metrics import get_logger

    source = _real_finalization_source(tmp_path, "linked", "A")
    source.operation_id = "targeted-log-linked"
    calls = 0

    async def execute_with_providers(_source, sequence_id, _preflight):
        nonlocal calls
        calls += 1
        get_logger().info("adapter and cumulative decisions recorded")
        return FixedBlueprintRegenerationResult(
            status="REGENERATION_EXHAUSTED",
            target=source.targets[0],
            attempts=(
                RegenerationAttemptEvidence(
                    phase="realization",
                    attempt=1,
                    disposition="CUMULATIVE_VALIDATOR_RETRY",
                    rationale="semantic mismatch",
                ),
            ),
            reason=f"sequence {sequence_id} exhausted",
        )

    monkeypatch.setattr(
        generation,
        "_execute_targeted_regeneration_sequence_with_providers",
        execute_with_providers,
    )
    monkeypatch.setattr(
        generation,
        "setup_provider_meter_metrics",
        lambda *_args, **_kwargs: pytest.fail("must not initialize metrics"),
    )

    outcome = await generation._execute_targeted_regeneration_sequence(
        source, "A", object()
    )

    assert calls == 1
    assert len(outcome.operation_diagnostics) == 1
    log_record = outcome.operation_diagnostics[0]
    assert log_record["disposition"] == "LOG_PATHS"
    assert Path(log_record["generation_log_path"]).exists()
    assert Path(log_record["transform_log_path"]).exists()
    diagnostics = build_regeneration_run_diagnostics(
        operation_id=source.operation_id,
        outcomes={"A": outcome},
        final_disposition="NO_COMMIT",
    ).to_dict()
    linked = diagnostics["sequence_attempts"]["A"][0]["diagnostics"][-1]
    assert linked == log_record


@pytest.mark.asyncio
async def test_targeted_sequence_logging_isolates_concurrent_sequence_files(
    tmp_path,
):
    import env.generation as generation
    from env.gen_helpers.targeted_regeneration import FrozenBlueprintTarget
    from env.misc_helpers.logs_and_metrics import get_logger

    source = _real_finalization_source(tmp_path, "concurrent", "A")
    source.operation_id = "targeted-log-concurrent"
    identity = source.targets[0].source_run_identity
    source.targets = (
        source.targets[0],
        FrozenBlueprintTarget(identity, "B", "concurrent"),
    )
    source.sequence_ids = ("A", "B")
    arrived = 0
    release = asyncio.Event()

    async def write(sequence_id):
        nonlocal arrived
        with generation._targeted_generation_logging_scope(
            source, sequence_id
        ) as logging_context:
            arrived += 1
            if arrived == 2:
                release.set()
            await release.wait()
            get_logger().info(f"only-sequence-{sequence_id}")
            await asyncio.sleep(0)
            return logging_context

    context_a, context_b = await asyncio.gather(write("A"), write("B"))

    text_a = context_a.generation_log_path.read_text()
    text_b = context_b.generation_log_path.read_text()
    assert "only-sequence-A" in text_a
    assert "only-sequence-B" not in text_a
    assert "only-sequence-B" in text_b
    assert "only-sequence-A" not in text_b


@pytest.mark.asyncio
@pytest.mark.parametrize("control", ["exception", "cancellation"])
async def test_targeted_sequence_logging_closes_handlers_on_abnormal_exit(
    tmp_path,
    control,
):
    import env.generation as generation

    source = _real_finalization_source(tmp_path, control, "A")
    source.operation_id = f"targeted-log-{control}"
    logging_context = None
    error_type = asyncio.CancelledError if control == "cancellation" else RuntimeError

    with pytest.raises(error_type):
        with generation._targeted_generation_logging_scope(
            source, "A"
        ) as logging_context:
            raise error_type(control)

    assert logging_context is not None
    assert logging_context.generation_log_path.exists()
    assert logging_context.transform_log_path.exists()
    assert not logging_context.generation_logger.handlers
    assert not logging_context.transform_logger.handlers


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["emit", "close"])
async def test_targeted_sequence_logging_failure_fails_before_candidate_return(
    monkeypatch,
    tmp_path,
    failure,
):
    import env.generation as generation
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintRegenerationResult,
    )
    from env.misc_helpers.logs_and_metrics import get_logger

    source = _real_finalization_source(tmp_path, failure, "A")
    source.operation_id = f"targeted-log-{failure}-failure"
    created_loggers = []
    real_setup_logger = generation.setup_logger

    def setup_logger(*args, **kwargs):
        logger, path = real_setup_logger(*args, **kwargs)
        created_loggers.append(logger)
        return logger, path

    async def execute_with_providers(_source, _sequence_id, _preflight):
        handler = next(
            item
            for item in get_logger().handlers
            if isinstance(item, logging.FileHandler)
        )
        if failure == "emit":
            stream = handler.stream

            class FailingWriteStream:
                def write(self, _value):
                    raise OSError("targeted log disk full")

                def flush(self):
                    stream.flush()

                def close(self):
                    stream.close()

            monkeypatch.setattr(handler, "stream", FailingWriteStream())
            get_logger().info("candidate accepted before commit")
        else:
            real_close = handler.close

            def fail_close():
                real_close()
                raise OSError("targeted log close failed")

            handler.close = fail_close
        return FixedBlueprintRegenerationResult(
            status="REGENERATED",
            target=source.targets[0],
            reason="candidate must not reach commit",
        )

    monkeypatch.setattr(generation, "setup_logger", setup_logger)
    monkeypatch.setattr(
        generation,
        "_execute_targeted_regeneration_sequence_with_providers",
        execute_with_providers,
    )

    with pytest.raises(RuntimeError, match="targeted logging is incomplete"):
        await generation._execute_targeted_regeneration_sequence(
            source, "A", object()
        )

    assert len(created_loggers) == 2
    assert all(not logger.handlers for logger in created_loggers)


def test_targeted_sequence_logging_preserves_cancellation_with_failure_note(
    tmp_path,
):
    import env.generation as generation

    source = _real_finalization_source(tmp_path, "cancel-log-failure", "A")
    source.operation_id = "targeted-log-cancel-failure"

    with pytest.raises(asyncio.CancelledError) as caught:
        with generation._targeted_generation_logging_scope(
            source, "A"
        ) as logging_context:
            handler = next(
                item
                for item in logging_context.generation_logger.handlers
                if isinstance(item, logging.FileHandler)
            )
            real_close = handler.close

            def fail_close():
                real_close()
                raise OSError("targeted log close failed")

            handler.close = fail_close
            raise asyncio.CancelledError("cancelled")

    assert any(
        "targeted logging is incomplete" in note
        for note in getattr(caught.value, "__notes__", ())
    )
    assert not logging_context.generation_logger.handlers
    assert not logging_context.transform_logger.handlers


def test_targeted_sequence_logging_closes_generation_handler_when_transform_setup_fails(
    monkeypatch,
    tmp_path,
):
    import env.generation as generation

    source = _real_finalization_source(tmp_path, "partial-setup", "A")
    source.operation_id = "targeted-log-partial-setup"
    real_setup_logger = generation.setup_logger
    created_loggers = []

    def setup_logger(*args, **kwargs):
        if created_loggers:
            raise OSError("transformation log unavailable")
        logger, path = real_setup_logger(*args, **kwargs)
        created_loggers.append(logger)
        return logger, path

    monkeypatch.setattr(generation, "setup_logger", setup_logger)

    with pytest.raises(OSError, match="transformation log unavailable"):
        with generation._targeted_generation_logging_scope(source, "A"):
            pytest.fail("scope must not start")

    assert len(created_loggers) == 1
    assert not created_loggers[0].handlers


@pytest.mark.parametrize("operation_id", ["../escape", "nested/path", "space id"])
def test_targeted_sequence_logging_rejects_unsafe_operation_path_components(
    tmp_path,
    operation_id,
):
    import env.generation as generation

    source = _real_finalization_source(tmp_path, "unsafe", "A")
    source.operation_id = operation_id

    with pytest.raises(ValueError, match="operation ID"):
        with generation._targeted_generation_logging_scope(source, "A"):
            pytest.fail("scope must not start")


@pytest.mark.asyncio
async def test_production_batch_discovers_all_targets_then_uses_one_flat_global_queue(
    monkeypatch: pytest.MonkeyPatch,
):
    import env.generation as generation

    rows = [_row("a"), _row("b")]
    sources = {
        "a": _source("a", ("0", "1", "2")),
        "b": _source("b", ("3", "4")),
    }
    discovered: list[str] = []
    prepared: list[str] = []
    active = 0
    peak = 0
    release = asyncio.Event()
    commits: list[tuple[str, tuple[str, ...]]] = []
    sealed: list[str] = []
    operation_rows: list[tuple[str, tuple[str, ...]]] = []

    def discover(row):
        label = row[0].label
        discovered.append(label)
        return sources[label]

    def prepare(source):
        assert set(discovered) == {"a", "b"}
        prepared.append(source.source_id)
        return source

    def aggregate(source_rows):
        assert [source.source_id for source in source_rows] == ["a", "b"]
        return SimpleNamespace(status="READY", blueprints=object())

    async def execute(source, sequence_id, preflight):
        del preflight
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if peak == 2:
            release.set()
        await release.wait()
        await asyncio.sleep(0)
        active -= 1
        return _outcome(sequence_id)

    def commit(source, outcomes):
        commits.append((source.source_id, tuple(sorted(outcomes))))
        return SimpleNamespace(committed=True, transaction_identity=source.source_id)

    def seal(source, outcomes, commit_result, operation_id, *, cancelled):
        assert cancelled is False
        assert commit_result.committed is True
        sealed.append(source.source_id)
        return source.report, SimpleNamespace(
            operation_id=operation_id,
            source_run_identity={"digest": source.source_id},
            statuses=tuple(outcome.status for outcome in outcomes.values()),
        )

    def finalize(operation_id, diagnostics, source_rows):
        operation_rows.append(
            (operation_id, tuple(row.source_run_identity["digest"] for row in diagnostics))
        )
        assert tuple(source.source_id for source in source_rows) == ("a", "b")

    monkeypatch.setattr(generation, "_discover_targeted_regeneration_source_sync", discover, raising=False)
    monkeypatch.setattr(generation, "_prepare_targeted_regeneration_source_sync", prepare, raising=False)
    monkeypatch.setattr(generation, "_aggregate_targeted_regeneration_preflight_sync", aggregate, raising=False)
    monkeypatch.setattr(generation, "_execute_targeted_regeneration_sequence", execute, raising=False)
    monkeypatch.setattr(generation, "_commit_targeted_regeneration_source_sync", commit, raising=False)
    monkeypatch.setattr(generation, "_seal_targeted_regeneration_source_sync", seal, raising=False)
    monkeypatch.setattr(generation, "_write_targeted_regeneration_batch_evidence_sync", finalize, raising=False)

    result = await generation.run_generation_targeted_regeneration_batch(
        rows,
        max_concurrent=2,
        operation_id="targeted-one",
    )

    assert result == ["a-report", "b-report"]
    assert discovered == ["a", "b"]
    assert prepared == ["a", "b"]
    assert peak == 2
    assert commits == [
        ("a", ("0", "1", "2")),
        ("b", ("3", "4")),
    ]
    assert sealed == ["a", "b"]
    assert operation_rows == [("targeted-one", ("a", "b"))]


@pytest.mark.asyncio
async def test_production_batch_preflight_exception_releases_every_row_without_providers(
    monkeypatch: pytest.MonkeyPatch,
):
    import env.generation as generation

    sources = [_source("bad", ("0",)), _source("peer", ("1",))]
    prepared: list[str] = []
    aggregate_calls: list[tuple[str, ...]] = []
    sealed_statuses: dict[str, tuple[str, ...]] = {}
    finalized = 0

    monkeypatch.setattr(
        generation,
        "_discover_targeted_regeneration_source_sync",
        lambda row: sources[0] if row[0].label == "bad" else sources[1],
        raising=False,
    )

    def prepare(source):
        prepared.append(source.source_id)
        if source.source_id == "bad":
            raise ValueError("corrupt authority")
        return source

    async def forbidden_provider(*_args, **_kwargs):
        raise AssertionError("aggregate preflight failure must construct zero providers")

    def aggregate(source_rows):
        aggregate_calls.append(tuple(source.source_id for source in source_rows))
        assert isinstance(source_rows[0].preflight_error, ValueError)
        assert source_rows[1].preflight_error is None
        return SimpleNamespace(status="REGENERATION_UNAVAILABLE", blueprints=None)

    def seal(source, outcomes, commit_result, operation_id, *, cancelled):
        del commit_result, cancelled
        sealed_statuses[source.source_id] = tuple(
            outcome.status for outcome in outcomes.values()
        )
        return source.report, SimpleNamespace(
            operation_id=operation_id,
            source_run_identity={"digest": source.source_id},
        )

    def finalize(*_args):
        nonlocal finalized
        finalized += 1

    monkeypatch.setattr(generation, "_prepare_targeted_regeneration_source_sync", prepare, raising=False)
    monkeypatch.setattr(generation, "_aggregate_targeted_regeneration_preflight_sync", aggregate, raising=False)
    monkeypatch.setattr(generation, "_execute_targeted_regeneration_sequence", forbidden_provider, raising=False)
    monkeypatch.setattr(generation, "_seal_targeted_regeneration_source_sync", seal, raising=False)
    monkeypatch.setattr(generation, "_write_targeted_regeneration_batch_evidence_sync", finalize, raising=False)

    result = await asyncio.wait_for(
        generation.run_generation_targeted_regeneration_batch(
            [_row("bad"), _row("peer")],
            max_concurrent=2,
            operation_id="targeted-preflight",
        ),
        timeout=1,
    )

    assert result == ["bad-report", "peer-report"]
    assert prepared == ["bad", "peer"]
    assert aggregate_calls == [("bad", "peer")]
    assert sealed_statuses == {
        "bad": ("REGENERATION_UNAVAILABLE",),
        "peer": ("REGENERATION_UNAVAILABLE",),
    }
    assert finalized == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cancel_phase",
    ["before_provider", "during_provider", "before_commit", "after_sibling_commit"],
)
async def test_production_batch_cancellation_seals_rows_and_one_cost_before_reraising(
    monkeypatch: pytest.MonkeyPatch,
    cancel_phase: str,
):
    import env.generation as generation

    sources = [_source("first", ("0",)), _source("second", ("1",))]
    started = {source.source_id: asyncio.Event() for source in sources}
    release = {source.source_id: asyncio.Event() for source in sources}
    aggregate_started = threading.Event()
    aggregate_release = threading.Event()
    commit_checkpoint_started = asyncio.Event()
    commit_checkpoint_release = asyncio.Event()
    commits: list[str] = []
    sealed: dict[str, tuple[tuple[str, ...], bool, object]] = {}
    aggregate_rows: list[tuple[str, ...]] = []
    canonical_usage = object()

    monkeypatch.setattr(
        generation,
        "_discover_targeted_regeneration_source_sync",
        lambda row: sources[0] if row[0].label == "first" else sources[1],
        raising=False,
    )
    monkeypatch.setattr(generation, "_prepare_targeted_regeneration_source_sync", lambda source: source, raising=False)
    def aggregate(_sources):
        if cancel_phase == "before_provider":
            aggregate_started.set()
            aggregate_release.wait(timeout=1)
        return SimpleNamespace(status="READY", blueprints=object())

    monkeypatch.setattr(
        generation,
        "_aggregate_targeted_regeneration_preflight_sync",
        aggregate,
        raising=False,
    )

    async def execute(source, sequence_id, preflight):
        del preflight
        started[source.source_id].set()
        try:
            if cancel_phase == "after_sibling_commit" and source.source_id == "first":
                return _outcome(sequence_id, usage=(canonical_usage,))
            if cancel_phase == "before_commit":
                return _outcome(sequence_id, usage=(canonical_usage,))
            await release[source.source_id].wait()
            return _outcome(sequence_id, usage=(canonical_usage,))
        except asyncio.CancelledError:
            return _outcome(sequence_id, "CANCELLED", usage=(canonical_usage,))

    def commit(source, outcomes):
        commits.append(source.source_id)
        return SimpleNamespace(committed=True, transaction_identity=source.source_id)

    def seal(source, outcomes, commit_result, operation_id, *, cancelled):
        incurred = tuple(
            attempt
            for outcome in outcomes.values()
            for attempt in outcome.attempts
        )
        sealed[source.source_id] = (
            tuple(outcome.status for outcome in outcomes.values()),
            cancelled,
            incurred[0] if incurred else None,
        )
        return source.report, SimpleNamespace(
            operation_id=operation_id,
            source_run_identity={"digest": source.source_id},
        )

    def finalize(_operation_id, diagnostics, _sources):
        aggregate_rows.append(
            tuple(row.source_run_identity["digest"] for row in diagnostics)
        )

    async def commit_checkpoint():
        if cancel_phase == "before_commit":
            commit_checkpoint_started.set()
            await commit_checkpoint_release.wait()
        else:
            await asyncio.sleep(0)

    monkeypatch.setattr(generation, "_execute_targeted_regeneration_sequence", execute, raising=False)
    monkeypatch.setattr(generation, "_commit_targeted_regeneration_source_sync", commit, raising=False)
    monkeypatch.setattr(generation, "_seal_targeted_regeneration_source_sync", seal, raising=False)
    monkeypatch.setattr(generation, "_write_targeted_regeneration_batch_evidence_sync", finalize, raising=False)
    monkeypatch.setattr(generation, "_targeted_regeneration_commit_checkpoint", commit_checkpoint, raising=False)

    task = asyncio.create_task(
        generation.run_generation_targeted_regeneration_batch(
            [_row("first"), _row("second")],
            max_concurrent=2,
            operation_id="targeted-cancel",
        )
    )
    if cancel_phase == "before_provider":
        assert await asyncio.to_thread(aggregate_started.wait, 1)
    elif cancel_phase == "before_commit":
        await asyncio.wait_for(commit_checkpoint_started.wait(), timeout=1)
    else:
        await asyncio.wait_for(
            asyncio.gather(*(event.wait() for event in started.values())),
            timeout=1,
        )
    if cancel_phase == "after_sibling_commit":
        for _index in range(100):
            if commits:
                break
            await asyncio.sleep(0)
        assert commits == ["first"]
    task.cancel()
    aggregate_release.set()
    commit_checkpoint_release.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert set(sealed) == {"first", "second"}
    if cancel_phase == "before_provider":
        assert all(row[2] is None for row in sealed.values())
    else:
        assert all(row[2] is canonical_usage for row in sealed.values())
    assert aggregate_rows == [("first", "second")]
    if cancel_phase == "after_sibling_commit":
        assert commits == ["first"]
        assert sealed["first"][0] == ("REGENERATED",)
        assert sealed["second"][0] == ("CANCELLED",)
    else:
        assert commits == []
        assert all(row[0] == ("CANCELLED",) for row in sealed.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_index", [0, 1, 2])
async def test_provider_construction_registers_each_client_and_preserves_primary_failure(
    monkeypatch: pytest.MonkeyPatch,
    failure_index: int,
):
    import env.generation as generation

    constructor_error = RuntimeError(f"constructor-{failure_index}")
    close_calls: list[str] = []

    class Handler:
        def __init__(self, label: str):
            self.label = label

        async def close(self):
            close_calls.append(self.label)
            if self.label == "primary":
                raise RuntimeError("cleanup failed")

    labels = ("primary", "planner", "critic")
    constructed: list[Handler] = []

    def construct(_args, _model):
        index = len(constructed)
        if index == failure_index:
            raise constructor_error
        handler = Handler(labels[index])
        constructed.append(handler)
        return handler

    monkeypatch.setattr(generation, "build_generation_llm_handler", construct)
    args = Namespace(
        generation_model="primary",
        planner_model="planner",
        critic_model="critic",
    )

    with pytest.raises(RuntimeError) as raised:
        await generation._build_targeted_regeneration_handlers(args)

    assert raised.value is constructor_error
    assert close_calls == [handler.label for handler in constructed]


@pytest.mark.asyncio
async def test_provider_close_all_attempts_every_distinct_handler_and_preserves_cancellation():
    import env.generation as generation

    close_calls: list[str] = []

    class Handler:
        def __init__(self, label: str, fails: bool = False):
            self.label = label
            self.fails = fails

        async def close(self):
            close_calls.append(self.label)
            if self.fails:
                raise RuntimeError(f"close-{self.label}")

    first = Handler("first", fails=True)
    second = Handler("second", fails=True)
    cancellation = asyncio.CancelledError()

    await generation._close_targeted_handlers(
        [first, first, second], primary_error=cancellation
    )

    assert close_calls == ["first", "second"]
    assert any("close-first" in note for note in cancellation.__notes__)
    assert any("close-second" in note for note in cancellation.__notes__)


@pytest.mark.asyncio
@pytest.mark.parametrize("commit_phase", ["commit", "revalidation", "persistence"])
async def test_source_commit_failure_waits_for_peer_then_seals_costs_closes_and_reraises(
    monkeypatch: pytest.MonkeyPatch,
    commit_phase: str,
):
    import env.generation as generation

    sources = [_source("broken", ("0",)), _source("peer", ("1",))]
    first_failed = threading.Event()
    peer_release = threading.Event()
    peer_committed = threading.Event()
    sealed: list[tuple[str, BaseException | None]] = []
    finalized: list[tuple[str, ...]] = []
    closed: list[str] = []
    primary = RuntimeError(f"{commit_phase} failed")

    monkeypatch.setattr(
        generation,
        "_discover_targeted_regeneration_source_sync",
        lambda row: sources[0] if row[0].label == "broken" else sources[1],
    )
    monkeypatch.setattr(
        generation,
        "_prepare_targeted_regeneration_source_sync",
        lambda source: source,
    )
    monkeypatch.setattr(
        generation,
        "_aggregate_targeted_regeneration_preflight_sync",
        lambda _sources: SimpleNamespace(status="READY", blueprints=object()),
    )
    monkeypatch.setattr(
        generation,
        "_execute_targeted_regeneration_sequence",
        lambda _source, sequence_id, _preflight: asyncio.sleep(
            0, result=_outcome(sequence_id)
        ),
    )

    def commit(source, _outcomes):
        if source.source_id == "broken":
            first_failed.set()
            raise primary
        assert peer_release.wait(timeout=1)
        peer_committed.set()
        return SimpleNamespace(committed=True, transaction_identity="peer")

    def seal(source, _outcomes, _commit, _operation_id, *, cancelled):
        assert cancelled is False
        sealed.append((source.source_id, source.settlement_error))
        return source.report, SimpleNamespace(
            source_run_identity={"digest": source.source_id}
        )

    def finalize(_operation_id, diagnostics, _sources):
        finalized.append(
            tuple(row.source_run_identity["digest"] for row in diagnostics)
        )
        raise RuntimeError("aggregate cost finalization failed")

    def close(source):
        closed.append(source.source_id)
        if source.source_id == "broken":
            raise RuntimeError("source close failed")

    monkeypatch.setattr(generation, "_commit_targeted_regeneration_source_sync", commit)
    monkeypatch.setattr(generation, "_seal_targeted_regeneration_source_sync", seal)
    monkeypatch.setattr(
        generation, "_write_targeted_regeneration_batch_evidence_sync", finalize
    )
    monkeypatch.setattr(generation, "_close_targeted_regeneration_source_sync", close)

    task = asyncio.create_task(
        generation.run_generation_targeted_regeneration_batch(
            [_row("broken"), _row("peer")],
            max_concurrent=2,
            operation_id="targeted-settlement-error",
        )
    )
    assert await asyncio.to_thread(first_failed.wait, 1)
    await asyncio.sleep(0)
    assert task.done() is False
    peer_release.set()
    with pytest.raises(RuntimeError) as raised:
        await task

    assert raised.value is primary
    assert peer_committed.is_set()
    assert sealed == [("broken", primary), ("peer", None)]
    assert finalized == [("broken", "peer")]
    assert closed == ["broken", "peer"]
    notes = getattr(primary, "__notes__", ())
    assert any("aggregate cost finalization failed" in note for note in notes)
    assert any("source close failed" in note for note in notes)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    ["REGENERATED", "REGENERATION_EXHAUSTED", "UNSATISFIABLE_BLUEPRINT"],
)
async def test_sequence_cleanup_failures_preserve_canonical_outcome_and_evidence(
    monkeypatch: pytest.MonkeyPatch,
    status: "RegenerationStatus",
):
    import env.generation as generation
    import env.gen_helpers.targeted_regeneration as targeted
    import run_generation
    from env.gen_helpers.generation_run_index import (
        build_generation_run_identity_key,
    )

    close_calls: list[str] = []

    class Handler:
        def __init__(self, label: str):
            self.label = label

        async def close(self):
            close_calls.append(self.label)
            raise RuntimeError(f"close-{self.label}")

    identity_args, _parser, _groups, _sensitive = (
        run_generation.parse_generation_args([])
    )
    target = targeted.FrozenBlueprintTarget(
        build_generation_run_identity_key(identity_args),
        "A",
        "cleanup test",
    )
    attempt = targeted.RegenerationAttemptEvidence(
        phase="realization",
        attempt=1,
        disposition="canonical",
    )
    candidate_task = {"candidate": "task"} if status == "REGENERATED" else None
    candidate_info = {"candidate": "info"} if status == "REGENERATED" else None
    canonical = targeted.FixedBlueprintRegenerationResult(
        status=status,
        target=target,
        attempts=(attempt,),
        candidate_task=candidate_task,
        candidate_task_info=candidate_info,
        reason="canonical reason",
    )
    handlers = (Handler("primary"), Handler("planner"), Handler("critic"))
    monkeypatch.setattr(
        generation,
        "_build_targeted_regeneration_handlers",
        lambda _args: asyncio.sleep(0, result=handlers),
    )
    monkeypatch.setattr(
        targeted,
        "build_future_aware_regeneration_runtime",
        lambda **_kwargs: object(),
    )
    monkeypatch.setattr(
        targeted,
        "regenerate_fixed_blueprint",
        lambda **_kwargs: asyncio.sleep(0, result=canonical),
    )
    args = Namespace(
        generation_model="primary",
        planner_model="planner",
        critic_model="critic",
        temperature=0,
        top_p=1,
        max_completion_tokens=100,
        indent_amount=2,
        seed=1,
    )
    source = generation._TargetedRegenerationSource(
        args=args,
        parser=ArgumentParser(),
        arg_groups=([], [], []),
        directory_handles=None,
        targets=(target,),
        context=generation._TargetedRuntimeContext(
            authority=object(),
            database_filter=None,
            prompting_static_info=("assistant",),
            prompting_constructed_info=(),
            verification_static_info=(),
        ),
        acceptance=object(),
        source_snapshot=object(),
        source_plan=object(),
    )

    outcome = await generation._execute_targeted_regeneration_sequence(
        source, "A", object()
    )

    assert outcome.status == canonical.status
    assert outcome.attempts == canonical.attempts
    assert outcome.candidate_task is canonical.candidate_task
    assert outcome.candidate_task_info is canonical.candidate_task_info
    assert outcome.reason == canonical.reason
    assert close_calls == ["primary", "planner", "critic"]
    assert [item["error"] for item in outcome.cleanup_diagnostics] == [
        "close-primary",
        "close-planner",
        "close-critic",
    ]


@pytest.mark.asyncio
async def test_discovery_failure_normalizes_one_slot_closes_open_peers_and_uses_no_provider(
    monkeypatch: pytest.MonkeyPatch,
):
    import env.generation as generation

    before = _source("before", ("0",))
    after = _source("after", ("1",))
    closed: list[str] = []
    aggregate_rows: list[tuple[str, ...]] = []
    sealed: list[str] = []

    def discover(row):
        if row[0].label == "broken":
            raise ValueError("discovery corrupt")
        return before if row[0].label == "before" else after

    def aggregate(sources):
        aggregate_rows.append(tuple(source.source_id for source in sources))
        return SimpleNamespace(status="READY", blueprints=object())

    async def forbidden_provider(*_args, **_kwargs):
        raise AssertionError("discovery failure must construct zero providers")

    def seal(source, outcomes, _commit, _operation_id, *, cancelled):
        assert cancelled is False
        assert {outcome.status for outcome in outcomes.values()} == {
            "REGENERATION_UNAVAILABLE"
        }
        sealed.append(source.source_id)
        return source.report, SimpleNamespace(
            source_run_identity={"digest": source.source_id}
        )

    monkeypatch.setattr(generation, "_discover_targeted_regeneration_source_sync", discover)
    monkeypatch.setattr(
        generation,
        "_prepare_targeted_regeneration_source_sync",
        lambda source: source,
    )
    monkeypatch.setattr(generation, "_aggregate_targeted_regeneration_preflight_sync", aggregate)
    monkeypatch.setattr(generation, "_execute_targeted_regeneration_sequence", forbidden_provider)
    monkeypatch.setattr(generation, "_seal_targeted_regeneration_source_sync", seal)
    monkeypatch.setattr(
        generation,
        "_write_targeted_regeneration_batch_evidence_sync",
        lambda *_args: None,
    )
    monkeypatch.setattr(
        generation,
        "_close_targeted_regeneration_source_sync",
        lambda source: closed.append(source.source_id),
    )

    results = await generation.run_generation_targeted_regeneration_batch(
        [_row("before"), _row("broken"), _row("after")],
        max_concurrent=2,
        operation_id="targeted-discovery-error",
    )

    assert len(results) == 3
    assert results[0] == "before-report"
    assert results[1].status == "unavailable"
    assert "discovery corrupt" in (results[1].summary_reason or "")
    assert results[2] == "after-report"
    assert len(aggregate_rows) == 1
    assert aggregate_rows[0][0] == "before"
    assert aggregate_rows[0][1].startswith("ordinary:")
    assert aggregate_rows[0][2] == "after"
    assert sealed == ["before", "after"]
    assert closed[0] == "before"
    assert closed[1].startswith("ordinary:")
    assert closed[2] == "after"


@pytest.mark.asyncio
async def test_discovery_process_control_closes_open_peers_then_propagates(
    monkeypatch: pytest.MonkeyPatch,
):
    import env.generation as generation

    class PipelineStop(BaseException):
        pass

    peer = _source("peer", ("0",))
    closed: list[str] = []
    stop = PipelineStop("stop now")

    def discover(row):
        if row[0].label == "stop":
            raise stop
        return peer

    monkeypatch.setattr(generation, "_discover_targeted_regeneration_source_sync", discover)
    monkeypatch.setattr(
        generation,
        "_close_targeted_regeneration_source_sync",
        lambda source: closed.append(source.source_id),
    )

    with pytest.raises(PipelineStop) as raised:
        await generation.run_generation_targeted_regeneration_batch(
            [_row("peer"), _row("stop")],
            max_concurrent=1,
            operation_id="targeted-process-control",
        )

    assert raised.value is stop
    assert closed == ["peer"]


@pytest.mark.asyncio
async def test_real_cancelled_finalization_writes_every_no_commit_row_and_one_cost(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    import env.generation as generation

    sources = [
        _real_finalization_source(tmp_path, "first", "A"),
        _real_finalization_source(tmp_path, "second", "B"),
    ]
    aggregate_started = threading.Event()
    aggregate_release = threading.Event()

    monkeypatch.setattr(
        generation,
        "_discover_targeted_regeneration_source_sync",
        lambda row: sources[0] if row[0].label == "first" else sources[1],
    )
    monkeypatch.setattr(
        generation,
        "_prepare_targeted_regeneration_source_sync",
        lambda source: source,
    )

    def aggregate(_sources):
        aggregate_started.set()
        assert aggregate_release.wait(timeout=2)
        return SimpleNamespace(status="READY", blueprints=object())

    monkeypatch.setattr(
        generation, "_aggregate_targeted_regeneration_preflight_sync", aggregate
    )
    rows = [
        (Namespace(label="first"), ArgumentParser(), ([], [], [])),
        (Namespace(label="second"), ArgumentParser(), ([], [], [])),
    ]
    operation = asyncio.create_task(
        generation.run_generation_targeted_regeneration_batch(
            rows,
            max_concurrent=2,
            operation_id="real-cancelled-finalization",
        )
    )
    assert await asyncio.to_thread(aggregate_started.wait, 1)

    operation.cancel()
    aggregate_release.set()
    with pytest.raises(asyncio.CancelledError):
        await operation

    diagnostic_files = sorted(
        (
            tmp_path
            / "targeted_regeneration"
            / "diagnostics"
            / "real-cancelled-finalization"
        ).glob("*.json")
    )
    assert len(diagnostic_files) == 2
    diagnostic_rows = [json.loads(path.read_text()) for path in diagnostic_files]
    assert {row["final_disposition"] for row in diagnostic_rows} == {
        "NO_COMMIT"
    }
    assert {
        tuple(row["sequence_statuses"].values()) for row in diagnostic_rows
    } == {("CANCELLED",)}
    cost_path = (
        tmp_path
        / "targeted_regeneration"
        / "costs"
        / "records"
        / "real-cancelled-finalization.json"
    )
    cost = json.loads(cost_path.read_text())
    assert len(cost["source_runs"]) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("process_control", ["cancelled", "base_exception"])
async def test_source_task_ownership_drains_live_peer_before_process_control(
    process_control: str,
):
    import env.generation as generation

    class PipelineStop(BaseException):
        pass

    peer_started = asyncio.Event()
    peer_finished = asyncio.Event()

    async def fail():
        await peer_started.wait()
        if process_control == "cancelled":
            raise asyncio.CancelledError()
        raise PipelineStop("stop")

    async def peer():
        peer_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            peer_finished.set()

    tasks = {
        "failed": asyncio.create_task(fail()),
        "peer": asyncio.create_task(peer()),
    }
    expected = asyncio.CancelledError if process_control == "cancelled" else PipelineStop

    with pytest.raises(expected):
        await generation._gather_targeted_source_outcomes(tasks)

    assert peer_finished.is_set()
    assert all(task.done() for task in tasks.values())


@pytest.mark.asyncio
async def test_real_batch_finalization_costs_committed_source_before_report_failure(
    tmp_path,
):
    import env.generation as generation
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintRegenerationResult,
        RegenerationAttemptEvidence,
    )

    broken = _real_finalization_source(tmp_path, "broken", "A")
    peer = _real_finalization_source(tmp_path, "peer", "B")
    broken.source_snapshot = None
    sources = [broken, peer]
    outcomes_by_source = {}
    commits_by_source = {}
    for index, source in enumerate(sources, start=1):
        target = source.targets[0]
        usage = _canonical_usage(f"model-{index}", 10 * index)
        outcomes_by_source[id(source)] = {
            target.sequence_id: FixedBlueprintRegenerationResult(
                status="REGENERATED",
                target=target,
                attempts=(
                    RegenerationAttemptEvidence(
                        phase="realization",
                        attempt=1,
                        disposition="ACCEPTED",
                        usage_entries=(usage,),
                    ),
                ),
            )
        }
        commits_by_source[id(source)] = SimpleNamespace(
            committed=True,
            transaction_identity=f"transaction-{index}",
        )

    with pytest.raises(AttributeError):
        await generation._finalize_targeted_regeneration_batch(
            sources,
            outcomes_by_source=outcomes_by_source,
            commits_by_source=commits_by_source,
            operation_id="post-commit-report-failure",
            cancellation_requested=False,
        )

    diagnostic_files = sorted(
        (
            tmp_path
            / "targeted_regeneration"
            / "diagnostics"
            / "post-commit-report-failure"
        ).glob("*.json")
    )
    assert len(diagnostic_files) == 2
    cost_path = (
        tmp_path
        / "targeted_regeneration"
        / "costs"
        / "records"
        / "post-commit-report-failure.json"
    )
    cost = json.loads(cost_path.read_text())
    assert len(cost["source_runs"]) == 2
    assert [
        usage["prompt_tokens"]
        for source_row in cost["source_runs"]
        for attempts in source_row["sequence_attempts"].values()
        for attempt in attempts
        for usage in attempt["usage_entries"]
    ] == [10, 20]


@pytest.mark.asyncio
@pytest.mark.parametrize("process_control", ["cancelled", "base_exception"])
async def test_child_control_recovers_completed_same_source_evidence_before_cancelling(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    process_control: str,
):
    import env.generation as generation
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintRegenerationResult,
        RegenerationAttemptEvidence,
    )

    class PipelineStop(BaseException):
        pass

    source = _real_finalization_source(tmp_path, "same-source", "A")
    second_target = type(source.targets[0])(
        source.targets[0].source_run_identity,
        "B",
        "same-source",
    )
    source.sequence_ids = ("A", "B")
    source.targets = (source.targets[0], second_target)
    source.source_plan.sequence_results["B"] = "TARGETED_REGENERATION_REQUIRED"
    usage = _canonical_usage("completed-peer", 37)
    completed = FixedBlueprintRegenerationResult(
        status="REGENERATED",
        target=second_target,
        attempts=(
            RegenerationAttemptEvidence(
                phase="realization",
                attempt=1,
                disposition="ACCEPTED",
                usage_entries=(usage,),
            ),
        ),
    )
    peer_task: asyncio.Task[object] | None = None
    peer_finished = asyncio.Event()
    failed_finished = asyncio.Event()

    async def execute(_source, sequence_id, _preflight):
        nonlocal peer_task
        try:
            if sequence_id == "B":
                current = asyncio.current_task()
                assert current is not None
                peer_task = current
                return completed
            while peer_task is None or not peer_task.done():
                await asyncio.sleep(0)
            await asyncio.sleep(0)
            if process_control == "cancelled":
                raise asyncio.CancelledError()
            raise PipelineStop("child control")
        finally:
            (peer_finished if sequence_id == "B" else failed_finished).set()

    monkeypatch.setattr(
        generation,
        "_discover_targeted_regeneration_source_sync",
        lambda _row: source,
    )
    monkeypatch.setattr(
        generation,
        "_prepare_targeted_regeneration_source_sync",
        lambda discovered: discovered,
    )
    monkeypatch.setattr(
        generation,
        "_aggregate_targeted_regeneration_preflight_sync",
        lambda _sources: SimpleNamespace(status="READY", blueprints=object()),
    )
    monkeypatch.setattr(
        generation, "_execute_targeted_regeneration_sequence", execute
    )
    expected = asyncio.CancelledError if process_control == "cancelled" else PipelineStop
    operation_id = f"completed-peer-{process_control}"

    with pytest.raises(expected):
        await generation.run_generation_targeted_regeneration_batch(
            [(source.args, source.parser, source.arg_groups)],
            max_concurrent=2,
            operation_id=operation_id,
        )

    assert peer_finished.is_set()
    assert failed_finished.is_set()
    diagnostic_path = next(
        (
            tmp_path
            / "targeted_regeneration"
            / "diagnostics"
            / operation_id
        ).glob("*.json")
    )
    diagnostic = json.loads(diagnostic_path.read_text())
    assert diagnostic["sequence_statuses"] == {
        "A": "CANCELLED",
        "B": "CANCELLED",
    }
    assert diagnostic["sequence_attempts"]["B"][0]["usage_entries"][0][
        "prompt_tokens"
    ] == 37
    cost = json.loads(
        (
            tmp_path
            / "targeted_regeneration"
            / "costs"
            / "records"
            / f"{operation_id}.json"
        ).read_text()
    )
    assert cost["source_runs"][0]["sequence_attempts"]["B"][0][
        "usage_entries"
    ][0]["prompt_tokens"] == 37


@pytest.mark.asyncio
async def test_child_control_signal_prevents_other_source_commit_entry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    import env.generation as generation
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintRegenerationResult,
        RegenerationAttemptEvidence,
    )

    cancelled_source = _real_finalization_source(tmp_path, "cancelled", "A")
    peer_source = _real_finalization_source(tmp_path, "peer-commit", "B")
    usage = _canonical_usage("uncommitted-peer", 41)
    peer_outcome = FixedBlueprintRegenerationResult(
        status="REGENERATED",
        target=peer_source.targets[0],
        attempts=(
            RegenerationAttemptEvidence(
                phase="realization",
                attempt=1,
                disposition="ACCEPTED",
                usage_entries=(usage,),
            ),
        ),
    )
    checkpoint_entered = asyncio.Event()
    control_observed = asyncio.Event()
    commits: list[str] = []
    original_gather = generation._gather_targeted_source_outcomes

    async def execute(source, _sequence_id, _preflight):
        if source is peer_source:
            return peer_outcome
        await checkpoint_entered.wait()
        raise asyncio.CancelledError()

    async def observe_control(*args, **kwargs):
        try:
            return await original_gather(*args, **kwargs)
        except BaseException:
            control_observed.set()
            raise

    async def checkpoint():
        checkpoint_entered.set()
        await control_observed.wait()

    def commit(source, _outcomes):
        commits.append("peer" if source is peer_source else "cancelled")
        return SimpleNamespace(committed=True, transaction_identity="too-late")

    sources = [cancelled_source, peer_source]
    monkeypatch.setattr(
        generation,
        "_discover_targeted_regeneration_source_sync",
        lambda row: sources[0] if row[0] is cancelled_source.args else sources[1],
    )
    monkeypatch.setattr(
        generation,
        "_prepare_targeted_regeneration_source_sync",
        lambda source: source,
    )
    monkeypatch.setattr(
        generation,
        "_aggregate_targeted_regeneration_preflight_sync",
        lambda _sources: SimpleNamespace(status="READY", blueprints=object()),
    )
    monkeypatch.setattr(
        generation, "_execute_targeted_regeneration_sequence", execute
    )
    monkeypatch.setattr(
        generation, "_gather_targeted_source_outcomes", observe_control
    )
    monkeypatch.setattr(
        generation, "_targeted_regeneration_commit_checkpoint", checkpoint
    )
    monkeypatch.setattr(
        generation, "_commit_targeted_regeneration_source_sync", commit
    )

    with pytest.raises(asyncio.CancelledError):
        await generation.run_generation_targeted_regeneration_batch(
            [
                (cancelled_source.args, cancelled_source.parser, cancelled_source.arg_groups),
                (peer_source.args, peer_source.parser, peer_source.arg_groups),
            ],
            max_concurrent=2,
            operation_id="cross-source-control-signal",
        )

    assert commits == []
    cost = json.loads(
        (
            tmp_path
            / "targeted_regeneration"
            / "costs"
            / "records"
            / "cross-source-control-signal.json"
        ).read_text()
    )
    peer_rows = [
        row
        for row in cost["source_runs"]
        if "B" in row["sequence_statuses"]
    ]
    assert peer_rows[0]["sequence_statuses"] == {"B": "CANCELLED"}
    assert peer_rows[0]["sequence_attempts"]["B"][0]["usage_entries"][0][
        "prompt_tokens"
    ] == 41


@pytest.mark.asyncio
@pytest.mark.parametrize("process_control", ["cancelled", "base_exception"])
async def test_child_control_atomically_excludes_post_check_worker_commit_entry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    process_control: str,
):
    import env.generation as generation
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintRegenerationResult,
        RegenerationAttemptEvidence,
    )

    class PipelineStop(BaseException):
        pass

    cancelled_source = _real_finalization_source(tmp_path, "worker-stopped", "A")
    peer_source = _real_finalization_source(tmp_path, "worker-peer", "B")
    usage = _canonical_usage("post-check-peer", 43)
    peer_outcome = FixedBlueprintRegenerationResult(
        status="REGENERATED",
        target=peer_source.targets[0],
        attempts=(
            RegenerationAttemptEvidence(
                phase="realization",
                attempt=1,
                disposition="ACCEPTED",
                usage_entries=(usage,),
            ),
        ),
    )
    control_error: BaseException
    if process_control == "cancelled":
        control_error = asyncio.CancelledError()
        expected = asyncio.CancelledError
    else:
        control_error = PipelineStop("child process control")
        expected = PipelineStop
    dispatch_waiting = asyncio.Event()
    dispatch_release = asyncio.Event()
    signal_captured = asyncio.Event()
    invocation_signal: asyncio.Event | None = None
    commit_entries: list[str] = []
    paused_dispatch = False
    original_gather = generation._gather_targeted_source_outcomes
    original_to_thread = asyncio.to_thread

    async def execute(source, _sequence_id, _preflight):
        if source is peer_source:
            return peer_outcome
        await dispatch_waiting.wait()
        raise control_error

    async def capture_signal(*args, **kwargs):
        nonlocal invocation_signal
        signal = kwargs.get("control_signal")
        assert isinstance(signal, asyncio.Event)
        if invocation_signal is None:
            invocation_signal = signal
            signal_captured.set()
        else:
            assert invocation_signal is signal
        return await original_gather(*args, **kwargs)

    async def pause_peer_commit_dispatch(function, /, *args, **kwargs):
        nonlocal paused_dispatch
        is_peer_commit = (
            not paused_dispatch
            and any(argument is peer_source for argument in args)
            and any(type(argument) is dict for argument in args)
        )
        if is_peer_commit:
            paused_dispatch = True
            dispatch_waiting.set()
            await dispatch_release.wait()
        return await original_to_thread(function, *args, **kwargs)

    def commit(source, _outcomes):
        commit_entries.append("peer" if source is peer_source else "cancelled")
        return SimpleNamespace(committed=True, transaction_identity="too-late")

    sources = [cancelled_source, peer_source]
    monkeypatch.setattr(
        generation,
        "_discover_targeted_regeneration_source_sync",
        lambda row: sources[0] if row[0] is cancelled_source.args else sources[1],
    )
    monkeypatch.setattr(
        generation,
        "_prepare_targeted_regeneration_source_sync",
        lambda source: source,
    )
    monkeypatch.setattr(
        generation,
        "_aggregate_targeted_regeneration_preflight_sync",
        lambda _sources: SimpleNamespace(status="READY", blueprints=object()),
    )
    monkeypatch.setattr(
        generation, "_execute_targeted_regeneration_sequence", execute
    )
    monkeypatch.setattr(
        generation, "_gather_targeted_source_outcomes", capture_signal
    )
    monkeypatch.setattr(
        generation, "_commit_targeted_regeneration_source_sync", commit
    )
    monkeypatch.setattr(asyncio, "to_thread", pause_peer_commit_dispatch)
    operation_id = f"post-check-worker-{process_control}"
    operation = asyncio.create_task(
        generation.run_generation_targeted_regeneration_batch(
            [
                (
                    cancelled_source.args,
                    cancelled_source.parser,
                    cancelled_source.arg_groups,
                ),
                (
                    peer_source.args,
                    peer_source.parser,
                    peer_source.arg_groups,
                ),
            ],
            max_concurrent=2,
            operation_id=operation_id,
        )
    )

    await asyncio.wait_for(dispatch_waiting.wait(), timeout=1)
    await asyncio.wait_for(signal_captured.wait(), timeout=1)
    assert invocation_signal is not None
    await asyncio.wait_for(invocation_signal.wait(), timeout=1)
    assert invocation_signal.is_set()
    assert commit_entries == []
    dispatch_release.set()

    with pytest.raises(expected) as raised:
        await operation
    if process_control == "base_exception":
        assert raised.value is control_error

    assert paused_dispatch is True
    assert commit_entries == []
    diagnostic_files = sorted(
        (
            tmp_path
            / "targeted_regeneration"
            / "diagnostics"
            / operation_id
        ).glob("*.json")
    )
    assert len(diagnostic_files) == 2
    diagnostic_rows = [json.loads(path.read_text()) for path in diagnostic_files]
    assert {row["final_disposition"] for row in diagnostic_rows} == {
        "NO_COMMIT"
    }
    peer_diagnostics = [
        row for row in diagnostic_rows if "B" in row["sequence_statuses"]
    ]
    assert peer_diagnostics[0]["sequence_statuses"] == {"B": "CANCELLED"}
    assert peer_diagnostics[0]["sequence_attempts"]["B"][0]["usage_entries"][
        0
    ]["prompt_tokens"] == 43
    records_dir = tmp_path / "targeted_regeneration" / "costs" / "records"
    assert [path.name for path in records_dir.glob("*.json")] == [
        f"{operation_id}.json"
    ]
    cost = json.loads((records_dir / f"{operation_id}.json").read_text())
    assert len(cost["source_runs"]) == 2
    peer_cost = [
        row for row in cost["source_runs"] if "B" in row["sequence_statuses"]
    ]
    assert peer_cost[0]["sequence_statuses"] == {"B": "CANCELLED"}
    assert peer_cost[0]["sequence_attempts"]["B"][0]["usage_entries"][0][
        "prompt_tokens"
    ] == 43


@pytest.mark.asyncio
async def test_mixed_source_models_commit_and_publish_one_honest_cost_operation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    import env.generation as generation
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintRegenerationResult,
        RegenerationAttemptEvidence,
    )
    from env.misc_helpers.gen_cost_tracking import read_cost_run_jsons

    mini_source = _real_finalization_source(
        tmp_path,
        "mixed-mini",
        "A",
        generation_model="gpt-5.4-mini",
    )
    full_source = _real_finalization_source(
        tmp_path,
        "mixed-full-source",
        "B",
        generation_model="gpt-5.4",
    )
    sources = [mini_source, full_source]
    for source in sources:
        source.source_plan.sequence_results[source.sequence_ids[0]] = "PASS"
    prompt_tokens = {
        id(mini_source): 47,
        id(full_source): 53,
    }
    outcomes = {
        id(source): FixedBlueprintRegenerationResult(
            status="REGENERATED",
            target=source.targets[0],
            attempts=(
                RegenerationAttemptEvidence(
                    phase="realization",
                    attempt=1,
                    disposition="ACCEPTED",
                    usage_entries=(
                        _canonical_usage(
                            source.args.generation_model,
                            prompt_tokens[id(source)],
                        ),
                    ),
                ),
            ),
        )
        for source in sources
    }
    commit_counts = {id(source): 0 for source in sources}

    async def execute(source, _sequence_id, _preflight):
        return outcomes[id(source)]

    def commit(source, _outcomes):
        commit_counts[id(source)] += 1
        assert commit_counts[id(source)] == 1
        return SimpleNamespace(
            committed=True,
            transaction_identity=f"transaction-{source.targets[0].sequence_id}",
        )

    monkeypatch.setattr(
        generation,
        "_discover_targeted_regeneration_source_sync",
        lambda row: mini_source if row[0] is mini_source.args else full_source,
    )
    monkeypatch.setattr(
        generation,
        "_prepare_targeted_regeneration_source_sync",
        lambda source: source,
    )
    monkeypatch.setattr(
        generation,
        "_aggregate_targeted_regeneration_preflight_sync",
        lambda _sources: SimpleNamespace(status="READY", blueprints=object()),
    )
    monkeypatch.setattr(
        generation, "_execute_targeted_regeneration_sequence", execute
    )
    monkeypatch.setattr(
        generation, "_commit_targeted_regeneration_source_sync", commit
    )
    operation_id = "mixed-source-model-contexts"

    reports = await generation.run_generation_targeted_regeneration_batch(
        [
            (mini_source.args, mini_source.parser, mini_source.arg_groups),
            (full_source.args, full_source.parser, full_source.arg_groups),
        ],
        max_concurrent=2,
        operation_id=operation_id,
    )

    assert commit_counts == {id(mini_source): 1, id(full_source): 1}
    assert [
        report.path_lines[0].rsplit("/", 1)[-1] for report in reports
    ] == ["mixed-mini-tasks.json", "mixed-full-source-tasks.json"]
    diagnostic_files = sorted(
        (
            tmp_path
            / "targeted_regeneration"
            / "diagnostics"
            / operation_id
        ).glob("*.json")
    )
    assert len(diagnostic_files) == 2
    assert {
        json.loads(path.read_text())["final_disposition"]
        for path in diagnostic_files
    } == {"COMMITTED"}
    records_dir = tmp_path / "targeted_regeneration" / "costs" / "records"
    assert [path.name for path in records_dir.glob("*.json")] == [
        f"{operation_id}.json"
    ]
    cost_path = records_dir / f"{operation_id}.json"
    cost = json.loads(cost_path.read_text())
    assert len(cost["source_runs"]) == 2
    assert [
        row["source_run_identity"]["generation_model"]
        for row in cost["source_runs"]
    ] == ["gpt-5.4-mini", "gpt-5.4"]
    assert {
        row["source_run_identity"]["planner_model"]
        for row in cost["source_runs"]
    } == {"gpt-5.4-mini"}
    assert {
        row["source_run_identity"]["critic_model"]
        for row in cost["source_runs"]
    } == {"gpt-5.4-mini"}
    assert cost["primary_model"] is None
    assert cost["planner_model"] == "gpt-5.4-mini"
    assert cost["critic_model"] == "gpt-5.4-mini"
    assert [
        usage["prompt_tokens"] for usage in cost["usage_entries"]
    ] == [47, 53]
    reloaded = read_cost_run_jsons(records_dir)
    assert len(reloaded) == 1
    summary = reloaded[0]
    assert summary.primary_model is None
    assert summary.planner_model == "gpt-5.4-mini"
    assert summary.critic_model == "gpt-5.4-mini"
    assert summary.models_used == tuple(cost["models_used"])
    assert summary.prompt_tokens == cost["prompt_tokens"] == 100
    assert summary.completion_tokens == cost["completion_tokens"] == 2
    assert summary.total_tokens == cost["total_tokens"] == 102
    assert summary.total_cost_usd == cost["total_cost_usd"]
    assert summary.per_model == cost["per_model"]
    assert [
        (entry.requested_model, entry.prompt_tokens)
        for entry in summary.usage_entries
    ] == [("gpt-5.4-mini", 47), ("gpt-5.4", 53)]
    assert cost["requested_sequences"] == 2
    cost["requested_sequences"] = 3
    cost_path.write_text(json.dumps(cost))
    with pytest.raises(ValueError, match="counts"):
        read_cost_run_jsons(records_dir)
