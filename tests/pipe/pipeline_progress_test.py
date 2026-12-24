from io import StringIO
from argparse import ArgumentParser, Namespace
from types import SimpleNamespace

import asyncio
import os
import pytest

import run_pipeline
from env.misc_helpers.pipeline_progress_display import (
    ProgressReport,
    build_generation_progress_report,
    generation_diagnostic_label,
)
from env.misc_helpers.pipeline_progress_tracking import GenerationProgressPlan
from env.gen_helpers.generation_dry_run import GenerationValidationPlan
from env.gen_helpers.generation_diagnostics import GENERATION_DIAGNOSTIC_LABELS

from env.gen_helpers.generation_progress import (
    AsyncQueueGenerationProgressSink,
    GenerationProgressUpdate,
    NullGenerationProgressSink,
)
import env.gen_helpers.gen_pipeline_progress as progress_module
from env.gen_helpers.gen_pipeline_progress import (
    GenerationBulkProgressJob,
    GenerationBulkProgressRenderer,
    build_generation_progress_job,
    format_generation_job_label,
    generation_progress_job_id,
)


def test_generation_stage_handler_returns_the_dispatch_report(monkeypatch):
    report = ProgressReport(
        "Generation progress report",
        "Generation",
        {},
        ["selected_tasks.json"],
        [],
        "complete",
    )

    async def fake_dispatch(*_args):
        return report

    monkeypatch.setattr(run_pipeline, "async_dispatch_generation_handler", fake_dispatch)

    result = asyncio.run(
        run_pipeline.generation_stage_handler(
            Namespace(dry_run=True),
            ArgumentParser(),
            ([], [], []),
            [],
            None,
        )
    )

    assert result is report


def test_generation_diagnostic_category_summary_uses_canonical_labels():
    results = {
        **{f"pass-{index}": "PASS" for index in range(246)},
        **{
            f"dependency-{index}": "ORIGINAL_DEPENDENCY_DRIFT: drift"
            for index in range(60)
        },
        **{
            f"state-{index}": "SEQUENCE_STATE_FILTER_REJECTED: rejected"
            for index in range(11)
        },
        **{f"info-{index}": "TASK_INFO_DRIFT: changed" for index in range(2)},
        "group": "DEPENDENCY_GROUP_INCOMPATIBLE: conflict",
    }
    plan = GenerationValidationPlan(
        sequence_results=results,
        sequence_diagnostics={
            sequence_id: {"code": rendered.partition(":")[0]}
            for sequence_id, rendered in results.items()
            if rendered != "PASS"
        },
    )

    report = build_generation_progress_report(
        {"num_sequences": 320}, "tasks.json", "tasks_info.json", plan
    )

    assert report.body_lines[:6] == [
        "tasks.json:",
        "246 pass",
        "60 authored dependency drift",
        "11 sequence-state filter rejections",
        "2 task-info drift",
        "1 dependency-group incompatibility",
    ]


GENERATION_DIAGNOSTIC_LABEL_FORMS = {
    "GENERATION_RUN_UNAVAILABLE": ("generation run unavailable", "generation runs unavailable"),
    "GENERATION_RECOVERY_REQUIRED": ("generation recovery required", "generation recoveries required"),
    "INVALID_RUN_FILE": ("invalid run file", "invalid run files"),
    "INVALID_SEQUENCE_ID": ("invalid sequence ID", "invalid sequence IDs"),
    "UNEXPECTED_SEQUENCE": ("unexpected sequence", "unexpected sequences"),
    "ORPHAN_TASK_INFO_SEQUENCE": ("orphan task-info sequence", "orphan task-info sequences"),
    "MISSING_SEQUENCE": ("missing sequence", "missing sequences"),
    "MISSING_TASK_INFO_SEQUENCE": ("missing task-info sequence", "missing task-info sequences"),
    "MISSING_SEQUENCE_FIELD": ("missing sequence field", "missing sequence fields"),
    "INVALID_SEQUENCE_FIELD": ("invalid sequence field", "invalid sequence fields"),
    "SEQUENCE_LENGTH_MISMATCH": ("sequence length mismatch", "sequence length mismatches"),
    "ORIGINAL_DEPENDENCY_DRIFT": ("authored dependency drift", "authored dependency drift"),
    "DEPENDENCY_NOT_SELECTABLE": ("dependency not selectable", "dependencies not selectable"),
    "DEPENDENCY_GROUP_INCOMPATIBLE": ("dependency-group incompatibility", "dependency-group incompatibilities"),
    "EXPANDED_DEPENDENCY_DRIFT": ("expanded dependency drift", "expanded dependency drift"),
    "TASK_INFO_DRIFT": ("task-info drift", "task-info drift"),
    "INITIAL_DATABASE_FORMAT_INVALID": ("invalid initial-database format", "invalid initial-database formats"),
    "INITIAL_DATABASE_FILTER_REJECTED": ("initial-database filter rejection", "initial-database filter rejections"),
    "DEPENDENCY_PARAMETERS_FORMAT_INVALID": ("invalid dependency-parameter format", "invalid dependency-parameter formats"),
    "DEPENDENCY_PARAMETERS_FILTER_REJECTED": ("dependency-parameter filter rejection", "dependency-parameter filter rejections"),
    "SEQUENCE_FILTER_REJECTED": ("sequence-filter rejection", "sequence-filter rejections"),
    "SEQUENCE_STATE_FILTER_REJECTED": ("sequence-state filter rejection", "sequence-state filter rejections"),
    "USER_KNOWN_FORMAT_INVALID": ("invalid user-known format", "invalid user-known formats"),
    "USER_KNOWN_FILTER_REJECTED": ("user-known filter rejection", "user-known filter rejections"),
    "SEMANTIC_REPLAY_ERROR": ("semantic replay error", "semantic replay errors"),
    "SEMANTIC_REPLAY_MISMATCH": ("semantic replay mismatch", "semantic replay mismatches"),
    "SEQUENCE_SUFFIX_FILTER_REJECTED": ("sequence-suffix filter rejection", "sequence-suffix filter rejections"),
    "DERIVED_OUTPUT_INVALID": ("invalid derived output", "invalid derived outputs"),
    "VALIDATION_CONTEXT_ERROR": ("validation-context error", "validation-context errors"),
    "VALIDATION_LAYER_ERROR": ("validation-layer error", "validation-layer errors"),
    "PASS": ("pass", "pass"),
}


@pytest.mark.parametrize(
    ("code", "singular", "plural"),
    [
        (code, singular, plural)
        for code, (singular, plural) in GENERATION_DIAGNOSTIC_LABEL_FORMS.items()
    ],
)
def test_generation_diagnostic_label_has_explicit_catalog_forms(
    code, singular, plural
):
    assert set(GENERATION_DIAGNOSTIC_LABEL_FORMS) == set(
        GENERATION_DIAGNOSTIC_LABELS
    )
    assert generation_diagnostic_label.__module__ == (
        "env.gen_helpers.generation_diagnostics"
    )
    assert generation_diagnostic_label(code, 1) == singular
    assert generation_diagnostic_label(code, 2) == plural


def test_generation_diagnostic_label_preserves_unknown_code_verbatim():
    assert generation_diagnostic_label("UNKNOWN_CODE", 1) == "UNKNOWN_CODE"
    assert generation_diagnostic_label("UNKNOWN_CODE", 2) == "UNKNOWN_CODE"


def test_null_generation_progress_sink_accepts_events_without_side_effects():
    sink = NullGenerationProgressSink()

    asyncio.run(
        sink.emit(
            GenerationProgressUpdate(
                job_id="bank|l3-n1|legacy|gpt-5-mini",
                phase="start",
                completed=0,
                total=1,
            )
        )
    )
    asyncio.run(
        sink.emit(
            GenerationProgressUpdate(
                job_id="bank|l3-n1|legacy|gpt-5-mini",
                phase="update",
                completed=1,
                total=1,
            )
        )
    )
    asyncio.run(
        sink.emit(
            GenerationProgressUpdate(
                job_id="bank|l3-n1|legacy|gpt-5-mini",
                phase="close",
                completed=1,
                total=1,
            )
        )
    )


def test_async_queue_generation_progress_sink_enqueues_typed_updates():
    async def scenario():
        queue = asyncio.Queue()
        sink = AsyncQueueGenerationProgressSink(queue)
        event = GenerationProgressUpdate(
            job_id="bank|l3-n1|legacy|gpt-5-mini",
            phase="update",
            completed=1,
            total=2,
        )

        await sink.emit(event)

        assert await queue.get() == event

    asyncio.run(scenario())


def test_format_generation_job_label_title_cases_domain_and_generation_type():
    spec = {
        "domain": "dmv",
        "data_header": "l3-n1",
        "generation_type": "future_aware",
    }

    assert format_generation_job_label(spec) == "DMV l3-n1 Future Aware"


def test_generation_progress_job_helpers_accept_parsed_args():
    args = SimpleNamespace(
        domain="dmv",
        data_header="l3-n1",
        generation_type="future_aware",
        gpt_model="gpt-5-mini",
        num_sequences=1,
    )

    assert generation_progress_job_id(args) == "dmv|l3-n1|future_aware|gpt-5-mini"
    assert build_generation_progress_job(args) == GenerationBulkProgressJob(
        job_id="dmv|l3-n1|future_aware|gpt-5-mini",
        label="DMV l3-n1 Future Aware",
        total=1,
    )


def test_non_tty_renderer_prints_clean_start_done_and_fail_lines():
    stream = StringIO()
    jobs = [
        GenerationBulkProgressJob(job_id="bank", label="Bank l3-n1 Legacy", total=1),
        GenerationBulkProgressJob(job_id="dmv", label="DMV l3-n1 Legacy", total=1),
    ]
    renderer = GenerationBulkProgressRenderer(jobs, stream=stream, is_tty=False)

    renderer.start("bank")
    renderer.update("bank", completed=1, total=1)
    renderer.mark_success("bank")
    renderer.start("dmv")
    renderer.mark_failure("dmv")
    renderer.close()

    assert stream.getvalue().splitlines() == [
        "START Bank l3-n1 Legacy",
        "DONE  Bank l3-n1 Legacy 1/1",
        "START DMV l3-n1 Legacy",
        "FAIL  DMV l3-n1 Legacy",
    ]


def test_renderer_preserves_retry_total_growth():
    stream = StringIO()
    jobs = [
        GenerationBulkProgressJob(
            job_id="healthcare", label="Healthcare l5-n5 Legacy", total=5
        )
    ]
    renderer = GenerationBulkProgressRenderer(jobs, stream=stream, is_tty=False)

    renderer.start("healthcare")
    renderer.update("healthcare", completed=4, total=5)
    renderer.update("healthcare", completed=5, total=6)
    renderer.mark_success("healthcare")
    renderer.close()

    assert "DONE  Healthcare l5-n5 Legacy 5/6" in stream.getvalue()


def test_non_tty_renderer_is_idempotent_for_start_finish_and_close():
    stream = StringIO()
    jobs = [GenerationBulkProgressJob(job_id="bank", label="Bank l3-n1 Legacy", total=1)]
    renderer = GenerationBulkProgressRenderer(jobs, stream=stream, is_tty=False)

    renderer.start("bank")
    renderer.start("bank")
    renderer.mark_failure("bank")
    renderer.mark_failure("bank")
    renderer.close()
    renderer.close()

    assert stream.getvalue().splitlines() == [
        "START Bank l3-n1 Legacy",
        "FAIL  Bank l3-n1 Legacy",
    ]


def test_non_tty_renderer_prints_only_one_done_line_for_repeated_success():
    stream = StringIO()
    jobs = [
        GenerationBulkProgressJob(job_id="healthcare", label="Healthcare l5-n5 Legacy", total=5)
    ]
    renderer = GenerationBulkProgressRenderer(jobs, stream=stream, is_tty=False)

    renderer.start("healthcare")
    renderer.update("healthcare", completed=5, total=6)
    renderer.mark_success("healthcare")
    renderer.mark_success("healthcare")
    renderer.close()

    assert stream.getvalue().splitlines() == [
        "START Healthcare l5-n5 Legacy",
        "DONE  Healthcare l5-n5 Legacy 5/6",
    ]


def test_non_tty_renderer_keeps_terminal_state_one_way_from_failure_to_success():
    stream = StringIO()
    jobs = [GenerationBulkProgressJob(job_id="bank", label="Bank l3-n1 Legacy", total=1)]
    renderer = GenerationBulkProgressRenderer(jobs, stream=stream, is_tty=False)

    renderer.start("bank")
    renderer.mark_failure("bank")
    renderer.mark_success("bank")
    renderer.close()

    assert stream.getvalue().splitlines() == [
        "START Bank l3-n1 Legacy",
        "FAIL  Bank l3-n1 Legacy",
    ]


def test_non_tty_renderer_keeps_terminal_state_one_way_from_success_to_failure():
    stream = StringIO()
    jobs = [GenerationBulkProgressJob(job_id="bank", label="Bank l3-n1 Legacy", total=1)]
    renderer = GenerationBulkProgressRenderer(jobs, stream=stream, is_tty=False)

    renderer.start("bank")
    renderer.update("bank", completed=1, total=1)
    renderer.mark_success("bank")
    renderer.mark_failure("bank")
    renderer.close()

    assert stream.getvalue().splitlines() == [
        "START Bank l3-n1 Legacy",
        "DONE  Bank l3-n1 Legacy 1/1",
    ]


def test_tty_renderer_avoids_duplicate_pbar_creation(monkeypatch: pytest.MonkeyPatch):
    class FakeTqdm:
        instances: list["FakeTqdm"] = []

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.total = kwargs["total"]
            self.n = kwargs["initial"]
            self.desc = kwargs["desc"]
            self.position = kwargs["position"]
            self.dynamic_ncols = kwargs["dynamic_ncols"]
            self.ncols = kwargs["ncols"]
            self.leave = kwargs["leave"]
            self.file = kwargs["file"]
            self.refresh_calls = 0
            self.close_calls = 0
            self.set_description_calls: list[str] = []
            FakeTqdm.instances.append(self)

        def refresh(self):
            self.refresh_calls += 1

        def close(self):
            self.close_calls += 1

        def set_description(self, desc):
            self.desc = desc
            self.set_description_calls.append(desc)

    monkeypatch.setattr(progress_module, "tqdm", FakeTqdm)

    stream = StringIO()
    jobs = [
        GenerationBulkProgressJob(job_id="bank", label="Bank l3-n1 Legacy", total=1),
        GenerationBulkProgressJob(job_id="dmv", label="DMV l3-n1 Legacy", total=2),
    ]
    renderer = GenerationBulkProgressRenderer(jobs, stream=stream, is_tty=True)

    renderer.start("bank")
    renderer.start("bank")
    renderer.update("bank", completed=1, total=2)
    renderer.mark_success("bank")
    renderer.mark_failure("bank")
    renderer.start("dmv")
    renderer.update("dmv", completed=1, total=2)
    renderer.mark_failure("dmv")
    renderer.mark_success("dmv")
    renderer.close()
    renderer.close()

    assert len(FakeTqdm.instances) == 2
    assert FakeTqdm.instances[0].desc == "DONE  Bank l3-n1 Legacy"
    assert FakeTqdm.instances[1].desc == "FAIL  DMV l3-n1 Legacy "
    assert FakeTqdm.instances[0].kwargs["desc"] == "START Bank l3-n1 Legacy"
    assert FakeTqdm.instances[1].kwargs["desc"] == "START DMV l3-n1 Legacy "
    assert FakeTqdm.instances[0].dynamic_ncols is False
    assert FakeTqdm.instances[1].dynamic_ncols is False
    assert FakeTqdm.instances[0].set_description_calls == ["DONE  Bank l3-n1 Legacy"]
    assert FakeTqdm.instances[0].close_calls == 1
    assert FakeTqdm.instances[1].set_description_calls == ["FAIL  DMV l3-n1 Legacy "]
    assert FakeTqdm.instances[1].close_calls == 1


def test_tty_renderer_refreshes_active_progress_bars(monkeypatch: pytest.MonkeyPatch):
    class FakeTqdm:
        instances: list["FakeTqdm"] = []

        def __init__(self, **kwargs):
            self.total = kwargs["total"]
            self.n = kwargs["initial"]
            self.ncols = kwargs["ncols"]
            self.refresh_calls = 0
            self.close_calls = 0
            FakeTqdm.instances.append(self)

        def refresh(self):
            self.refresh_calls += 1

        def close(self):
            self.close_calls += 1

        def set_description(self, _desc):
            pass

    monkeypatch.setattr(progress_module, "tqdm", FakeTqdm)
    monkeypatch.setattr(
        progress_module.shutil,
        "get_terminal_size",
        lambda fallback: os.terminal_size((40, 24)),
    )

    renderer = GenerationBulkProgressRenderer(
        [GenerationBulkProgressJob(job_id="bank", label="Bank l3-n1 Legacy", total=1)],
        stream=StringIO(),
        is_tty=True,
    )

    renderer.refresh()
    renderer.start("bank")
    renderer.refresh()
    renderer.update("bank", completed=1, total=1)
    renderer.mark_success("bank")
    renderer.refresh()
    renderer.close()
    renderer.refresh()

    assert FakeTqdm.instances[0].refresh_calls == 3
    assert FakeTqdm.instances[0].ncols == 39


def test_tty_renderer_recomputes_bounded_ncols_before_refresh(monkeypatch: pytest.MonkeyPatch):
    terminal_widths = [80, 60, 50, 40]

    class FakeTqdm:
        instances: list["FakeTqdm"] = []

        def __init__(self, **kwargs):
            self.total = kwargs["total"]
            self.n = kwargs["initial"]
            self.ncols = kwargs["ncols"]
            self.initial_ncols = kwargs["ncols"]
            self.dynamic_ncols = kwargs["dynamic_ncols"]
            self.refresh_ncols: list[int] = []
            self.close_calls = 0
            self.set_description_calls: list[str] = []
            FakeTqdm.instances.append(self)

        def refresh(self):
            self.refresh_ncols.append(self.ncols)

        def close(self):
            self.close_calls += 1

        def set_description(self, desc):
            self.set_description_calls.append(desc)

    def fake_terminal_size(fallback):
        width = terminal_widths.pop(0)
        return os.terminal_size((width, 24))

    monkeypatch.setattr(progress_module, "tqdm", FakeTqdm)
    monkeypatch.setattr(progress_module.shutil, "get_terminal_size", fake_terminal_size)

    renderer = GenerationBulkProgressRenderer(
        [GenerationBulkProgressJob(job_id="bank", label="Bank l3-n2 Legacy", total=2)],
        stream=StringIO(),
        is_tty=True,
    )

    renderer.start("bank")
    renderer.refresh()
    renderer.update("bank", completed=1, total=2)
    renderer.mark_success("bank")

    [pbar] = FakeTqdm.instances
    assert pbar.dynamic_ncols is False
    assert pbar.initial_ncols == 79
    assert pbar.refresh_ncols == [59, 49, 39]
    assert all(ncols < width for ncols, width in zip([pbar.initial_ncols, *pbar.refresh_ncols], [80, 60, 50, 40]))
