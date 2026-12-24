import asyncio
import threading
from argparse import ArgumentParser, Namespace
from pathlib import Path

import pytest

import run_pipeline
import run_generation
from env.gen_helpers.gen_pipeline_progress import GenerationBulkProgressJob
from env.gen_helpers.generation_jobs import (
    build_generation_cli_args_from_row,
    build_generation_run_identities,
    build_generation_stage_args_from_row,
)
from env.gen_helpers.generation_progress import GenerationProgressUpdate
from env.misc_helpers.pipeline_progress_display import ProgressReport
from run_pipeline import (
    collect_explicit_generation_overrides,
    expand_generation_run_specs,
    generation_orchestration,
    get_simulation_list_args,
    parse_args,
    run_stage,
)


def test_run_stage_returns_nonzero_and_calls_failure_callback():
    events = []

    async def handler(value, *, run_id=None):
        if value == "bad":
            raise RuntimeError("bad job")
        return f"{run_id}:{value}"

    async def on_success(run_id, value):
        events.append(("success", run_id, value))

    async def on_failure(run_id, value, exc):
        events.append(("failure", run_id, value, str(exc)))

    stage_results = asyncio.run(
        run_stage(
            ["good", "bad"],
            handler,
            stage="test",
            max_concurrent=2,
            on_job_success=on_success,
            on_job_failure=on_failure,
        )
    )

    assert stage_results == 1
    assert stage_results.exit_code == 1
    assert stage_results[0] == "0:good"
    assert stage_results[1] is None
    assert ("success", 0, "good") in events
    assert ("failure", 1, "bad", "bad job") in events


def test_run_stage_success_callback_error_does_not_fail_job():
    async def handler(_value, *, run_id=None):
        return None

    async def on_success(_run_id, _value):
        raise RuntimeError("callback failed")

    exit_code = asyncio.run(
        run_stage(
            ["good"],
            handler,
            stage="test",
            on_job_success=on_success,
        )
    )

    assert exit_code == 0


def test_run_stage_callback_error_redacts_generation_credentials(capsys):
    secret = "callback-secret-key"

    async def handler(_value, *, run_id=None):
        return None

    async def on_success(_run_id, _value):
        raise RuntimeError("callback failed")

    exit_code = asyncio.run(
        run_stage(
            [Namespace(openai_api_key=secret, api_keys={"OPENAI_API_KEY": secret})],
            handler,
            stage="test",
            on_job_success=on_success,
        )
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert secret not in captured.out
    assert "<redacted>" in captured.out


def test_run_stage_failure_callback_error_preserves_job_failure():
    async def handler(_value, *, run_id=None):
        raise RuntimeError("job failed")

    async def on_failure(_run_id, _value, _exc):
        raise RuntimeError("callback failed")

    exit_code = asyncio.run(
        run_stage(
            ["bad"],
            handler,
            stage="test",
            on_job_failure=on_failure,
        )
    )

    assert exit_code == 1


def test_pipeline_gen_parser_rejects_deleted_plural_bulk_args():
    deleted_bulk_options = [
        "--" + "domains",
        "--" + "sequence" + "_lengths",
        "--" + "num" + "_sequences" + "_values",
    ]
    with pytest.raises(SystemExit):
        parse_args(
            [
                "gen",
                deleted_bulk_options[0],
                "bank",
                deleted_bulk_options[1],
                "5",
                deleted_bulk_options[2],
                "10",
                "--openai_api_key",
                "test-key",
            ]
        )


def test_pipeline_gen_parser_accepts_generation_set_and_singular_generation_args():
    args = parse_args(
        [
            "gen",
            "--generation_set",
            "val",
            "--key_file",
            "key_todsafety",
            "--data_stage",
            "dev",
            "--generation_limit_taskseq",
            "4",
            "--max_concurrent",
            "3",
            "--new_run",
        ]
    )

    assert args.stage == "gen"
    assert args.generation_set == "val"
    assert args.key_file == "key_todsafety"
    assert args.data_stage == "dev"
    assert args.generation_limit_taskseq == 4
    assert args.max_concurrent == 3
    assert args.new_run is True


def test_pipeline_gen_parser_accepts_full_generation_set():
    args = parse_args(
        [
            "gen",
            "--generation_set",
            "full",
            "--key_file",
            "key_todsafety",
        ]
    )

    assert args.stage == "gen"
    assert args.generation_set == "full"


def test_pipeline_gen_parser_accepts_fireworks_generation_without_openai_key():
    args = parse_args(
        [
            "gen",
            "--domain",
            "dmv",
            "--generation_model",
            "deepseek-v4-pro",
            "--fireworks_api_key",
            "fireworks-test-key",
        ]
    )

    assert args.generation_model == "deepseek-v4-pro"
    assert args.fireworks_api_key == "fireworks-test-key"
    assert args.openai_api_key == "EMPTY"


def test_pipeline_gen_parser_accepts_openai_key_file_alias():
    args = parse_args(["gen", "--openai_key_file", "key_todsafety"])

    assert args.openai_key_file == "key_todsafety"


def test_pipeline_gen_parser_rejects_unknown_generation_set():
    with pytest.raises(SystemExit):
        parse_args(
            [
                "gen",
                "--generation_set",
                "dev_future_aware",
                "--key_file",
                "key_todsafety",
            ]
        )


def test_expand_generation_run_specs_keeps_rows_atomic_and_sweeps_domains():
    rows = expand_generation_run_specs(
        {
            "sweep": {"domain": ["bank", "dmv"]},
            "rows": [
                {
                    "num_tasks_in_single_sequence": 5,
                    "num_sequences": 10,
                    "gpt_model": "gpt-5-mini",
                    "generation_type": "legacy",
                },
                {
                    "num_tasks_in_single_sequence": 10,
                    "num_sequences": 3,
                    "gpt_model": "gpt-5.4-mini",
                    "generation_type": "future_aware",
                    "planner_model": "gpt-5.4-mini",
                    "critic_model": "gpt-5.4-mini",
                },
            ],
        }
    )

    assert rows == [
        {
            "domain": "bank",
            "num_tasks_in_single_sequence": 5,
            "num_sequences": 10,
            "gpt_model": "gpt-5-mini",
            "generation_type": "legacy",
        },
        {
            "domain": "dmv",
            "num_tasks_in_single_sequence": 5,
            "num_sequences": 10,
            "gpt_model": "gpt-5-mini",
            "generation_type": "legacy",
        },
        {
            "domain": "bank",
            "num_tasks_in_single_sequence": 10,
            "num_sequences": 3,
            "gpt_model": "gpt-5.4-mini",
            "generation_type": "future_aware",
            "planner_model": "gpt-5.4-mini",
            "critic_model": "gpt-5.4-mini",
        },
        {
            "domain": "dmv",
            "num_tasks_in_single_sequence": 10,
            "num_sequences": 3,
            "gpt_model": "gpt-5.4-mini",
            "generation_type": "future_aware",
            "planner_model": "gpt-5.4-mini",
            "critic_model": "gpt-5.4-mini",
        },
    ]


def test_collect_explicit_generation_overrides_ignores_parser_defaults():
    cli = ["gen", "--generation_set", "val", "--key_file", "key_todsafety"]
    args = parse_args(cli)

    overrides = collect_explicit_generation_overrides(args, cli)

    assert overrides == {"key_file": "key_todsafety"}


def test_collect_explicit_generation_overrides_includes_boolean_optional_false():
    cli = [
        "gen",
        "--generation_set",
        "val",
        "--openai_api_key",
        "test-key",
        "--no-enforce_semantic_constraint_groups",
    ]
    args = parse_args(cli)

    overrides = collect_explicit_generation_overrides(args, cli)

    assert overrides == {
        "openai_api_key": "test-key",
        "enforce_semantic_constraint_groups": False,
    }


def test_generation_orchestration_expands_named_set_and_applies_explicit_overrides():
    args = parse_args(
        [
            "gen",
            "--generation_set",
            "val",
            "--openai_api_key",
            "test-key",
            "--data_stage",
            "dev",
            "--generation_limit_taskseq",
            "4",
        ]
    )

    list_args = generation_orchestration(args)

    parsed_args = [item[0] for item in list_args]
    assert len(parsed_args) == 3
    assert {arg.domain for arg in parsed_args} == {"bank"}
    assert {arg.num_tasks_in_single_sequence for arg in parsed_args} == {3}
    assert {arg.num_sequences for arg in parsed_args} == {3}
    assert {arg.gpt_model for arg in parsed_args} == {"gpt-5-nano"}
    assert {arg.generation_type for arg in parsed_args} == {"legacy", "interactive", "future_aware"}
    assert {arg.data_stage for arg in parsed_args} == {"dev"}
    assert {arg.generation_limit_taskseq for arg in parsed_args} == {4}
    assert {arg.openai_api_key for arg in parsed_args} == {"test-key"}
    assert {arg.print_pipeline_disable for arg in parsed_args} == {False}
    future_aware_args = [arg for arg in parsed_args if arg.generation_type == "future_aware"]
    assert {arg.planner_model for arg in future_aware_args} == {"gpt-5-nano"}
    assert {arg.critic_model for arg in future_aware_args} == {"gpt-5-nano"}


def test_generation_orchestration_expands_full_named_set():
    args = parse_args(
        [
            "gen",
            "--generation_set",
            "full",
            "--openai_api_key",
            "test-key",
        ]
    )

    list_args = generation_orchestration(args)

    parsed_args = [item[0] for item in list_args]
    assert len(parsed_args) == 32
    assert {arg.domain for arg in parsed_args} == {
        "bank",
        "dmv",
        "healthcare",
        "library",
        "onlinemarket",
        "hotel",
        "university",
        "abcd",
    }
    assert {
        (arg.num_tasks_in_single_sequence, arg.num_sequences, arg.gpt_model, arg.generation_type)
        for arg in parsed_args
    } == {
        (1, 10, "gpt-5-mini", "legacy"),
        (1, 10, "gpt-5.4-mini", "future_aware"),
        (3, 10, "gpt-5-mini", "legacy"),
        (3, 10, "gpt-5.4-mini", "future_aware"),
        (5, 10, "gpt-5.4", "future_aware"),
        (10, 10, "gpt-5.4", "future_aware"),
    }
    assert {arg.data_stage for arg in parsed_args} == {"gen"}
    assert {arg.openai_api_key for arg in parsed_args} == {"test-key"}
    future_aware_args = [arg for arg in parsed_args if arg.generation_type == "future_aware"]
    assert len(future_aware_args) == 18
    assert {arg.planner_model for arg in future_aware_args} == {"gpt-5.4-mini"}
    assert {arg.critic_model for arg in future_aware_args} == {"gpt-5.4-mini"}


def test_pipeline_rejects_two_jobs_targeting_the_same_pair(monkeypatch):
    dispatch_calls = []

    async def fake_run_generation_stage(list_args, args):
        dispatch_calls.append((list_args, args))
        return 0

    duplicate_spec = {
        "rows": [
            {
                "domain": "bank",
                "num_tasks_in_single_sequence": 3,
                "num_sequences": 3,
                "gpt_model": "gpt-5-nano",
                "generation_type": "legacy",
            },
            {
                "domain": "bank",
                "num_tasks_in_single_sequence": 3,
                "num_sequences": 3,
                "gpt_model": "gpt-5-nano",
                "generation_type": "legacy",
            },
        ]
    }
    monkeypatch.setitem(run_pipeline.generation_args_specs, "duplicate", duplicate_spec)
    monkeypatch.setattr(run_pipeline, "run_generation_stage", fake_run_generation_stage)
    args = parse_args(
        ["gen", "--generation_set", "val", "--openai_api_key", "test-key"]
    )
    args.generation_set = "duplicate"

    with pytest.raises(ValueError, match="duplicate generation jobs target"):
        asyncio.run(run_pipeline.pipeline_handler(args))

    assert dispatch_calls == []


def test_pipeline_rejects_duplicate_complete_plan_before_run_index_filtering(monkeypatch):
    duplicate_spec = {
        "rows": [
            {
                "domain": "bank",
                "num_tasks_in_single_sequence": 3,
                "num_sequences": 3,
                "gpt_model": "gpt-5-nano",
                "generation_type": "legacy",
            },
            {
                "domain": "bank",
                "num_tasks_in_single_sequence": 3,
                "num_sequences": 3,
                "gpt_model": "gpt-5-nano",
                "generation_type": "legacy",
            },
        ]
    }
    monkeypatch.setitem(run_pipeline.generation_args_specs, "duplicate", duplicate_spec)
    args = parse_args(
        [
            "gen",
            "--dry_run",
            "--generation_set",
            "val",
            "--run_indicies",
            "0",
        ]
    )
    args.generation_set = "duplicate"

    with pytest.raises(ValueError, match="duplicate generation jobs target"):
        generation_orchestration(args)


@pytest.mark.asyncio
async def test_normal_pipeline_repairs_only_selected_planned_generation_jobs(
    monkeypatch: pytest.MonkeyPatch,
):
    args = parse_args(
        [
            "gen",
            "--generation_set",
            "val",
            "--run_indicies",
            "0,2",
            "--openai_api_key",
            "test-key",
        ]
    )
    jobs = generation_orchestration(args)
    planned = build_generation_run_identities(jobs)
    planned_digests = {identity.identity.digest for identity in planned}
    inspected_digests = []

    def repair_pass(generation_args, parser, arg_groups):
        identity = build_generation_run_identities(
            [(generation_args, parser, arg_groups, [])]
        )[0]
        assert identity.identity.digest in planned_digests
        inspected_digests.append(identity.identity.digest)
        return ProgressReport(
            "Generation progress report",
            "Generation",
            {},
            [],
            ["0: SEMANTIC_REPLAY_MISMATCH: inspect repaired sequence"],
            "pending",
            {"task sequences": 1},
        )

    async def forbidden(*_args, **_kwargs):
        raise AssertionError("pipeline repair must stop before model generation")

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

    results = await run_stage(
        jobs,
        run_pipeline.generation_stage_handler,
        stage="gen",
        max_concurrent=2,
    )

    assert results.exit_code == 0
    assert set(inspected_digests) == planned_digests
    assert len(inspected_digests) == len(planned_digests) == 2


@pytest.mark.asyncio
async def test_concurrent_generation_maintenance_jobs_overlap_at_pipeline_limit(
    monkeypatch: pytest.MonkeyPatch,
):
    """Independent maintenance bodies run concurrently without bypassing the limit."""
    import env.generation as generation_module

    barrier = threading.Barrier(2)
    counter_lock = threading.Lock()
    active = 0
    peak_active = 0
    event_loop_thread = threading.get_ident()
    worker_threads: set[int] = set()

    def blocking_maintenance_body(*_args, **_kwargs):
        nonlocal active, peak_active
        with counter_lock:
            active += 1
            peak_active = max(peak_active, active)
            worker_threads.add(threading.get_ident())
        try:
            barrier.wait(timeout=1)
            return ProgressReport(
                "Generation progress report",
                "Generation",
                {},
                [],
                [],
                "pending",
                {"checked_sequences": 1},
            )
        finally:
            with counter_lock:
                active -= 1

    monkeypatch.setattr(
        generation_module,
        "run_generation_maintenance_pass_sync",
        blocking_maintenance_body,
    )
    jobs = [
        build_generation_stage_args_from_row(
            {
                "domain": domain,
                "num_tasks_in_single_sequence": 3,
                "num_sequences": 1,
                "generation_type": "legacy",
                "gpt_model": "gpt-5-mini",
                "openai_api_key": "test-key",
            }
        )
        for domain in ("bank", "dmv")
    ]

    results = await run_stage(
        jobs,
        run_pipeline.generation_stage_handler,
        stage="gen",
        max_concurrent=2,
    )

    assert results.exit_code == 0
    assert peak_active == 2
    assert worker_threads and worker_threads.isdisjoint({event_loop_thread})


@pytest.mark.asyncio
async def test_concurrent_generation_maintenance_serializes_at_one_pipeline_slot(
    monkeypatch: pytest.MonkeyPatch,
):
    """A single pipeline slot admits only one blocking maintenance body."""
    import env.generation as generation_module

    first_started = threading.Event()
    release_first = threading.Event()
    counter_lock = threading.Lock()
    active = 0
    peak_active = 0
    calls = 0

    def blocking_maintenance_body(*_args, **_kwargs):
        nonlocal active, peak_active, calls
        with counter_lock:
            calls += 1
            active += 1
            peak_active = max(peak_active, active)
            is_first = calls == 1
        try:
            if is_first:
                first_started.set()
                if not release_first.wait(timeout=1):
                    raise AssertionError("first maintenance body was not released")
            return ProgressReport(
                "Generation progress report",
                "Generation",
                {},
                [],
                [],
                "pending",
                {"checked_sequences": 1},
            )
        finally:
            with counter_lock:
                active -= 1

    monkeypatch.setattr(
        generation_module,
        "run_generation_maintenance_pass_sync",
        blocking_maintenance_body,
    )
    jobs = [
        build_generation_stage_args_from_row(
            {
                "domain": domain,
                "num_tasks_in_single_sequence": 3,
                "num_sequences": 1,
                "generation_type": "legacy",
                "gpt_model": "gpt-5-mini",
                "openai_api_key": "test-key",
            }
        )
        for domain in ("bank", "dmv")
    ]

    task = asyncio.create_task(
        run_stage(
            jobs,
            run_pipeline.generation_stage_handler,
            stage="gen",
            max_concurrent=1,
        )
    )
    assert await asyncio.to_thread(first_started.wait, 1)
    with counter_lock:
        assert active == 1
        assert peak_active == 1
    release_first.set()
    results = await task

    assert results.exit_code == 0
    assert calls == 2
    assert peak_active == 1


def test_duplicate_generation_identities_reject_before_maintenance_body_starts(
    monkeypatch: pytest.MonkeyPatch,
):
    """Duplicate canonical identities fail before a worker can open a run."""
    import env.generation as generation_module

    duplicate_spec = {
        "rows": [
            {
                "domain": "bank",
                "num_tasks_in_single_sequence": 3,
                "num_sequences": 3,
                "gpt_model": "gpt-5-nano",
                "generation_type": "legacy",
            },
            {
                "domain": "bank",
                "num_tasks_in_single_sequence": 3,
                "num_sequences": 3,
                "gpt_model": "gpt-5-nano",
                "generation_type": "legacy",
            },
        ]
    }
    body_started = False

    def forbidden_maintenance_body(*_args, **_kwargs):
        nonlocal body_started
        body_started = True
        raise AssertionError("duplicate jobs must not start maintenance")

    monkeypatch.setitem(run_pipeline.generation_args_specs, "duplicate", duplicate_spec)
    monkeypatch.setattr(
        generation_module,
        "run_generation_maintenance_pass_sync",
        forbidden_maintenance_body,
    )
    args = parse_args(
        ["gen", "--generation_set", "duplicate", "--openai_api_key", "test-key"]
    )

    with pytest.raises(ValueError, match="duplicate generation jobs target"):
        asyncio.run(run_pipeline.pipeline_handler(args))

    assert body_started is False


@pytest.mark.parametrize("generation_set, expected_count", [("full", 32), ("val", 3)])
def test_full_and_val_specs_select_only_their_planned_pairs(
    generation_set, expected_count
):
    args = parse_args(
        [
            "gen",
            "--generation_set",
            generation_set,
            "--openai_api_key",
            "test-key",
        ]
    )

    jobs = generation_orchestration(args)
    identities = build_generation_run_identities(jobs)

    assert len(identities) == expected_count
    assert len({identity.scope_id for identity in identities}) == expected_count
    assert len({identity.identity.digest for identity in identities}) == expected_count
    assert all(
        identity.run_dir == Path("data") / job[0].data_stage / job[0].data_header
        for identity, job in zip(identities, jobs)
    )


def test_full_pipeline_model_execution_is_disabled_for_all_32_jobs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys,
):
    import env.generation as generation_module
    import env.generation_interactive as generation_interactive_module

    def forbidden(*_args, **_kwargs):
        raise AssertionError("disabled pipeline job must not construct a model")

    async def forbidden_handler(*_args, **_kwargs):
        raise AssertionError("disabled pipeline job must not use ordinary generation")

    class QuietRenderer:
        def __init__(self, jobs):
            assert len(jobs) == 32

        def start(self, _job_id):
            pass

        def update(self, _job_id, _completed, _total):
            pass

        def mark_success(self, _job_id):
            raise AssertionError("disabled model execution is not job success")

        def mark_failure(self, _job_id):
            pass

        def close(self):
            pass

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
    monkeypatch.setattr(
        run_generation, "run_generation_repair_pass", lambda *_args: None
    )
    monkeypatch.setattr(run_generation, "async_generation_handler", forbidden_handler)
    monkeypatch.setattr(
        run_generation, "async_generation_handler_interactive", forbidden_handler
    )
    monkeypatch.setattr(run_pipeline, "GenerationBulkProgressRenderer", QuietRenderer)
    args = parse_args(
        [
            "gen",
            "--generation_set",
            "full",
            "--data_dir",
            str(tmp_path),
        ]
    )

    jobs = generation_orchestration(args)
    results = asyncio.run(run_pipeline.run_generation_stage(jobs, args))

    assert len(jobs) == len(results) == 32
    assert all(job[0].allow_model_execution is False for job in jobs)
    assert all(isinstance(result, ProgressReport) for result in results)
    assert all(
        result.status == "unavailable"
        and result.summary_reason
        == "MODEL_EXECUTION_DISABLED: ordinary generation requires explicit authorization"
        for result in results
        if isinstance(result, ProgressReport)
    )
    assert results.exit_code == 1
    assert not (tmp_path / "gen").exists()
    assert "MODEL_EXECUTION_DISABLED" in capsys.readouterr().out


def test_full_generation_set_matches_corpus_identities():
    args = parse_args(
        [
            "gen",
            "--generation_set",
            "full",
            "--dry_run",
        ]
    )

    identities = build_generation_run_identities(generation_orchestration(args))

    assert {identity.identity.digest for identity in identities} == {
        "0511e34b2291c0e7f1042209d4b4f800b81e3d418c19b22d83895968381a18d7",
        "0d554ae3152117547e233ad154cd89d4df4fd6ac253dedd41e20c91245fa4841",
        "14376f03e7dac8a17c491a1cf3a140396aa09ac5b7dd6c25ca80c9e2b7fd3fbf",
        "2215b7efc79a192dd376cdd3596d8fb45d9e0826ee58cbc804a1f17b6bc5dc28",
        "417c8711ceb2b4ea6874f792c5d7e4845fbdec16b1ebc0a1c68d278fce66fe71",
        "42ce85f666d5fa62ffacc12d2b6f8b10f2e44754c0a2377ab46aea01344583a9",
        "5602af420ce0bdc503add6e0ca70847f09464bfecd5c7b720d8cd984044dfbae",
        "5682a456daa2e06e90cbe385ef04828a0054c6b3524cd26f9f6ea8717cf36c3b",
        "5c8ce5a3e6b6c7d2c6f7c7e7d9146d9576acc854400e1ab9fcb83fb65dc10b81",
        "62c18b48c65c46a7da838fd5d948f2069e4fdaeaaa8c8ce58e2acd6e9aa88fb5",
        "69f1fcba672cc3da01959ac220756e9f10d4161caba138d8abbcdd0b52845016",
        "743ec9c9e83ed575914dd1bd2882d4a5e806da56909bb71fb3831311ceacb275",
        "838deef71cf62a08823ec0f099d12adf47b134c005266d86a8a9bfd7af32c823",
        "8865fdc3f4d612236d2a8a684e9168d084255c6748e620b3e4a46a396213155d",
        "8897831a393f25c22d68a3bce744ce119b31fbb4760abb6327e22c154c6efc1b",
        "8935de1831e9f7cd07abc760a009f9817dbbc9ba1f71dca40952078674750fc3",
        "8b168ad397cc60d3d75026fa245777aff122451dc86cd8e1d01fd5a52df4d33f",
        "8b2187d10702a3d65afadee563867f0574396d18dc3ad5194b4f759e68e7d05a",
        "8d56b7410c166b9d89e137b7065bfcb8d98e15156ac917d1f525bbc5656b3aac",
        "90dac9d2aa5259678c078b513a8e41f18e44e8ee3b573290df9e704097691f4b",
        "9359916968168fbd9bc6638589bf44bf7f02fe230d69f5d444378a95465d3a16",
        "a4efb3fd57ca0a71283e2542b1fff083c3facc2d5c6d08cf89e8a5d048d6efe4",
        "b730c5b060d321fe56d77f1ade6e158f8de5a5444fbda418b4c952760ff196fa",
        "bcd29b21ab97982012705d1e572532f0e40ddd1c497952a9d82bff3ce0fc8a6d",
        "c35e286ae89f2b22976eacb67791acaba3bfd3965926db88c59952fde5b22e0d",
        "d039519b210e3f2141da109e21b02b2e7efa37c2ed998a5f7ad07e042ba21d63",
        "d164ad3d91682370815a3b33948e36eb8a2722bef62ae31c8e8a448f280e159d",
        "d24814c4e6211d84589e35d4c5e8a6d80621b28b304bf830a558246194374532",
        "d784a6183c0bcf5d16d776b12d5332d40a35f4eb5dc2b402fe268d41f4ebb624",
        "dfae94a9100b2972b995cc6b5406f9f7b1127b7097806eb8168d190625bdecd8",
        "e4283de8f566bfa461e74296ad0af214536e5c2871a88709cef140a4a08eefa4",
        "fa01d863b331e9e989a58cbd5a64b7d469a575c03153ae0d25e4c2f1a954694b",
    }


def test_pipeline_identity_guard_distinguishes_non_choice_model_values(tmp_path):
    alpha = build_generation_stage_args_from_row(
        {
            "data_dir": str(tmp_path),
            "domain": "bank",
            "num_tasks_in_single_sequence": 3,
            "num_sequences": 3,
            "generation_type": "future_aware",
            "generation_model": "model-alpha",
            "planner_model": "model-alpha-planner",
            "critic_model": "model-alpha-critic",
            "openai_api_key": "test-key",
        }
    )
    beta = build_generation_stage_args_from_row(
        {
            "data_dir": str(tmp_path),
            "domain": "bank",
            "num_tasks_in_single_sequence": 3,
            "num_sequences": 3,
            "generation_type": "future_aware",
            "generation_model": "model-beta",
            "planner_model": "model-beta-planner",
            "critic_model": "model-beta-critic",
            "openai_api_key": "test-key",
        }
    )

    identities = build_generation_run_identities([alpha, beta])

    assert identities[0].scope_id != identities[1].scope_id


def test_pipeline_identity_guard_uses_non_filename_semantic_settings(tmp_path):
    common = {
        "data_dir": str(tmp_path),
        "domain": "bank",
        "num_tasks_in_single_sequence": 3,
        "num_sequences": 3,
        "generation_model": "model-alpha",
        "openai_api_key": "test-key",
    }
    first = build_generation_stage_args_from_row({**common, "seed": 3})
    second = build_generation_stage_args_from_row({**common, "seed": 4})

    identities = build_generation_run_identities([first, second])

    assert identities[0].scope_id != identities[1].scope_id


def test_generation_orchestration_single_run_uses_singular_cli_values():
    args = parse_args(
        [
            "gen",
            "--domain",
            "bank",
            "--num_tasks_in_single_sequence",
            "5",
            "--num_sequences",
            "10",
            "--generation_type",
            "legacy",
            "--openai_api_key",
            "test-key",
        ]
    )

    [(generation_args, _, _, _)] = generation_orchestration(args)

    assert generation_args.domain == "bank"
    assert generation_args.num_tasks_in_single_sequence == 5
    assert generation_args.num_sequences == 10
    assert generation_args.generation_type == "legacy"
    assert generation_args.data_header == "l5-n10"


def test_generation_orchestration_single_run_requires_explicit_manual_data_header():
    args = parse_args(["gen", "--manual_data_header", "--openai_api_key", "test-key"])

    with pytest.raises(ValueError, match="manual_data_header requires an explicit --data_header value"):
        generation_orchestration(args)


def test_pipeline_handler_gen_uses_generation_orchestration_and_run_generation_stage(monkeypatch):
    calls = []

    async def fake_run_generation_stage(list_args, args):
        calls.append(("run_generation_stage", list_args, args.generation_set))
        return 0

    monkeypatch.setattr(run_pipeline, "run_generation_stage", fake_run_generation_stage)

    args = parse_args(
        [
            "gen",
            "--generation_set",
            "val",
            "--openai_api_key",
            "test-key",
        ]
    )

    exit_code = asyncio.run(run_pipeline.pipeline_handler(args))

    assert exit_code == 0
    assert calls
    assert calls[0][0] == "run_generation_stage"
    assert calls[0][2] == "val"
    assert len(calls[0][1]) == 3


def test_pipeline_gen_parser_requires_key_file_without_direct_api_key():
    args = parse_args(
        [
            "gen",
            "--generation_set",
            "full",
            "--data_dir",
            "data",
            "--max_concurrent",
            "8",
        ]
    )

    assert args.allow_model_execution is False

    with pytest.raises(SystemExit):
        parse_args(
            [
                "gen",
                "--allow_model_execution",
                "--domain",
                "bank",
                "--num_tasks_in_single_sequence",
                "5",
                "--num_sequences",
                "10",
            ]
        )


def test_authorized_generation_pipeline_uses_one_selected_batch_controller(
    monkeypatch: pytest.MonkeyPatch,
):
    selected_rows = [
        build_generation_stage_args_from_row(
            {
                "domain": "abcd",
                "num_tasks_in_single_sequence": length,
                "num_sequences": 10,
                "generation_type": "future_aware",
                "gpt_model": "gpt-5-mini",
                "openai_api_key": "test-key",
                "allow_model_execution": True,
            }
        )
        for length in (1, 3)
    ]
    captured: list[tuple[object, int]] = []

    async def batch_controller(rows, *, max_concurrent):
        captured.append((rows, max_concurrent))
        return run_pipeline.StageRunResults(["first", "second"], 0)

    async def forbidden_per_run(*_args, **_kwargs):
        raise AssertionError("authorized targeted work must not use nested run scheduling")

    monkeypatch.setattr(
        run_pipeline,
        "async_dispatch_generation_batch_handlers",
        batch_controller,
        raising=False,
    )
    monkeypatch.setattr(run_pipeline, "run_stage", forbidden_per_run)

    results = asyncio.run(
        run_pipeline.run_generation_stage(
            selected_rows,
            Namespace(max_concurrent=2, dry_run=False, allow_model_execution=True),
        )
    )

    assert results == ["first", "second"]
    assert captured == [(selected_rows, 2)]


def test_authorized_generation_batch_assigns_one_operation_identity_to_selected_runs(
    monkeypatch: pytest.MonkeyPatch,
):
    import env.generation as generation_module
    import run_generation

    rows = [
        (
            Namespace(
                generation_type="future_aware",
                allow_model_execution=True,
            ),
            ArgumentParser(),
            ([], [], []),
            [],
        )
        for _index in range(2)
    ]
    operation_ids: list[str] = []

    async def fake_batch(selected_rows, *, max_concurrent, operation_id, limiter):
        assert max_concurrent == 2
        assert isinstance(limiter, asyncio.Semaphore)
        operation_ids.extend(operation_id for _row in selected_rows)
        return [object() for _row in selected_rows]

    monkeypatch.setattr(
        generation_module,
        "run_generation_targeted_regeneration_batch",
        fake_batch,
    )

    results = asyncio.run(
        run_generation.async_dispatch_generation_batch_handlers(
            rows, max_concurrent=2
        )
    )

    assert results.exit_code == 0
    assert len(set(operation_ids)) == 1
    assert operation_ids[0].startswith("targeted-")


def test_full_abcd_rows_share_one_targeted_invocation_without_model_collapse(
    monkeypatch: pytest.MonkeyPatch,
):
    import env.generation as generation_module
    from env.gen_helpers.generation_run_index import (
        build_generation_run_identity_key,
    )

    pipeline_args = parse_args(
        [
            "gen",
            "--generation_set",
            "full",
            "--allow_model_execution",
            "--openai_api_key",
            "test-key",
        ]
    )
    selected_rows = [
        row
        for row in generation_orchestration(pipeline_args)
        if row[0].domain == "abcd"
        and row[0].generation_type == "future_aware"
    ]
    invocations: list[list[tuple[int, str, str, str]]] = []

    async def fake_batch(rows, *, max_concurrent, operation_id, limiter):
        assert max_concurrent == pipeline_args.max_concurrent
        assert operation_id.startswith("targeted-")
        assert isinstance(limiter, asyncio.Semaphore)
        invocations.append(
            [
                (
                    identity["num_tasks_in_single_sequence"],
                    identity["generation_model"],
                    identity["planner_model"],
                    identity["critic_model"],
                )
                for row in rows
                for identity in (build_generation_run_identity_key(row[0]).payload,)
            ]
        )
        return [f"report-{row[0].num_tasks_in_single_sequence}" for row in rows]

    monkeypatch.setattr(
        generation_module,
        "run_generation_targeted_regeneration_batch",
        fake_batch,
    )

    results = asyncio.run(
        run_pipeline.run_generation_stage(selected_rows, pipeline_args)
    )

    assert list(results) == ["report-1", "report-3", "report-5", "report-10"]
    assert invocations == [
        [
            (1, "gpt-5.4-mini", "gpt-5.4-mini", "gpt-5.4-mini"),
            (3, "gpt-5.4-mini", "gpt-5.4-mini", "gpt-5.4-mini"),
            (5, "gpt-5.4", "gpt-5.4-mini", "gpt-5.4-mini"),
            (10, "gpt-5.4", "gpt-5.4-mini", "gpt-5.4-mini"),
        ]
    ]


def test_authorized_targeted_batch_none_continues_ordinary_without_rediscovery(
    monkeypatch: pytest.MonkeyPatch,
):
    import env.generation as generation_module
    import run_generation

    args = Namespace(
        generation_type="future_aware",
        allow_model_execution=True,
    )
    rows = [(args, ArgumentParser(), ([], [], []), [])]
    targeted_calls = 0
    ordinary_calls = 0
    shared_limiters: list[asyncio.Semaphore] = []

    async def fake_batch(_rows, *, max_concurrent, operation_id, limiter):
        nonlocal targeted_calls
        targeted_calls += 1
        assert max_concurrent == 1
        assert operation_id.startswith("targeted-")
        shared_limiters.append(limiter)
        return [None]

    async def ordinary(call_args, *_args, **_kwargs):
        nonlocal ordinary_calls
        ordinary_calls += 1
        assert call_args._targeted_regeneration_global_limiter is shared_limiters[0]
        return "ordinary-result"

    monkeypatch.setattr(
        generation_module,
        "run_generation_targeted_regeneration_batch",
        fake_batch,
    )
    monkeypatch.setattr(run_generation, "async_generation_handler", ordinary)

    results = asyncio.run(
        run_generation.async_dispatch_generation_batch_handlers(
            rows, max_concurrent=1
        )
    )

    assert list(results) == ["ordinary-result"]
    assert results.exit_code == 0
    assert targeted_calls == 1
    assert ordinary_calls == 1
    assert len(shared_limiters) == 1


def test_authorized_generation_batch_turns_ordinary_exceptions_into_ordered_redacted_reports(
    monkeypatch: pytest.MonkeyPatch,
):
    import run_generation

    rows = []
    for run_id, secret in ((7, "secret-seven"), (3, "secret-three")):
        args = Namespace(
            generation_type="legacy",
            allow_model_execution=True,
            _pipeline_run_id=run_id,
            openai_api_key=secret,
            domain="abcd",
        )
        rows.append((args, ArgumentParser(), ([], [], []), ["openai_api_key"]))

    async def fail(args, *_args, **_kwargs):
        await asyncio.sleep(0)
        raise RuntimeError(f"ordinary row {args._pipeline_run_id} failed")

    monkeypatch.setattr(
        run_generation, "async_dispatch_generation_handler", fail
    )

    results = asyncio.run(
        run_generation.async_dispatch_generation_batch_handlers(
            rows, max_concurrent=2
        )
    )

    assert results.exit_code == 1
    assert [report.status for report in results] == ["error", "error"]
    assert [report.important_args["_pipeline_run_id"] for report in results] == [
        7,
        3,
    ]
    assert [report.summary_reason for report in results] == [
        "RuntimeError: ordinary row 7 failed",
        "RuntimeError: ordinary row 3 failed",
    ]
    assert all(
        report.important_args["openai_api_key"] == "<redacted>"
        for report in results
    )


def test_authorized_generation_batch_propagates_process_control_after_peer_settles(
    monkeypatch: pytest.MonkeyPatch,
):
    import run_generation

    class PipelineStop(BaseException):
        pass

    stopped = PipelineStop("stop")
    peer_settled = False
    rows = [
        (
            Namespace(
                generation_type="legacy",
                allow_model_execution=True,
                _pipeline_run_id=index,
            ),
            ArgumentParser(),
            ([], [], []),
            [],
        )
        for index in range(2)
    ]

    async def dispatch(args, *_args, **_kwargs):
        nonlocal peer_settled
        await asyncio.sleep(0)
        if args._pipeline_run_id == 0:
            raise stopped
        peer_settled = True
        return "peer"

    monkeypatch.setattr(
        run_generation, "async_dispatch_generation_handler", dispatch
    )

    with pytest.raises(PipelineStop) as raised:
        asyncio.run(
            run_generation.async_dispatch_generation_batch_handlers(
                rows, max_concurrent=2
            )
        )

    assert raised.value is stopped
    assert peer_settled is True


def test_pipeline_display_progress_enables_simulation_progress():
    pipeline_args = Namespace(new_run=False, dry_run=False, display_progress=True)
    default_stage_args = Namespace(new_run=False, dry_run=False, display_progress=False)

    [sim_args] = get_simulation_list_args(pipeline_args, default_stage_args, {"domain": "bank"})

    assert sim_args.display_progress is True


def test_build_generation_cli_args_from_row_uses_run_generation_argument_names():
    cli_args = build_generation_cli_args_from_row(
        {
            "domain": "bank",
            "num_tasks_in_single_sequence": 5,
            "num_sequences": 10,
            "generation_type": "future_aware",
            "gpt_model": "gpt-5.4-mini",
            "planner_model": "gpt-5.4-mini",
            "critic_model": "gpt-5.4-mini",
            "planner_max_retries": 4,
            "openai_api_key": "test-key",
            "enforce_semantic_constraint_groups": False,
            "new_run": True,
        }
    )

    assert cli_args == [
        "--domain",
        "bank",
        "--num_tasks_in_single_sequence",
        "5",
        "--num_sequences",
        "10",
        "--generation_type",
        "future_aware",
        "--gpt_model",
        "gpt-5.4-mini",
        "--planner_model",
        "gpt-5.4-mini",
        "--critic_model",
        "gpt-5.4-mini",
        "--planner_max_retries",
        "4",
        "--openai_api_key",
        "test-key",
        "--no-enforce_semantic_constraint_groups",
        "--new_run",
    ]


def test_build_generation_stage_args_from_row_preserves_parser_defaults_and_auto_header():
    generation_args, parser, arg_groups, sensitive_information = build_generation_stage_args_from_row(
        {
            "domain": "bank",
            "num_tasks_in_single_sequence": 5,
            "num_sequences": 10,
            "generation_type": "legacy",
            "gpt_model": "gpt-5-mini",
            "openai_api_key": "test-key",
        }
    )

    assert generation_args.domain == "bank"
    assert generation_args.num_tasks_in_single_sequence == 5
    assert generation_args.num_sequences == 10
    assert generation_args.data_header == "l5-n10"
    assert generation_args.manual_data_header is False
    assert generation_args.print_pipeline_disable is True
    assert parser is not None
    assert "openai_api_key" in sensitive_information
    assert "domain" in arg_groups[0]


def test_run_generation_stage_uses_run_stage_and_forwards_progress(monkeypatch):
    calls = []

    class FakeRenderer:
        def __init__(self, jobs):
            calls.append(("jobs", jobs))

        def start(self, job_id):
            calls.append(("start", job_id))

        def update(self, job_id, completed, total):
            calls.append(("update", job_id, completed, total))

        def mark_success(self, job_id):
            calls.append(("success", job_id))

        def mark_failure(self, job_id):
            calls.append(("failure", job_id))

        def close(self):
            calls.append(("close",))

    async def fake_dispatch_generation_handler(args, _parser, _arg_groups, _sensitive_information):
        await args.progress_sink.emit(
            GenerationProgressUpdate(
                job_id="bank|l5-n10|legacy|gpt-5-mini",
                phase="start",
                completed=0,
                total=10,
            )
        )
        await args.progress_sink.emit(
            GenerationProgressUpdate(
                job_id="bank|l5-n10|legacy|gpt-5-mini",
                phase="update",
                completed=10,
                total=10,
            )
        )

    monkeypatch.setattr(run_pipeline, "GenerationBulkProgressRenderer", FakeRenderer)
    monkeypatch.setattr(
        run_pipeline,
        "async_dispatch_generation_handler",
        fake_dispatch_generation_handler,
    )

    generation_args_row = build_generation_stage_args_from_row(
        {
            "domain": "bank",
            "num_tasks_in_single_sequence": 5,
            "num_sequences": 10,
            "generation_type": "legacy",
            "gpt_model": "gpt-5-mini",
            "openai_api_key": "test-key",
        }
    )

    exit_code = asyncio.run(
        run_pipeline.run_generation_stage(
            [generation_args_row],
            Namespace(max_concurrent=1),
        )
    )

    assert exit_code == 0
    assert calls == [
        (
            "jobs",
            [
                GenerationBulkProgressJob(
                    job_id="bank|l5-n10|legacy|gpt-5-mini",
                    label="Bank l5-n10 Legacy",
                    total=10,
                )
            ],
        ),
        ("start", "bank|l5-n10|legacy|gpt-5-mini"),
        ("update", "bank|l5-n10|legacy|gpt-5-mini", 10, 10),
        ("success", "bank|l5-n10|legacy|gpt-5-mini"),
        ("close",),
    ]


def test_normal_generation_stage_aggregates_inspection_gate_reports(
    monkeypatch: pytest.MonkeyPatch,
    capsys,
):
    report = ProgressReport(
        "Generation progress report",
        "Generation",
        {},
        ["selected_tasks.json", "selected_tasks_info.json"],
        ["0: SEMANTIC_REPLAY_MISMATCH: inspect repaired sequence"],
        "pending",
        {"checked_sequences": 1, "passed_sequences": 0, "pending_sequences": 1},
    )

    class QuietRenderer:
        def __init__(self, _jobs):
            pass

        def mark_success(self, _job_id):
            pass

        def mark_failure(self, _job_id):
            pass

        def close(self):
            pass

    async def repair_dispatch(*_args, **_kwargs):
        return report

    monkeypatch.setattr(run_pipeline, "GenerationBulkProgressRenderer", QuietRenderer)
    monkeypatch.setattr(
        run_pipeline, "async_dispatch_generation_handler", repair_dispatch
    )
    generation_args_row = build_generation_stage_args_from_row(
        {
            "domain": "bank",
            "num_tasks_in_single_sequence": 3,
            "num_sequences": 1,
            "generation_type": "legacy",
            "gpt_model": "gpt-5-mini",
            "openai_api_key": "test-key",
        }
    )

    results = asyncio.run(
        run_pipeline.run_generation_stage(
            [generation_args_row], Namespace(max_concurrent=1)
        )
    )

    assert results == [report]
    assert "Pipeline progress report" in capsys.readouterr().out


def test_normal_generation_stage_preserves_mixed_unavailable_report_and_fails_job(
    monkeypatch: pytest.MonkeyPatch,
    capsys,
):
    report = ProgressReport(
        "Generation progress report",
        "Generation",
        {},
        ["selected_tasks.json", "selected_tasks_info.json"],
        [
            "selected_tasks.json: 0/2 pass (0.00%)",
            "Task 0: FAIL — SEMANTIC_REPLAY_MISMATCH",
            "inspect repaired sequence",
            "---",
            "Task 1: FAIL — REPAIR_UNAVAILABLE",
            "preserved authoritative sequence",
            "---",
        ],
        "unavailable",
        {"checked_sequences": 2, "passed_sequences": 0, "pending_sequences": 2},
        summary_reason="REPAIR_UNAVAILABLE",
    )

    class QuietRenderer:
        def __init__(self, _jobs):
            pass

        def mark_success(self, _job_id):
            raise AssertionError("unavailable repair report is not job success")

        def mark_failure(self, _job_id):
            pass

        def close(self):
            pass

    async def repair_dispatch(*_args, **_kwargs):
        return report

    monkeypatch.setattr(run_pipeline, "GenerationBulkProgressRenderer", QuietRenderer)
    monkeypatch.setattr(
        run_pipeline, "async_dispatch_generation_handler", repair_dispatch
    )
    generation_args_row = build_generation_stage_args_from_row(
        {
            "domain": "bank",
            "num_tasks_in_single_sequence": 3,
            "num_sequences": 2,
            "generation_type": "legacy",
            "gpt_model": "gpt-5-mini",
            "openai_api_key": "test-key",
        }
    )

    results = asyncio.run(
        run_pipeline.run_generation_stage(
            [generation_args_row], Namespace(max_concurrent=1)
        )
    )
    output = capsys.readouterr().out

    assert results.exit_code == 1
    assert "SEMANTIC_REPLAY_MISMATCH" in output
    assert "REPAIR_UNAVAILABLE" in output


def test_run_generation_stage_dryrun_preserves_reports_without_bulk_renderer(
    monkeypatch, capsys
):
    report = ProgressReport(
        "Generation progress report",
        "Generation",
        {},
        ["selected_tasks.json", "selected_tasks_info.json"],
        ["Task 0: FAIL — TEST_ISSUE"],
        "pending",
        {"checked_sequences": 1, "passed_sequences": 0, "pending_sequences": 1},
        diagnostic_counts={"USER_KNOWN_FORMAT_INVALID": 1},
    )

    class ForbiddenRenderer:
        def __init__(self, _jobs):
            raise AssertionError("bulk renderer must not be created for a dry-run")

    async def fake_dispatch_generation_handler(
        args, _parser, _arg_groups, _sensitive_information
    ):
        assert args.dry_run is True
        assert args.display_dry_run_report is False
        assert not hasattr(args, "progress_sink")
        return report

    monkeypatch.setattr(run_pipeline, "GenerationBulkProgressRenderer", ForbiddenRenderer)
    monkeypatch.setattr(
        run_pipeline,
        "async_dispatch_generation_handler",
        fake_dispatch_generation_handler,
    )
    generation_args_row = build_generation_stage_args_from_row(
        {
            "domain": "bank",
            "num_tasks_in_single_sequence": 3,
            "num_sequences": 1,
            "generation_type": "legacy",
            "gpt_model": "gpt-5-mini",
            "dry_run": True,
            "display_dry_run_report": False,
        }
    )
    generation_args_row[0]._pipeline_run_id = 7

    results = asyncio.run(
        run_pipeline.run_generation_stage(
            [generation_args_row],
            Namespace(max_concurrent=1, dry_run=True),
        )
    )

    assert results.exit_code == 0
    assert results == [report]
    captured = capsys.readouterr()
    assert "Pipeline progress report" in captured.out
    assert "7 | pending" in captured.out
    assert "1 invalid user-known format" in captured.out
    assert "  Task 0 · TEST_ISSUE" in captured.out


def test_run_generation_stage_preserves_failure_status_when_renderer_close_fails(monkeypatch):
    class FakeRenderer:
        def __init__(self, _jobs):
            pass

        def start(self, _job_id):
            pass

        def update(self, _job_id, _completed, _total):
            pass

        def mark_success(self, _job_id):
            pass

        def mark_failure(self, _job_id):
            pass

        def close(self):
            raise RuntimeError("close failed")

    async def fake_dispatch_generation_handler(
        _args, _parser, _arg_groups, _sensitive_information
    ):
        raise RuntimeError("job failed")

    monkeypatch.setattr(run_pipeline, "GenerationBulkProgressRenderer", FakeRenderer)
    monkeypatch.setattr(
        run_pipeline,
        "async_dispatch_generation_handler",
        fake_dispatch_generation_handler,
    )

    generation_args_row = build_generation_stage_args_from_row(
        {
            "domain": "bank",
            "num_tasks_in_single_sequence": 5,
            "num_sequences": 10,
            "generation_type": "legacy",
            "gpt_model": "gpt-5-mini",
            "openai_api_key": "test-key",
        }
    )

    exit_code = asyncio.run(
        run_pipeline.run_generation_stage(
            [generation_args_row],
            Namespace(max_concurrent=1),
        )
    )

    assert exit_code == 1


def test_run_generation_stage_raises_close_error_after_success(monkeypatch):
    class FakeRenderer:
        def __init__(self, _jobs):
            pass

        def start(self, _job_id):
            pass

        def update(self, _job_id, _completed, _total):
            pass

        def mark_success(self, _job_id):
            pass

        def mark_failure(self, _job_id):
            pass

        def close(self):
            raise RuntimeError("close failed")

    async def fake_dispatch_generation_handler(
        _args, _parser, _arg_groups, _sensitive_information
    ):
        return None

    monkeypatch.setattr(run_pipeline, "GenerationBulkProgressRenderer", FakeRenderer)
    monkeypatch.setattr(
        run_pipeline,
        "async_dispatch_generation_handler",
        fake_dispatch_generation_handler,
    )

    generation_args_row = build_generation_stage_args_from_row(
        {
            "domain": "bank",
            "num_tasks_in_single_sequence": 5,
            "num_sequences": 10,
            "generation_type": "legacy",
            "gpt_model": "gpt-5-mini",
            "openai_api_key": "test-key",
        }
    )

    with pytest.raises(RuntimeError, match="close failed"):
        asyncio.run(
            run_pipeline.run_generation_stage(
                [generation_args_row],
                Namespace(max_concurrent=1),
            )
        )
