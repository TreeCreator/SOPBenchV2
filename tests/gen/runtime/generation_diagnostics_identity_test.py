from argparse import Namespace
import json
import logging
from typing import Any

from env.gen_helpers.generation_diagnostics import (
    build_generation_log_prefix,
    resolve_generation_diagnostics_identity,
    setup_generation_diagnostics,
)
from env.helpers import OptionChecker
from env.generation_interactive import _build_interactive_log_paths
from env.misc_helpers.logs_and_metrics import FileMetricExporter
from env.misc_helpers.data_read_and_write import resolve_current_run_encoding
from run_generation import build_generation_parser, get_generation_arg_groups


class _DummyLogger(logging.Logger):
    def __init__(self):
        super().__init__("testing.generation_diagnostics_identity.dummy")

    def info(self, *_args, **_kwargs):
        return None

    def debug(self, *_args, **_kwargs):
        return None

    def warning(self, *_args, **_kwargs):
        return None

    def error(self, *_args, **_kwargs):
        return None


def _args(tmp_path):
    return Namespace(
        domain="bank",
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="l5-n10",
        new_run=False,
        num_tasks_in_single_sequence=5,
        num_sequences=10,
        dependency_option="random",
        prop_succ_goals=0.75,
        goal_selection_exponent=1.0,
        goal_selection_dep_weight=0.5,
        repla_goal_selection=False,
        generation_limit_task=3,
        generation_limit_taskseq=3,
        failure_mode=1,
        min_taskseq_gensuccprop=0.1,
        gpt_model="gpt-5-mini",
        generation_model="gpt-5-mini",
        temperature=0.4,
        top_p=1.0,
        max_completion_tokens=50000,
        manual_task_input=False,
        manual_task_dir="manual",
        manual_task_file="bank_sequences.json",
        seed=3,
        generation_type="legacy",
        enforce_semantic_constraint_groups=True,
        planner_model=None,
        critic_model=None,
        planner_max_retries=None,
        diagnostics_dir=str(tmp_path / "diagnostics"),
        logs_dir="logs",
        metrics_dir="metrics",
    )


def test_resolve_current_run_encoding_returns_expected_identity(tmp_path):
    parser = build_generation_parser()
    args = _args(tmp_path)
    encoded_arg_keys = [
        "domain",
        "dependency_option",
        "num_tasks_in_single_sequence",
        "num_sequences",
        "prop_succ_goals",
        "goal_selection_exponent",
        "goal_selection_dep_weight",
        "repla_goal_selection",
        "gpt_model",
        "manual_task_input",
        "manual_task_file",
        "generation_type",
        "enforce_semantic_constraint_groups",
        "planner_model",
        "critic_model",
    ]
    identity = resolve_current_run_encoding(
        tmp_path / "gen" / "l5-n10",
        parser,
        args,
        encoded_arg_keys=encoded_arg_keys,
        hidden_arg_keys=["openai_api_key", "key_file"],
        exposed_arg_keys=["domain", "num_tasks_in_single_sequence", "num_sequences"],
        force_write=False,
    )
    assert identity.startswith("bank_5_10")


def test_generation_diagnostics_identity_and_interactive_paths(tmp_path):
    parser = build_generation_parser()
    args = _args(tmp_path)
    encoded_arg_keys = [
        "domain",
        "dependency_option",
        "num_tasks_in_single_sequence",
        "num_sequences",
        "prop_succ_goals",
        "goal_selection_exponent",
        "goal_selection_dep_weight",
        "repla_goal_selection",
        "gpt_model",
        "manual_task_input",
        "manual_task_file",
        "generation_type",
        "enforce_semantic_constraint_groups",
        "planner_model",
        "critic_model",
    ]
    identity = resolve_generation_diagnostics_identity(
        args,
        parser,
        encoded_arg_keys,
        ["openai_api_key", "key_file"],
        ["domain", "num_tasks_in_single_sequence", "num_sequences"],
    )
    interactive_log_path, prompt_log_path = _build_interactive_log_paths(identity, args)
    assert interactive_log_path.endswith(f"generation_interactive_{identity}.jsonl")
    assert prompt_log_path.endswith(f"generation_interactive_{identity}.prompts.jsonl")


def test_generation_diagnostics_identity_is_semantic_and_never_scans_run_directory(
    monkeypatch, tmp_path
):
    import env.gen_helpers.generation_diagnostics as diagnostics_module
    import env.misc_helpers.data_read_and_write as data_read_module

    run_dir = tmp_path / "gen" / "l5-n10"
    run_dir.mkdir(parents=True)
    (run_dir / "unplanned-malformed.json").write_text("{broken", encoding="utf-8")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("generation diagnostics identity must not inspect run files")

    monkeypatch.setattr(
        diagnostics_module, "resolve_current_run_encoding", forbidden, raising=False
    )
    monkeypatch.setattr(data_read_module, "load_run_json_files", forbidden)
    monkeypatch.setattr(data_read_module, "migrate_and_encode_run_jsons", forbidden)

    parser = build_generation_parser()
    encoded, hidden, exposed = get_generation_arg_groups()
    first_args = _args(tmp_path)
    second_args = _args(tmp_path)
    second_args.seed = first_args.seed + 1

    first = resolve_generation_diagnostics_identity(
        first_args, parser, encoded, hidden, exposed
    )
    second = resolve_generation_diagnostics_identity(
        second_args, parser, encoded, hidden, exposed
    )

    assert first.startswith("bank_5_10_")
    assert len(first.removeprefix("bank_5_10_")) == 64
    assert first != second


def test_setup_generation_diagnostics_never_scans_or_migrates_siblings(
    monkeypatch, tmp_path
):
    import env.gen_helpers.generation_diagnostics as diagnostics_module
    import env.misc_helpers.data_read_and_write as data_read_module

    run_dir = tmp_path / "gen" / "l5-n10"
    run_dir.mkdir(parents=True)
    (run_dir / "unplanned-malformed.json").write_text("{broken", encoding="utf-8")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("generation diagnostics setup must not inspect run files")

    monkeypatch.setattr(
        diagnostics_module, "resolve_current_run_encoding", forbidden, raising=False
    )
    monkeypatch.setattr(data_read_module, "load_run_json_files", forbidden)
    monkeypatch.setattr(data_read_module, "migrate_and_encode_run_jsons", forbidden)

    prefixes = []
    logger = _DummyLogger()

    def fake_setup_logger(directory, *args, **kwargs):
        prefixes.append(kwargs["prefix"])
        return logger, str(tmp_path / directory / "generation.log")

    def fake_setup_metrics(_name, exporter_kwargs):
        prefixes.append(exporter_kwargs["metrics_filename_prefix"])
        return object(), object(), {}, str(tmp_path / "metrics.json")

    parser = build_generation_parser()
    args = _args(tmp_path)
    encoded, hidden, exposed = get_generation_arg_groups()
    context = setup_generation_diagnostics(
        args=args,
        parser=parser,
        encoded_arg_keys=encoded,
        hidden_arg_keys=hidden,
        exposed_arg_keys=exposed,
        sensitive_information=[],
        option_checker=OptionChecker(3, 0),
        print_pipeline=False,
        init_color=lambda **_kwargs: None,
        setup_logger_func=fake_setup_logger,
        set_logger_func=lambda _logger: None,
        set_transform_logger_func=lambda _logger: None,
        setup_provider_meter_metrics_func=fake_setup_metrics,
        set_provider_meter_metrics_func=lambda *_args: None,
    )

    assert context.diagnostics_identity.startswith("bank_5_10_")
    assert prefixes == [
        build_generation_log_prefix(args, context.diagnostics_identity, context.timestamp),
        f"generation_transforms_{context.diagnostics_identity}",
        f"generation_{context.diagnostics_identity}",
    ]


def test_build_generation_log_prefix_inserts_timestamp_before_encoding(tmp_path):
    args = _args(tmp_path)

    prefix = build_generation_log_prefix(args, "bank_5_10_abc123", "20260507_123456")

    assert prefix == "geneartaion_bank_5_10_20260507_123456_abc123"


def test_exact_metric_exporter_filename_remains_valid_json_across_reruns(tmp_path):
    exporter = FileMetricExporter(
        str(tmp_path),
        metrics_filename_prefix="generation_bank_5_10_abc",
        include_timestamp=False,
    )
    exporter.shutdown()

    exporter = FileMetricExporter(
        str(tmp_path),
        metrics_filename_prefix="generation_bank_5_10_abc",
        include_timestamp=False,
    )
    exporter.shutdown()

    metrics_path = tmp_path / "generation_bank_5_10_abc.json"
    assert json.loads(metrics_path.read_text(encoding="utf-8")) == []


def test_setup_generation_diagnostics_omits_noncopyable_progress_sink(tmp_path):
    class NonCopyableProgressSink:
        def __deepcopy__(self, _memo):
            raise TypeError("progress sink should not be copied")

    logger = _DummyLogger()

    def fake_setup_logger(directory, *args, **kwargs):
        return logger, str(tmp_path / directory / "generation.log")

    def fake_setup_metrics(_name, exporter_kwargs):
        return object(), object(), {}, str(tmp_path / exporter_kwargs["metrics_filename_prefix"])

    parser = build_generation_parser()
    args = _args(tmp_path)
    args.openai_api_key = "secret-key"
    args.key_file = "key_personal"
    args.progress_sink = NonCopyableProgressSink()
    encoded_arg_keys, hidden_arg_keys, exposed_arg_keys = get_generation_arg_groups()

    context = setup_generation_diagnostics(
        args=args,
        parser=parser,
        encoded_arg_keys=encoded_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        sensitive_information=["openai_api_key"],
        option_checker=OptionChecker(3, 0),
        print_pipeline=False,
        init_color=lambda **_kwargs: None,
        setup_logger_func=fake_setup_logger,
        set_logger_func=lambda _logger: None,
        set_transform_logger_func=lambda _logger: None,
        setup_provider_meter_metrics_func=fake_setup_metrics,
        set_provider_meter_metrics_func=lambda *_args: None,
    )

    assert "progress_sink" not in context.args_dict
    assert "openai_api_key" not in context.args_dict
    assert "key_file" not in context.args_dict


def test_generation_diagnostics_contextvars_isolate_concurrent_loggers(monkeypatch):
    import contextvars
    from env.misc_helpers.logs_and_metrics import get_logger, set_logger

    logger_a = _DummyLogger()
    logger_b = _DummyLogger()

    ctx_a = contextvars.copy_context()
    ctx_b = contextvars.copy_context()
    ctx_a.run(set_logger, logger_a)
    ctx_b.run(set_logger, logger_b)

    assert ctx_a.run(get_logger) is logger_a
    assert ctx_b.run(get_logger) is logger_b


def test_generation_diagnostics_contextvars_isolate_transform_logger_and_metrics():
    import contextvars
    from env.misc_helpers.logs_and_metrics import (
        get_provider_meter_metrics,
        get_transform_logger,
        set_provider_meter_metrics,
        set_transform_logger,
    )

    logger_a = _DummyLogger()
    logger_b = _DummyLogger()
    provider_a: Any = object()
    meter_a: Any = object()
    metrics_a = {"metric": object()}
    provider_b: Any = object()
    meter_b: Any = object()
    metrics_b = {"metric": object()}

    ctx_a = contextvars.copy_context()
    ctx_b = contextvars.copy_context()
    ctx_a.run(set_transform_logger, logger_a)
    ctx_a.run(set_provider_meter_metrics, provider_a, meter_a, metrics_a)
    ctx_b.run(set_transform_logger, logger_b)
    ctx_b.run(set_provider_meter_metrics, provider_b, meter_b, metrics_b)

    assert ctx_a.run(get_transform_logger) is logger_a
    assert ctx_b.run(get_transform_logger) is logger_b
    assert ctx_a.run(get_provider_meter_metrics) == (provider_a, meter_a, metrics_a)
    assert ctx_b.run(get_provider_meter_metrics) == (provider_b, meter_b, metrics_b)
