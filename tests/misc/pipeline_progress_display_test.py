from argparse import Namespace

from env.misc_helpers.pipeline_progress_display import (
    ProgressReport,
    build_generation_progress_report,
    build_pipeline_progress_report,
    get_pipeline_progress_file_label,
)
from env.misc_helpers.pipeline_progress_tracking import GenerationProgressPlan
from env.gen_helpers.generation_dry_run import GenerationValidationPlan


def make_stage_args(name: str) -> Namespace:
    return Namespace(
        domain=name,
        assistant_model="assistant",
        user_model="user",
        num_tasks_in_single_sequence=3,
        num_sequences=2,
        conversation_mode="one-round",
        user_prompting_mode="separate-tasks",
        tool_list="full",
    )

def make_report(status: str, filename: str, counts: dict[str, int] | None = None) -> ProgressReport:
    return ProgressReport(
        "Stage progress report",
        "Stage",
        {},
        [f"stage output: {filename}"],
        [],
        status,
        counts or {},
        None if status != "unavailable" else "source data is missing",
    )

def test_buildpipelineprogressreport_returns_none_without_reports():
    assert build_pipeline_progress_report("sim", [], 2) is None

def test_buildpipelineprogressreport_aggregates_stage_reports():
    reports = [
        (make_stage_args("bank"), make_report("complete", "bank.json")),
        (make_stage_args("dmv"), make_report("pending", "dmv.json", {"interactions": 2, "tasks": 1})),
        (make_stage_args("hotel"), make_report("unavailable", "hotel.json", {"interactions": 1})),
    ]
    report = build_pipeline_progress_report("sim", reports, 4)
    assert report is not None
    assert report.status == "pending"
    assert report.important_args == {
        "stage": "sim",
        "jobs": 4,
        "progress_reports": 3,
    }
    assert report.summary_counts["files"] == 3
    assert report.summary_counts["complete_files"] == 1
    assert report.summary_counts["pending_files"] == 1
    assert report.summary_counts["unavailable_files"] == 1
    assert report.summary_counts["missing_progress_files"] == 2
    assert report.summary_counts["interactions"] == 3
    assert report.summary_counts["tasks"] == 1
    assert any("dmv.json" in line for line in report.body_lines)
    assert "Files checked: 3" in report.body_lines
    assert any("Files with missing progress: 2/3" in line for line in report.body_lines)

def test_buildpipelineprogressreport_marks_all_unavailable_as_unavailable():
    reports = [
        (make_stage_args("bank"), make_report("unavailable", "bank.json")),
        (make_stage_args("dmv"), make_report("unavailable", "dmv.json")),
    ]
    report = build_pipeline_progress_report("eval", reports, 2)
    assert report is not None
    assert report.status == "unavailable"

def test_buildpipelineprogressreport_counts_errors_as_missing_progress():
    reports = [
        (make_stage_args("bank"), make_report("complete", "bank.json")),
        (make_stage_args("dmv"), make_report("error", "dmv.json")),
    ]
    report = build_pipeline_progress_report("sim", reports, 2)
    assert report is not None
    assert report.status == "error"
    assert report.summary_counts["files"] == 2
    assert report.summary_counts["complete_files"] == 1
    assert report.summary_counts["error_files"] == 1
    assert report.summary_counts["missing_progress_files"] == 1
    assert "Error files: 1" in report.body_lines

def test_buildpipelineprogressreport_aligns_run_summary_columns():
    reports = [
        (make_stage_args("bank"), make_report("complete", "bank.json")),
        (make_stage_args("dmv"), make_report("pending", "dmv-long.json", {"tasks": 2})),
    ]
    report = build_pipeline_progress_report("sim", reports, 2, run_ids=[2, 11])
    assert report is not None
    run_lines = report.body_lines[:2]
    assert run_lines[0].startswith(" 2 | complete")
    assert run_lines[1].startswith("11 | pending ")
    separator_positions = [
        [index for index, char in enumerate(line) if char == "|"]
        for line in run_lines
    ]
    assert separator_positions[0] == separator_positions[1]


def test_generation_report_shows_compact_run_summary_and_failed_sequence_detail():
    plan = GenerationProgressPlan(
        sequence_results={
            "0": "PASS",
            "1": "ORIGINAL_DEPENDENCY_DRIFT: refund dependency changed",
            "2": "PASS",
        }
    )

    report = build_generation_progress_report(
        {"num_sequences": 3},
        "/runs/selected_tasks.json",
        "/runs/selected_tasks_info.json",
        plan,
    )

    assert report.status == "pending"
    assert report.summary_counts == {
        "checked_sequences": 3,
        "passed_sequences": 2,
        "pending_sequences": 1,
    }
    assert report.summary_reason == "2 pass; 1 authored dependency drift"
    assert report.diagnostic_counts == {
        "PASS": 2,
        "ORIGINAL_DEPENDENCY_DRIFT": 1,
    }
    assert report.body_lines == [
        "selected_tasks.json:",
        "2 pass",
        "1 authored dependency drift",
        "Task 1: FAIL — ORIGINAL_DEPENDENCY_DRIFT",
        "refund dependency changed",
        "---",
    ]


def test_all_pass_generation_report_collapses_to_run_summary():
    plan = GenerationProgressPlan(
        sequence_results={"0": "PASS", "1": "PASS"}
    )

    report = build_generation_progress_report(
        {"num_sequences": 2},
        "/runs/selected_tasks.json",
        "/runs/selected_tasks_info.json",
        plan,
    )

    assert report.status == "complete"
    assert report.body_lines == ["selected_tasks.json:", "2 pass"]


def test_generation_diagnostic_category_summary_uses_exact_readiness_order_and_wording():
    sequence_results = {
        **{f"pass-{index}": "PASS" for index in range(246)},
        **{
            f"dependency-{index}": "ORIGINAL_DEPENDENCY_DRIFT: historical drift"
            for index in range(60)
        },
        **{
            f"state-filter-{index}": "SEQUENCE_STATE_FILTER_REJECTED: verifier rejected"
            for index in range(11)
        },
        **{f"task-info-{index}": "TASK_INFO_DRIFT: identity changed" for index in range(2)},
        "group": "DEPENDENCY_GROUP_INCOMPATIBLE: semantic groups conflict",
    }
    plan = GenerationValidationPlan(
        sequence_results=sequence_results,
        sequence_diagnostics={
            sequence_id: {
                "code": rendered.partition(":")[0],
                "explanation": rendered.partition(": ")[2],
                "context": {},
            }
            for sequence_id, rendered in sequence_results.items()
            if rendered != "PASS"
        },
    )

    report = build_generation_progress_report(
        {"num_sequences": 320},
        "/runs/readiness_tasks.json",
        "/runs/readiness_tasks_info.json",
        plan,
    )

    assert report.body_lines[:6] == [
        "readiness_tasks.json:",
        "246 pass",
        "60 authored dependency drift",
        "11 sequence-state filter rejections",
        "2 task-info drift",
        "1 dependency-group incompatibility",
    ]
    assert "Task group: FAIL — DEPENDENCY_GROUP_INCOMPATIBLE" in report.body_lines


def test_generation_inspection_errors_are_not_pending_and_aggregate_as_error():
    plan = GenerationProgressPlan(
        sequence_results={"0": "PASS", "1": "VALIDATION_LAYER_ERROR: inspection failed"},
        sequence_errors={"1": "VALIDATION_LAYER_ERROR: inspection failed"},
    )
    report = build_generation_progress_report(
        {"num_sequences": 2},
        "/runs/bank_tasks.json",
        "/runs/bank_tasks_info.json",
        plan,
    )

    assert report.status == "error"
    assert report.summary_counts == {
        "checked_sequences": 2,
        "passed_sequences": 1,
        "pending_sequences": 0,
        "error_sequences": 1,
    }
    assert report.has_pending_work is False
    assert "Task 1: ERROR — VALIDATION_LAYER_ERROR" in report.body_lines

    aggregate = build_pipeline_progress_report(
        "gen", [(make_stage_args("bank"), report)], 1
    )
    assert aggregate is not None
    assert aggregate.status == "error"
    assert aggregate.summary_counts["error_sequences"] == 1
    assert "  Task 1 · ERROR · VALIDATION_LAYER_ERROR" in aggregate.body_lines
    assert "  Task 1 · VALIDATION_LAYER_ERROR" not in aggregate.body_lines


def test_generation_pipeline_report_keeps_one_run_line_per_report_and_appends_failures():
    complete = build_generation_progress_report(
        {"num_sequences": 1},
        "/runs/bank_tasks.json",
        "/runs/bank_tasks_info.json",
        GenerationProgressPlan(sequence_results={"0": "PASS"}),
    )
    pending = build_generation_progress_report(
        {"num_sequences": 1},
        "/runs/dmv_tasks.json",
        "/runs/dmv_tasks_info.json",
        GenerationProgressPlan(
            sequence_results={"0": "MISSING_SEQUENCE: expected task sequence is absent"}
        ),
    )

    report = build_pipeline_progress_report(
        "gen",
        [(make_stage_args("bank"), complete), (make_stage_args("dmv"), pending)],
        2,
        run_ids=[0, 1],
    )

    assert report is not None
    run_lines = report.body_lines[:2]
    assert len(run_lines) == 2
    assert "bank_tasks.json" in run_lines[0]
    assert "1 pass" in run_lines[0]
    assert "dmv_tasks.json" in run_lines[1]
    assert "1 missing sequence" in run_lines[1]
    assert "  Task 0 · MISSING_SEQUENCE" in report.body_lines
    assert report.body_lines.count("  Task 0 · MISSING_SEQUENCE") == 1
    assert "Checked sequences: 2" in report.body_lines
    assert "Passed sequences: 1" in report.body_lines
    assert "Pending sequences: 1" in report.body_lines
    assert not any("Pending checked_sequences" in line for line in report.body_lines)
    assert not any("Pending passed_sequences" in line for line in report.body_lines)
    assert report.diagnostic_counts == {"PASS": 1, "MISSING_SEQUENCE": 1}
    assert "Generation diagnostic categories:" in report.body_lines
    assert "1 missing sequence" in report.body_lines
    assert "1 pass" in report.body_lines


def test_generation_pipeline_details_preserve_builder_and_manual_stable_codes():
    builder_report = build_generation_progress_report(
        {"num_sequences": 1},
        "/runs/builder_tasks.json",
        "/runs/builder_tasks_info.json",
        GenerationProgressPlan(
            sequence_results={
                "0": "USER_KNOWN_FORMAT_INVALID: builder detail explanation"
            }
        ),
    )
    manual_report = ProgressReport(
        "Generation progress report",
        "Generation",
        {},
        ["generation tasks output: /runs/manual_tasks.json"],
        [
            "Task 1: FAIL — SEMANTIC_REPLAY_MISMATCH",
            "manual detail explanation",
            "---",
        ],
        "pending",
        {"checked_sequences": 1, "passed_sequences": 0, "pending_sequences": 1},
        diagnostic_counts={"SEMANTIC_REPLAY_MISMATCH": 1},
    )

    report = build_pipeline_progress_report(
        "gen",
        [
            (make_stage_args("bank"), builder_report),
            (make_stage_args("dmv"), manual_report),
        ],
        2,
    )

    assert report is not None
    assert report.body_lines.count(
        "  Task 0 · USER_KNOWN_FORMAT_INVALID"
    ) == 1
    assert report.body_lines.count(
        "  Task 1 · SEMANTIC_REPLAY_MISMATCH"
    ) == 1


def test_generation_pipeline_groups_maintenance_issues_by_named_run_without_run_index():
    stage_args = make_stage_args("abcd")
    stage_args.num_tasks_in_single_sequence = 10
    stage_args.num_sequences = 10
    maintenance_report = ProgressReport(
        "Generation progress report",
        "Generation",
        {},
        [
            "generation tasks output: "
            "/runs/abcd_10_10_200001001100_tasks.json"
        ],
        [
            "abcd_10_10_200001001100_tasks.json:",
            "2 sequence-state filter rejections",
            "Run: FAIL — REPAIR_UNAVAILABLE",
            "one or more selected sequences remain unavailable after maintenance",
            "---",
            "Task 2: FAIL — SEQUENCE_STATE_FILTER_REJECTED",
            "Disposition: REPAIR_UNAVAILABLE",
            "persisted sequence state fails: ABCDTaskSequenceFilter.verify_refunds",
            "---",
            "Task 4: FAIL — SEQUENCE_STATE_FILTER_REJECTED",
            "Disposition: REPAIR_UNAVAILABLE",
            "persisted sequence state fails: ABCDTaskSequenceFilter.verify_refunds",
            "---",
        ],
        "unavailable",
        {"checked_sequences": 10, "passed_sequences": 8, "pending_sequences": 2},
        diagnostic_counts={"SEQUENCE_STATE_FILTER_REJECTED": 2},
    )
    setattr(
        maintenance_report,
        "sequence_dispositions",
        {"2": "REPAIR_UNAVAILABLE", "4": "REPAIR_UNAVAILABLE"},
    )
    setattr(
        maintenance_report,
        "disposition_counts",
        {"REPAIR_UNAVAILABLE": 2},
    )

    report = build_pipeline_progress_report(
        "gen", [(stage_args, maintenance_report)], 1, run_ids=[31]
    )

    assert report is not None
    assert report.body_lines[:11] == [
        report.body_lines[0],
        "",
        "Issues by run (1)",
        "",
        "ABCD · l10-n10 · abcd_10_10_200001001100_tasks.json",
        "  UNAVAILABLE · 2 repair unavailable",
        "",
        "  Tasks 2, 4 · SEQUENCE_STATE_FILTER_REJECTED",
        "    Disposition: REPAIR_UNAVAILABLE",
        (
            "    persisted sequence state fails: "
            "ABCDTaskSequenceFilter.verify_refunds"
        ),
        "",
    ]
    assert report.body_lines[0].startswith("31 | unavailable")
    assert "[31]" not in "\n".join(report.body_lines)
    assert "Run: FAIL — REPAIR_UNAVAILABLE" not in report.body_lines
    assert "---" not in report.body_lines
    assert "Totals" in report.body_lines


def test_generation_pipeline_preserves_genuine_run_issues_in_named_run_section():
    report_with_run_issue = ProgressReport(
        "Generation progress report",
        "Generation",
        {},
        ["generation tasks output: /runs/hotel_3_2_tasks.json"],
        [
            "hotel_3_2_tasks.json:",
            "Run: FAIL — INVALID_RUN_FILE",
            "persisted run metadata is malformed",
            "---",
            "Task 1: ERROR — VALIDATION_LAYER_ERROR",
            "inspection failed",
            "---",
        ],
        "error",
        {"checked_sequences": 2, "passed_sequences": 1, "error_sequences": 1},
    )

    report = build_pipeline_progress_report(
        "gen", [(make_stage_args("hotel"), report_with_run_issue)], 1
    )

    assert report is not None
    assert "HOTEL · l3-n2 · hotel_3_2_tasks.json" in report.body_lines
    assert "  Run · INVALID_RUN_FILE" in report.body_lines
    assert "    persisted run metadata is malformed" in report.body_lines
    assert "  Task 1 · ERROR · VALIDATION_LAYER_ERROR" in report.body_lines


def test_generation_validation_failures_render_in_numeric_hex_order_before_invalid_ids():
    plan = GenerationProgressPlan(
        sequence_results={
            "10": "UNEXPECTED_SEQUENCE: unexpected sequence ID 10",
            "bad": "INVALID_SEQUENCE_ID: non-canonical sequence ID 'bad'",
            "F": "UNEXPECTED_SEQUENCE: unexpected sequence ID F",
            "2": "MISSING_SEQUENCE: expected task sequence is absent",
        }
    )

    report = build_generation_progress_report(
        {"num_sequences": 3},
        "/runs/selected_tasks.json",
        "/runs/selected_tasks_info.json",
        plan,
    )

    failure_lines = [line for line in report.body_lines if line.startswith("Task ")]
    assert failure_lines == [
        "Task 2: FAIL — MISSING_SEQUENCE",
        "Task F: FAIL — UNEXPECTED_SEQUENCE",
        "Task 10: FAIL — UNEXPECTED_SEQUENCE",
        "Task bad: FAIL — INVALID_SEQUENCE_ID",
    ]


def test_legacy_generation_report_keeps_task_info_file_as_pipeline_label():
    plan = GenerationProgressPlan()
    plan.add_pending_sequence("scope", 0, "task sequence is missing")
    report = build_generation_progress_report(
        {"num_sequences": 1},
        "/runs/legacy_tasks.json",
        "/runs/legacy_tasks_info.json",
        plan,
    )

    assert "checked_sequences" not in report.summary_counts
    assert get_pipeline_progress_file_label(report, make_stage_args("bank")) == (
        "legacy_tasks_info.json"
    )
