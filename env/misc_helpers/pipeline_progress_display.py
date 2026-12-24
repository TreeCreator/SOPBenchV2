"""Progress report display helpers for pipeline stages."""

from env.gen_helpers.generation_diagnostics import generation_diagnostic_label
from env.helpers import get_dict_str, get_title_str

from argparse import Namespace
from dataclasses import dataclass, field
from logging import Logger
from pathlib import Path
from typing import Any


"""Generic progress display"""

@dataclass
class ProgressReport:
    """Progress report data shared by individual and pipeline operations."""
    report_title: str
    stage_title: str
    important_args: dict[str, Any]
    path_lines: list[str]
    body_lines: list[str]
    status: str
    summary_counts: dict[str, int] = field(default_factory=dict)
    summary_reason: str | None = None
    diagnostic_counts: dict[str, int] = field(default_factory=dict)

    @property
    def has_pending_work(self) -> bool:
        return self.status == "pending"

def format_progress_path(label: str, path: str | None) -> str:
    return f"{label}: {path if path is not None else '(not found)'}"

def format_progress_report(report: ProgressReport) -> list[str]:
    lines = [
        get_title_str(report.report_title),
        "Important args",
        get_dict_str(report.important_args),
        "",
        get_title_str(report.stage_title),
    ]
    lines.extend(report.path_lines)
    lines.extend(report.body_lines)
    return lines

def print_progress_report(report: ProgressReport) -> None:
    for line in format_progress_report(report): print(line)

def log_progress_report(report: ProgressReport, logger: Logger) -> None:
    logger.info("\n".join(format_progress_report(report)))


"""Generation progress display"""

def _generation_sequence_sort_key(sequence_id: str) -> tuple[int, int | str]:
    try:
        numeric_id = int(sequence_id, 16)
    except ValueError:
        return 1, sequence_id
    if sequence_id != f"{numeric_id:0{len(sequence_id)}X}":
        return 1, sequence_id
    return 0, numeric_id

def _render_generation_issue(issue: Any) -> str:
    render = getattr(issue, "render", None)
    return str(render()) if callable(render) else str(issue)

def format_generation_diagnostic_summary(
    diagnostic_counts: dict[str, int],
) -> list[str]:
    """Render nonzero category counts in deterministic compact order."""
    return [
        f"{count} {generation_diagnostic_label(code, count)}"
        for code, count in sorted(
            diagnostic_counts.items(), key=lambda item: (-item[1], item[0])
        )
        if count
    ]

def format_generation_progress_plan(
    plan: Any,
    *,
    tasks_data_path: str | None = None,
    expected_sequences: int | None = None,
) -> list[str]:
    sequence_results = plan.sequence_results
    run_issues = getattr(plan, "run_issues", None)
    if sequence_results or run_issues is not None:
        tasks_filename = Path(tasks_data_path).name if tasks_data_path is not None else "(not found)"
        lines = [f"{tasks_filename}:"]
        lines.extend(format_generation_diagnostic_summary(plan.diagnostic_counts))
        for issue in run_issues or []:
            issue_code, separator, explanation = _render_generation_issue(issue).partition(": ")
            lines.append(f"Run: FAIL — {issue_code}")
            if separator: lines.append(explanation)
            lines.append("---")
        for sequence_id in sorted(sequence_results, key=_generation_sequence_sort_key):
            result = sequence_results[sequence_id]
            if result == "PASS": continue
            issue_code, separator, explanation = result.partition(": ")
            status = plan.get_sequence_status(sequence_id)
            lines.append(f"Task {sequence_id}: {status} — {issue_code}")
            if separator: lines.append(explanation)
            lines.append("---")
        return lines
    lines: list[str] = []
    if not plan.pending_task_sequences:
        lines.append("Pending task sequences: none")
        return lines
    lines.append(f"Pending task sequences: {plan.num_pending_task_sequences}")
    for generation_scope_id in plan.generation_scope_ids:
        sequence_indices = plan.get_task_sequence_indices(generation_scope_id)
        if not sequence_indices: continue
        lines.append(f"  scope {generation_scope_id}:")
        for sequence_index in sequence_indices:
            reason = plan.get_task_sequence_reason(generation_scope_id, sequence_index)
            lines.append(f"    - task sequence {sequence_index}: {reason}")
    return lines

def build_generation_progress_report(
    important_args: dict[str, Any],
    tasks_data_path: str | None,
    tasks_info_data_path: str | None,
    plan: Any | None,
    unavailable_reason: str | None = None,
) -> ProgressReport:
    path_lines = [
        format_progress_path("generation tasks output", tasks_data_path),
        format_progress_path("generation tasks info output", tasks_info_data_path),
    ]
    if plan is None:
        reason = unavailable_reason or "Cannot inspect generation progress."
        return ProgressReport(
            "Generation progress report",
            "Generation",
            important_args,
            path_lines,
            [reason],
            "unavailable",
            summary_reason=reason
        )
    run_issues = getattr(plan, "run_issues", None)
    if plan.sequence_results or run_issues is not None:
        checked_sequences = plan.num_checked_sequences
        passed_sequences = plan.num_passed_sequences
        error_sequences = plan.num_error_sequences
        pending_sequences = plan.num_failed_sequences - error_sequences
        expected_sequences = int(important_args.get("num_sequences", checked_sequences))
        diagnostic_counts = plan.diagnostic_counts
        diagnostic_summary = format_generation_diagnostic_summary(diagnostic_counts)
        summary_reason = "; ".join(diagnostic_summary)
        if run_issues:
            issue_summary = _render_generation_issue(run_issues[0])
            summary_reason = (
                f"{summary_reason} | {issue_summary}"
                if summary_reason
                else issue_summary
            )
        elif error_sequences:
            error_summary = f"inspection errors: {error_sequences}"
            summary_reason = (
                f"{summary_reason} | {error_summary}"
                if summary_reason
                else error_summary
            )
        summary_counts = {
            "checked_sequences": checked_sequences,
            "passed_sequences": passed_sequences,
            "pending_sequences": pending_sequences,
        }
        if error_sequences:
            summary_counts["error_sequences"] = error_sequences
        return ProgressReport(
            "Generation progress report",
            "Generation",
            important_args,
            path_lines,
            format_generation_progress_plan(
                plan,
                tasks_data_path=tasks_data_path,
                expected_sequences=expected_sequences,
            ),
            "unavailable" if run_issues else "error" if error_sequences else "pending" if pending_sequences else "complete",
            summary_counts,
            summary_reason=summary_reason,
            diagnostic_counts=diagnostic_counts,
        )
    if not plan.has_pending_work:
        return ProgressReport(
            "Generation progress report",
            "Generation",
            important_args,
            path_lines,
            ["Generation is complete."],
            "complete",
        )
    return ProgressReport(
        "Generation progress report",
        "Generation",
        important_args,
        path_lines,
        format_generation_progress_plan(plan),
        "pending",
        {
            "task_sequences": plan.num_pending_task_sequences
        }
    )


"""Simulation progress display"""

def format_simulation_progress_plan(plan: Any) -> list[str]:
    lines: list[str] = []
    if not plan.pending_interactions:
        lines.append("Pending interactions: none")
        return lines
    lines.append(f"Pending interactions: {plan.num_pending_interactions}")
    for task_id in plan.task_ids:
        interaction_indices = plan.get_interaction_indices(task_id)
        if not interaction_indices: continue
        lines.append(f"  task {task_id}:")
        for interaction_index in interaction_indices:
            reason = plan.get_interaction_reason(task_id, interaction_index)
            lines.append(f"    - interaction {interaction_index}: {reason}")
    return lines

def build_simulation_progress_report(
    important_args: dict[str, Any],
    generation_data_path: str | None,
    simulation_data_path: str | None,
    plan: Any | None,
    unavailable_reason: str | None = None,
) -> ProgressReport:
    path_lines = [
        format_progress_path("generation input", generation_data_path),
        format_progress_path("simulation output", simulation_data_path),
    ]
    if plan is None:
        reason = unavailable_reason or "Cannot inspect simulation progress."
        return ProgressReport(
            "Simulation progress report",
            "Simulation",
            important_args,
            path_lines,
            [reason],
            "unavailable",
            summary_reason=reason
        )
    if not plan.has_pending_work:
        return ProgressReport(
            "Simulation progress report",
            "Simulation",
            important_args,
            path_lines,
            ["Simulation is complete."],
            "complete",
        )
    pending_task_count = sum(
        1
        for task_id in plan.task_ids
        if plan.get_interaction_indices(task_id)
    )
    return ProgressReport(
        "Simulation progress report",
        "Simulation",
        important_args,
        path_lines,
        format_simulation_progress_plan(plan),
        "pending",
        {
            "interactions": plan.num_pending_interactions,
            "tasks": pending_task_count
        }
    )


"""Evaluation progress display"""

def format_evaluation_progress_plan(plan: Any) -> list[str]:
    lines = format_simulation_progress_plan(plan)
    if plan.pending_tasks:
        lines.append(f"Pending task evaluations: {len(plan.pending_tasks)}")
        for task_id, reason in plan.pending_tasks.items():
            lines.append(f"  - task {task_id}: {reason}")
    else:
        lines.append("Pending task evaluations: none")
    if plan.run_reasons:
        lines.append("Pending run evaluation:")
        for reason in plan.run_reasons:
            lines.append(f"  - {reason}")
    else:
        lines.append("Pending run evaluation: none")
    return lines

def build_evaluation_progress_report(
    important_args: dict[str, Any],
    simulation_data_path: str | None,
    evaluation_data_path: str | None,
    plan: Any | None,
    unavailable_reason: str | None = None,
) -> ProgressReport:
    path_lines = [
        format_progress_path("simulation input", simulation_data_path),
        format_progress_path("evaluation output", evaluation_data_path),
    ]
    if plan is None:
        reason = unavailable_reason or "Cannot inspect evaluation progress."
        return ProgressReport(
            "Evaluation progress report",
            "Evaluation",
            important_args,
            path_lines,
            [reason],
            "unavailable",
            summary_reason=reason
        )
    if not plan.has_pending_work:
        return ProgressReport(
            "Evaluation progress report",
            "Evaluation",
            important_args,
            path_lines,
            ["Evaluation is complete."],
            "complete",
        )
    return ProgressReport(
        "Evaluation progress report",
        "Evaluation",
        important_args,
        path_lines,
        format_evaluation_progress_plan(plan),
        "pending",
        {
            "interactions": plan.num_pending_interactions,
            "tasks": len(plan.pending_tasks),
            "run": len(plan.run_reasons)
        }
    )


"""Pipeline progress display"""

def format_pipeline_progress_summary(
    report: ProgressReport,
    stage_args: Namespace,
) -> str:
    count_parts = [
        f"{key}={value}"
        for key, value in report.summary_counts.items()
    ]
    counts_str = " ".join(count_parts) if count_parts else "pending=0"
    reason_str = f" | {report.summary_reason}" if report.summary_reason else ""
    return (
        f"{report.status} | "
        f"domain={stage_args.domain} "
        f"assistant={stage_args.assistant_model} "
        f"user={stage_args.user_model} "
        f"len={stage_args.num_tasks_in_single_sequence} "
        f"n={stage_args.num_sequences} "
        f"mode={stage_args.conversation_mode} "
        f"prompt={stage_args.user_prompting_mode} "
        f"tool={stage_args.tool_list} | "
        f"{counts_str}"
        f"{reason_str}"
    )

def _get_progress_path_filename(path_line: str) -> str | None:
    _label, sep, path = path_line.partition(": ")
    if not sep or path == "(not found)": return None
    return Path(path).name

def get_pipeline_progress_file_label(
    report: ProgressReport,
    stage_args: Namespace,
    *,
    display_progress_args: bool = False,
) -> str:
    if display_progress_args:
        return (
            f"domain={stage_args.domain} "
            f"assistant={stage_args.assistant_model} "
            f"user={stage_args.user_model} "
            f"len={stage_args.num_tasks_in_single_sequence} "
            f"n={stage_args.num_sequences} "
            f"mode={stage_args.conversation_mode} "
            f"prompt={stage_args.user_prompting_mode} "
            f"tool={stage_args.tool_list}"
        )
    path_lines = report.path_lines
    if report.stage_title == "Generation" and "checked_sequences" in report.summary_counts:
        path_lines = [
            path_line
            for path_line in report.path_lines
            if path_line.startswith("generation tasks output: ")
        ] or report.path_lines
    for path_line in reversed(path_lines):
        filename = _get_progress_path_filename(path_line)
        if filename is not None: return filename
    direct_output_filename = getattr(stage_args, "direct_output_filename", None)
    if direct_output_filename: return str(direct_output_filename)
    return "(file not found)"

def format_pipeline_progress_report_line(
    report: ProgressReport,
    stage_args: Namespace,
    *,
    display_progress_args: bool = False,
    run_id: int | str | None = None,
    run_id_width: int = 0,
    status_width: int = 0,
    file_label_width: int = 0,
) -> str:
    count_parts = [
        f"{key}={value}"
        for key, value in report.summary_counts.items()
    ]
    counts_str = " ".join(count_parts) if count_parts else "pending=0"
    reason_str = f" | {report.summary_reason}" if report.summary_reason else ""
    file_label = get_pipeline_progress_file_label(
        report,
        stage_args,
        display_progress_args=display_progress_args,
    )
    run_id_str = "" if run_id is None else str(run_id)
    return (
        f"{run_id_str.rjust(run_id_width)} | "
        f"{report.status.ljust(status_width)} | "
        f"{file_label.ljust(file_label_width)} | "
        f"{counts_str}{reason_str}"
    )

def get_pipeline_progress_summary_counts(
    reports: list[tuple[Namespace, ProgressReport]],
) -> dict[str, int]:
    total_counts: dict[str, int] = {
        "files": len(reports),
        "complete_files": 0,
        "pending_files": 0,
        "unavailable_files": 0,
        "error_files": 0,
        "missing_progress_files": 0,
    }
    for _stage_args, report in reports:
        if report.status == "complete":
            total_counts["complete_files"] += 1
        elif report.status == "pending":
            total_counts["pending_files"] += 1
            total_counts["missing_progress_files"] += 1
        elif report.status == "unavailable":
            total_counts["unavailable_files"] += 1
            total_counts["missing_progress_files"] += 1
        elif report.status == "error":
            total_counts["error_files"] += 1
            total_counts["missing_progress_files"] += 1
        else:
            total_counts["missing_progress_files"] += 1
        for key, value in report.summary_counts.items():
            total_counts[key] = total_counts.get(key, 0) + value
    return total_counts

def get_pipeline_progress_diagnostic_counts(
    reports: list[tuple[Namespace, ProgressReport]],
) -> dict[str, int]:
    """Aggregate generation categories separately from generic progress counts."""
    totals: dict[str, int] = {}
    for _stage_args, report in reports:
        for code, count in report.diagnostic_counts.items():
            totals[code] = totals.get(code, 0) + count
    return totals


@dataclass(frozen=True)
class _GenerationPipelineDetail:
    subject: str
    sequence_id: str | None
    status: str
    issue_code: str
    disposition: str | None
    messages: tuple[str, ...]


def _parse_generation_pipeline_detail_block(
    block: list[str],
) -> _GenerationPipelineDetail | None:
    if not block:
        return None
    subject, subject_separator, result = block[0].partition(": ")
    status, result_separator, issue_code = result.partition(" — ")
    if not subject_separator or not result_separator:
        return None
    sequence_id: str | None = None
    if subject.startswith("Task "):
        sequence_id = subject.removeprefix("Task ")
        subject = "Task"
    elif subject != "Run":
        return None
    disposition: str | None = None
    messages = block[1:]
    if messages and messages[0].startswith("Disposition: "):
        disposition = messages[0].removeprefix("Disposition: ")
        messages = messages[1:]
    return _GenerationPipelineDetail(
        subject,
        sequence_id,
        status,
        issue_code,
        disposition,
        tuple(messages),
    )


def _split_generation_pipeline_detail_blocks(
    detail_lines: list[str],
) -> list[list[str]]:
    blocks: list[list[str]] = []
    block: list[str] = []
    for line in detail_lines:
        if line == "---":
            if block:
                blocks.append(block)
                block = []
            continue
        block.append(line)
    if block:
        blocks.append(block)
    return blocks


def _format_generation_pipeline_details(
    report: ProgressReport,
    detail_lines: list[str],
) -> list[str]:
    parsed_details: list[_GenerationPipelineDetail | list[str]] = []
    sequence_dispositions = getattr(report, "sequence_dispositions", {})
    maintenance_dispositions = set(sequence_dispositions.values())
    for block in _split_generation_pipeline_detail_blocks(detail_lines):
        detail = _parse_generation_pipeline_detail_block(block)
        if detail is None:
            parsed_details.append(block)
            continue
        if (
            detail.subject == "Run"
            and detail.issue_code in maintenance_dispositions
            and detail.messages
            == (
                "one or more selected sequences remain unavailable after maintenance",
            )
        ):
            continue
        parsed_details.append(detail)

    grouped_details: list[
        tuple[_GenerationPipelineDetail | list[str], list[str]]
    ] = []
    grouped_task_indices: dict[
        tuple[str, str, str | None, tuple[str, ...]], int
    ] = {}
    for detail in parsed_details:
        if not isinstance(detail, _GenerationPipelineDetail):
            grouped_details.append((detail, []))
            continue
        if detail.subject != "Task" or detail.sequence_id is None:
            grouped_details.append((detail, []))
            continue
        group_key = (
            detail.status,
            detail.issue_code,
            detail.disposition,
            detail.messages,
        )
        group_index = grouped_task_indices.get(group_key)
        if group_index is None:
            grouped_task_indices[group_key] = len(grouped_details)
            grouped_details.append((detail, [detail.sequence_id]))
        else:
            grouped_details[group_index][1].append(detail.sequence_id)

    lines: list[str] = []
    for detail, sequence_ids in grouped_details:
        if lines:
            lines.append("")
        if isinstance(detail, list):
            lines.extend(f"  {line}" for line in detail)
            continue
        status_label = "" if detail.status == "FAIL" else f" · {detail.status}"
        if detail.subject == "Task":
            task_label = "Task" if len(sequence_ids) == 1 else "Tasks"
            lines.append(
                f"  {task_label} {', '.join(sequence_ids)}"
                f"{status_label} · {detail.issue_code}"
            )
        else:
            lines.append(f"  Run{status_label} · {detail.issue_code}")
        if detail.disposition is not None:
            lines.append(f"    Disposition: {detail.disposition}")
        lines.extend(f"    {message}" for message in detail.messages)
    return lines


def _format_generation_pipeline_run_heading(
    stage_args: Namespace,
    report: ProgressReport,
) -> str:
    domain = str(getattr(stage_args, "domain", "unknown")).upper()
    sequence_length = getattr(stage_args, "num_tasks_in_single_sequence", "?")
    sequence_count = getattr(stage_args, "num_sequences", "?")
    filename = get_pipeline_progress_file_label(report, stage_args)
    return f"{domain} · l{sequence_length}-n{sequence_count} · {filename}"


def _format_generation_pipeline_run_status(report: ProgressReport) -> str:
    parts = [report.status.upper()]
    disposition_counts = getattr(report, "disposition_counts", {})
    disposition_order = {
        "REPAIR_UNAVAILABLE": 0,
        "REGENERATION_UNAVAILABLE": 1,
        "MODEL_EXECUTION_DISABLED": 2,
    }
    for disposition, count in sorted(
        disposition_counts.items(),
        key=lambda item: (disposition_order.get(item[0], 99), item[0]),
    ):
        if count:
            parts.append(f"{count} {disposition.lower().replace('_', ' ')}")
    return "  " + " · ".join(parts)

def format_pipeline_progress_totals(
    reports: list[tuple[Namespace, ProgressReport]],
) -> list[str]:
    totals = get_pipeline_progress_summary_counts(reports)
    total_files = totals["files"]
    missing_files = totals["missing_progress_files"]
    missing_proportion = missing_files / total_files if total_files else 0
    lines = [
        f"Files checked: {total_files}",
        f"Files with missing progress: {missing_files}/{total_files} ({missing_proportion:.2%})",
        f"Complete files: {totals['complete_files']}",
        f"Pending files: {totals['pending_files']}",
        f"Unavailable files: {totals['unavailable_files']}",
        f"Error files: {totals['error_files']}",
    ]
    for key, value in totals.items():
        if key in {
            "files",
            "complete_files",
            "pending_files",
            "unavailable_files",
            "error_files",
            "missing_progress_files",
        }:
            continue
        if key.startswith("checked_"):
            lines.append(f"Checked {key.removeprefix('checked_')}: {value}")
        elif key.startswith("passed_"):
            lines.append(f"Passed {key.removeprefix('passed_')}: {value}")
        elif key.startswith("pending_"):
            lines.append(f"Pending {key.removeprefix('pending_')}: {value}")
        elif key.startswith("error_"):
            lines.append(f"Error {key.removeprefix('error_')}: {value}")
        else:
            lines.append(f"Pending {key}: {value}")
    diagnostic_counts = get_pipeline_progress_diagnostic_counts(reports)
    if diagnostic_counts:
        lines.append("Generation diagnostic categories:")
        lines.extend(format_generation_diagnostic_summary(diagnostic_counts))
    return lines

def build_pipeline_progress_report(
    stage: str,
    reports: list[tuple[Namespace, ProgressReport]],
    num_jobs: int,
    *,
    run_ids: list[int | str | None] | None = None,
) -> ProgressReport | None:
    if not reports: return None
    if run_ids is None:
        run_ids = list(range(len(reports)))
    if len(run_ids) != len(reports):
        raise ValueError("run_ids must match the number of progress reports")
    totals = get_pipeline_progress_summary_counts(reports)
    diagnostic_counts = get_pipeline_progress_diagnostic_counts(reports)
    file_labels = [
        get_pipeline_progress_file_label(report, stage_args)
        for stage_args, report in reports
    ]
    run_id_width = max(len(str(run_id)) for run_id in run_ids)
    status_width = max(len(report.status) for _stage_args, report in reports)
    file_label_width = max(len(file_label) for file_label in file_labels)
    body_lines = [
        format_pipeline_progress_report_line(
            report,
            stage_args,
            run_id=run_id,
            run_id_width=run_id_width,
            status_width=status_width,
            file_label_width=file_label_width,
        )
        for run_id, (stage_args, report) in zip(run_ids, reports)
    ]
    generation_detail_sections: list[list[str]] = []
    if stage == "gen":
        for _stage_args, report in reports:
            is_validation_report = "checked_sequences" in report.summary_counts
            if report.stage_title != "Generation" or not (
                report.status in {"pending", "error"}
                or is_validation_report and report.status == "unavailable"
            ):
                continue
            detail_lines = report.body_lines
            if is_validation_report:
                summary_prefix = [
                    f"{get_pipeline_progress_file_label(report, _stage_args)}:",
                    *format_generation_diagnostic_summary(report.diagnostic_counts),
                ]
                if detail_lines[:len(summary_prefix)] == summary_prefix:
                    detail_lines = detail_lines[len(summary_prefix):]
            formatted_details = _format_generation_pipeline_details(
                report, detail_lines
            )
            if not formatted_details:
                continue
            generation_detail_sections.append(
                [
                    _format_generation_pipeline_run_heading(_stage_args, report),
                    _format_generation_pipeline_run_status(report),
                    "",
                    *formatted_details,
                ]
            )
    if generation_detail_sections:
        body_lines.extend(["", f"Issues by run ({len(generation_detail_sections)})"])
        for section in generation_detail_sections:
            body_lines.extend(["", *section])
    if stage == "gen":
        body_lines.extend(["", "Totals"])
    body_lines.extend(format_pipeline_progress_totals(reports))
    status = "complete"
    if totals["error_files"]:
        status = "error"
    elif totals["unavailable_files"] == totals["files"]:
        status = "unavailable"
    elif totals["missing_progress_files"]:
        status = "pending"
    return ProgressReport(
        "Pipeline progress report",
        f"{stage} pipeline",
        {
            "stage": stage,
            "jobs": num_jobs,
            "progress_reports": len(reports),
        },
        [],
        body_lines,
        status,
        totals,
        diagnostic_counts=diagnostic_counts,
    )
