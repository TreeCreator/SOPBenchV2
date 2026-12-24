"""Model-free orchestration types and issue partitioning for generation maintenance."""

from __future__ import annotations

import asyncio
from argparse import ArgumentParser, Namespace
from dataclasses import dataclass, field
from typing import Protocol

from env.gen_helpers.generation_diagnostics import (
    DETERMINISTIC_REPAIR_ISSUE_CODES,
    FROZEN_BLUEPRINT_TERMINAL_ISSUE_CODES,
    SCENARIO_REGENERATION_ISSUE_CODES,
    TERMINAL_REPAIR_UNAVAILABLE_ISSUE_CODES,
    UNAVAILABLE_OR_ERROR_ISSUE_CODES,
)
from env.gen_helpers.generation_dry_run import (
    GenerationArgGroups,
    GenerationRunPairSnapshot,
    GenerationValidationPlan,
)
from env.gen_helpers.generation_repair import GenerationRunRepairResult
from env.misc_helpers.pipeline_progress_display import ProgressReport


@dataclass(frozen=True)
class GenerationMaintenancePartitions:
    passed: frozenset[str]
    deterministic: frozenset[str]
    scenario: frozenset[str]
    terminal: frozenset[str]
    missing: frozenset[str]


class ScenarioRegenerator(Protocol):
    def __call__(
        self,
        *,
        args: Namespace,
        source_snapshot: GenerationRunPairSnapshot,
        source_plan: GenerationValidationPlan,
        sequence_ids: frozenset[str],
    ) -> GenerationRunRepairResult: ...


@dataclass
class GenerationMaintenanceProgressReport(ProgressReport):
    sequence_dispositions: dict[str, str] = field(default_factory=dict)
    disposition_counts: dict[str, int] = field(default_factory=dict)


def partition_generation_maintenance_issues(
    sequence_issue_codes: dict[str, str],
) -> GenerationMaintenancePartitions:
    """Freeze one disjoint maintenance route for every source sequence."""
    categories = {
        "PASS": frozenset({"PASS"}),
        "deterministic": DETERMINISTIC_REPAIR_ISSUE_CODES,
        "scenario": SCENARIO_REGENERATION_ISSUE_CODES,
        "terminal": frozenset(
            TERMINAL_REPAIR_UNAVAILABLE_ISSUE_CODES
            | FROZEN_BLUEPRINT_TERMINAL_ISSUE_CODES
            | (UNAVAILABLE_OR_ERROR_ISSUE_CODES - {"MISSING_SEQUENCE"})
        ),
        "missing": frozenset({"MISSING_SEQUENCE"}),
    }
    category_names = tuple(categories)
    for index, left_name in enumerate(category_names):
        for right_name in category_names[index + 1 :]:
            overlap = categories[left_name] & categories[right_name]
            if overlap:
                raise ValueError(
                    "generation maintenance issue partitions overlap: "
                    f"{left_name}/{right_name}={sorted(overlap)}"
                )

    routed: dict[str, set[str]] = {name: set() for name in categories}
    for sequence_id, issue_code in sequence_issue_codes.items():
        matching = [
            name for name, issue_codes in categories.items() if issue_code in issue_codes
        ]
        if len(matching) != 1:
            if not matching:
                raise ValueError(
                    f"unknown maintenance issue code {issue_code!r} "
                    f"for sequence {sequence_id!r}"
                )
            raise ValueError(
                f"generation maintenance issue code {issue_code!r} has overlap"
            )
        routed[matching[0]].add(sequence_id)
    return GenerationMaintenancePartitions(
        passed=frozenset(routed["PASS"]),
        deterministic=frozenset(routed["deterministic"]),
        scenario=frozenset(routed["scenario"]),
        terminal=frozenset(routed["terminal"]),
        missing=frozenset(routed["missing"]),
    )


def attach_generation_maintenance_dispositions(
    report: ProgressReport,
    sequence_dispositions: dict[str, str],
) -> GenerationMaintenanceProgressReport:
    """Keep source diagnostics intact while rendering dispositions separately."""
    dispositions = {
        sequence_id: sequence_dispositions[sequence_id]
        for sequence_id in sorted(sequence_dispositions)
    }
    body_lines: list[str] = []
    for line in report.body_lines:
        body_lines.append(line)
        for sequence_id, disposition in dispositions.items():
            if line.startswith(f"Task {sequence_id}:"):
                body_lines.append(f"Disposition: {disposition}")
                break
    disposition_counts: dict[str, int] = {}
    for disposition in dispositions.values():
        disposition_counts[disposition] = disposition_counts.get(disposition, 0) + 1
    return GenerationMaintenanceProgressReport(
        report_title=report.report_title,
        stage_title=report.stage_title,
        important_args=report.important_args,
        path_lines=report.path_lines,
        body_lines=body_lines,
        status=report.status,
        summary_counts=report.summary_counts,
        summary_reason=report.summary_reason,
        diagnostic_counts=report.diagnostic_counts,
        sequence_dispositions=dispositions,
        disposition_counts=disposition_counts,
    )


async def run_generation_maintenance_pass(
    args: Namespace,
    parser: ArgumentParser,
    arg_groups: GenerationArgGroups,
    *,
    scenario_regenerator: ScenarioRegenerator | None = None,
) -> ProgressReport | None:
    """Run one source-frozen maintenance pass without constructing a model."""
    from env.generation import run_generation_maintenance_pass_sync

    maintenance_task = asyncio.create_task(
        asyncio.to_thread(
            run_generation_maintenance_pass_sync,
            args,
            parser,
            arg_groups,
            scenario_regenerator=scenario_regenerator,
        )
    )
    try:
        return await asyncio.shield(maintenance_task)
    except asyncio.CancelledError:
        while not maintenance_task.done():
            try:
                await asyncio.shield(maintenance_task)
            except asyncio.CancelledError:
                continue
            except BaseException:
                break
        if maintenance_task.done():
            try:
                maintenance_task.result()
            except BaseException:
                pass
        raise
