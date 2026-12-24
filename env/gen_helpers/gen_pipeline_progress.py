from __future__ import annotations

import shutil
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from tqdm import tqdm

TTY_PROGRESS_WIDTH_PADDING = 1


@dataclass(frozen=True)
class GenerationBulkProgressJob:
    job_id: str
    label: str
    total: int


@dataclass
class _ProgressState:
    label: str
    total: int
    completed: int = 0
    status: str = "pending"
    started: bool = False
    pbar: tqdm | None = None
    printed_done: bool = False


def _title_generation_type(generation_type: str) -> str:
    return generation_type.replace("_", " ").title()


def _title_domain(domain: str) -> str:
    if domain == "dmv":
        return "DMV"
    return domain.replace("_", " ").title()


def generation_progress_job_id(args: Any) -> str:
    return "|".join(
        [
            str(args.domain),
            str(args.data_header),
            str(args.generation_type),
            str(args.gpt_model),
        ]
    )


def _get_arg_value(args_or_mapping: Any, key: str) -> Any:
    if isinstance(args_or_mapping, Mapping):
        return args_or_mapping[key]
    return getattr(args_or_mapping, key)


def format_generation_job_label(args_or_mapping: Any) -> str:
    domain = _title_domain(str(_get_arg_value(args_or_mapping, "domain")))
    data_header = str(_get_arg_value(args_or_mapping, "data_header"))
    generation_type = _title_generation_type(
        str(_get_arg_value(args_or_mapping, "generation_type"))
    )
    return f"{domain} {data_header} {generation_type}"


def build_generation_progress_job(args: Any) -> GenerationBulkProgressJob:
    return GenerationBulkProgressJob(
        job_id=generation_progress_job_id(args),
        label=format_generation_job_label(args),
        total=int(args.num_sequences),
    )


class GenerationBulkProgressRenderer:
    def __init__(
        self,
        jobs: list[GenerationBulkProgressJob],
        *,
        stream: Any | None = None,
        is_tty: bool | None = None,
    ) -> None:
        self.stream = stream if stream is not None else sys.stdout
        self.is_tty = self.stream.isatty() if is_tty is None else is_tty
        self.label_width = max((len(job.label) for job in jobs), default=0)
        self._states: dict[str, _ProgressState] = {
            job.job_id: _ProgressState(label=job.label, total=job.total) for job in jobs
        }
        self._positions = {job.job_id: index for index, job in enumerate(jobs)}

    def _get_state(self, job_id: str) -> _ProgressState:
        return self._states[job_id]

    def _tty_desc(self, prefix: str, label: str) -> str:
        return f"{prefix} {label:<{self.label_width}}"

    def _tty_ncols(self) -> int:
        columns = shutil.get_terminal_size(fallback=(80, 24)).columns
        return max(1, columns - TTY_PROGRESS_WIDTH_PADDING)

    def _refresh_tty_ncols(self, state: _ProgressState) -> None:
        if state.pbar is not None:
            state.pbar.ncols = self._tty_ncols()

    def _print_line(self, status: str, label: str, suffix: str = "") -> None:
        if suffix:
            print(f"{status}  {label} {suffix}", file=self.stream, flush=True)
        else:
            print(f"{status}  {label}", file=self.stream, flush=True)

    def start(self, job_id: str) -> None:
        state = self._get_state(job_id)
        if state.started or state.status != "pending":
            return

        state.started = True
        if self.is_tty:
            if state.pbar is not None:
                return
            state.pbar = tqdm(
                total=state.total,
                initial=state.completed,
                desc=self._tty_desc("START", state.label),
                position=self._positions[job_id],
                dynamic_ncols=False,
                ncols=self._tty_ncols(),
                leave=True,
                file=self.stream,
            )
            return

        print(f"START {state.label}", file=self.stream, flush=True)

    def update(self, job_id: str, completed: int, total: int) -> None:
        state = self._get_state(job_id)
        state.completed = completed
        state.total = total
        if state.pbar is not None:
            state.pbar.total = total
            state.pbar.n = completed
            self._refresh_tty_ncols(state)
            state.pbar.refresh()

    def mark_success(self, job_id: str) -> None:
        state = self._get_state(job_id)
        if state.status in {"success", "failure"}:
            return
        state.status = "success"
        if state.pbar is not None:
            state.pbar.n = state.completed
            state.pbar.total = state.total
            state.pbar.set_description(self._tty_desc("DONE ", state.label))
            self._refresh_tty_ncols(state)
            state.pbar.refresh()
            return

        if not state.printed_done:
            self._print_line("DONE", state.label, f"{state.completed}/{state.total}")
            state.printed_done = True

    def mark_failure(self, job_id: str) -> None:
        state = self._get_state(job_id)
        if state.status in {"success", "failure"}:
            return
        state.status = "failure"
        if state.pbar is not None:
            state.pbar.set_description(self._tty_desc("FAIL ", state.label))
            self._refresh_tty_ncols(state)
            state.pbar.refresh()
            return

        self._print_line("FAIL", state.label)

    def refresh(self) -> None:
        if not self.is_tty:
            return
        for state in self._states.values():
            if state.status == "pending" and state.pbar is not None:
                self._refresh_tty_ncols(state)
                state.pbar.refresh()

    def close(self) -> None:
        for state in self._states.values():
            if state.pbar is not None:
                state.pbar.close()
                state.pbar = None
