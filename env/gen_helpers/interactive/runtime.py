"""Runtime state for interactive task generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import json
import uuid

from env.gen_helpers.chat_types import ChatCompletionMessageParam


@dataclass
class VerifierToolResult:
    ok: bool
    failure_stage: str
    summary: str
    mismatches: list[dict[str, Any]] = field(default_factory=list)
    failed_filters: list[str] = field(default_factory=list)
    state_filter_prompts: list[str] = field(default_factory=list)
    user_known_filter_prompts: list[str] = field(default_factory=list)
    failed_sequence_verifiers: list[str] = field(default_factory=list)
    failed_sequence_prompts: list[str] = field(default_factory=list)
    remaining_actions: list[str] = field(default_factory=list)
    accepted_database: Any = None
    rejected_database: Any = None
    ignored_constraints: set[tuple] = field(default_factory=set)


@dataclass
class InteractiveSessionState:
    session_id: str
    sequence_id: int
    task_index: int
    phase: str
    task_attempt: int
    messages: list[ChatCompletionMessageParam] = field(default_factory=list)
    turn_index: int = 0


class InteractiveEventLogger:
    def __init__(self, log_path: str):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, payload: dict[str, Any]):
        data = dict(payload)
        data.setdefault("timestamp", datetime.now().isoformat())
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=True) + "\n")


class InteractiveRuntime:
    def __init__(self, event_logger: InteractiveEventLogger, prompt_logger: Optional[InteractiveEventLogger] = None):
        self.event_logger = event_logger
        self.prompt_logger = prompt_logger
        self.sessions: dict[int, InteractiveSessionState] = {}
        self.last_task_index: Optional[int] = None
        self.sequence_id: int = 0
        self.task_attempt_counter: dict[int, int] = {}
        self.admitted_sequence_started: bool = False

    def _next_session_id(self, task_index: int) -> str:
        suffix = uuid.uuid4().hex[:8]
        return f"seq{self.sequence_id:04d}-task{task_index:03d}-{suffix}"

    def invalidate_from(self, task_index: int, reason: str):
        to_del = [idx for idx in self.sessions if idx >= task_index]
        for idx in to_del:
            session = self.sessions[idx]
            self.event_logger.write(
                {
                    "event_type": "session_invalidate",
                    "sequence_id": session.sequence_id,
                    "task_index": session.task_index,
                    "task_attempt": session.task_attempt,
                    "session_id": session.session_id,
                    "reason": reason,
                }
            )
            del self.sessions[idx]
            if idx in self.task_attempt_counter:
                del self.task_attempt_counter[idx]

    def restart_from_task(self, task_index: int, reason: str):
        self.invalidate_from(task_index, reason)
        remaining = [idx for idx in self.sessions if idx < task_index]
        self.last_task_index = max(remaining) if remaining else None

    def begin_admitted_sequence(self, reason: str):
        self.invalidate_from(0, reason)
        if self.admitted_sequence_started:
            self.sequence_id += 1
        else:
            self.admitted_sequence_started = True
        self.task_attempt_counter = {}
        self.last_task_index = None

    def start_new_sequence(self, reason: str):
        self.invalidate_from(0, reason)
        self.sequence_id += 1
        self.admitted_sequence_started = True
        self.task_attempt_counter = {}
        self.last_task_index = None

    def on_task_entry(self, task_index: int):
        self.last_task_index = task_index
        self.task_attempt_counter[task_index] = self.task_attempt_counter.get(task_index, 0) + 1

    def get_or_create_session(self, task_index: int, phase: str) -> InteractiveSessionState:
        session = self.sessions.get(task_index)
        if session is None:
            session = InteractiveSessionState(
                session_id=self._next_session_id(task_index),
                sequence_id=self.sequence_id,
                task_index=task_index,
                phase=phase,
                task_attempt=self.task_attempt_counter.get(task_index, 1),
            )
            self.sessions[task_index] = session
        else:
            session.task_attempt = self.task_attempt_counter.get(task_index, session.task_attempt)
            session.phase = phase
        return session


_interactive_runtime: Optional[InteractiveRuntime] = None


def set_interactive_runtime(runtime: Optional[InteractiveRuntime]):
    global _interactive_runtime
    _interactive_runtime = runtime


def get_interactive_runtime() -> Optional[InteractiveRuntime]:
    return _interactive_runtime


__all__ = [
    "VerifierToolResult",
    "InteractiveSessionState",
    "InteractiveEventLogger",
    "InteractiveRuntime",
    "set_interactive_runtime",
    "get_interactive_runtime",
]
