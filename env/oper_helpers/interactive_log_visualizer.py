from __future__ import annotations

import argparse
import atexit
import html
import json
import os
import re
import select
import shutil
import sys
import tempfile
import textwrap
import time
import webbrowser
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

try:
    from colorama import Fore, Style, init
except Exception:  # pragma: no cover - fallback for environments without colorama
    class _Dummy:
        def __getattr__(self, _name: str) -> str:
            return ""

    Fore = _Dummy()  # type: ignore[assignment]
    Style = _Dummy()  # type: ignore[assignment]

    def init(*_args: Any, **_kwargs: Any) -> None:
        return None


init()

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

BG_RIGHT = "\033[48;5;236m"
RESET_ALL = Style.RESET_ALL


@dataclass
class SessionEvent:
    order: int
    turn_index: int
    event_type: str
    side: str
    title: str
    content: str


@dataclass
class SessionData:
    session_id: str
    sequence_id: Optional[int] = None
    task_index: Optional[int] = None
    task_attempt: Optional[int] = None
    phase: Optional[str] = None
    events: list[SessionEvent] = field(default_factory=list)
    prompt_event_positions: dict[int, int] = field(default_factory=dict)


def _strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def _pad_visible(text: str, width: int) -> str:
    plain_len = len(_strip_ansi(text))
    if plain_len >= width:
        return text
    return text + (" " * (width - plain_len))


def _as_pretty_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, indent=2, ensure_ascii=True)


def _clear_screen() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def _read_new_jsonl(path: Path, offset: int) -> tuple[int, list[dict[str, Any]]]:
    if not path.exists():
        return offset, []
    file_size = path.stat().st_size
    if file_size < offset:
        offset = 0
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        f.seek(offset)
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                rows.append(parsed)
        new_offset = f.tell()
    return new_offset, rows


def _find_latest_interactive_log(diagnostics_dir: Path) -> Optional[Path]:
    log_dir = diagnostics_dir / "interactive_logs"
    if not log_dir.exists():
        return None
    candidates = sorted(log_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def _resolve_interactive_log_path(
    diagnostics_dir: Path,
    domain: Optional[str],
    timestamp: Optional[str],
) -> Optional[Path]:
    del domain, timestamp
    return _find_latest_interactive_log(diagnostics_dir)


def _derive_prompt_sidecar_path(diagnostics_dir: Path, interactive_log_path: Path) -> Path:
    prompt_dir = diagnostics_dir / "interactive_prompts"
    stem = interactive_log_path.name
    if stem.endswith(".jsonl"):
        stem = stem[:-6]
    return prompt_dir / f"{stem}.prompts.jsonl"


class InteractiveLogStore:
    def __init__(
        self,
        interactive_log_path: Path,
        prompt_sidecar_path: Optional[Path],
        diagnostics_dir: Path,
        include_budget: bool = False,
    ):
        self.interactive_log_path = interactive_log_path
        self.prompt_sidecar_path = prompt_sidecar_path
        self.diagnostics_dir = diagnostics_dir
        self.include_budget = include_budget

        self._interactive_offset = 0
        self._prompt_offset = 0
        self._order_counter = 0

        self._sessions: dict[str, SessionData] = {}
        self._session_order: list[str] = []
        self._queued_prompt_texts: dict[str, dict[int, str]] = defaultdict(dict)

    @property
    def session_ids(self) -> list[str]:
        return list(self._session_order)

    def get_session(self, session_id: str) -> SessionData:
        return self._sessions[session_id]

    def get_event_count(self, session_id: str) -> int:
        session = self._sessions.get(session_id)
        return len(session.events) if session is not None else 0

    def refresh(self) -> bool:
        changed = False

        self._interactive_offset, interactive_rows = _read_new_jsonl(self.interactive_log_path, self._interactive_offset)
        for row in interactive_rows:
            changed = self._ingest_interactive_row(row) or changed

        if self.prompt_sidecar_path is not None:
            self._prompt_offset, prompt_rows = _read_new_jsonl(self.prompt_sidecar_path, self._prompt_offset)
            for row in prompt_rows:
                changed = self._ingest_prompt_row(row) or changed
        return changed

    def _get_or_create_session(self, row: dict[str, Any]) -> SessionData:
        session_id = row.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            session_id = f"unknown-session-{len(self._session_order)}"
        session = self._sessions.get(session_id)
        if session is None:
            session = SessionData(session_id=session_id)
            self._sessions[session_id] = session
            self._session_order.append(session_id)
        session.sequence_id = row.get("sequence_id", session.sequence_id)
        session.task_index = row.get("task_index", session.task_index)
        session.task_attempt = row.get("task_attempt", session.task_attempt)
        session.phase = row.get("phase", session.phase)
        return session

    def _next_order(self) -> int:
        order = self._order_counter
        self._order_counter += 1
        return order

    def _append_event(
        self,
        session: SessionData,
        turn_index: int,
        event_type: str,
        side: str,
        title: str,
        content: str,
    ) -> None:
        event = SessionEvent(
            order=self._next_order(),
            turn_index=turn_index,
            event_type=event_type,
            side=side,
            title=title,
            content=content,
        )
        session.events.append(event)
        if event_type == "prompt":
            session.prompt_event_positions[turn_index] = len(session.events) - 1

    def _insert_prompt_event_for_turn(self, session: SessionData, turn_index: int, prompt_text: str) -> None:
        same_turn_indices = [idx for idx, event in enumerate(session.events) if event.turn_index == turn_index]
        if not same_turn_indices:
            self._append_event(session, turn_index, "prompt", "right", "PROMPT", prompt_text)
            return

        insert_index = min(same_turn_indices)
        insert_order = session.events[insert_index].order
        for event in session.events:
            if event.order >= insert_order:
                event.order += 1
        self._order_counter += 1
        event = SessionEvent(
            order=insert_order,
            turn_index=turn_index,
            event_type="prompt",
            side="right",
            title="PROMPT",
            content=prompt_text,
        )
        for existing_turn, existing_pos in list(session.prompt_event_positions.items()):
            if existing_pos >= insert_index:
                session.prompt_event_positions[existing_turn] = existing_pos + 1
        session.events.insert(insert_index, event)
        session.prompt_event_positions[turn_index] = insert_index

    def _consume_queued_prompt_text(self, session_id: str, turn_index: int) -> Optional[str]:
        queue = self._queued_prompt_texts.get(session_id)
        if not queue:
            return None
        return queue.pop(turn_index, None)

    def _resolve_prompt_text(self, session_id: str, turn_index: int, prompt_text: str) -> bool:
        session = self._sessions.get(session_id)
        if session is None:
            self._queued_prompt_texts[session_id][turn_index] = prompt_text
            return False
        pos = session.prompt_event_positions.get(turn_index)
        if pos is None:
            self._insert_prompt_event_for_turn(session, turn_index, prompt_text)
            return True
        session.events[pos].content = prompt_text
        return True

    def _ingest_prompt_row(self, row: dict[str, Any]) -> bool:
        if row.get("event_type") != "prompt":
            return False
        session_id = row.get("session_id")
        prompt_text = row.get("prompt_text")
        turn_index = row.get("turn_index")
        if not isinstance(session_id, str) or not isinstance(prompt_text, str):
            return False
        return self._resolve_prompt_text(session_id, int(turn_index or 0), prompt_text)

    def _ingest_interactive_row(self, row: dict[str, Any]) -> bool:
        session = self._get_or_create_session(row)
        turn_index = int(row.get("turn_index", 0))
        event_type = row.get("event_type")
        if not isinstance(event_type, str):
            return False

        changed = False
        if event_type == "assistant_output":
            if row.get("prompt_appended"):
                if turn_index in session.prompt_event_positions:
                    changed = True
                else:
                    prompt_text = self._consume_queued_prompt_text(session.session_id, turn_index)
                    if prompt_text is None:
                        changed = True
                    else:
                        self._append_event(
                            session,
                            turn_index,
                            "prompt",
                            "right",
                            "PROMPT",
                            prompt_text,
                        )
                    changed = True
            assistant_message = row.get("assistant_message")
            if isinstance(assistant_message, dict):
                content = assistant_message.get("content")
                if content is not None:
                    self._append_event(
                        session,
                        turn_index,
                        "assistant_output",
                        "left",
                        "MODEL RESPONSE",
                        _as_pretty_text(content),
                    )
                    changed = True
                tool_calls = assistant_message.get("tool_calls")
                if tool_calls:
                    self._append_event(
                        session,
                        turn_index,
                        "tool_call",
                        "left",
                        "TOOL CALL",
                        _as_pretty_text(tool_calls),
                    )
                    changed = True
        elif event_type == "tool_call":
            body = {
                "tool_name": row.get("tool_name"),
                "tool_args_summary": row.get("tool_args_summary"),
            }
            self._append_event(session, turn_index, "tool_call", "left", "TOOL CALL", _as_pretty_text(body))
            changed = True
        elif event_type == "tool_result":
            body = {
                "tool_name": row.get("tool_name"),
                "tool_result_summary": row.get("tool_result_summary"),
            }
            self._append_event(session, turn_index, "tool_result", "right", "TOOL RESULT", _as_pretty_text(body))
            changed = True
        elif event_type == "progressive_suffix_failure":
            body = {
                "failure_stage": row.get("failure_stage"),
                "remaining_actions": row.get("remaining_actions"),
                "failed_sequence_verifiers": row.get("failed_sequence_verifiers"),
                "failed_sequence_prompts": row.get("failed_sequence_prompts"),
                "accepted_database": row.get("accepted_database"),
                "rejected_database": row.get("rejected_database"),
                "retry_instruction": row.get("retry_instruction"),
            }
            self._append_event(
                session,
                turn_index,
                "progressive_suffix_failure",
                "center",
                "PROGRESSIVE SUFFIX FAILURE",
                _as_pretty_text(body),
            )
            changed = True
        elif event_type in {"task_pass", "task_fail", "session_invalidate"}:
            summary = _as_pretty_text(row)
            self._append_event(session, turn_index, event_type, "center", event_type.upper(), summary)
            changed = True
        elif event_type == "budget_update" and self.include_budget:
            self._append_event(session, turn_index, event_type, "center", "BUDGET UPDATE", _as_pretty_text(row))
            changed = True
        return changed


def _event_title_style(title: str) -> str:
    styles = {
        "PROMPT": Fore.BLUE + Style.BRIGHT,
        "MODEL RESPONSE": Fore.GREEN + Style.BRIGHT,
        "TOOL CALL": Fore.MAGENTA + Style.BRIGHT,
        "TOOL RESULT": Fore.CYAN + Style.BRIGHT,
        "TASK_PASS": Fore.GREEN + Style.BRIGHT,
        "TASK_FAIL": Fore.RED + Style.BRIGHT,
        "PROGRESSIVE SUFFIX FAILURE": Fore.RED + Style.BRIGHT,
        "SESSION_INVALIDATE": Fore.YELLOW + Style.BRIGHT,
        "BUDGET UPDATE": Fore.YELLOW + Style.BRIGHT,
    }
    return styles.get(title, Fore.WHITE + Style.BRIGHT)


def _wrap_text_lines(text: str, width: int) -> list[str]:
    wrapper = textwrap.TextWrapper(width=max(10, width), replace_whitespace=False, drop_whitespace=False)
    out: list[str] = []
    for line in text.splitlines():
        if not line:
            out.append("")
            continue
        wrapped = wrapper.wrap(line)
        out.extend(wrapped if wrapped else [""])
    return out if out else [""]


def _render_session(
    session: SessionData,
    session_index: int,
    total_sessions: int,
    interactive_log_path: Path,
    notice: Optional[str] = None,
) -> None:
    _clear_screen()
    term = shutil.get_terminal_size((140, 40))
    width = term.columns
    content_width = max(20, width)

    header = (
        f"{Style.BRIGHT}{Fore.WHITE}INTERACTIVE LOG VIEWER{RESET_ALL}  "
        f"{Fore.CYAN}{session_index + 1}/{total_sessions}{RESET_ALL}  "
        f"{Fore.YELLOW}{interactive_log_path.name}{RESET_ALL}"
    )
    print(header)
    print(
        f"{Fore.CYAN}session_id={session.session_id}{RESET_ALL} "
        + f"{Fore.CYAN}sequence={session.sequence_id} task={session.task_index} attempt={session.task_attempt} phase={session.phase}{RESET_ALL}"
    )
    print("-" * width)

    ordered_events = sorted(session.events, key=lambda e: e.order)
    for event in ordered_events:
        title = f"{_event_title_style(event.title)}{event.title}{RESET_ALL}"
        lines = [title] + _wrap_text_lines(event.content, content_width)
        if event.side == "right":
            for line in lines:
                padded = _pad_visible(line, content_width)
                print(f"{BG_RIGHT}{padded}{RESET_ALL}")
            print()
        elif event.side == "center":
            wrapped = _wrap_text_lines(f"{title}: {event.content}", max(10, content_width - 4))
            for line in wrapped:
                print(line.center(content_width))
            print()
        else:
            for line in lines:
                print(_pad_visible(line, content_width))
            print()

    print("-" * width)
    print(f"{Fore.YELLOW}Press Enter for next/refresh, or q then Enter to quit.{RESET_ALL}")
    if notice:
        print(f"{Fore.YELLOW}{notice}{RESET_ALL}")


def _stdin_ready(timeout: float) -> bool:
    try:
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
    except Exception:
        time.sleep(timeout)
        return False
    return bool(ready)


def _wait_for_command(store: InteractiveLogStore, session_id: str, session_index: int, poll_interval: float, baseline_events: int) -> str:
    notified_new = False
    while True:
        if _stdin_ready(poll_interval):
            raw = sys.stdin.readline()
            if raw is None:
                continue
            value = raw.strip().lower()
            if value == "q":
                return "quit"
            if value == "":
                store.refresh()
                now_events = store.get_event_count(session_id)
                if now_events > baseline_events:
                    return "rerender"
                if session_index + 1 < len(store.session_ids):
                    return "next"
                return "last_page"
        else:
            before_sessions = len(store.session_ids)
            before_events = store.get_event_count(session_id)
            changed = store.refresh()
            if not changed:
                continue
            now_sessions = len(store.session_ids)
            now_events = store.get_event_count(session_id)
            if now_sessions > before_sessions or now_events > before_events:
                if not notified_new:
                    print(f"{Fore.YELLOW}New log entries detected. Press Enter to continue.{RESET_ALL}")
                    notified_new = True


def _event_title_html_color(title: str) -> str:
    colors = {
        "PROMPT": "#69a7ff",
        "MODEL RESPONSE": "#7cd68f",
        "TOOL CALL": "#f2a4ff",
        "TOOL RESULT": "#7ed7ea",
        "TASK_PASS": "#76d676",
        "TASK_FAIL": "#ff7f7f",
        "PROGRESSIVE SUFFIX FAILURE": "#ff7f7f",
        "SESSION_INVALIDATE": "#f0cf5a",
        "BUDGET UPDATE": "#f0cf5a",
    }
    return colors.get(title, "#f2f2f2")


def _render_html_document(
    session: SessionData,
    session_index: int,
    total_sessions: int,
    interactive_log_path: Path,
    notice: Optional[str] = None,
) -> str:
    header = f"INTERACTIVE LOG VIEWER | {session_index + 1}/{total_sessions} | {interactive_log_path.name}"
    meta = (
        f"session_id={session.session_id} "
        f"sequence={session.sequence_id} task={session.task_index} attempt={session.task_attempt} phase={session.phase}"
    )
    notice_html = f'<div class="notice">{html.escape(notice)}</div>' if notice else ""

    blocks: list[str] = []
    for event in sorted(session.events, key=lambda e: e.order):
        klass = "block stripe" if event.side == "right" else ("block center" if event.side == "center" else "block")
        title_color = _event_title_html_color(event.title)
        title = html.escape(event.title)
        body = html.escape(event.content)
        blocks.append(
            f'<section class="{klass}"><div class="title" style="color:{title_color}">{title}</div><pre>{body}</pre></section>'
        )

    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Interactive Log Viewer</title>
  <style>
    :root {{
      --bg: #111111;
      --fg: #efefef;
      --stripe: #3c3c3c;
      --notice: #f0cf5a;
      --border: #2a2a2a;
    }}
    body {{
      margin: 0;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
      background: var(--bg);
      color: var(--fg);
    }}
    .wrap {{
      max-width: 1600px;
      margin: 0 auto;
      padding: 14px;
    }}
    .header {{
      font-weight: 700;
      margin-bottom: 6px;
    }}
    .meta {{
      color: #8fd4f7;
      margin-bottom: 10px;
      white-space: pre-wrap;
      word-break: break-word;
    }}
    .notice {{
      color: #111;
      background: var(--notice);
      padding: 8px 10px;
      border-radius: 8px;
      margin: 8px 0 12px 0;
      font-weight: 700;
    }}
    .block {{
      border: 1px solid var(--border);
      border-radius: 8px;
      margin: 10px 0;
      padding: 10px;
      background: transparent;
    }}
    .stripe {{
      background: var(--stripe);
      border-color: #505050;
    }}
    .center {{
      background: #1f1f1f;
    }}
    .title {{
      font-weight: 800;
      margin-bottom: 8px;
      letter-spacing: 0.02em;
    }}
    pre {{
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      line-height: 1.3;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="header">{html.escape(header)}</div>
    <div class="meta">{html.escape(meta)}</div>
    {notice_html}
    {''.join(blocks)}
  </div>
</body>
</html>
"""


class HtmlMirror:
    def __init__(self, enabled: bool, diagnostics_dir: Path):
        self.enabled = enabled
        self.path: Optional[Path] = None
        self._opened = False
        if not self.enabled:
            return
        out_dir = diagnostics_dir / "interactive_views"
        out_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".html",
            prefix="interactive_view_",
            dir=out_dir,
            delete=False,
            encoding="utf-8",
        ) as f:
            self.path = Path(f.name)
        atexit.register(self.close)

    def render(
        self,
        session: SessionData,
        session_index: int,
        total_sessions: int,
        interactive_log_path: Path,
        notice: Optional[str] = None,
    ) -> None:
        if not self.enabled or self.path is None:
            return
        html_doc = _render_html_document(session, session_index, total_sessions, interactive_log_path, notice)
        self.path.write_text(html_doc, encoding="utf-8")
        if not self._opened:
            self._opened = True
            webbrowser.open(self.path.as_uri())

    def close(self) -> None:
        if self.path is None:
            return
        try:
            if self.path.exists():
                self.path.unlink()
        except Exception:
            pass
        self.path = None


def run_interactive_log_visualizer_view(args: Any) -> None:
    diagnostics_dir = Path(getattr(args, "diagnostics_dir", "diagnostics"))
    domain = getattr(args, "domain", None)
    timestamp = getattr(args, "timestamp", None)
    poll_interval = float(getattr(args, "interactive_poll_interval", 0.5))
    include_budget = bool(getattr(args, "interactive_show_budget", False))
    html_enabled = bool(getattr(args, "html", True))

    if domain is not None or timestamp is not None:
        print("Ignoring --domain/--timestamp for interactive log lookup; showing the latest interactive log.")

    interactive_log_path = _resolve_interactive_log_path(diagnostics_dir, domain, timestamp)
    if interactive_log_path is None:
        print("No interactive log files found under diagnostics/interactive_logs.")
        return

    prompt_sidecar_path = _derive_prompt_sidecar_path(diagnostics_dir, interactive_log_path)

    store = InteractiveLogStore(
        interactive_log_path=interactive_log_path,
        prompt_sidecar_path=prompt_sidecar_path,
        diagnostics_dir=diagnostics_dir,
        include_budget=include_budget,
    )
    store.refresh()
    html_mirror = HtmlMirror(enabled=html_enabled, diagnostics_dir=diagnostics_dir)

    if not store.session_ids:
        print("Waiting for sessions to appear in the interactive log. Press q then Enter to quit.")
        while True:
            if _stdin_ready(poll_interval):
                value = sys.stdin.readline().strip().lower()
                if value == "q":
                    return
            else:
                store.refresh()
                if store.session_ids:
                    break

    session_index = 0
    notice: Optional[str] = None
    try:
        while True:
            session_ids = store.session_ids
            if not session_ids:
                print("No sessions available.")
                return
            if session_index >= len(session_ids):
                session_index = len(session_ids) - 1
            session_id = session_ids[session_index]
            session = store.get_session(session_id)
            _render_session(session, session_index, len(session_ids), interactive_log_path, notice=notice)
            html_mirror.render(session, session_index, len(session_ids), interactive_log_path, notice=notice)
            baseline_events = len(session.events)
            action = _wait_for_command(store, session_id, session_index, poll_interval, baseline_events)
            if action == "quit":
                return
            if action == "next":
                notice = None
                session_index += 1
            elif action == "last_page":
                notice = "Reached the last session. Press Enter to refresh for new entries, or q to quit."
            else:
                notice = None
    finally:
        html_mirror.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run interactive log visualizer")
    parser.add_argument("--diagnostics_dir", type=str, default="diagnostics", help="diagnostics root directory")
    parser.add_argument("--domain", type=str, default=None, help="domain name (for example: bank)")
    parser.add_argument("--timestamp", type=str, default=None, help="timestamp in YYYYMMDD_HHMMSS")
    html_group = parser.add_mutually_exclusive_group()
    html_group.add_argument("--html", dest="html", action="store_true", help="enable HTML companion view")
    html_group.add_argument("--no_html", dest="html", action="store_false", help="disable HTML companion view")
    parser.set_defaults(html=True)
    parser.add_argument("--interactive_poll_interval", type=float, default=0.5, help="poll interval in seconds for live updates")
    parser.add_argument("--interactive_show_budget", action="store_true", help="show budget update events")
    run_interactive_log_visualizer_view(parser.parse_args())
