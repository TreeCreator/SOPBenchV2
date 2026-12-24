from __future__ import annotations

import json
import os
from pathlib import Path

import env.oper_helpers.interactive_log_visualizer as _visualizer_module


InteractiveLogStore = _visualizer_module.InteractiveLogStore


def _append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _base_row(event_type: str, session_id: str, turn_index: int) -> dict:
    return {
        "event_type": event_type,
        "sequence_id": 0,
        "task_index": 0,
        "task_attempt": 1,
        "session_id": session_id,
        "turn_index": turn_index,
        "phase": "initial",
    }


def test_visualizer_store_joins_prompt_sidecar_and_maps_columns(tmp_path):
    diagnostics_dir = tmp_path / "diagnostics"
    interactive_path = diagnostics_dir / "interactive_logs" / "generation_interactive_seq0000_task000_join.jsonl"
    prompt_path = diagnostics_dir / "interactive_prompts" / "generation_interactive_seq0000_task000_join.prompts.jsonl"

    _append_jsonl(
        interactive_path,
        [
            {**_base_row("assistant_output", "s1", 0), "prompt_appended": True, "prompt_size": 12},
            {**_base_row("assistant_output", "s1", 0), "assistant_message": {"role": "assistant", "content": "{\"ok\": true}"}},
            {**_base_row("tool_call", "s1", 1), "tool_name": "verify_candidate_initial_step", "tool_args_summary": {"x": 1}},
            {**_base_row("tool_result", "s1", 1), "tool_name": "verify_candidate_initial_step", "tool_result_summary": {"ok": True}},
        ],
    )
    _append_jsonl(
        prompt_path,
        [
            {
                **_base_row("prompt", "s1", 0),
                "prompt_text": "Generate candidate JSON.",
                "prompt_size": 24,
            }
        ],
    )

    store = InteractiveLogStore(interactive_path, prompt_path, diagnostics_dir)
    changed = store.refresh()
    assert changed is True
    assert store.session_ids == ["s1"]

    session = store.get_session("s1")
    assert [e.title for e in session.events] == ["PROMPT", "MODEL RESPONSE", "TOOL CALL", "TOOL RESULT"]
    assert [e.side for e in session.events] == ["right", "left", "left", "right"]
    assert session.events[0].content == "Generate candidate JSON."


def test_visualizer_store_requires_sidecar_and_ignores_generation_log_prompt_markers(tmp_path):
    diagnostics_dir = tmp_path / "diagnostics"
    interactive_path = diagnostics_dir / "interactive_logs" / "generation_interactive_seq0000_task000_sidecar.jsonl"
    prompt_path = diagnostics_dir / "interactive_prompts" / "generation_interactive_seq0000_task000_sidecar.prompts.jsonl"
    generation_log_path = diagnostics_dir / "logs" / "generation_bank-20260305_121500.log"

    _append_jsonl(
        interactive_path,
        [
            {**_base_row("assistant_output", "seq0000-task000-aaaa1111", 0), "prompt_appended": True, "prompt_size": 32},
            {**_base_row("assistant_output", "legacy-session", 0), "prompt_appended": True, "prompt_size": 20},
        ],
    )
    generation_log_path.parent.mkdir(parents=True, exist_ok=True)
    generation_log_path.write_text(
        "\n".join(
            [
                "2026-03-05 12:15:00,000 [INFO] [interactive] using session_id=seq0000-task000-aaaa1111 task_index=0 phase=initial",
                "2026-03-05 12:15:00,001 [DEBUG] TASK PROMPT:",
                "Task: generate something useful.",
                "Line two.",
                "2026-03-05 12:15:03,000 [INFO] [interactive] using session_id=legacy-session task_index=0 phase=initial",
                "2026-03-05 12:15:03,001 [DEBUG] Prompt:",
                "legacy fallback prompt",
                "2026-03-05 12:15:05,000 [INFO] Response:",
            ]
        ),
        encoding="utf-8",
    )

    store = InteractiveLogStore(interactive_path, prompt_path, diagnostics_dir)
    store.refresh()

    for session_id in ["seq0000-task000-aaaa1111", "legacy-session"]:
        session = store.get_session(session_id)
        assert [e.title for e in session.events] == []


def test_visualizer_store_supports_incremental_growth(tmp_path):
    diagnostics_dir = tmp_path / "diagnostics"
    interactive_path = diagnostics_dir / "interactive_logs" / "generation_interactive_seq0000_task000_growth.jsonl"
    prompt_path = diagnostics_dir / "interactive_prompts" / "generation_interactive_seq0000_task000_growth.prompts.jsonl"

    _append_jsonl(
        interactive_path,
        [
            {**_base_row("assistant_output", "s1", 0), "prompt_appended": True, "prompt_size": 8},
        ],
    )
    _append_jsonl(
        prompt_path,
        [
            {**_base_row("prompt", "s1", 0), "prompt_text": "prompt s1", "prompt_size": 9},
        ],
    )

    store = InteractiveLogStore(interactive_path, prompt_path, diagnostics_dir)
    store.refresh()
    assert store.session_ids == ["s1"]
    first_count = store.get_event_count("s1")
    assert first_count == 1

    _append_jsonl(
        interactive_path,
        [
            {**_base_row("assistant_output", "s1", 0), "assistant_message": {"role": "assistant", "content": "{\"v\": 1}"}},
            {**_base_row("assistant_output", "s2", 0), "prompt_appended": True, "prompt_size": 8},
        ],
    )
    _append_jsonl(
        prompt_path,
        [
            {**_base_row("prompt", "s2", 0), "prompt_text": "prompt s2", "prompt_size": 9},
        ],
    )

    changed = store.refresh()
    assert changed is True
    assert store.session_ids == ["s1", "s2"]
    assert store.get_event_count("s1") == first_count + 1
    assert store.get_event_count("s2") == 1


def test_visualizer_store_adds_delayed_sidecar_prompt_and_does_not_reuse_it(tmp_path):
    diagnostics_dir = tmp_path / "diagnostics"
    interactive_path = diagnostics_dir / "interactive_logs" / "generation_interactive_seq0000_task000_delayed.jsonl"
    prompt_path = diagnostics_dir / "interactive_prompts" / "generation_interactive_seq0000_task000_delayed.prompts.jsonl"
    generation_log_path = diagnostics_dir / "logs" / "generation_bank-20260305_124500.log"

    _append_jsonl(
        interactive_path,
        [
            {**_base_row("assistant_output", "s1", 0), "prompt_appended": True, "prompt_size": 18},
        ],
    )
    generation_log_path.parent.mkdir(parents=True, exist_ok=True)
    generation_log_path.write_text(
        "\n".join(
            [
                "2026-03-05 12:45:00,000 [INFO] [interactive] using session_id=s1 task_index=0 phase=initial",
                "2026-03-05 12:45:00,001 [DEBUG] TASK PROMPT:",
                "fallback prompt turn 0",
                "2026-03-05 12:45:05,000 [INFO] Response:",
            ]
        ),
        encoding="utf-8",
    )

    store = InteractiveLogStore(interactive_path, prompt_path, diagnostics_dir)
    store.refresh()
    session = store.get_session("s1")
    assert [e.title for e in session.events] == []

    _append_jsonl(
        prompt_path,
        [
            {**_base_row("prompt", "s1", 0), "prompt_text": "sidecar prompt turn 0", "prompt_size": 20},
        ],
    )
    _append_jsonl(
        interactive_path,
        [
            {**_base_row("assistant_output", "s1", 1), "prompt_appended": True, "prompt_size": 18},
            {**_base_row("assistant_output", "s1", 1), "assistant_message": {"role": "assistant", "content": "{\"ok\": true}"}},
        ],
    )

    store.refresh()
    session = store.get_session("s1")
    prompt_events = [e for e in session.events if e.title == "PROMPT"]
    assert len(prompt_events) == 1
    assert prompt_events[0].turn_index == 0
    assert prompt_events[0].content == "sidecar prompt turn 0"


def test_visualizer_store_matches_prompts_by_session_and_turn_when_interleaved(tmp_path):
    diagnostics_dir = tmp_path / "diagnostics"
    interactive_path = diagnostics_dir / "interactive_logs" / "generation_interactive_seq0000_task000_interleaved.jsonl"
    prompt_path = diagnostics_dir / "interactive_prompts" / "generation_interactive_seq0000_task000_interleaved.prompts.jsonl"

    _append_jsonl(
        prompt_path,
        [
            {**_base_row("prompt", "s1", 0), "prompt_text": "prompt s1 turn 0", "prompt_size": 16},
            {**_base_row("prompt", "s2", 0), "prompt_text": "prompt s2 turn 0", "prompt_size": 16},
            {**_base_row("prompt", "s1", 1), "prompt_text": "prompt s1 turn 1", "prompt_size": 16},
        ],
    )
    _append_jsonl(
        interactive_path,
        [
            {**_base_row("assistant_output", "s1", 0), "prompt_appended": True, "prompt_size": 16},
            {**_base_row("assistant_output", "s2", 0), "prompt_appended": True, "prompt_size": 16},
            {**_base_row("assistant_output", "s1", 1), "prompt_appended": True, "prompt_size": 16},
        ],
    )

    store = InteractiveLogStore(interactive_path, prompt_path, diagnostics_dir)
    store.refresh()

    s1_prompts = [e.content for e in store.get_session("s1").events if e.title == "PROMPT"]
    s2_prompts = [e.content for e in store.get_session("s2").events if e.title == "PROMPT"]
    assert s1_prompts == ["prompt s1 turn 0", "prompt s1 turn 1"]
    assert s2_prompts == ["prompt s2 turn 0"]


def test_resolve_path_uses_latest_identity_log(tmp_path):
    diagnostics_dir = tmp_path / "diagnostics"
    old_path = diagnostics_dir / "interactive_logs" / "generation_interactive_seq0000_task000_old.jsonl"
    new_path = diagnostics_dir / "interactive_logs" / "generation_interactive_seq0000_task000_new.jsonl"
    _append_jsonl(old_path, [{**_base_row("assistant_output", "s1", 0), "prompt_appended": True, "prompt_size": 1}])
    _append_jsonl(new_path, [{**_base_row("assistant_output", "s2", 0), "prompt_appended": True, "prompt_size": 1}])
    os.utime(old_path, (1, 1))
    os.utime(new_path, (2, 2))

    resolved = _visualizer_module._resolve_interactive_log_path(
        diagnostics_dir=diagnostics_dir,
        domain="bank",
        timestamp="20260305_121500",
    )
    assert resolved == new_path


def test_visualizer_warns_when_legacy_lookup_args_are_ignored(
    tmp_path,
    monkeypatch,
    capsys,
):
    diagnostics_dir = tmp_path / "diagnostics"
    old_path = diagnostics_dir / "interactive_logs" / "generation_interactive_seq0000_task000_old.jsonl"
    new_path = diagnostics_dir / "interactive_logs" / "generation_interactive_seq0000_task000_new.jsonl"
    _append_jsonl(old_path, [{**_base_row("assistant_output", "s1", 0), "prompt_appended": True, "prompt_size": 1}])
    _append_jsonl(new_path, [{**_base_row("assistant_output", "s2", 0), "prompt_appended": True, "prompt_size": 1}])
    os.utime(old_path, (1, 1))
    os.utime(new_path, (2, 2))

    rendered_paths: list[Path] = []
    monkeypatch.setattr(
        _visualizer_module,
        "_render_session",
        lambda _session, _session_index, _total_sessions, interactive_log_path, notice=None: rendered_paths.append(
            interactive_log_path
        ),
    )
    monkeypatch.setattr(_visualizer_module, "_wait_for_command", lambda *_args, **_kwargs: "quit")

    args = type(
        "Args",
        (),
        {
            "diagnostics_dir": str(diagnostics_dir),
            "domain": "bank",
            "timestamp": "20260305_121500",
            "interactive_poll_interval": 0.01,
            "interactive_show_budget": False,
            "html": False,
        },
    )()

    _visualizer_module.run_interactive_log_visualizer_view(args)

    captured = capsys.readouterr()
    assert "Ignoring --domain/--timestamp for interactive log lookup; showing the latest interactive log." in captured.out
    assert rendered_paths == [new_path]


def test_html_mirror_temp_file_is_deleted_on_close(tmp_path):
    diagnostics_dir = tmp_path / "diagnostics"
    _visualizer_module.webbrowser.open = lambda *_args, **_kwargs: True
    mirror = _visualizer_module.HtmlMirror(enabled=True, diagnostics_dir=diagnostics_dir)
    assert mirror.path is not None
    html_path = mirror.path

    session = _visualizer_module.SessionData(session_id="s1")
    session.events.append(
        _visualizer_module.SessionEvent(
            order=0,
            turn_index=0,
            event_type="prompt",
            side="right",
            title="PROMPT",
            content="Long prompt text",
        )
    )
    mirror.render(
        session=session,
        session_index=0,
        total_sessions=1,
        interactive_log_path=Path("generation_interactive_seq0000_task000_html.jsonl"),
        notice="Reached the last session.",
    )
    assert html_path.exists()
    html_text = html_path.read_text(encoding="utf-8")
    assert "Reached the last session." in html_text
    mirror.close()
    assert not html_path.exists()
