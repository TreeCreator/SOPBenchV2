"""Tests for the standalone simulation lock-invocation boundary."""

import asyncio
from pathlib import Path

import pytest

import env.simulation as simulation_module
from env.misc_helpers.lock_manager import (
    InvocationOwner,
    InvocationRecord,
    RuntimeLayout,
    RuntimeRecordStore,
)

def _handler_args() -> tuple[object, object, object, object, object]:
    return object(), object(), object(), object(), object()

def test_simulation_handler_owns_one_invocation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    handler_args = _handler_args()
    observed = {}

    async def handle_simulation(*args, lock_session, run_id=None):
        invocation_path = lock_session.store.layout.get_invocation_record_path(
            lock_session.ref.invocation_id
        )
        observed.update(
            args=args,
            run_id=run_id,
            session=lock_session,
            invocation_record=InvocationRecord.from_payload(
                lock_session.store.read(invocation_path)
            ),
        )
        assert len(tuple(lock_session.store.layout.invocations_dir.glob("*.json"))) == 1
        assert len(tuple(lock_session.store.layout.sessions_dir.glob("*.json"))) == 1
        return "complete"

    monkeypatch.setattr(simulation_module, "_simulation_handler", handle_simulation)

    result = asyncio.run(
        simulation_module.simulation_handler(
            *handler_args,
            run_id=7,
            project_root=tmp_path,
        )
    )
    layout = RuntimeLayout.for_project(tmp_path)

    assert result == "complete"
    assert observed["args"] == handler_args
    assert observed["run_id"] == 7
    assert observed["invocation_record"].kind == "simulation"
    assert observed["invocation_record"].owner_session_id == (
        observed["session"].record.session_id
    )
    assert observed["session"].record.role == "simulation-handler"
    assert layout.registry_mutex_path.is_file()
    assert not tuple(layout.invocations_dir.glob("*.json"))
    assert not tuple(layout.sessions_dir.glob("*.json"))
    assert not tuple(layout.resources_dir.rglob("lock.json"))

def test_simulation_handler_reuses_an_explicit_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    owner = InvocationOwner.create(store, "pipeline")
    observed = {}

    async def handle_simulation(*_args, lock_session, run_id=None):
        observed.update(session=lock_session, run_id=run_id)
        return "complete"

    monkeypatch.setattr(simulation_module, "_simulation_handler", handle_simulation)
    try:
        result = asyncio.run(
            simulation_module.simulation_handler(
                *_handler_args(),
                lock_session=owner.session,
            )
        )

        assert result == "complete"
        assert observed == {"session": owner.session, "run_id": None}
        assert len(tuple(store.layout.invocations_dir.glob("*.json"))) == 1
        assert len(tuple(store.layout.sessions_dir.glob("*.json"))) == 1
    finally:
        owner.close()

def test_simulation_handler_closes_its_invocation_after_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    async def fail_simulation(*_args, lock_session, run_id=None):
        assert lock_session is not None
        raise RuntimeError("simulation failed")

    monkeypatch.setattr(simulation_module, "_simulation_handler", fail_simulation)

    with pytest.raises(RuntimeError, match="simulation failed"):
        asyncio.run(
            simulation_module.simulation_handler(
                *_handler_args(),
                project_root=tmp_path,
            )
        )

    layout = RuntimeLayout.for_project(tmp_path)
    assert layout.registry_mutex_path.is_file()
    assert not tuple(layout.invocations_dir.glob("*.json"))
    assert not tuple(layout.sessions_dir.glob("*.json"))
    assert not tuple(layout.resources_dir.rglob("lock.json"))
