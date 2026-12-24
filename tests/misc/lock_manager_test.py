"""Tests for the project-scoped directory-lock foundations."""

import asyncio
import json
import multiprocessing
import os
import pickle
import stat
from pathlib import Path
from uuid import uuid4

import pytest

import env.misc_helpers.lock_manager as lock_manager
from env.misc_helpers.lock_manager import (
    AbandonedInvocationSweepReport,
    AdvisoryFileMutex,
    DirectoryLockAcquisition,
    InvocationOwner,
    InvocationRecord,
    LockOwnershipError,
    ProcessSession,
    ProcessSessionRecord,
    ProcessSessionState,
    RunInvocationRef,
    RunLockRecord,
    RunProcessSessionRef,
    RuntimeLayout,
    RuntimeRecordStore,
    async_dir_lock,
    dir_lock,
    join_lock_invocation,
    own_lock_invocation,
    probe_process_session,
    reap_process_session,
    sweep_abandoned_invocations,
)

def _hold_registry_mutex(
    project_root: str,
    ready,
    release,
) -> None:
    store = RuntimeRecordStore(RuntimeLayout.for_project(project_root))
    store.initialize()
    with store.registry_mutex.hold(timeout=5.0, retry_delay=0.01):
        ready.set()
        if not release.wait(timeout=10.0):
            raise TimeoutError("test process was not released")

def _crash_process_session(
    project_root: str,
    invocation_payload: dict[str, object],
    parent_session_payload: dict[str, object],
    connection,
) -> None:
    store = RuntimeRecordStore(RuntimeLayout.for_project(project_root))
    session = ProcessSession.join(
        store,
        RunInvocationRef.from_payload(invocation_payload),
        RunProcessSessionRef.from_payload(parent_session_payload),
        role="simulation-worker",
    )
    connection.send(session.ref.to_payload())
    if connection.recv() != "crash":
        raise RuntimeError("unexpected process-session test command")
    os._exit(23)

def _crash_process_session_with_lock(
    project_root: str,
    invocation_payload: dict[str, object],
    parent_session_payload: dict[str, object],
    resource: str,
    connection,
) -> None:
    store = RuntimeRecordStore(RuntimeLayout.for_project(project_root))
    session = ProcessSession.join(
        store,
        RunInvocationRef.from_payload(invocation_payload),
        RunProcessSessionRef.from_payload(parent_session_payload),
        role="simulation-worker",
    )
    acquisition = DirectoryLockAcquisition.acquire(session, resource)
    connection.send((session.ref.to_payload(), acquisition.record.to_payload()))
    if connection.recv() != "crash":
        raise RuntimeError("unexpected process-session test command")
    os._exit(23)

def _crash_invocation_with_lock(
    project_root: str,
    resource: str,
    connection,
) -> None:
    store = RuntimeRecordStore(RuntimeLayout.for_project(project_root))
    owner = InvocationOwner.create(store, "pipeline")
    acquisition = DirectoryLockAcquisition.acquire(owner.session, resource)
    connection.send(
        (
            owner.ref.to_payload(),
            owner.session_ref.to_payload(),
            acquisition.record.to_payload(),
        )
    )
    if connection.recv() != "crash":
        raise RuntimeError("unexpected invocation test command")
    os._exit(23)

def _ensure_private_test_directory(root: Path, directory: Path) -> None:
    current = root
    for part in directory.relative_to(root).parts:
        current /= part
        if not current.exists():
            current.mkdir(mode=0o700)

def _create_runtime_temp(record_path: Path, data: bytes = b"partial") -> Path:
    temp_path = record_path.parent / (
        f".{record_path.name}.{uuid4().hex}{lock_manager.RUNTIME_RECORD_TEMP_SUFFIX}"
    )
    temp_path.touch(mode=0o600)
    temp_path.write_bytes(data)
    return temp_path

def test_runtime_layout_uses_project_runtime_tree_without_creating_it(tmp_path: Path):
    layout = RuntimeLayout.for_project(tmp_path)

    assert layout.project_root == tmp_path.resolve()
    assert layout.runtime_root == tmp_path / ".runtime"
    assert layout.locks_root == tmp_path / ".runtime" / "run-locks"
    assert layout.registry_mutex_path == layout.locks_root / "registry.mutex"
    assert layout.invocations_dir == layout.locks_root / "invocations"
    assert layout.sessions_dir == layout.locks_root / "sessions"
    assert layout.resources_dir == layout.locks_root / "resources"
    assert not layout.runtime_root.exists()

def test_runtime_layout_mirrors_relative_and_absolute_resource_paths(tmp_path: Path):
    layout = RuntimeLayout.for_project(tmp_path)
    relative_resource = Path("data") / "sim" / "gpt-5.4"
    expected = layout.resources_dir / relative_resource / "lock.json"
    invocation_id = uuid4().hex
    session_id = uuid4().hex

    assert layout.get_resource_relative_path(relative_resource) == relative_resource
    assert layout.get_resource_lock_path(relative_resource) == expected
    assert layout.get_resource_lock_path(tmp_path / relative_resource) == expected
    assert layout.get_invocation_record_path(invocation_id) == (
        layout.invocations_dir / f"{invocation_id}.json"
    )
    assert layout.get_session_record_path(session_id) == (
        layout.sessions_dir / f"{session_id}.json"
    )

def test_runtime_layout_rejects_resources_outside_its_project(tmp_path: Path):
    layout = RuntimeLayout.for_project(tmp_path)
    regular_file = tmp_path / "not-a-directory"
    regular_file.write_text("content", encoding="utf-8")

    with pytest.raises(ValueError, match="inside the project root"):
        layout.get_resource_lock_path(tmp_path.parent / "outside")
    with pytest.raises(ValueError, match="project root"):
        layout.get_resource_lock_path(tmp_path)
    with pytest.raises(ValueError, match="runtime directory"):
        layout.get_resource_lock_path(tmp_path / ".runtime" / "nested")
    with pytest.raises(ValueError, match="must be a directory"):
        layout.get_resource_lock_path(regular_file)
    with pytest.raises(ValueError, match="UUID hex"):
        layout.get_session_record_path("../foreign")

def test_default_runtime_layout_uses_repository_root():
    layout = RuntimeLayout.for_project()

    assert layout.project_root == Path(lock_manager.__file__).resolve().parents[2]

def test_invocation_and_process_session_refs_validate_and_round_trip():
    invocation_id = uuid4().hex
    session_id = uuid4().hex
    invocation = RunInvocationRef(invocation_id)
    session = RunProcessSessionRef(invocation_id, session_id)

    assert RunInvocationRef.from_payload(invocation.to_payload()) == invocation
    assert RunProcessSessionRef.from_payload(session.to_payload()) == session
    assert pickle.loads(pickle.dumps(invocation)) == invocation
    assert pickle.loads(pickle.dumps(session)) == session

    with pytest.raises(ValueError, match="lowercase UUID hex"):
        RunInvocationRef(str(uuid4()))
    with pytest.raises(ValueError, match="invalid fields"):
        RunProcessSessionRef.from_payload(
            {**session.to_payload(), "parent_session_id": uuid4().hex}
        )

def test_invocation_and_process_session_records_have_strict_schemas():
    invocation_id = uuid4().hex
    owner_session_id = uuid4().hex
    invocation = InvocationRecord(
        invocation_id=invocation_id,
        owner_session_id=owner_session_id,
        kind="pipeline",
        created_at=100.5,
    )
    session = ProcessSessionRecord(
        invocation_id=invocation_id,
        session_id=uuid4().hex,
        parent_session_id=owner_session_id,
        role="simulation-worker",
        pid=1234,
        created_at=101.5,
    )

    assert InvocationRecord.from_payload(invocation.to_payload()) == invocation
    assert ProcessSessionRecord.from_payload(session.to_payload()) == session
    assert invocation.ref == RunInvocationRef(invocation_id)
    assert session.ref == RunProcessSessionRef(invocation_id, session.session_id)
    assert session.parent_session_id == owner_session_id

    with pytest.raises(ValueError, match="invalid fields"):
        InvocationRecord.from_payload({**invocation.to_payload(), "pid": 1234})
    with pytest.raises(ValueError, match="trimmed"):
        ProcessSessionRecord(
            invocation_id=invocation_id,
            session_id=uuid4().hex,
            parent_session_id=owner_session_id,
            role=" ",
            pid=1234,
            created_at=101.5,
        )
    with pytest.raises(ValueError, match="own parent"):
        ProcessSessionRecord(
            invocation_id=invocation_id,
            session_id=owner_session_id,
            parent_session_id=owner_session_id,
            role="simulation-worker",
            pid=1234,
            created_at=101.5,
        )

def test_directory_lock_record_has_strict_round_trip_schema():
    record = RunLockRecord(
        resource_path="data/sim/gpt-5.4",
        invocation_id=uuid4().hex,
        session_id=uuid4().hex,
        acquisition_id=uuid4().hex,
        pid=1234,
        acquired_at=100.5,
    )

    assert RunLockRecord.from_payload(record.to_payload()) == record

    payload_with_extra = record.to_payload()
    payload_with_extra["owner"] = "unexpected"
    with pytest.raises(ValueError, match="invalid fields"):
        RunLockRecord.from_payload(payload_with_extra)
    with pytest.raises(ValueError, match="canonical project-relative"):
        RunLockRecord(
            resource_path="../outside",
            invocation_id=record.invocation_id,
            session_id=record.session_id,
            acquisition_id=record.acquisition_id,
            pid=record.pid,
            acquired_at=record.acquired_at,
        )
    with pytest.raises(ValueError, match="unsupported"):
        RunLockRecord.from_payload({**record.to_payload(), "version": 2})

def test_invocation_and_process_session_lifecycle_cleans_exact_records(
    tmp_path: Path,
):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    child_ref: RunProcessSessionRef | None = None
    exception_ref: RunProcessSessionRef | None = None

    with own_lock_invocation("pipeline", store=store) as owner:
        invocation_path = store.layout.get_invocation_record_path(
            owner.ref.invocation_id
        )
        owner_session_path = store.layout.get_session_record_path(
            owner.session_ref.session_id
        )
        assert InvocationRecord.from_payload(store.read(invocation_path)) == owner.record
        assert ProcessSessionRecord.from_payload(
            store.read(owner_session_path)
        ) == owner.session.record
        assert probe_process_session(
            owner.session_ref, store=store
        ) is ProcessSessionState.LIVE
        with pytest.raises(TypeError, match="parent-only"):
            pickle.dumps(owner)

        with join_lock_invocation(
            owner.ref,
            owner.session_ref,
            role="simulation-worker",
            store=store,
        ) as child:
            child_ref = child.ref
            child_path = store.layout.get_session_record_path(child.ref.session_id)
            bytes_before = child_path.read_bytes()
            stat_before = child_path.stat()
            assert probe_process_session(
                child.ref, store=store
            ) is ProcessSessionState.LIVE
            assert child_path.read_bytes() == bytes_before
            assert os.path.samestat(stat_before, child_path.stat())
            with pytest.raises(TypeError, match="process-local"):
                pickle.dumps(child)
        assert child_ref is not None
        assert probe_process_session(
            child_ref, store=store
        ) is ProcessSessionState.MISSING

        with pytest.raises(RuntimeError, match="sentinel"):
            with join_lock_invocation(
                owner.ref,
                owner.session_ref,
                role="exception-worker",
                store=store,
            ) as exception_session:
                exception_ref = exception_session.ref
                raise RuntimeError("sentinel")
        assert exception_ref is not None
        assert probe_process_session(
            exception_ref, store=store
        ) is ProcessSessionState.MISSING

    assert not invocation_path.exists()
    assert not owner_session_path.exists()

def test_invocation_owner_refuses_to_remove_replaced_foreign_record(
    tmp_path: Path,
):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    owner = InvocationOwner.create(store, "simulation")
    invocation_path = store.layout.get_invocation_record_path(owner.ref.invocation_id)
    foreign_record = InvocationRecord(
        invocation_id=owner.ref.invocation_id,
        owner_session_id=uuid4().hex,
        kind="foreign",
        created_at=owner.record.created_at,
    )
    with store.locked():
        store.remove(invocation_path)
        store.publish_exclusive(invocation_path, foreign_record.to_payload())

    with pytest.raises(LockOwnershipError, match="foreign invocation"):
        owner.close()

    assert InvocationRecord.from_payload(store.read(invocation_path)) == foreign_record
    assert not store.layout.get_session_record_path(
        owner.session_ref.session_id
    ).exists()
    with store.locked():
        store.remove(invocation_path)

def test_process_session_liveness_uses_the_lease_not_the_pid(tmp_path: Path):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    with own_lock_invocation("simulation", store=store) as owner:
        dead_record = ProcessSessionRecord(
            invocation_id=owner.ref.invocation_id,
            session_id=uuid4().hex,
            parent_session_id=owner.session_ref.session_id,
            role="abandoned-worker",
            pid=os.getpid(),
            created_at=100.5,
        )
        dead_path = store.layout.get_session_record_path(dead_record.session_id)
        with store.locked():
            store.publish_exclusive(dead_path, dead_record.to_payload())

        assert probe_process_session(
            dead_record.ref, store=store
        ) is ProcessSessionState.DEAD
        assert reap_process_session(dead_record.ref, store=store)
        assert not dead_path.exists()

        corrupt_ref = RunProcessSessionRef(
            invocation_id=owner.ref.invocation_id,
            session_id=uuid4().hex,
        )
        corrupt_path = store.layout.get_session_record_path(corrupt_ref.session_id)
        with store.locked():
            store.publish_exclusive(corrupt_path, {"invalid": True})
        with pytest.raises(ValueError, match="invalid fields"):
            probe_process_session(corrupt_ref, store=store)
        assert corrupt_path.exists()
        with store.locked():
            store.remove(corrupt_path)

def test_spawned_process_crash_releases_session_lease_for_exact_reaping(
    tmp_path: Path,
):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    owner = InvocationOwner.create(store, "pipeline")
    context = multiprocessing.get_context("spawn")
    parent_connection, child_connection = context.Pipe()
    process = context.Process(
        target=_crash_process_session,
        args=(
            str(tmp_path),
            owner.ref.to_payload(),
            owner.session_ref.to_payload(),
            child_connection,
        ),
    )
    process.start()
    child_connection.close()
    child_ref: RunProcessSessionRef | None = None
    try:
        assert parent_connection.poll(10.0)
        child_ref = RunProcessSessionRef.from_payload(parent_connection.recv())
        assert probe_process_session(
            child_ref, store=store
        ) is ProcessSessionState.LIVE
        parent_connection.send("crash")
        process.join(timeout=10.0)
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5.0)
        parent_connection.close()
    try:
        assert process.exitcode == 23
        assert child_ref is not None
        child_path = store.layout.get_session_record_path(child_ref.session_id)
        assert child_path.exists()
        assert probe_process_session(
            child_ref, store=store
        ) is ProcessSessionState.DEAD
        assert reap_process_session(child_ref, store=store)
        assert not child_path.exists()
    finally:
        owner.close()

def test_invocation_owner_reaps_crashed_child_session_and_resource(
    tmp_path: Path,
):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    owner = InvocationOwner.create(store, "pipeline")
    resource = tmp_path / "data" / "sim" / "crashed-worker"
    resource_path = store.layout.get_resource_lock_path(resource)
    invocation_path = store.layout.get_invocation_record_path(
        owner.ref.invocation_id
    )
    root_session_path = store.layout.get_session_record_path(
        owner.session_ref.session_id
    )
    context = multiprocessing.get_context("spawn")
    parent_connection, child_connection = context.Pipe()
    process = context.Process(
        target=_crash_process_session_with_lock,
        args=(
            str(tmp_path),
            owner.ref.to_payload(),
            owner.session_ref.to_payload(),
            str(resource),
            child_connection,
        ),
    )
    process.start()
    child_connection.close()
    child_ref: RunProcessSessionRef | None = None
    try:
        assert parent_connection.poll(10.0)
        child_payload, lock_payload = parent_connection.recv()
        child_ref = RunProcessSessionRef.from_payload(child_payload)
        lock_record = RunLockRecord.from_payload(lock_payload)
        assert lock_record.session_ref == child_ref
        assert resource_path.is_file()
        assert probe_process_session(child_ref, store=store) is ProcessSessionState.LIVE
        parent_connection.send("crash")
        process.join(timeout=10.0)
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5.0)
        parent_connection.close()
    assert process.exitcode == 23
    assert child_ref is not None
    child_path = store.layout.get_session_record_path(child_ref.session_id)
    assert probe_process_session(child_ref, store=store) is ProcessSessionState.DEAD

    owner.close()

    assert owner.is_closed
    assert not resource_path.exists()
    assert not child_path.exists()
    assert not root_session_path.exists()
    assert not invocation_path.exists()
    assert store.layout.registry_mutex_path.is_file()

def test_invocation_owner_leaves_live_child_records_untouched(tmp_path: Path):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    owner = InvocationOwner.create(store, "pipeline")
    worker = ProcessSession.join(
        store,
        owner.ref,
        owner.session_ref,
        role="simulation-worker",
    )
    resource = tmp_path / "data" / "sim" / "live-worker"
    acquisition = DirectoryLockAcquisition.acquire(worker, resource)
    resource_path = acquisition.record_path
    invocation_path = store.layout.get_invocation_record_path(
        owner.ref.invocation_id
    )
    root_session_path = store.layout.get_session_record_path(
        owner.session_ref.session_id
    )
    worker_path = store.layout.get_session_record_path(worker.ref.session_id)

    with pytest.raises(RuntimeError, match="child sessions are live"):
        owner.close()

    assert invocation_path.is_file()
    assert not root_session_path.exists()
    assert worker_path.is_file()
    assert resource_path.is_file()
    assert probe_process_session(worker.ref, store=store) is ProcessSessionState.LIVE

    acquisition.close()
    worker.close()
    owner.close()

    assert owner.is_closed
    assert not invocation_path.exists()
    assert not worker_path.exists()
    assert not resource_path.exists()

def test_invocation_owner_preserves_mismatched_dead_child_lock(tmp_path: Path):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    owner = InvocationOwner.create(store, "pipeline")
    dead_session = ProcessSessionRecord(
        invocation_id=owner.ref.invocation_id,
        session_id=uuid4().hex,
        parent_session_id=owner.session_ref.session_id,
        role="simulation-worker",
        pid=os.getpid(),
        created_at=100.5,
    )
    dead_session_path = store.layout.get_session_record_path(dead_session.session_id)
    resource = tmp_path / "data" / "sim" / "mismatched-worker"
    resource_path = store.layout.get_resource_lock_path(resource)
    mismatched_lock = RunLockRecord(
        resource_path=store.layout.get_resource_relative_path(resource).as_posix(),
        invocation_id=dead_session.invocation_id,
        session_id=dead_session.session_id,
        acquisition_id=uuid4().hex,
        pid=dead_session.pid + 1,
        acquired_at=101.5,
    )
    invocation_path = store.layout.get_invocation_record_path(
        owner.ref.invocation_id
    )
    with store.locked():
        store.publish_exclusive(dead_session_path, dead_session.to_payload())
        store.publish_exclusive(resource_path, mismatched_lock.to_payload())

    with pytest.raises(LockOwnershipError, match="does not match its session"):
        owner.close()

    assert invocation_path.is_file()
    assert ProcessSessionRecord.from_payload(store.read(dead_session_path)) == dead_session
    assert RunLockRecord.from_payload(store.read(resource_path)) == mismatched_lock
    with store.locked():
        store.remove(resource_path)
        store.remove(dead_session_path)
    owner.close()
    assert not invocation_path.exists()

def test_invocation_owner_cleanup_leaves_foreign_live_lock_untouched(
    tmp_path: Path,
):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    first_owner = InvocationOwner.create(store, "pipeline")
    second_owner = InvocationOwner.create(store, "pipeline")
    first_invocation_path = store.layout.get_invocation_record_path(
        first_owner.ref.invocation_id
    )
    second_invocation_path = store.layout.get_invocation_record_path(
        second_owner.ref.invocation_id
    )
    second_session_path = store.layout.get_session_record_path(
        second_owner.session_ref.session_id
    )
    resource = tmp_path / "data" / "sim" / "foreign-live-owner"

    with DirectoryLockAcquisition.acquire(second_owner.session, resource) as acquisition:
        first_owner.close()
        assert first_owner.is_closed
        assert not first_invocation_path.exists()
        assert second_invocation_path.is_file()
        assert second_session_path.is_file()
        assert acquisition.record_path.is_file()
        assert probe_process_session(
            second_owner.session_ref, store=store
        ) is ProcessSessionState.LIVE

    second_owner.close()
    assert not second_invocation_path.exists()
    assert not second_session_path.exists()

def test_runtime_sweep_removes_temps_and_prunes_empty_resource_directories(
    tmp_path: Path,
):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    store.initialize()
    mutex_stat = store.layout.registry_mutex_path.stat()
    invocation_target = store.layout.get_invocation_record_path(uuid4().hex)
    session_target = store.layout.get_session_record_path(uuid4().hex)
    resource_target = store.layout.get_resource_lock_path(
        tmp_path / "data" / "sim" / "abandoned-temp"
    )
    _ensure_private_test_directory(
        store.layout.resources_dir, resource_target.parent
    )
    invocation_temp = _create_runtime_temp(invocation_target)
    session_temp = _create_runtime_temp(session_target, b"")
    resource_temp = _create_runtime_temp(resource_target, b"incomplete JSON")

    report = sweep_abandoned_invocations(store=store)

    assert report == AbandonedInvocationSweepReport(
        invocations_examined=0,
        live_invocations=0,
        invocations_removed=0,
        sessions_removed=0,
        resources_removed=0,
        temporary_records_removed=3,
    )
    assert not invocation_temp.exists()
    assert not session_temp.exists()
    assert not resource_temp.exists()
    assert not (store.layout.resources_dir / "data").exists()
    for fixed_directory in (
        store.layout.runtime_root,
        store.layout.locks_root,
        store.layout.invocations_dir,
        store.layout.sessions_dir,
        store.layout.resources_dir,
    ):
        assert fixed_directory.is_dir()
    assert os.path.samestat(mutex_stat, store.layout.registry_mutex_path.stat())

def test_abandoned_invocation_sweep_preserves_a_live_ownership_tree(
    tmp_path: Path,
):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    resource = tmp_path / "data" / "sim" / "live-sweep-owner"

    with own_lock_invocation("simulation", store=store) as owner:
        invocation_path = store.layout.get_invocation_record_path(
            owner.ref.invocation_id
        )
        session_path = store.layout.get_session_record_path(
            owner.session_ref.session_id
        )
        published_temp = invocation_path.parent / (
            f".{invocation_path.name}.{uuid4().hex}"
            f"{lock_manager.RUNTIME_RECORD_TEMP_SUFFIX}"
        )
        os.link(invocation_path, published_temp)
        with DirectoryLockAcquisition.acquire(owner.session, resource) as acquisition:
            empty_sibling = acquisition.record_path.parent.parent / "empty-sibling"
            _ensure_private_test_directory(
                store.layout.resources_dir, empty_sibling
            )
            report = sweep_abandoned_invocations(store=store)

            assert report == AbandonedInvocationSweepReport(
                invocations_examined=1,
                live_invocations=1,
                invocations_removed=0,
                sessions_removed=0,
                resources_removed=0,
                temporary_records_removed=1,
            )
            assert invocation_path.is_file()
            assert session_path.is_file()
            assert acquisition.record_path.is_file()
            assert acquisition.record_path.parent.is_dir()
            assert not published_temp.exists()
            assert not empty_sibling.exists()
        assert not acquisition.record_path.parent.exists()

def test_abandoned_invocation_sweep_reaps_a_crashed_owner_tree(tmp_path: Path):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    resource = tmp_path / "data" / "sim" / "crashed-owner"
    context = multiprocessing.get_context("spawn")
    parent_connection, child_connection = context.Pipe()
    process = context.Process(
        target=_crash_invocation_with_lock,
        args=(str(tmp_path), str(resource), child_connection),
    )
    process.start()
    child_connection.close()
    invocation_ref: RunInvocationRef | None = None
    session_ref: RunProcessSessionRef | None = None
    lock_record: RunLockRecord | None = None
    try:
        assert parent_connection.poll(10.0)
        invocation_payload, session_payload, lock_payload = parent_connection.recv()
        invocation_ref = RunInvocationRef.from_payload(invocation_payload)
        session_ref = RunProcessSessionRef.from_payload(session_payload)
        lock_record = RunLockRecord.from_payload(lock_payload)
        assert lock_record.session_ref == session_ref
        assert probe_process_session(session_ref, store=store) is ProcessSessionState.LIVE
        mutex_stat = store.layout.registry_mutex_path.stat()
        parent_connection.send("crash")
        process.join(timeout=10.0)
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5.0)
        parent_connection.close()

    assert process.exitcode == 23
    assert invocation_ref is not None
    assert session_ref is not None
    assert lock_record is not None
    invocation_path = store.layout.get_invocation_record_path(
        invocation_ref.invocation_id
    )
    session_path = store.layout.get_session_record_path(session_ref.session_id)
    resource_path = store.layout.get_resource_lock_path(resource)
    assert probe_process_session(session_ref, store=store) is ProcessSessionState.DEAD

    report = sweep_abandoned_invocations(store=store)

    assert report == AbandonedInvocationSweepReport(
        invocations_examined=1,
        live_invocations=0,
        invocations_removed=1,
        sessions_removed=1,
        resources_removed=1,
    )
    assert not invocation_path.exists()
    assert not session_path.exists()
    assert not resource_path.exists()
    assert os.path.samestat(mutex_stat, store.layout.registry_mutex_path.stat())

def test_new_invocation_automatically_sweeps_abandoned_records(tmp_path: Path):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    store.initialize()
    invocation = InvocationRecord(
        invocation_id=uuid4().hex,
        owner_session_id=uuid4().hex,
        kind="abandoned",
        created_at=100.5,
    )
    session = ProcessSessionRecord(
        invocation_id=invocation.invocation_id,
        session_id=invocation.owner_session_id,
        parent_session_id=None,
        role="owner",
        pid=os.getpid(),
        created_at=100.5,
    )
    resource = tmp_path / "data" / "sim" / "automatic-sweep"
    lock_record = RunLockRecord(
        resource_path=store.layout.get_resource_relative_path(resource).as_posix(),
        invocation_id=invocation.invocation_id,
        session_id=session.session_id,
        acquisition_id=uuid4().hex,
        pid=session.pid,
        acquired_at=101.5,
    )
    invocation_path = store.layout.get_invocation_record_path(
        invocation.invocation_id
    )
    session_path = store.layout.get_session_record_path(session.session_id)
    resource_path = store.layout.get_resource_lock_path(resource)
    temporary_target = store.layout.get_invocation_record_path(uuid4().hex)
    empty_resource_directory = store.layout.resources_dir / "old" / "empty"
    with store.locked():
        store.publish_exclusive(invocation_path, invocation.to_payload())
        store.publish_exclusive(session_path, session.to_payload())
        store.publish_exclusive(resource_path, lock_record.to_payload())
        temporary_path = _create_runtime_temp(temporary_target)
        _ensure_private_test_directory(
            store.layout.resources_dir, empty_resource_directory
        )

    owner = InvocationOwner.create(store, "next")
    try:
        assert not invocation_path.exists()
        assert not session_path.exists()
        assert not resource_path.exists()
        assert not temporary_path.exists()
        assert not empty_resource_directory.exists()
        assert len(tuple(store.layout.invocations_dir.glob("*.json"))) == 1
        assert len(tuple(store.layout.sessions_dir.glob("*.json"))) == 1
    finally:
        owner.close()

def test_abandoned_invocation_sweep_validates_every_tree_before_deleting(
    tmp_path: Path,
):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    store.initialize()
    valid_invocation = InvocationRecord(
        invocation_id="00000000000000000000000000000001",
        owner_session_id="10000000000000000000000000000001",
        kind="valid-abandoned",
        created_at=100.5,
    )
    invalid_invocation = InvocationRecord(
        invocation_id="ffffffffffffffffffffffffffffffff",
        owner_session_id="efffffffffffffffffffffffffffffff",
        kind="invalid-abandoned",
        created_at=101.5,
    )
    orphan_session = ProcessSessionRecord(
        invocation_id=invalid_invocation.invocation_id,
        session_id="dfffffffffffffffffffffffffffffff",
        parent_session_id=None,
        role="orphan",
        pid=os.getpid(),
        created_at=101.5,
    )
    valid_path = store.layout.get_invocation_record_path(
        valid_invocation.invocation_id
    )
    invalid_path = store.layout.get_invocation_record_path(
        invalid_invocation.invocation_id
    )
    orphan_path = store.layout.get_session_record_path(orphan_session.session_id)
    with store.locked():
        store.publish_exclusive(valid_path, valid_invocation.to_payload())
        store.publish_exclusive(invalid_path, invalid_invocation.to_payload())
        store.publish_exclusive(orphan_path, orphan_session.to_payload())

    with pytest.raises(LockOwnershipError, match="not descended"):
        sweep_abandoned_invocations(store=store)

    assert valid_path.is_file()
    assert invalid_path.is_file()
    assert orphan_path.is_file()
    with store.locked():
        store.remove(orphan_path)
        store.remove(invalid_path)
        store.remove(valid_path)

def test_runtime_sweep_validates_all_temp_names_before_deleting(tmp_path: Path):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    store.initialize()
    valid_target = store.layout.get_invocation_record_path(uuid4().hex)
    valid_temp = _create_runtime_temp(valid_target)
    invalid_temp = store.layout.invocations_dir / "notes.tmp"
    invalid_temp.touch(mode=0o600)

    with pytest.raises(ValueError, match="invalid name"):
        sweep_abandoned_invocations(store=store)

    assert valid_temp.is_file()
    assert invalid_temp.is_file()
    valid_temp.unlink()
    invalid_temp.unlink()

def test_directory_lock_acquisition_cleans_normal_and_exceptional_exits(
    tmp_path: Path,
):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    resource = tmp_path / "data" / "sim" / "normal"
    record_path = store.layout.get_resource_lock_path(resource)

    with own_lock_invocation("simulation", store=store) as owner:
        with DirectoryLockAcquisition.acquire(owner.session, resource) as acquisition:
            assert RunLockRecord.from_payload(store.read(record_path)) == acquisition.record
            assert acquisition.record.session_ref == owner.session_ref
            with pytest.raises(RuntimeError, match="owns directory locks"):
                owner.session.close()
            with pytest.raises(TypeError, match="process-local"):
                pickle.dumps(acquisition)
        assert not record_path.exists()

        with pytest.raises(RuntimeError, match="sentinel"):
            with DirectoryLockAcquisition.acquire(owner.session, resource):
                raise RuntimeError("sentinel")
        assert not record_path.exists()

    assert store.layout.registry_mutex_path.is_file()
    assert not tuple(store.layout.invocations_dir.glob("*.json"))
    assert not tuple(store.layout.sessions_dir.glob("*.json"))

def test_directory_lock_release_preserves_a_foreign_replacement(tmp_path: Path):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    resource = tmp_path / "data" / "sim" / "foreign"

    with own_lock_invocation("simulation", store=store) as owner:
        acquisition = DirectoryLockAcquisition.acquire(owner.session, resource)
        foreign_record = RunLockRecord(
            resource_path=acquisition.record.resource_path,
            invocation_id=acquisition.record.invocation_id,
            session_id=acquisition.record.session_id,
            acquisition_id=uuid4().hex,
            pid=acquisition.record.pid,
            acquired_at=acquisition.record.acquired_at,
        )
        with store.locked():
            store.remove(acquisition.record_path)
            store.publish_exclusive(
                acquisition.record_path, foreign_record.to_payload()
            )

        with pytest.raises(LockOwnershipError, match="foreign directory-lock"):
            acquisition.close()
        assert acquisition.is_closed
        assert RunLockRecord.from_payload(
            store.read(acquisition.record_path)
        ) == foreign_record
        with store.locked():
            store.remove(acquisition.record_path)

def test_live_directory_lock_blocks_only_its_resource(tmp_path: Path):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    first_resource = tmp_path / "data" / "sim" / "first"
    second_resource = tmp_path / "data" / "sim" / "second"

    with own_lock_invocation("pipeline", store=store) as owner:
        with join_lock_invocation(
            owner.ref,
            owner.session_ref,
            role="simulation-worker",
            store=store,
        ) as worker:
            worker_lock = DirectoryLockAcquisition.acquire(worker, first_resource)
            try:
                with pytest.raises(TimeoutError, match="directory lock"):
                    DirectoryLockAcquisition.acquire(
                        owner.session,
                        first_resource,
                        timeout=0.05,
                        retry_delay=0.01,
                    )
                with DirectoryLockAcquisition.acquire(
                    owner.session,
                    second_resource,
                    timeout=0.2,
                    retry_delay=0.01,
                ):
                    pass
            finally:
                worker_lock.close()
            with DirectoryLockAcquisition.acquire(
                owner.session,
                first_resource,
                timeout=0.2,
                retry_delay=0.01,
            ):
                pass

def test_directory_lock_reclaims_dead_and_missing_session_records(tmp_path: Path):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    dead_resource = tmp_path / "data" / "sim" / "dead"
    missing_resource = tmp_path / "data" / "sim" / "missing"

    with own_lock_invocation("simulation", store=store) as owner:
        dead_session = ProcessSessionRecord(
            invocation_id=owner.ref.invocation_id,
            session_id=uuid4().hex,
            parent_session_id=owner.session_ref.session_id,
            role="abandoned-worker",
            pid=os.getpid(),
            created_at=100.5,
        )
        dead_session_path = store.layout.get_session_record_path(
            dead_session.session_id
        )
        dead_lock = RunLockRecord(
            resource_path=store.layout.get_resource_relative_path(
                dead_resource
            ).as_posix(),
            invocation_id=dead_session.invocation_id,
            session_id=dead_session.session_id,
            acquisition_id=uuid4().hex,
            pid=dead_session.pid,
            acquired_at=101.5,
        )
        dead_lock_path = store.layout.get_resource_lock_path(dead_resource)
        missing_lock = RunLockRecord(
            resource_path=store.layout.get_resource_relative_path(
                missing_resource
            ).as_posix(),
            invocation_id=owner.ref.invocation_id,
            session_id=uuid4().hex,
            acquisition_id=uuid4().hex,
            pid=os.getpid(),
            acquired_at=102.5,
        )
        missing_lock_path = store.layout.get_resource_lock_path(missing_resource)
        with store.locked():
            store.publish_exclusive(dead_session_path, dead_session.to_payload())
            store.publish_exclusive(dead_lock_path, dead_lock.to_payload())
            store.publish_exclusive(missing_lock_path, missing_lock.to_payload())

        with DirectoryLockAcquisition.acquire(owner.session, dead_resource) as current:
            assert current.record.session_ref == owner.session_ref
            assert not dead_session_path.exists()
        with DirectoryLockAcquisition.acquire(owner.session, missing_resource) as current:
            assert current.record.session_ref == owner.session_ref

def test_directory_lock_fails_closed_for_mismatched_owner_metadata(tmp_path: Path):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    resource = tmp_path / "data" / "sim" / "mismatched"

    with own_lock_invocation("simulation", store=store) as owner:
        record = RunLockRecord(
            resource_path=store.layout.get_resource_relative_path(resource).as_posix(),
            invocation_id=uuid4().hex,
            session_id=owner.session_ref.session_id,
            acquisition_id=uuid4().hex,
            pid=owner.session.record.pid,
            acquired_at=100.5,
        )
        record_path = store.layout.get_resource_lock_path(resource)
        with store.locked():
            store.publish_exclusive(record_path, record.to_payload())
        original_bytes = record_path.read_bytes()

        with pytest.raises(LockOwnershipError, match="does not match"):
            DirectoryLockAcquisition.acquire(
                owner.session,
                resource,
                timeout=0.0,
                retry_delay=0.01,
            )
        assert record_path.read_bytes() == original_bytes
        with store.locked():
            store.remove(record_path)

def test_dir_lock_implicit_session_cleans_temporary_records(tmp_path: Path):
    layout = RuntimeLayout.for_project(tmp_path)
    resource = tmp_path / "data" / "sim" / "implicit"

    with dir_lock(resource, project_root=tmp_path):
        invocation_paths = tuple(layout.invocations_dir.glob("*.json"))
        session_paths = tuple(layout.sessions_dir.glob("*.json"))
        lock_paths = tuple(layout.resources_dir.rglob("lock.json"))
        assert resource.is_dir()
        assert len(invocation_paths) == 1
        assert len(session_paths) == 1
        assert len(lock_paths) == 1
        lock_record = RunLockRecord.from_payload(
            RuntimeRecordStore(layout).read(lock_paths[0])
        )
        session_record = ProcessSessionRecord.from_payload(
            RuntimeRecordStore(layout).read(session_paths[0])
        )
        assert lock_record.session_ref == session_record.ref
        assert not (resource / ".runs.lock").exists()

    assert layout.registry_mutex_path.is_file()
    assert not tuple(layout.invocations_dir.glob("*.json"))
    assert not tuple(layout.sessions_dir.glob("*.json"))
    assert not tuple(layout.resources_dir.rglob("lock.json"))

def test_dir_lock_implicit_session_cleans_after_exception(tmp_path: Path):
    layout = RuntimeLayout.for_project(tmp_path)
    resource = tmp_path / "data" / "sim" / "exception"

    with pytest.raises(RuntimeError, match="sentinel"):
        with dir_lock(resource, project_root=tmp_path):
            raise RuntimeError("sentinel")

    assert not tuple(layout.invocations_dir.glob("*.json"))
    assert not tuple(layout.sessions_dir.glob("*.json"))
    assert not tuple(layout.resources_dir.rglob("lock.json"))

def test_dir_lock_timeout_cleans_only_its_implicit_session(tmp_path: Path):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    resource = tmp_path / "data" / "sim" / "contended"
    owner = InvocationOwner.create(store, "holder")
    acquisition = DirectoryLockAcquisition.acquire(owner.session, resource)
    try:
        with pytest.raises(TimeoutError, match="directory lock"):
            with dir_lock(
                resource,
                project_root=tmp_path,
                timeout=0.2,
                retry_delay=0.01,
            ):
                pass
        assert len(tuple(store.layout.invocations_dir.glob("*.json"))) == 1
        assert len(tuple(store.layout.sessions_dir.glob("*.json"))) == 1
        assert RunLockRecord.from_payload(
            store.read(acquisition.record_path)
        ) == acquisition.record
    finally:
        acquisition.close()
        owner.close()

def test_dir_lock_reuses_only_an_explicit_process_session(tmp_path: Path):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    resource = tmp_path / "data" / "sim" / "reused"

    with own_lock_invocation("pipeline", store=store) as outer_owner:
        with dir_lock(resource, project_root=tmp_path):
            lock_path = store.layout.get_resource_lock_path(resource)
            lock_record = RunLockRecord.from_payload(store.read(lock_path))
            assert lock_record.session_ref != outer_owner.session_ref
            assert len(tuple(store.layout.invocations_dir.glob("*.json"))) == 2
            assert len(tuple(store.layout.sessions_dir.glob("*.json"))) == 2
        assert not lock_path.exists()
        assert len(tuple(store.layout.invocations_dir.glob("*.json"))) == 1
        assert len(tuple(store.layout.sessions_dir.glob("*.json"))) == 1

        with dir_lock(resource, session=outer_owner.session, store=store):
            lock_record = RunLockRecord.from_payload(store.read(lock_path))
            assert lock_record.session_ref == outer_owner.session_ref
            assert len(tuple(store.layout.invocations_dir.glob("*.json"))) == 1
            assert len(tuple(store.layout.sessions_dir.glob("*.json"))) == 1
        assert not lock_path.exists()

@pytest.mark.asyncio
async def test_async_dir_lock_yields_while_waiting_for_the_same_resource(
    tmp_path: Path,
):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    resource = tmp_path / "data" / "sim" / "async-contention"
    holder_owner = InvocationOwner.create(store, "holder")
    waiter_owner = InvocationOwner.create(store, "waiter")
    holder_entered = asyncio.Event()
    release_holder = asyncio.Event()
    waiter_entered = asyncio.Event()

    async def hold_resource() -> None:
        async with async_dir_lock(
            resource,
            session=holder_owner.session,
            store=store,
        ):
            holder_entered.set()
            await release_holder.wait()

    async def wait_for_resource() -> None:
        async with async_dir_lock(
            resource,
            session=waiter_owner.session,
            store=store,
            timeout=1.0,
            retry_delay=0.01,
        ):
            waiter_entered.set()

    holder_task = asyncio.create_task(hold_resource())
    waiter_task: asyncio.Task[None] | None = None
    try:
        await asyncio.wait_for(holder_entered.wait(), timeout=1.0)
        waiter_task = asyncio.create_task(wait_for_resource())
        await asyncio.sleep(0.05)
        assert not waiter_entered.is_set()
        release_holder.set()
        await asyncio.wait_for(
            asyncio.gather(holder_task, waiter_task),
            timeout=2.0,
        )
        assert waiter_entered.is_set()
    finally:
        release_holder.set()
        tasks = [holder_task]
        if waiter_task is not None:
            tasks.append(waiter_task)
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        holder_owner.close()
        waiter_owner.close()

@pytest.mark.asyncio
async def test_async_dir_lock_cancellation_while_waiting_cleans_implicit_owner(
    tmp_path: Path,
):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    resource = tmp_path / "data" / "sim" / "async-wait-cancel"
    holder_owner = InvocationOwner.create(store, "holder")
    holder_lock = DirectoryLockAcquisition.acquire(holder_owner.session, resource)

    async def wait_for_resource() -> None:
        async with async_dir_lock(
            resource,
            project_root=tmp_path,
            timeout=5.0,
            retry_delay=0.01,
        ):
            pass

    waiter_task = asyncio.create_task(wait_for_resource())
    try:
        for _ in range(100):
            if len(tuple(store.layout.sessions_dir.glob("*.json"))) == 2:
                break
            await asyncio.sleep(0.01)
        assert len(tuple(store.layout.invocations_dir.glob("*.json"))) == 2
        assert len(tuple(store.layout.sessions_dir.glob("*.json"))) == 2
        waiter_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter_task
        assert len(tuple(store.layout.invocations_dir.glob("*.json"))) == 1
        assert len(tuple(store.layout.sessions_dir.glob("*.json"))) == 1
        assert RunLockRecord.from_payload(
            store.read(holder_lock.record_path)
        ) == holder_lock.record
    finally:
        if not waiter_task.done():
            waiter_task.cancel()
            await asyncio.gather(waiter_task, return_exceptions=True)
        holder_lock.close()
        holder_owner.close()

@pytest.mark.asyncio
async def test_async_dir_lock_cancellation_while_held_cleans_all_records(
    tmp_path: Path,
):
    layout = RuntimeLayout.for_project(tmp_path)
    resource = tmp_path / "data" / "sim" / "async-held-cancel"
    entered = asyncio.Event()
    remain_held = asyncio.Event()

    async def hold_resource() -> None:
        async with async_dir_lock(resource, project_root=tmp_path):
            entered.set()
            await remain_held.wait()

    holder_task = asyncio.create_task(hold_resource())
    await asyncio.wait_for(entered.wait(), timeout=1.0)
    assert len(tuple(layout.invocations_dir.glob("*.json"))) == 1
    assert len(tuple(layout.sessions_dir.glob("*.json"))) == 1
    assert len(tuple(layout.resources_dir.rglob("lock.json"))) == 1
    holder_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await holder_task
    assert not tuple(layout.invocations_dir.glob("*.json"))
    assert not tuple(layout.sessions_dir.glob("*.json"))
    assert not tuple(layout.resources_dir.rglob("lock.json"))

def test_write_direct_run_uses_an_explicit_registry_session(tmp_path: Path):
    from env.misc_helpers.data_read_and_write import write_direct_run

    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    run_path = tmp_path / "data" / "sim" / "direct" / "result.json"
    owner = InvocationOwner.create(store, "simulation")

    try:
        assert write_direct_run(
            {"value": 1},
            run_path,
            lock_session=owner.session,
        ) == str(run_path)
        assert json.loads(run_path.read_text(encoding="utf-8")) == {"value": 1}
        assert len(tuple(store.layout.invocations_dir.glob("*.json"))) == 1
        assert len(tuple(store.layout.sessions_dir.glob("*.json"))) == 1
        assert not tuple(store.layout.resources_dir.rglob("lock.json"))
        assert not (run_path.parent / ".runs.lock").exists()
    finally:
        owner.close()

@pytest.mark.asyncio
async def test_write_run_async_uses_one_async_directory_lock(
    monkeypatch,
    tmp_path: Path,
):
    from env.misc_helpers.data_read_and_write import write_run_async

    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    run_dir = tmp_path / "data" / "sim" / "async-run"
    owner = InvocationOwner.create(store, "simulation")

    def fail_sync_acquire(cls, *_args, **_kwargs):
        raise AssertionError("write_run_async reacquired the lock synchronously")

    monkeypatch.setattr(
        DirectoryLockAcquisition,
        "acquire",
        classmethod(fail_sync_acquire),
    )
    try:
        result = await write_run_async(
            {"value": 1},
            run_dir,
            filename="result.json",
            lock_session=owner.session,
        )

        assert result == str(run_dir / "result.json")
        assert json.loads(Path(result).read_text(encoding="utf-8")) == {"value": 1}
        assert len(tuple(store.layout.invocations_dir.glob("*.json"))) == 1
        assert len(tuple(store.layout.sessions_dir.glob("*.json"))) == 1
        assert not tuple(store.layout.resources_dir.rglob("lock.json"))
    finally:
        owner.close()

@pytest.mark.asyncio
async def test_write_direct_run_async_uses_one_async_directory_lock(
    monkeypatch,
    tmp_path: Path,
):
    from env.misc_helpers.data_read_and_write import write_direct_run_async

    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    run_path = tmp_path / "data" / "sim" / "async-direct" / "result.json"
    owner = InvocationOwner.create(store, "simulation")

    def fail_sync_acquire(cls, *_args, **_kwargs):
        raise AssertionError("write_direct_run_async reacquired the lock synchronously")

    monkeypatch.setattr(
        DirectoryLockAcquisition,
        "acquire",
        classmethod(fail_sync_acquire),
    )
    try:
        result = await write_direct_run_async(
            {"value": 2},
            run_path,
            lock_session=owner.session,
        )

        assert result == str(run_path)
        assert json.loads(run_path.read_text(encoding="utf-8")) == {"value": 2}
        assert len(tuple(store.layout.invocations_dir.glob("*.json"))) == 1
        assert len(tuple(store.layout.sessions_dir.glob("*.json"))) == 1
        assert not tuple(store.layout.resources_dir.rglob("lock.json"))
    finally:
        owner.close()

@pytest.mark.asyncio
async def test_write_run_async_releases_its_lock_when_writing_fails(tmp_path: Path):
    from env.misc_helpers.data_read_and_write import write_run_async

    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    run_dir = tmp_path / "data" / "sim" / "async-failure"

    with own_lock_invocation("simulation", store=store) as owner:
        with pytest.raises(RuntimeError, match="No valid output filename"):
            await write_run_async(
                {},
                run_dir,
                lock_session=owner.session,
            )
        assert not tuple(store.layout.resources_dir.rglob("lock.json"))

    assert not tuple(store.layout.invocations_dir.glob("*.json"))
    assert not tuple(store.layout.sessions_dir.glob("*.json"))

def test_dir_lock_read_only_does_not_create_or_modify_the_resource(tmp_path: Path):
    layout = RuntimeLayout.for_project(tmp_path)
    resource = tmp_path / "data" / "sim" / "reader"
    resource.mkdir(parents=True)

    with dir_lock(resource, project_root=tmp_path, read_only=True):
        assert layout.get_resource_lock_path(resource).is_file()
        assert not (resource / ".runs.lock").exists()
    assert not layout.get_resource_lock_path(resource).exists()

    missing_resource = tmp_path / "data" / "sim" / "missing-reader"
    with pytest.raises(FileNotFoundError, match="read-only lock directory"):
        with dir_lock(missing_resource, project_root=tmp_path, read_only=True):
            pass
    assert not missing_resource.exists()
    assert not tuple(layout.invocations_dir.glob("*.json"))
    assert not tuple(layout.sessions_dir.glob("*.json"))
    assert not tuple(layout.resources_dir.rglob("lock.json"))

def test_dir_lock_rejects_an_explicit_session_from_another_project(tmp_path: Path):
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first_root.mkdir()
    second_root.mkdir()
    store = RuntimeRecordStore(RuntimeLayout.for_project(first_root))

    with own_lock_invocation("pipeline", store=store) as owner:
        with pytest.raises(ValueError, match="different project root"):
            with dir_lock(
                second_root / "data" / "sim",
                session=owner.session,
                project_root=second_root,
            ):
                pass
        assert not (second_root / ".runtime").exists()

def test_runtime_store_initialization_is_idempotent_and_preserves_mutex_inode(
    tmp_path: Path,
):
    layout = RuntimeLayout.for_project(tmp_path)
    store = RuntimeRecordStore(layout)

    store.initialize()
    mutex_stat_before = layout.registry_mutex_path.stat()
    with store.registry_mutex.hold():
        store.initialize()
    mutex_stat_after = layout.registry_mutex_path.stat()

    for directory in (
        layout.runtime_root,
        layout.locks_root,
        layout.invocations_dir,
        layout.sessions_dir,
        layout.resources_dir,
    ):
        assert directory.is_dir()
        assert not directory.is_symlink()
    assert stat.S_ISREG(mutex_stat_after.st_mode)
    assert layout.registry_mutex_path.read_bytes() == b"\0"
    assert os.path.samestat(mutex_stat_before, mutex_stat_after)
    assert not tuple(layout.resources_dir.rglob("lock.json"))

def test_registry_mutex_serializes_spawned_processes_and_keeps_its_inode(
    tmp_path: Path,
):
    layout = RuntimeLayout.for_project(tmp_path)
    store = RuntimeRecordStore(layout)
    store.initialize()
    mutex_stat_before = layout.registry_mutex_path.stat()
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    release = context.Event()
    process = context.Process(
        target=_hold_registry_mutex,
        args=(str(tmp_path), ready, release),
    )
    process.start()
    try:
        assert ready.wait(timeout=10.0)
        with pytest.raises(TimeoutError, match="registry mutex"):
            with store.registry_mutex.hold(timeout=0.15, retry_delay=0.01):
                pass
    finally:
        release.set()
        process.join(timeout=10.0)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5.0)
    assert process.exitcode == 0
    with store.registry_mutex.hold(timeout=1.0, retry_delay=0.01):
        pass
    assert os.path.samestat(mutex_stat_before, layout.registry_mutex_path.stat())

def test_registry_mutex_releases_after_exception(tmp_path: Path):
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    store.initialize()
    mutex = AdvisoryFileMutex(store.layout.registry_mutex_path)

    with pytest.raises(RuntimeError, match="sentinel"):
        with mutex.hold():
            raise RuntimeError("sentinel")
    with AdvisoryFileMutex(store.layout.registry_mutex_path).hold(
        timeout=0.2, retry_delay=0.01
    ):
        pass

def test_runtime_initialization_rejects_non_directory_component(tmp_path: Path):
    layout = RuntimeLayout.for_project(tmp_path)
    layout.runtime_root.write_text("not a directory", encoding="utf-8")

    with pytest.raises(ValueError, match="real directory"):
        RuntimeRecordStore(layout).initialize()

def test_runtime_initialization_rejects_symlink_component(tmp_path: Path):
    layout = RuntimeLayout.for_project(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "sentinel"
    sentinel.write_text("unchanged", encoding="utf-8")
    try:
        layout.runtime_root.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symlink creation privilege is unavailable")
        raise

    with pytest.raises(ValueError, match="real directory"):
        RuntimeRecordStore(layout).initialize()
    assert sentinel.read_text(encoding="utf-8") == "unchanged"

def test_record_store_exclusively_publishes_and_reads_record(tmp_path: Path):
    layout = RuntimeLayout.for_project(tmp_path)
    store = RuntimeRecordStore(layout)
    store.initialize()
    resource = tmp_path / "data" / "sim" / "gpt-5.4"
    record_path = layout.get_resource_lock_path(resource)
    record = RunLockRecord(
        resource_path="data/sim/gpt-5.4",
        invocation_id=uuid4().hex,
        session_id=uuid4().hex,
        acquisition_id=uuid4().hex,
        pid=os.getpid(),
        acquired_at=100.5,
    )

    with store.locked():
        store.publish_exclusive(record_path, record.to_payload())
    original_bytes = record_path.read_bytes()
    original_stat = record_path.stat()

    assert RunLockRecord.from_payload(store.read(record_path)) == record
    assert original_bytes == (
        json.dumps(record.to_payload(), separators=(",", ":"), sort_keys=True).encode()
        + b"\n"
    )
    assert not tuple(record_path.parent.glob("*.tmp"))
    with store.locked():
        with pytest.raises(FileExistsError):
            store.publish_exclusive(record_path, {"replacement": True})
    assert record_path.read_bytes() == original_bytes
    assert os.path.samestat(original_stat, record_path.stat())

def test_record_store_removes_durably(monkeypatch, tmp_path: Path):
    layout = RuntimeLayout.for_project(tmp_path)
    store = RuntimeRecordStore(layout)
    store.initialize()
    record_path = layout.get_session_record_path(uuid4().hex)
    synced_directories: list[Path] = []
    monkeypatch.setattr(
        lock_manager,
        "_fsync_directory",
        lambda path: synced_directories.append(Path(path)),
    )

    with store.locked():
        store.publish_exclusive(record_path, {"state": "created"})
    assert store.read(record_path) == {"state": "created"}

    with store.locked():
        store.remove(record_path)
        store.remove(record_path, missing_ok=True)
    assert not record_path.exists()
    assert synced_directories.count(record_path.parent) >= 2

def test_record_store_rejects_paths_outside_registry(tmp_path: Path):
    layout = RuntimeLayout.for_project(tmp_path)
    store = RuntimeRecordStore(layout)
    store.initialize()

    invalid_paths = (
        tmp_path / "outside.json",
        layout.registry_mutex_path,
        layout.resources_dir / "data" / "unexpected.json",
        layout.invocations_dir / "nested" / f"{uuid4().hex}.json",
    )
    for invalid_path in invalid_paths:
        with pytest.raises(ValueError, match="record|resource"):
            store.publish_exclusive(invalid_path, {"value": 1})

def test_record_store_fails_closed_for_corrupt_and_symlink_records(tmp_path: Path):
    layout = RuntimeLayout.for_project(tmp_path)
    store = RuntimeRecordStore(layout)
    store.initialize()
    corrupt_path = layout.get_session_record_path(uuid4().hex)
    corrupt_path.write_text("[]", encoding="utf-8")
    if hasattr(os, "chmod"):
        os.chmod(corrupt_path, 0o600)

    with pytest.raises(ValueError, match="JSON object"):
        store.read(corrupt_path)

    corrupt_path.unlink()
    outside = tmp_path / "outside.json"
    outside.write_text('{"state":"unchanged"}', encoding="utf-8")
    try:
        corrupt_path.symlink_to(outside)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symlink creation privilege is unavailable")
        raise
    with pytest.raises(ValueError, match="regular file"):
        store.read(corrupt_path)
    assert outside.read_text(encoding="utf-8") == '{"state":"unchanged"}'
