"""Generic pipeline job scheduling utilities."""

from env.helpers.display_info import get_dict_str

import asyncio
import contextlib
import inspect
import multiprocessing
import os
import pickle
import queue as stdlib_queue
import signal
import subprocess
import sys
import traceback
from argparse import Namespace
from collections.abc import Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from multiprocessing.process import BaseProcess
from tqdm import tqdm
from typing import Any


def _redact_error_input(
    value: Any,
    *,
    field_name: str | None = None,
    _active_ids: set[int] | None = None,
) -> Any:
    normalized_name = (field_name or "").lower()
    if normalized_name == "api_keys" or "api_key" in normalized_name:
        return "<redacted>"
    if not isinstance(value, (dict, list, tuple, Namespace)):
        return value
    active_ids = _active_ids if _active_ids is not None else set()
    value_id = id(value)
    if value_id in active_ids:
        return "<cycle>"
    active_ids.add(value_id)
    try:
        if isinstance(value, dict):
            return {
                key: _redact_error_input(item, field_name=str(key), _active_ids=active_ids)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [_redact_error_input(item, _active_ids=active_ids) for item in value]
        return {
            key: _redact_error_input(item, field_name=key, _active_ids=active_ids)
            for key, item in vars(value).items()
        }
    finally:
        active_ids.remove(value_id)

FORCE_KILL_SIGNAL = getattr(signal, "SIGKILL", signal.SIGTERM)


"""Multiprocessing helper functions"""

@dataclass
class JobSpec:
    """
    A single schedulable unit of work for `run_jobs`.

    Fields:
        target: The callable that performs the job. It can be synchronous or
            async, but it must accept the positional arguments in `args` and
            keyword arguments in `kwargs`.
        args: Positional arguments passed directly to `target`. Use this for
            required inputs whose order is part of the target's call shape.
        kwargs: Keyword arguments passed directly to `target`. Use this for
            dynamic per-job options, named dependencies, or settings that differ
            between jobs.
        job_id: A stable display identifier for the job while it is running.
            This does not affect execution; it is used only for progress output
            and process bookkeeping.
        error_input: The original input representation to report if the job
            fails. This can differ from `args` and `kwargs` when the displayed
            error context should mirror the higher-level pipeline input.
    """
    target: Callable[..., Any]
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)
    job_id: int | str | None = None
    error_input: Any = None

def _iter_child_pids_posix(pid: int) -> list[int]:
    try: result = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True, check=False)
    except (OSError, ValueError): return []
    if result.returncode not in (0, 1): return []
    child_pids: list[int] = []
    for raw_pid in result.stdout.split():
        with contextlib.suppress(ValueError): child_pids.append(int(raw_pid))
    return child_pids

def _iter_descendant_pids_posix(pid: int) -> list[int]:
    descendants: list[int] = []
    stack = _iter_child_pids_posix(pid)
    while stack:
        child_pid = stack.pop()
        descendants.append(child_pid)
        stack.extend(_iter_child_pids_posix(child_pid))
    return descendants

def _signal_process_tree(pid: int | None, sig: int, *, force: bool = False) -> None:
    if pid is None: return
    if sys.platform == "win32":
        command = ["taskkill", "/PID", str(pid), "/T"]
        if force: command.append("/F")
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        return
    for target_pid in reversed([pid, *_iter_descendant_pids_posix(pid)]):
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.kill(target_pid, sig)

def call_job_sync(job: JobSpec) -> Any:
    """Call one job synchronously, awaiting an awaitable result when needed."""
    result = job.target(*job.args, **job.kwargs)
    if inspect.isawaitable(result):
        async def await_result(result: Awaitable[Any]) -> Any: return await result
        return asyncio.run(await_result(result))
    return result

def call_job_process(
    result_queue: Any,
    job: JobSpec,
) -> None:
    """Process target that serializes job success/result or traceback into a queue."""
    try:
        result = call_job_sync(job)
        pickle.dumps(result)
    except BaseException as e:
        result_queue.put({
            "status": "error",
            "error": str(e),
            "traceback": traceback.format_exc(),
        })
        raise
    else: result_queue.put({"status": "success", "result": result})


"""Multiprocessing and ansynchronous handling"""

async def run_jobs(
    jobs: Sequence[JobSpec],
    *,
    name: str = "not selected",
    max_concurrent: int = 4,
    threaded: bool = False,
    process: bool = False,
    cancel_callback: Callable[[], Any] | None = None,
    result_callback: Callable[[int, JobSpec, Any | None, dict[str, Any] | None], Any] | None = None,
    num_run_ids_displayed: int = 8
) -> list[Any | None]:
    """
    Run callable jobs with async workers, optionally through threads or processes.

    Jobs carry their own positional arguments and keyword arguments. The worker
    queue is bounded by `max_concurrent`; each worker pulls the next job as soon
    as it completes its current one. Results are returned in the same order as
    the input jobs, regardless of the order in which jobs complete.

    Args:
        jobs: Ordered job specifications to execute. Each `JobSpec` contains
            the callable, its per-job arguments, and the display/error context
            needed by the scheduler.
        name: Human-readable label for this batch of jobs. It is shown in
            progress output and error messages, but does not affect scheduling.
        max_concurrent: Maximum number of workers allowed to run at once. The
            actual worker count is capped by the number of jobs.
        threaded: Run synchronous jobs through a `ThreadPoolExecutor`. Use this
            when the handlers are blocking but should share the parent process.
        process: Run each job in its own spawned process. Use this when handlers
            need process isolation, independent provider state, or stronger
            cancellation boundaries. Return values from process jobs must be
            pickleable so they can be sent back to the parent process.
        cancel_callback: Optional cleanup hook called when the job batch is
            cancelled. A suitable callback should release or abort resources
            owned outside the scheduler, such as provider sessions or stage
            handlers that are not represented by the worker processes alone.
        result_callback: Optional hook called after each job succeeds or fails.
            The hook receives the job index, job spec, result, and error details.

    Returns:
        list[Any | None]: Job return values ordered to match `jobs`. Failed
            jobs are reported in the existing error summary and leave `None` in
            their result slot. In `process=True` mode, a return value that
            cannot be pickled is treated as a job failure because it cannot be
            transferred from the child process back to the parent process.

    Raises:
        ValueError: If `max_concurrent` is not positive, or if both `threaded`
            and `process` are selected.
    """
    total = len(jobs)
    if max_concurrent <= 0:
        raise ValueError("max_concurrent must be positive")
    if total == 0:
        print(f"\nStarting stage: {name}")
        print(f"Finished stage: {name}")
        return []
    worker_count = min(max_concurrent, total)
    queue: asyncio.Queue[tuple[int, JobSpec] | None] = asyncio.Queue()
    lock = asyncio.Lock()
    display_lock = asyncio.Lock()
    errors: list[dict[str, Any]] = []
    results: list[Any | None] = [None for _job in jobs]
    running_job_ids: dict[int, int | str | None] = {}
    error_count = 0
    for job_index, job in enumerate(jobs):
        queue.put_nowait((job_index, job))
    for _ in range(worker_count): queue.put_nowait(None)
    if threaded and process:
        raise ValueError("threaded and process are mutually exclusive")
    executor = ThreadPoolExecutor(max_workers=worker_count) if threaded else None
    process_context = multiprocessing.get_context("spawn") if process else None
    running_processes: dict[int | str, BaseProcess] = {}
    def terminate_process(process_obj: BaseProcess, *, reason: str) -> None:
        if not process_obj.is_alive(): return
        print(f"Terminating {name} worker process {process_obj.pid} ({reason})...", flush=True)
        _signal_process_tree(process_obj.pid, signal.SIGTERM)
        process_obj.join(timeout=3)
        if not process_obj.is_alive(): return
        print(f"Killing {name} worker process {process_obj.pid}...", flush=True)
        _signal_process_tree(process_obj.pid, FORCE_KILL_SIGNAL, force=True)
        process_obj.join(timeout=3)
    def terminate_running_processes(reason: str) -> None:
        for process_obj in list(running_processes.values()):
            terminate_process(process_obj, reason=reason)
    async def execute_job(job: JobSpec):
        if executor is not None:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(executor, call_job_sync, job)
        if process_context is not None:
            loop = asyncio.get_running_loop()
            result_queue = process_context.Queue()
            process_obj = process_context.Process(
                target=call_job_process,
                args=(result_queue, job),
            )
            process_obj.start()
            process_key = job.job_id if job.job_id is not None else id(process_obj)
            running_processes[process_key] = process_obj
            try: await loop.run_in_executor(None, process_obj.join)
            except asyncio.CancelledError:
                terminate_process(process_obj, reason="pipeline cancelled")
                raise
            finally: running_processes.pop(process_key, None)
            result = None
            with contextlib.suppress(stdlib_queue.Empty): result = result_queue.get(timeout=1)
            result_queue.close()
            result_queue.join_thread()
            if result is not None and result.get("status") == "error":
                raise RuntimeError(result.get("traceback") or result.get("error"))
            if process_obj.exitcode not in (0, None):
                raise RuntimeError(f"{name} worker process exited with code {process_obj.exitcode}")
            if result is not None and result.get("status") == "success":
                return result.get("result")
            return None
        result = job.target(*job.args, **job.kwargs)
        if inspect.isawaitable(result): return await result
        return result
    def get_running_job_ids_str() -> str:
        if len(running_job_ids) == 0: return "none"
        return ", ".join(str(run_id) for run_id in sorted(running_job_ids.values(), key=str))
    def get_running_str() -> str:
        if len(running_job_ids) > num_run_ids_displayed:
            return f"number of concurrent runs: {len(running_job_ids)}"
        return f"running: {get_running_job_ids_str()}"
    async def emit_result(job_index: int, job: JobSpec, result: Any | None, error: dict[str, Any] | None) -> None:
        if result_callback is None: return
        callback_result = result_callback(job_index, job, result, error)
        if inspect.isawaitable(callback_result): await callback_result
    async def refresh_running_display(pbar: tqdm):
        async with display_lock:
            pbar.set_postfix_str(get_running_str(), refresh=False)
            pbar.refresh()
    print(f"\nStarting stage: {name}")
    try:
        with tqdm(total=total, desc=f"{name} jobs", dynamic_ncols=True, file=sys.stdout) as pbar:
            pbar.set_postfix_str("running: none")
            async def async_worker(worker_id: int):
                nonlocal error_count
                while True:
                    item = await queue.get()
                    if item is None:
                        queue.task_done()
                        return
                    job_index, job = item
                    completed = False
                    running_job_ids[worker_id] = job.job_id if job.job_id is not None else job_index
                    await refresh_running_display(pbar)
                    try:
                        results[job_index] = await execute_job(job)
                        completed = True
                        await emit_result(job_index, job, results[job_index], None)
                    except asyncio.CancelledError: raise
                    except Exception as e:
                        completed = True
                        error = {
                            "error": str(e),
                            "input": _redact_error_input(job.error_input),
                            "traceback": traceback.format_exc(),
                        }
                        async with lock:
                            error_count += 1
                            errors.append(error)
                        await emit_result(job_index, job, None, error)
                    finally:
                        running_job_ids.pop(worker_id, None)
                        if completed: pbar.update(1)
                        await refresh_running_display(pbar)
                        queue.task_done()
                        await asyncio.sleep(0)
            workers = [asyncio.create_task(async_worker(i)) for i in range(worker_count)]
            try: await queue.join()
            except (KeyboardInterrupt, asyncio.CancelledError):
                print("Cancelling jobs...")
                if cancel_callback is not None:
                    try: cancel_callback()
                    except Exception: pass
                terminate_running_processes("pipeline cancelled")
                for worker in workers: worker.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
                raise
            finally:
                for worker in workers:
                    if not worker.done(): worker.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
    finally:
        terminate_running_processes("pipeline shutdown")
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
    if error_count > 0:
        print("Errors:")
        for error in errors: print(get_dict_str(error))
        error_rate = error_count / total if total > 0 else 0
        print(f"Error Rate: {error_count}/{total} ({error_rate:.2%})")
    print(f"Finished stage: {name}")
    return results
