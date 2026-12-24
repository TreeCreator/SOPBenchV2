# Pipeline Stage Structure

This guide defines the stage contract from pipeline dispatch to the smallest independently executable operation. It is based on the common simulation and evaluation structure and is normative for new stages and stage reorganizations.

The goal is structural symmetry. Every stage should use the same layers, ownership boundaries, naming, and control flow even when its inputs, outputs, operation implementation, or persistence guarantees differ.

## 1. Scope and terms

In this guide, **must** identifies a structural requirement, **should** identifies the expected default, and **may** identifies a stage-specific extension point.

| Term | Meaning |
|---|---|
| Pipeline invocation | One top-level execution owned by `pipeline_handler` in `run_pipeline.py`. |
| Stage job | One configured run of a pipeline stage. |
| Stage entry point | The standalone `run_<stage>.py` CLI module. |
| Pipeline orchestration | Code that expands pipeline configuration into ordered stage jobs. |
| Public handler | The invocation boundary named `<stage>_handler`. |
| Private handler | The lifecycle controller named `_<stage>_handler`. |
| Run state | The typed, authoritative in-memory representation of one stage run. |
| Progress plan | A derived description of missing, stale, invalidated, or incomplete work. |
| Scope | A stable parent grouping for operation points, such as one task sequence. |
| Operation point | The smallest independently planned, executed, recorded, and retried unit. |
| State writer | The function that consumes run state and persists its projections. |
| Progress report | The common result returned by a stage handler. |

The operation point is the stage-specific business unit:

| Stage | Operation point |
|---|---|
| Generation | Generate one task sequence. |
| Simulation | Simulate one interaction. |
| Evaluation | Evaluate one interaction. |

Simulation and evaluation establish the reference pattern, but this guide does not assume that their current implementations are identical in every detail. It extracts their common architecture and defines the intended standardized form.

## 2. Required topology

Every primary pipeline stage must follow this call path:

```text
run_pipeline.py
  pipeline_handler
    owns the parent pipeline lock invocation
  _pipeline_handler
    selects a stage
  <stage>_orchestration
    materializes ordered stage jobs and stable run IDs
  run_stage
    schedules jobs and owns shared execution behavior
  <stage>_process_handler
    reconstructs process-local context and delegates
  env/<stage>.py::<stage>_handler
    reuses the pipeline lock session or owns one for standalone use
  env/<stage>.py::_<stage>_handler
    owns the complete stage lifecycle
  operation point
    executes exactly one planned unit of stage work
```

Inside the private handler, data must flow through the same middle structure:

```text
persisted upstream and output documents
  -> readers
  -> typed upstream state and current-stage run state
  -> progress-plan builder
  -> dry-run/no-op gate
  -> planned invalidation
  -> operation-point loop
  -> run-state mutation
  -> state writer
  -> progress report
```

The central invariant is:

> The progress checker and writer consume the same typed run state. The checker determines what must change, operation code computes results, run-state methods perform semantic mutation, and the writer serializes that state.

No layer may maintain independent raw dictionaries as another source of truth.

## 3. Standard files and names

Equivalent concepts must use equivalent names and locations.

| Location | Responsibility | Standard names |
|---|---|---|
| `run_<stage>.py` | Standalone argument boundary | `build_parser`, `process_args`, `<stage>_parse_args` |
| `run_pipeline.py` | Job materialization and shared scheduling | `<stage>_orchestration`, `<stage>_process_handler`, direct `run_stage` call |
| `env/<stage>.py` | Stage I/O facade and lifecycle | `write_<stage>_run_state`, `_<stage>_handler`, `<stage>_handler` |
| `env/misc_helpers/stage_state.py` | Typed semantic state | `<Stage>RunState` and its record types |
| `env/misc_helpers/pipeline_progress_tracking.py` | Derived work plan | `<Stage>ProgressPlan`, `build_<stage>_progress_plan` |
| `env/misc_helpers/pipeline_progress_display.py` | Report formatting | `build_<stage>_progress_report`, `format_<stage>_progress_plan` |
| Stage helper modules | Unit operations and stage algorithms | Explicitly named operation functions |

Within `env/<stage>.py`, readers and low-level writers should precede the state writer, the private lifecycle handler should follow them, and the public handler should be the final stage entry function.

## 4. Standalone entry-point contract

`run_<stage>.py` is an argument adapter, not a stage controller:

```python
def build_parser() -> ArgumentParser:
    ...

def process_args(args: Namespace, parser: ArgumentParser) -> tuple[...]:
    ...

def <stage>_parse_args(
    cli_args: Sequence[str] | None = None,
) -> tuple[...]:
    parser = build_parser()
    args = parser.parse_args(cli_args)
    return process_args(args, parser)

if __name__ == "__main__":
    asyncio.run(<stage>_handler(*<stage>_parse_args()))
```

The entry point may:

- Define options and help text.
- Parse and validate incoming values.
- Normalize argument-level aliases and defaults.
- Build important, hidden, and exposed argument groups.
- Resolve credentials named by the arguments and return them explicitly.
- Call one public stage handler.

The entry point must not:

- Read stage documents or inspect persisted completion.
- Build a progress plan or progress report.
- Select repair, maintenance, mode, or other runtime paths.
- Construct operation clients or resources.
- Invoke operation points or persist state.
- Schedule batches, aggregate errors, or decide pipeline exit codes.

`run_simulation.py` and `run_evaluation.py` are the reference: parser construction feeds argument processing, `<stage>_parse_args` composes them, and module main calls one public handler.

## 5. `run_pipeline.py` contract

### 5.1 Direct `run_stage` use

`pipeline_handler` owns one parent lock invocation. `_pipeline_handler` selects the stage and sends that stage's jobs directly to `run_stage`:

```python
list_args, run_ids = <stage>_orchestration(args)
stage_results = await run_stage(
    list_args,
    <stage>_process_handler,
    stage=args.stage,
    max_concurrent=args.max_concurrent,
    process_handlers=True,
    summarize_progress_reports=True,
    run_indicies=run_ids,
    lock_owner=lock_owner,
)
return stage_results.exit_code
```

There must not be a stage-specific scheduler such as `run_<stage>_stage` between `_pipeline_handler` and `run_stage`. Stage preparation may occur before `run_stage`, and live-display callbacks may be passed to it, but job execution remains shared.

### 5.2 Orchestration

`<stage>_orchestration` should:

1. Obtain standalone stage defaults through the stage parser contract.
2. Apply the selected pipeline set or experiment specification.
3. Propagate common controls such as `new_run`, `dry_run`, and display settings.
4. Validate each materialized argument set.
5. Select jobs while preserving stable source run IDs and order.
6. Resolve direct-file arguments when enabled.
7. Return ordered handler argument tuples and matching run IDs.

It must not execute operations, initialize stage resources, inspect progress, write output, or decide per-job success.

The first element of each run item should remain the stage `Namespace` while common reporting depends on that convention. Other values must be explicit, pickleable job inputs rather than hidden attributes attached to the namespace.

### 5.3 Process adapter

The process adapter is thin:

```python
def <stage>_process_handler(
    stage_args: Namespace,
    stage_inputs: ...,
    *,
    run_id: int | None = None,
    lock_session: ProcessSession | None = None,
):
    parser = reconstruct_process_local_parser_if_needed()
    return <stage>_handler(
        stage_args,
        stage_inputs,
        parser,
        run_id=run_id,
        lock_session=lock_session,
    )
```

It may reconstruct process-local parser context. It must otherwise delegate immediately and must not become another lifecycle controller.

### 5.4 Shared runner ownership

`run_stage` alone owns:

- Job construction, stable run IDs, execution mode, and concurrency.
- Worker joining to the parent lock invocation.
- `run_id` and `lock_session` injection.
- Success and failure callbacks.
- Ordered results and `StageRunResults`.
- Error-input redaction and exception reports.
- Aggregate progress summaries and pipeline exit codes.

Stage handlers return domain results or raise unexpected exceptions. They do not recreate this machinery.

## 6. Infrastructure propagation and handlers

Infrastructure must be explicit through the complete chain:

```text
pipeline InvocationOwner
  -> run_stage worker session
  -> <stage>_process_handler(lock_session, run_id)
  -> <stage>_handler(lock_session, run_id)
  -> _<stage>_handler(lock_session, run_id)
  -> every nested writer(lock_session)
```

Do not attach sessions, run IDs, semaphores, progress sinks, clients, or batch contexts to `Namespace`.

Each stage exposes one public and one private handler:

```python
async def _<stage>_handler(
    stage_inputs: ...,
    *,
    lock_session: ProcessSession,
    run_id: int | None = None,
) -> ProgressReport:
    ...

async def <stage>_handler(
    stage_inputs: ...,
    *,
    lock_session: ProcessSession | None = None,
    project_root: str | Path | None = None,
    run_id: int | None = None,
) -> ProgressReport:
    if lock_session is not None:
        return await _<stage>_handler(
            ...,
            lock_session=lock_session,
            run_id=run_id,
        )
    with own_lock_invocation(
        "<stage>",
        role="<stage>-handler",
        project_root=project_root,
    ) as owner:
        return await _<stage>_handler(
            ...,
            lock_session=owner.session,
            run_id=run_id,
        )
```

The public handler only owns or reuses the invocation. The private handler owns all loading, planning, execution, persistence, reporting, and cleanup.

## 7. Canonical private-handler lifecycle

The private handler should organize its body in this order:

1. **Initialize diagnostics.** Read display controls, start logging with `run_id`, and build a sanitized saved-argument snapshot.
2. **Resolve current output.** Locate and read resumable stage output.
3. **Resolve upstream input.** Locate and read every required upstream document.
4. **Handle missing input.** Dry run returns an unavailable report; normal execution raises an input-not-found error.
5. **Build typed state.** Convert upstream and output documents into their run-state types.
6. **Build one progress plan.** Give typed state and explicit configuration to the canonical planner.
7. **Apply the dry-run/no-op gate.** Return before state mutation or expensive resource creation when no execution is needed.
8. **Prepare execution state.** Assign saved arguments and start metadata only when work may be written. Apply planned invalidations through run-state methods.
9. **Prepare writers and resources.** Bind writers to the existing lock session and construct only resources needed by pending operations.
10. **Execute planned operation points.** Invoke one unit, record through run state, checkpoint according to policy, then complete the plan entry.
11. **Compute dependent results.** Recompute pending scope and run aggregates through run-state methods.
12. **Finalize and persist.** Record final metadata, write state, and ensure the plan reflects durable state.
13. **Build and return a report.** Every normal terminal path returns `ProgressReport`.
14. **Clean up.** One outer `finally` closes progress displays and owned clients, resets logger context, closes handlers, and re-raises cancellation.

Stage-specific algorithms belong inside operation or aggregation functions, not between lifecycle layers.

## 8. Run-state contract

Each stage must define one typed mutable run state. It is the sole authoritative semantic representation of persisted stage results.

Run state owns:

- Sanitized persisted arguments and run metadata.
- Records grouped by stable scope and operation identities.
- Inputs needed to validate saved operation results.
- Operation outputs and optional scope/run aggregates.
- Invariants connecting authoritative and projected documents.

It does not own parsers, CLI namespaces, active paths or file discovery, loggers, clients, locks, queues, semaphores, scheduling, or display objects. Paths may be serialized as provenance without making state a filesystem service.

### 8.1 Construction

`from_documents(...)` is the boundary between untrusted JSON and valid runtime state. It should:

- Accept missing current output as empty state when valid.
- Validate outer structures, identifiers, indices, and ordering.
- Reconcile fields shared by paired documents.
- Deep-copy retained values.
- Normalize persisted representations into runtime representations.
- Preserve recoverable incomplete records for the planner.
- Reject contradictions that cannot be safely reconciled.

Raw output dictionaries should not continue through the handler after conversion.

### 8.2 Mutation and invalidation

All semantic mutation uses state methods, using stage vocabulary where helpful:

```python
replace_scope_input(...)
replace_operation_input(...)
record_operation_result(...)
record_scope_result(...)
record_run_result(...)
```

State methods enforce dependent invalidation:

```text
changed scope input
  -> invalidate all operation outputs in the scope
  -> invalidate the scope aggregate
  -> invalidate the run aggregate

changed operation input
  -> invalidate that operation output
  -> invalidate the scope aggregate
  -> invalidate the run aggregate
```

Handlers and operation functions must not reproduce these rules with raw dictionary mutation.

### 8.3 Projections

Run state builds every persisted semantic projection through methods such as `build_authoritative_data`, `build_metadata_data`, or `build_filtered_data`. Builders must return defensive copies, set the correct run type, use deterministic ordering, derive secondary projections from authoritative state, and reject inconsistent state.

## 9. Progress-plan contract

Each stage must have one plan derived from `PipelineStageProgressPlan` and one canonical builder:

```python
def build_<stage>_progress_plan(
    run_state: StageRunState,
    upstream_state: UpstreamRunState,
    operation_config: StageOperationConfig,
    *,
    validate_inputs: bool = True,
) -> StageProgressPlan:
    ...
```

Only applicable arguments are required, but the builder consumes typed state rather than paths or separately parsed raw documents. It must not read files, write files, mutate state, execute operations, construct clients, or render output.

The common plan hierarchy is:

```text
pending items       individual operation points within a scope
pending scopes      scope-level aggregate or repair work
pending run reasons run-level aggregate or repair work
```

Stage-specific aliases are encouraged, but plans should expose ordered scope/item identities, reasons, `has_pending_work`, explicit completion methods, and invalidation information.

The planner classifies missing, malformed, incomplete, changed, or stale operation data and missing scope/run aggregates. Responsibility remains separated:

```text
planner identifies stale work and why
handler applies the invalidation plan
run state enforces which dependent records are cleared
```

Dry-run, resume, no-op detection, execution, and final reporting must use the same planner. A separate dry-run-only progress implementation is not permitted.

## 10. Operation-point contract

An operation point has a stable identity within a scope. Its function receives explicit domain input, configuration, and runtime resources, performs one unit, and returns a structured result.

It must not:

- Discover or read stage files.
- Select other pending operations.
- Mutate overall run state or persisted dictionaries.
- Persist output or own the stage lock.
- Build reports, schedule jobs, or decide exit codes.

The private handler owns iteration, failure policy, state recording, checkpointing, aggregation, and progress advancement.

A stage may use the hierarchy:

```text
run
  scope
    operation point
  scope aggregate
run aggregate
```

Evaluation demonstrates all levels: interaction evaluations feed task aggregates, which feed a run aggregate. Simulation uses task scopes containing interaction operations without equivalent evaluation aggregates.

## 11. Writer and checkpoint contract

Separate low-level document writing from state writing:

```text
write_<stage>_run(...)
  knows paths, filenames, encoded arguments, locks, and serialization

write_<stage>_run_state(...)
  consumes <Stage>RunState
  asks state to build every projection
  coordinates one logical checkpoint
  synchronizes resulting path metadata
```

The state writer must accept run state rather than parallel mappings, use state projection methods, reuse the handler's lock session, own multi-document order or transaction boundaries, and propagate failures without marking work durable.

Document count and transaction mechanism may vary. A stage may use one document, ordered authoritative and filtered projections, paired documents, or an atomic multi-document transaction. Structural parity requires the same state-writer boundary, not identical serialization.

At each checkpoint, the standard order is:

```text
execute operation
  -> record result in run state
  -> successfully persist the checkpoint
  -> mark the planned operation durably complete
```

This per-operation pattern is preferred for expensive or remote work. A stage may batch inexpensive deterministic operations, but it must collect provisional completions, persist the batch, and only then expose those items as durably complete. A complete report must never precede its checkpoint.

Failed or cancelled operations remain pending. If persistence fails after in-memory mutation, the exception propagates and the next invocation rebuilds its plan from persisted state.

## 12. Dry-run, reporting, and live progress

Planning must happen before expensive resources are initialized:

```python
progress_plan = build_<stage>_progress_plan(...)
if args.dry_run or not progress_plan.has_pending_work:
    return build_<stage>_progress_report(..., plan=progress_plan)
```

A dry run uses the real readers, state, and planner but performs no operation, repair, persistence, saved-argument replacement, metadata refresh, or expensive resource construction. A no-op execution also avoids writes made only to refresh metadata.

When upstream input is absent, dry run returns an `unavailable` report with a reason; normal execution raises the stage input-not-found exception.

Every normal terminal path returns `ProgressReport`, including unavailable dry-run inspection, pending or complete dry run, no-op execution, no-change execution, and normal completion. Common statuses are `unavailable`, `pending`, `complete`, and stage-specific inspectable `error`. Unexpected failures are raised so `run_stage` can produce the pipeline error report and exit code.

Persisted progress and live display are distinct:

```text
progress plan                    restart and completion truth
progress sink/bar/queue/renderer transient observability only
```

Live display state never determines resumability and is passed explicitly rather than stored on `Namespace`.

## 13. Failure and cleanup

The private handler must use one outer cleanup boundary for early returns, success, exceptions, and cancellation. It should close progress displays and invocation-owned resources, reset logger context before closing handlers, re-raise cancellation, avoid terminating concurrent jobs' resources, preserve earlier checkpoints, and leave the failed operation pending.

The handler owns domain lifecycle cleanup. `run_stage` owns job callbacks, exception capture, ordered result collection, summaries, and pipeline exit codes.

## 14. Explicit dependencies

Only entry-point and base orchestration layers should accept a broad `Namespace`. The private handler should unpack it once, after which helpers receive explicit named values or typed configuration objects.

Prefer:

```python
result = await execute_operation_point(
    operation_input,
    model_config=model_config,
    retry_limit=retry_limit,
    resources=resources,
)
```

Avoid passing the full namespace into operation, validation, data-loading, or writer helpers. Runtime services and secrets must be explicit and excluded from persisted argument snapshots.

## 15. Fixed structure and extension points

The following are fixed across stages:

- Argument-only standalone entry point.
- Direct `run_stage` use in the pipeline branch.
- Thin orchestration and process adapters.
- Explicit run ID and lock-session propagation.
- Public invocation handler plus private lifecycle handler.
- Typed run state as the semantic source of truth.
- One planner consuming typed state.
- Operation results recorded through state methods.
- State writer consuming run state.
- `ProgressReport` return contract.
- Shared concurrency, errors, ordered results, and exit codes in `run_stage`.

The following may vary:

- Upstream types and document count.
- Synchronous or asynchronous operation implementation.
- Scope count and operation identity.
- Presence of scope/run aggregates.
- Checkpoint frequency and transaction strength.
- Operation resources and semantic validators.
- Invalidation details and live display presentation.

Extensions must fit behind the standard interfaces. They must not create an alternate runner, scheduler, state representation, planner, or persistence lifecycle.

## 16. Reference mapping

| Contract role | Simulation | Evaluation |
|---|---|---|
| Standalone parser | `simulation_parse_args` | `evaluation_parse_args` |
| Pipeline orchestration | `simulation_orchestration` | `evaluation_orchestration` |
| Worker adapter | `simulation_process_handler` | `evaluation_process_handler` |
| Public/private handlers | `simulation_handler` / `_simulation_handler` | `evaluation_handler` / `_evaluation_handler` |
| Upstream state | Generated tasks used to construct simulation state | `SimulationRunState` |
| Current state | `SimulationRunState` | `EvaluationRunState` |
| Planner | `build_simulation_progress_plan` | `build_evaluation_progress_plan` |
| Scope | Task sequence | Task sequence |
| Operation | `simulate_interaction` | `evaluate_interaction` |
| Operation mutation | `record_interaction` | `record_interaction` |
| Scope/run aggregate | None | `record_task_evaluation` / `record_run_evaluation` |
| State writer | `write_simulation_run_state` | `write_evaluation_run_state` |
| Projections | Simulation data and metadata | Development data and filtered evaluation data |
| Report builder | `build_simulation_progress_report` | `build_evaluation_progress_report` |

Applying this contract to generation makes task-sequence generation its operation point. Paired persistence, indexing, recovery, modes, and semantic validation remain generation-specific implementations behind the standard state, planner, handler, and writer boundaries.

## 17. Canonical operation loop

Names may vary, but ownership and ordering should follow this skeleton:

```python
run_state = StageRunState.from_documents(*output_documents)
upstream_state = UpstreamRunState.from_documents(*upstream_documents)
progress_plan = build_<stage>_progress_plan(
    run_state,
    upstream_state,
    operation_config,
    validate_inputs=not args.new_run,
)

if args.dry_run or not progress_plan.has_pending_work:
    return build_<stage>_progress_report(..., plan=progress_plan)

run_state.args = build_persisted_args(args)
run_state.begin_run(...)
apply_progress_invalidations(run_state, upstream_state, progress_plan)

async with build_operation_resources(operation_config) as resources:
    for scope_id in progress_plan.scope_ids:
        for operation_id in list(progress_plan.get_item_indices(scope_id)):
            operation_input = get_operation_input(
                upstream_state,
                scope_id,
                operation_id,
            )
            result = await execute_operation_point(
                operation_input,
                operation_config=operation_config,
                resources=resources,
            )
            run_state.record_operation_result(
                scope_id,
                operation_id,
                operation_input=operation_input,
                operation_result=result,
            )
            output_paths = await write_<stage>_run_state(
                run_state,
                output_paths,
                writer=writer,
            )
            progress_plan.complete_pending_item(scope_id, operation_id)

        if progress_plan.is_scope_pending(scope_id):
            run_state.record_scope_result(
                scope_id,
                aggregate_scope(run_state, scope_id),
            )
            output_paths = await write_<stage>_run_state(
                run_state,
                output_paths,
                writer=writer,
            )
            progress_plan.complete_pending_scope(scope_id)

if progress_plan.pending_run_reasons:
    run_state.record_run_result(aggregate_run(run_state))

run_state.finish_run(...)
output_paths = await write_<stage>_run_state(
    run_state,
    output_paths,
    writer=writer,
)
progress_plan.complete_pending_run()
return build_<stage>_progress_report(
    ...,
    output_paths=output_paths,
    plan=progress_plan,
)
```

A batched writer collects completed operation, scope, and run identities and calls the corresponding completion methods only after the batch checkpoint succeeds.

## 18. Prohibited patterns

A stage is not conformant if it:

- Routes runtime modes from `run_<stage>.py`.
- Uses a stage-specific scheduler instead of direct `run_stage` dispatch.
- Stores runtime infrastructure on `Namespace`.
- Creates a second batch result, error, or exit-code system.
- Lets a process adapter become a lifecycle controller.
- Passes raw output dictionaries through the operation loop.
- Maintains parallel counters or maps that can disagree with state.
- Uses different planners for dry-run and execution.
- Lets the planner perform I/O or mutate state.
- Lets operation code select work, write documents, or update reports.
- Builds persisted projections outside run state.
- Writes multiple projections without a state-level writer.
- Marks work durably complete before its checkpoint.
- Returns `None` on a normal terminal path.
- Opens unrelated nested lock invocations instead of reusing the session.
- Duplicates cleanup across early-return branches.

## 19. Compliance checklist

- [ ] `run_<stage>.py` processes arguments and calls one public handler.
- [ ] `_pipeline_handler` calls `run_stage` directly for the stage.
- [ ] Orchestration prepares ordered inputs and stable run IDs only.
- [ ] The process adapter only reconstructs local context and delegates.
- [ ] The public handler only owns or reuses the lock invocation.
- [ ] The private handler owns the complete load-to-report lifecycle.
- [ ] `run_id` and `lock_session` are explicit through every layer.
- [ ] The stage has one typed `<Stage>RunState`.
- [ ] Documents become typed state before planning or execution.
- [ ] All semantic mutation and projections belong to run state.
- [ ] One `build_<stage>_progress_plan` serves every execution mode.
- [ ] The planner consumes typed state and performs no I/O or mutation.
- [ ] The handler executes only planned operation points.
- [ ] Each operation performs one unit without writing stage state.
- [ ] The state writer consumes state and reuses the lock session.
- [ ] Plan completion does not outrun durable persistence.
- [ ] Every normal terminal path returns `ProgressReport`.
- [ ] Live progress is separate from persisted progress truth.
- [ ] `run_stage` owns concurrency, ordered results, errors, and exit codes.
- [ ] Cancellation and exceptions pass through one cleanup boundary.

## 20. Minimum verification contract

A conforming stage should test:

- Entry-point parsing and one-handler delegation.
- Orchestration order, stable run IDs, and direct `run_stage` integration.
- Lock ownership, worker-session injection, and explicit-session reuse.
- Run-state round trips, normalization, defensive copying, and invalidation.
- Planner detection of missing, changed, incomplete, and complete work.
- Planner purity: no I/O and no state mutation.
- Unit operation behavior independently from orchestration and persistence.
- State-writer projection order or atomic transaction behavior.
- Persistence failure leaving work pending.
- Dry-run and no-op execution without writes or expensive resources.
- Report status and counts for unavailable, pending, and complete states.
- Cleanup after success, failure, and cancellation.
- End-to-end resume from the latest successful checkpoint.
