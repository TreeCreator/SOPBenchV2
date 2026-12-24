# Reproducibility Notes

This artifact supports several levels of reproduction. They differ substantially in cost, runtime, determinism, and required external access.

## Reproduction levels

| Level | Starting point | External APIs | Writes new data | Intended result |
|---|---|---:|---:|---|
| Artifact inspection | Downloaded `gen`, `sim`, `eval`, and `eval_all` JSON | No | Only an ignored diagnostics log for CLI dry runs | Verify layout, stored arguments, and completion status. |
| Offline evaluation | Downloaded simulation JSON | No | Yes | Recompute replay-based interaction and task metrics. |
| Evaluation plus aggregation | Full experiment simulations from a separate download (pending) | No | Yes | Recreate experiment aggregates. |
| Full rerun | Domain code and generation configuration | Yes | Yes | Replicate the workflow subject to provider access, deployment availability, and the pipeline limitation below. |


## Included experiment sets

| Named configuration | Main comparison | Bundled aggregate |
|---|---|---|
| `main_result` | Assistant models across eight domains and four sequence lengths. | `data/eval_all/main_result_True_eval.json` |
| `full_vs_oracle` | Full tool availability versus an oracle tool subset. | `data/eval_all/full_vs_oracle_True_eval.json` |
| `conversation_types` | Conversation and user-prompting modes. | `data/eval_all/conversation_types_True_eval.json` |
| `adversarial` | Task-oriented versus adversarial simulated users. | `data/eval_all/adversarial_True_eval.json` |

The named configurations are defined in `run_pipeline.py`. Each aggregate's stored `args` and nested dimensions should be used to verify its configuration rather than relying only on the filename.


## Recommended review sequence

1. Complete [the environment setup](setup.md) and skip the optional direct-secret parameters for offline review.
2. Place the [downloaded data](data.md#inventory) under `data/` and run the simulation inspection command in [the runbook](runbook.md#inspect-a-downloaded-simulation).
3. Inspect the relevant `data/eval_all/*.json` file and confirm its `args.evaluation_set` and `args.use_experiment` values.
4. Recompute one evaluation into `data/reproduced_eval/` with the offline example in [the runbook](runbook.md#evaluation).
5. Compare the recomputed filtered metrics with the corresponding downloaded `data/eval/` result using [the reference metric command](runbook.md#evaluation), allowing for serialization-order and timing/provenance differences.
6. Attempt the full evaluation/aggregation pipeline only if the additional time and storage are acceptable.

## Stage inputs, outputs, and completion checks

| Stage | Input | Output | Completion evidence |
|---|---|---|---|
| Generation | Domain definitions plus a model provider | Paired `tasks` and `tasks_info` JSON with an index entry | Both paired files resolve through `generation_run_index.json`; `info.status` is `completed`, and, where present, `info.repair_outcome.overall_status` is `complete`. |
| Simulation | A generated task file plus user and assistant models | Conversation JSON and metadata sidecar | Dry-run report states `Simulation is complete` and expected interaction counts are present. |
| Evaluation | A simulation JSON | Resumable `_dev.json` and filtered `_eval.json` | No pending interactions or task/run aggregates in the resumable evaluation. |
| Aggregation | A complete set of resumable evaluation files | Resumable and filtered aggregate JSON | Expected experiment dimensions and all named domains/models are present. |

## Filtered and resumable results

The repository includes the four filtered aggregates. Individual evaluations require the dataset download. Evaluation and aggregation use resumable `*_dev.json` files generated locally.

- The first evaluation dry run lists all 30 interactions as pending.
- To aggregate existing resumable per-run evaluations, use `--options_chosen 2` in a separate working copy. Use `--options_chosen 3` to run per-simulation evaluation followed by aggregation. Aggregation replaces the matching outputs. A run with `--run_indicies` aggregates only the selected jobs, so keep partial experiments in a separate working copy.

## Randomness and expected agreement

Generation stores a seed and its semantic generation arguments in each task file and in `generation_run_index.json`. This controls local pseudo-random choices, but it does not make remote model inference deterministic.

Simulation files store temperatures, top-p values, model names, serving modes, prompt modes, and repeated interactions. Even with the same arguments, live reruns can differ because of provider-side model updates, nondeterministic inference, service routing, retry timing, and discontinued or private deployments.

Therefore:

- The [Bank replay](runbook.md#evaluation) and saved result both have strict interaction success of 0 across 30 interactions. The mean user-goal success proportion changed from 0.222222 to 0.188889 on replay. The proportion with all goals successful changed from 0.066667 to 0. Record the evaluator revision when comparing results.
- A live simulation rerun should be compared at the aggregate metric level, not by exact conversation text or byte-for-byte JSON equality.
- A full generation rerun should be treated as a replication under the recorded configuration, not as deterministic regeneration of the supplied tasks.

## Environment and platform controls

- Reference interpreter: Python 3.11.7.
- Reference Python package versions: declared by the `gen`, `sim`, and `dev` extras in [the setup guide](setup.md#3-install-from-pyprojecttoml).
- Commands must run from the repository root.
- Linux or WSL is required for reliable generation in this snapshot. Native Windows generation can fail when directory descriptors are opened; simulation and evaluation remain usable there.
- On Windows, setting `PYTHONIOENCODING=utf-8` can avoid console encoding errors when relaying Unicode progress output.

## Resource and cost controls

- See the [data inventory](data.md#inventory) for the offline example and aggregate results.
- Fresh resumable evaluations are larger than the filtered files and can add several GiB during a full experiment.
- Evaluation is local and CPU-only but processes large JSON documents; available memory, filesystem speed, and worker count affect runtime.
- Generation and simulation call paid external APIs. Current provider pricing and quotas must be checked before running because they are not stable artifact properties.
- For pipeline commands, begin with one run (`--run_indicies 0`) and `--max_concurrent 1`. Individual stage commands instead use sequence counts or direct input filenames. Increase concurrency only after confirming provider rate limits, local memory, and output paths.
- Use unique output stages or a disposable working copy. `--new_run` can replace matching results.

## Known limitations

- `pyproject.toml` is the machine-readable dependency manifest. Its extras pin direct dependencies, but no lock file or package hashes are included.
- Native Windows generation and generation dry runs are not reliable; use Linux or WSL.
- CLI dry runs avoid model calls and staged-data writes but still create diagnostics logs.
- The named simulation pipeline accepts no direct secret parameters, and individual simulation currently forwards only the direct AWS pair. Under the direct-only credential policy, use downloaded simulations for review or run an individual AWS-backed simulation.
- Some recorded external model deployments may no longer be generally available. The downloaded simulations preserve their outputs for API-independent evaluation.

## Reporting a reproduced result

Record the following alongside any reproduced metrics:

- artifact version, archive checksum, or the dataset revision described in [the data guide](data.md#integrity-checks);
- operating system and Python version;
- installed package versions;
- exact command and named experiment configuration;
- selected run indices and concurrency;
- whether inputs were downloaded or newly generated;
- provider model identifiers and execution date for live runs;
- output file paths and whether `--new_run` was used.

These details separate deterministic evaluator checks from stochastic model-backed replication and make discrepancies easier to diagnose.
