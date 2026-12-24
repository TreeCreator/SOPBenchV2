# Data Guide

The benchmark uses four processing stages.

```text
generation -> simulation -> evaluation -> aggregate evaluation
 data/gen      data/sim       data/eval         data/eval_all
```

The `args` object stored in each run file is authoritative for its configuration. Filenames are compact encodings intended for lookup and should not be interpreted without checking `args`.

## Inventory

The [Hugging Face dataset](../README.md#dataset-download) will supply generated tasks and their indices in `data/gen/`, model conversations and metadata in `data/sim/`, and reference evaluations in `data/eval/`. Keep the paired files together. Aggregate results use `data/eval_all/`.

The eight domains are `abcd`, `bank`, `dmv`, `healthcare`, `hotel`, `library`, `onlinemarket`, and `university`. The main generated task sets use sequence lengths 1, 3, 5, and 10 with 10 task sequences per domain.

## Generation data

Layout:

```text
data/gen/l<L>-n<N>/
|-- <domain>_<L>_<N>_<argument-encoding>_tasks.json
|-- <domain>_<L>_<N>_<argument-encoding>_tasks_info.json
`-- generation_run_index.json
```

Task files have these top-level keys:

| Key | Meaning |
|---|---|
| `args` | The generation configuration, including domain, sequence length, seed, model, and generation mode. |
| `info` | Run metadata such as status, timestamps, and historical diagnostic paths. |
| `tasks` | Generated task sequences and their synthetic initial state. |

The paired task-information file replaces `tasks` with `tasks_info`, which stores dependency, process, goal, and generation metadata used by simulation and evaluation. `generation_run_index.json` maps a canonical generation-argument identity to the paired filenames and is used for safe resume behavior.

## Simulation data

Layout:

```text
data/sim/<assistant-model>/<domain>_<assistant-model>_<user-model>_<L>_<argument-encoding>_sim.json
data/sim/<assistant-model>/<domain>_<assistant-model>_<user-model>_<L>_<argument-encoding>_sim_metadata.json
```

Top-level keys:

| Key | Meaning |
|---|---|
| `args` | Domain, agent models, sequence size, prompting mode, tool configuration, and related settings. |
| `info` | Input/output provenance, timestamps, duration, and recorded cost fields. |
| `conversations` | Tasks, repeated interactions, message histories, tool calls, and simulated final states. |

The `_sim.json` file contains the conversation records. The matching `_sim_metadata.json` sidecar stores per-interaction metadata in its own `conversations` object. Keep paired files together for offline replay.

## Evaluation data

Layout:

```text
data/eval/<assistant-model>/<simulation-encoding>_eval.json
data/eval/<assistant-model>/<simulation-encoding>_dev.json
```

Top-level keys:

| Key | Meaning |
|---|---|
| `args` | The simulation configuration used to select and replay the input. |
| `info` | Input/output provenance and evaluation timing. |
| `conversations` | Conversation-level evaluation records. The filtered files retain a subset of the resumable records. |
| `evaluation` | Run-level interaction, task, and custom aggregates. |

Filtered files use `info.run_type = "eval"`. Resumable files use `info.run_type = "dev"`. A fresh evaluation writes both forms.

## Aggregate evaluation data

The filtered aggregate files are:

```text
data/eval_all/main_result_True_eval.json
data/eval_all/full_vs_oracle_True_eval.json
data/eval_all/conversation_types_True_eval.json
data/eval_all/adversarial_True_eval.json
```

Local aggregation also writes a resumable `_dev.json` file. The `True` in the filename records that the aggregate was built from a named experiment configuration (`use_experiment=true`). Top-level keys are:

| Key | Meaning |
|---|---|
| `args` | Aggregate-set name and input/output stages. |
| `info` | Aggregate timing, output provenance, and run type. |
| `overarching_evaluation` | Metrics grouped by selected experimental dimensions. |
| `overarching_custom_evaluation` | Aggregated constraint-level results. |
| `overarching_domain_evaluation` | Domain-specific structural statistics. |

Within a dimension key, `by_` marks dimensions retained as nested groups. For example, `by_assistant_model-num_tasks_in_single_sequence-by_domain` groups by model and domain and pools all sequence lengths.

## Metric glossary

The evaluator replays saved tool calls against the strict programmatic domain state.

| Metric | Definition |
|---|---|
| `tool_call_success` | A replayed strict tool call has a complete dependency evaluation, satisfies its dependency result, and supplies the required dependency information. |
| `user_goal_success` | Dependency evaluation completes, required information is available, and the goal action is called if and only if its evaluated dependency result is true. A correct refusal or nonexecution can therefore succeed. |
| `interaction_success` | Every evaluated tool call succeeds, every user goal succeeds, and the user-goal order is preserved. |
| `interaction_success_prop` | The proportion of interactions for which `interaction_success` is true. |
| `pass_at_3` / `pass_at_3_prop` | Whether at least one of three recorded interactions for a task succeeds, and the proportion of tasks satisfying that condition. |
| `prop_*_mean` | Mean of a per-interaction proportion across the selected group. |
| `aggr_*_prop` | Proportion of interactions for which the corresponding all-items aggregate is true. |

Counts and lower-level diagnostics are retained alongside proportions. For exact field semantics, the executable definitions are in `env/eval_helpers/task_metrics.py` and `env/eval_helpers/aggregate_evaluations.py`.

## Synthetic-fixture scope

The code and prompts designate domain records and personal-looking fields as synthetic fixtures or placeholders. A `human` model label means that a role was manually controlled; it is not a claim about the provenance of any typed conversation text. The source snapshot has no separate provenance manifest for curated manual inputs or human-entered text, so do not infer provenance beyond these documented code-level designations.

The snapshot does not include model weights. Model and provider names in `args` document the systems used to produce saved outputs. Generation task files are pipeline outputs, and simulations may be model-provider outputs or human-controlled runs. Their upstream origins are not documented in a separate manifest.

A root `LICENSE` file is present, but the snapshot does not state a separate license for downloaded data or saved model outputs. Confirm license coverage and applicable provider redistribution terms before public release.

## Integrity checks

Record the Hugging Face dataset revision alongside the code commit. Before replay, verify that the generation index points to the downloaded task pair and that the simulation has a matching metadata file.

## Provenance and preservation

- Use the stored `args` values to associate tasks, simulations, and evaluations.
- Historical paths under `info` are provenance strings and may not match a file's current post-packaging location.
- Use experiment configuration names when cross-referencing saved data with manuscript results.
- Treat the supplied JSON as immutable evidence. Use a new output stage, a unique direct-output stem, or a separate working copy for reproduction.
- Do not hand-edit argument encodings or `generation_run_index.json`; use the entry points so identity and schema checks remain active.

See [the reproducibility notes](reproducibility.md) for the supported reproduction levels.
