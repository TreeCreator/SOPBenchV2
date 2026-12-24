# Runbook

Run commands from the repository root. The offline Bank commands require the [dataset download](../README.md#dataset-download), including the tasks, simulation, metadata and reference evaluation.

## Inspect a downloaded simulation

```bash
python run_simulation.py \
  --domain bank \
  --num_tasks_in_single_sequence 3 \
  --num_sequences 10 \
  --user_model qwen3.6-plus \
  --assistant_model gpt-5.4-nano \
  --conversation_mode one-round \
  --user_prompting_mode separate-tasks \
  --dry_run
```

The report shows the downloaded simulation path and `Simulation is complete.` The dry run writes a diagnostics log and makes no provider calls.

## Generation

The README example generates one three-goal bank task sequence. It uses an explicit output header and enables model execution. [Generation command](../README.md#generation)

The command writes an encoded `*_tasks.json` and `*_tasks_info.json` pair and updates `generation_run_index.json` under `data/gen/demo_run/`. Rerun with the same arguments to resume. The default header for this configuration is `l3-n1` when you omit both `--data_header` and `--manual_data_header`.


## Simulation

The [offline check](#inspect-a-downloaded-simulation) uses the supplied tasks. For a new run, supply a matching generation directory and configure [provider access](setup.md#4-provider-credentials) before removing the dry-run flag. Use a separate working copy to preserve the reference files.

## Evaluation

Replay the Bank conversations locally into a separate directory. No API credentials are required.

```bash
python run_evaluation.py \
  --domain bank \
  --num_tasks_in_single_sequence 3 \
  --num_sequences 10 \
  --user_model qwen3.6-plus \
  --assistant_model gpt-5.4-nano \
  --conversation_mode one-round \
  --user_prompting_mode separate-tasks \
  --output_data_stage reproduced_eval
```

Compare the reference and replay metrics from the repository root.

```bash
python - <<'PYTHON'
import json
from pathlib import Path

for stage in ("eval", "reproduced_eval"):
    path = next((Path("data") / stage / "gpt-5.4-nano").glob("bank_*_3_0111111101_eval.json"))
    result = json.loads(path.read_text(encoding="utf-8"))
    print(stage, result["evaluation"]["run_interaction_evaluation"]["run_interaction_metrics"])
PYTHON
```

See [expected differences](reproducibility.md#randomness-and-expected-agreement).

## Pipeline

Full experiments require additional inputs. Preview the job list before running a batch.

```bash
python run_pipeline.py sim --experiment main_result --max_concurrent 1 --dry_run
```

After all matching simulations are available, run this command in a separate working copy to evaluate and aggregate them. It can replace existing results.

```bash
python run_pipeline.py eval --evaluation_set main_result --use_experiment --options_chosen 3 --max_concurrent 1
```

## Operation

Inspect the available maintenance commands before working on a copy of the data. Use the dry-run option to preview changes.

```bash
python run_operation.py oper --help
```
