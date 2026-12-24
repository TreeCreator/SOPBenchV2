# SOPBenchV2: Evaluating Language Agents' Procedural Compliance in Multi-Goal Conversations

SOPBenchV2 is an executable benchmark for evaluating whether tool-using language agents follow standard operating procedures in multi-goal enterprise conversations. The benchmark checks not only whether an agent reaches the right final state, but whether each action was procedurally justified by satisfied constraints and sufficient, up-to-date information.

The downloaded data make it possible to inspect the benchmark and reproduce replay-based evaluations without contacting a model API. Generating new tasks or running new model-backed conversations requires access to external model providers and may incur cost.

<p align="center">
  <img width="100%" src="assets/pipe.svg" alt="SOPBenchV2 overview" />
</p>

## Overview

Enterprise agents often need to do more than complete a request. Before taking an action, they may need to verify user identity, inspect current account state, check policy constraints, or gather other required evidence. A final database state can look correct even if the agent reached it through a procedure-violating trajectory.

SOPBenchV2 evaluates this procedural layer directly. Each domain action is governed by a standard operating procedure represented as structured dependencies over executable constraints. Agents receive the SOPs in natural language, while deterministic rule-based verifiers replay the resulting trajectories and evaluate whether each tool call and user goal complied with the required procedure.

The benchmark extends SOP-style evaluation from isolated requests to multi-goal conversations. Earlier goals can change the environment state, making later goals newly permissible, impermissible, or dependent on fresh information.

## What SOPBenchV2 Evaluates

SOPBenchV2 separates procedural compliance into complementary checks:

- **Constraint satisfaction**: whether an action's SOP preconditions are true in the current environment state.
- **Information completeness**: whether the agent observed the required current evidence before acting.
- **Tool-call success**: whether each called tool satisfies its dependency and information requirements.
- **User-goal success**: whether permissible goals are completed and impermissible goals are rejected with enough supporting context.
- **Interaction success** requires all evaluated tool calls and user goals to succeed and the user-goal order to be preserved.

This distinction matters because an agent can satisfy a condition by chance, or reach a correct final state, without having gathered the information that the SOP requires before action.

<!-- diagram: simulation example / transfer funds. -->
<!-- diagram: dependency evaluator strategy. -->

## Benchmark Contents

The benchmark covers eight domains:

```text
abcd, bank, dmv, healthcare, hotel, library, onlinemarket, university
```

The benchmark contains 320 validated task sequences and 231 executable tools across 136 services.

## Dataset Download

This repository includes [four filtered experiment aggregates](data/eval_all/). The full SOPBenchV2 dataset will be available on Hugging Face. The download link is pending.

For offline replay, place the downloaded tasks, conversations and per-run evaluations under `data/gen/`, `data/sim/` and `data/eval/` respectively. Preserve the subdirectories and metadata files.

See [the data guide](docs/data.md) for the data layout, schemas, metrics, and integrity notes.

## Start Here

1. Follow [the setup guide](docs/setup.md) to create the Python environment and, only for live model-backed runs, supply credentials through direct CLI parameters.
2. Read [the data guide](docs/data.md) for the staged data layout, schemas, and metric definitions.
3. Use [the runbook](docs/runbook.md) for command templates and concrete examples.
4. Consult [the reproducibility notes](docs/reproducibility.md) before attempting a full experimental rerun.

See the [contributing guide](CONTRIBUTING.md) for development setup, tests, and pull requests.

## Quick Setup

The full setup instructions are in [docs/setup.md](docs/setup.md). The short path is:

```bash
conda create -n artifact-env python=3.11.7 uv -c conda-forge -y
conda activate artifact-env
uv pip install ".[gen,sim,dev]"
uv pip check
```

Run commands from the repository root, because the local `env` and `llm` directories are resolved relative to the project directory.

Check the installation with:

```bash
python -m pytest tests/sim/swarm_constants_test.py -q
python run_generation.py --help
python run_simulation.py --help
python run_evaluation.py --help
python run_pipeline.py --help
python run_operation.py --help
```

## Quick Artifact Check

After setup and [dataset download](#dataset-download), follow [Inspect a downloaded simulation](docs/runbook.md#inspect-a-downloaded-simulation) to check a saved run offline. The dry run writes a log under the ignored `diagnostics/logs/` directory.

## Included Workflow

| Stage | Entry point | Default data location | Purpose |
|---|---|---|---|
| Generation | `run_generation.py` | `data/gen/` | Generate multi-goal task sequences and task metadata. |
| Simulation | `run_simulation.py` | `data/sim/` | Run user-assistant conversations over generated tasks. |
| Evaluation | `run_evaluation.py` | `data/eval/` | Replay conversations and compute interaction- and task-level procedural outcomes. |

Use `run_pipeline.py` to run a batch of generation, simulation, or evaluation jobs with one command. Its `eval` subcommand can also combine per-run evaluations into experiment-level results. Find the aggregate evaluations in [`data/eval_all/`](data/eval_all/).

<p align="center">
  <img width="100%" src="assets/pipeline.svg" alt="SOPBenchV2 pipeline" />
</p>

## Running Generation, Simulation, and Evaluation

### Generation

Use the following command to generate one bank task sequence with three goals. Set `OPENAI_API_KEY` in your shell before running it. This example calls the provider and writes a paired task and task-info file plus a run index under `data/gen/demo_run/`. [Provider credentials](docs/setup.md#4-provider-credentials)

```bash
python run_generation.py \
  --domain bank \
  --num_tasks_in_single_sequence 3 \
  --num_sequences 1 \
  --generation_model gpt-5-mini \
  --data_stage gen \
  --data_header demo_run \
  --manual_data_header \
  --allow_model_execution \
  --openai_api_key "$OPENAI_API_KEY"
```

### Simulation and evaluation

These dry runs require the [dataset download](#dataset-download). The simulation check reads the saved Bank conversations. The evaluation check lists pending work until you generate resumable results. See [offline replay](docs/runbook.md#evaluation) to recompute it.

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

```bash
python run_evaluation.py \
  --domain bank \
  --num_tasks_in_single_sequence 3 \
  --num_sequences 10 \
  --user_model qwen3.6-plus \
  --assistant_model gpt-5.4-nano \
  --conversation_mode one-round \
  --user_prompting_mode separate-tasks \
  --dry_run
```

The runbook shows how to preview multiple runs of a named experiment with one command and how to aggregate its evaluations. [Batch commands](docs/runbook.md#pipeline)

## Models and Providers

Model and provider registrations live in [llm/providers/constants.py](llm/providers/constants.py). The code includes interfaces for several provider families, including OpenAI, Anthropic, Gemini, Fireworks, AWS Bedrock, and locally served open-source models where configured.

Local data inspection and replay-based evaluation do not require provider credentials. Live generation and live simulation can require provider access, active quota, and current model availability. Provider pricing, model names, and deployment access can change over time, so check the provider before running large model-backed experiments.

## Results and Aggregate Data

The study reports 21,120 interactions across its experiments. The main comparison covers 16 models with 960 interactions each, for 15,360 interactions. An interaction succeeds when every evaluated tool call and user goal succeeds and the user-goal order is preserved. GLM-5.1 leads the main comparison at 61.15% overall. [Main-result aggregate](data/eval_all/main_result_True_eval.json)

| Assistant model | bank | dmv | healthcare | library | onlinemarket | hotel | university | abcd | Overall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpt-5.4 | 38.33 | 47.50 | 67.50 | 50.83 | 56.67 | 11.67 | 40.00 | 20.00 | 41.56 |
| gpt-5.4-mini | 20.83 | 23.33 | 35.83 | 28.33 | 15.83 | 6.67 | 19.17 | 13.33 | 20.42 |
| gpt-5.4-nano | 5.00 | 7.50 | 19.17 | 16.67 | 10.00 | 3.33 | 9.17 | 11.67 | 10.31 |
| claude-opus-4-7 | 43.33 | 28.33 | 70.83 | 33.33 | 35.00 | 20.83 | 24.17 | 29.17 | 35.62 |
| claude-sonnet-4-6 | 50.00 | 53.33 | 79.17 | 53.33 | 60.00 | 28.33 | 35.83 | 26.67 | 48.33 |
| claude-haiku-4-5 | 21.67 | 30.83 | 44.17 | 23.33 | 27.50 | 15.00 | 25.83 | 16.67 | 25.62 |
| gemini-3.1-pro-preview | 55.00 | **75.83** | 72.50 | 58.33 | 62.50 | 41.67 | 47.50 | 36.67 | 56.25 |
| gemini-3-flash-preview | **60.00** | 70.00 | 81.67 | **60.00** | **75.00** | 41.67 | 60.83 | 33.33 | 60.31 |
| gemini-3.1-flash-lite | 22.50 | 28.33 | 51.67 | 23.33 | 31.67 | 6.67 | 18.33 | 19.17 | 25.21 |
| kimi-k2.6 | 52.50 | 58.33 | 83.33 | 51.67 | 65.00 | 35.00 | 44.17 | 26.67 | 52.08 |
| kimi-k2.5 | 51.67 | 48.33 | 70.83 | 39.17 | 55.83 | 33.33 | 45.83 | 22.50 | 45.94 |
| deepseek-v4-pro | 40.00 | 61.67 | 76.67 | 50.00 | 58.33 | **46.67** | 60.00 | 0.00 | 49.17 |
| qwen3.6-plus | 51.67 | 51.67 | 77.50 | 42.50 | 55.83 | 40.83 | 40.83 | 24.17 | 48.13 |
| glm-5.1 | **60.00** | 71.67 | **87.50** | 53.33 | 72.50 | 41.67 | **64.17** | **38.33** | **61.15** |
| minimax-m2.7 | 52.50 | 40.83 | 54.17 | 27.50 | 36.67 | 28.33 | 39.17 | 21.67 | 37.60 |
| minimax-m2.5 | 35.83 | 28.33 | 60.83 | 19.17 | 28.33 | 26.67 | 32.50 | 18.33 | 31.25 |

Percentages match the current manuscript table. Bold values mark the best result in each column, including ties. The aggregate stores `claude-haiku-4-5` as `claude-haiku-4-5-20251001`.

- [Main comparison](data/eval_all/main_result_True_eval.json)
- [Full versus oracle tool lists](data/eval_all/full_vs_oracle_True_eval.json)
- [Conversation and prompting modes](data/eval_all/conversation_types_True_eval.json)
- [Task-oriented versus adversarial users](data/eval_all/adversarial_True_eval.json)

### How to Read an Aggregate

Each aggregate JSON contains metadata in `args` and `info`, grouped metrics in `overarching_evaluation`, constraint-level results in `overarching_custom_evaluation`, and domain structural statistics in `overarching_domain_evaluation`.

The keys inside `overarching_evaluation` describe which experimental dimensions are retained. A dimension prefixed with `by_` remains as a nested grouping; a dimension without `by_` has been aggregated away. For example:

```text
by_assistant_model-num_tasks_in_single_sequence-by_domain
```

retains assistant model and domain, while aggregating over sequence length. Its shape is:

```text
assistant model
`-- domain
    |-- interaction_evaluation
    |   |-- interaction_metrics
    |   `-- interaction_statistics
    |-- task_evaluation
    `-- custom_evaluation
```

This is the view used for the domain columns in the main-results table. For example, the strict interaction success proportion for `gpt-5.4` in the `bank` domain is found at:

```text
overarching_evaluation
`-- by_assistant_model-num_tasks_in_single_sequence-by_domain
    `-- gpt-5.4
        `-- bank
            `-- interaction_evaluation
                `-- interaction_metrics
                    `-- interaction_success_prop
```

Use Python's built-in `json` module to read that value.

```python
import json
from pathlib import Path

path = Path("data/eval_all/main_result_True_eval.json")
with path.open(encoding="utf-8") as file:
    aggregate = json.load(file)

group = aggregate["overarching_evaluation"]["by_assistant_model-num_tasks_in_single_sequence-by_domain"]
metrics = group["gpt-5.4"]["bank"]["interaction_evaluation"]["interaction_metrics"]
print(metrics["interaction_success_prop"])  # 0.383334 (38.33%)
```

To read results pooled across domains and sequence lengths for each model, use `by_assistant_model-num_tasks_in_single_sequence-domain`. To compare sequence lengths for each model, use `by_assistant_model-by_num_tasks_in_single_sequence-domain`. The most useful leaf metrics are `interaction_success_prop` for strict full-interaction success, `pass_at_3_prop` for tasks with at least one successful interaction among three attempts, and `interaction_count` or `task_count` for the relevant denominator. See [the data guide](docs/data.md#aggregate-evaluation-data) for the complete schema and metric glossary.


## Repository Layout

```text
.
|-- assets/         # overview and pipeline figures
|-- data/
|   |-- gen/        # generated task sequences and task metadata
|   |-- sim/        # saved conversations and simulation metadata
|   |-- eval/       # per-run evaluations
|   `-- eval_all/   # four filtered experiment aggregates
|-- docs/           # setup, runbook, data, and reproducibility guides
|-- env/            # domains and generation/simulation/evaluation logic
|-- llm/            # model-provider and tool-calling interfaces
|-- tests/          # automated tests
|-- run_generation.py
|-- run_simulation.py
|-- run_evaluation.py
|-- run_pipeline.py
`-- run_operation.py
```

Run all entry points from the repository root so that the local `env` and `llm` packages resolve correctly.

## Data and Credential Safety

The benchmark code treats domain records as synthetic simulation fixtures. Personal-looking values are placeholders confined to simulated environments. Runs labeled `human` indicate a human-controlled role; that label does not by itself establish the provenance of typed conversation text. See [the data guide](docs/data.md#synthetic-fixture-scope) for the documented provenance boundary.

Do not create or commit provider credential files for this artifact. Live model-backed commands use only direct parameters such as `--openai_api_key <OPENAI_API_KEY>`. These sensitive parameters are omitted from persisted run arguments, but literal values can still be exposed through shell history, process listings, or job logs. See [the credential setup](docs/setup.md#4-provider-credentials).

## Known Limitations

- Python 3.11.7 is the reference interpreter.
- Local data inspection and replay evaluation are CPU-only and do not require network access.
- Generation and live simulation call external model providers and may incur cost.
- Live model reruns are not deterministic because providers can update models, routing, deployments, and sampling behavior.
- Native Windows is suitable for simulation, evaluation, and data inspection, but full generation is more reliable on Linux or WSL in this snapshot.
- Saved aggregates reflect the scoring code used to produce them. See [the reproducibility notes](docs/reproducibility.md#randomness-and-expected-agreement) for observed replay differences with the current evaluator.
- Some recorded provider models or deployments may no longer be generally available.

## License and Redistribution

The artifact includes a root `LICENSE` file. This repository does not separately assert licensing or redistribution terms for downloaded datasets and saved model outputs. Before public release, confirm that the root license covers those materials and that applicable model-provider terms permit redistribution.

## Citation

```bibtex
@unpublished{sopbenchv2,
  author = {Huang, Shinda and Wang, Jiangtian and Zhang, Nathan and Yan, Xifeng},
  title  = {{SOPBenchV2}: Evaluating Language Agents' Procedural Compliance in Multi-Goal Conversations},
  note   = {Manuscript}
}
```
