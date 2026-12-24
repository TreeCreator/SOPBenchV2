# Setup

This guide prepares the artifact for its first command. It assumes that `conda` is installed. Git is needed to clone the repository.

## 1. Enter the artifact directory

For an extracted archive, change into its root directory:

```text
cd <artifact-directory>
```

To clone the public repository, run

```text
git clone https://github.com/TreeCreator/SOPBenchV2.git <artifact-directory>
cd <artifact-directory>
```

The root is the directory containing `pyproject.toml`, `run_generation.py`, `run_simulation.py`, and `run_evaluation.py`.

## 2. Create the conda environment

Create and activate a dedicated environment containing the reference Python interpreter and `uv` installer. The environment name is arbitrary.

```text
conda create -n artifact-env python=3.11.7 uv -c conda-forge -y
conda activate artifact-env
python --version
uv --version
```

The Python command should report `Python 3.11.7`. Keep this Conda environment activated for every command below. `uv` recognizes the activated Conda environment and installs into it.

## 3. Install from `pyproject.toml`

The root `pyproject.toml` is the authoritative dependency manifest. Install the complete generation, simulation, and test dependency set by selecting all three optional extras:

```text
uv pip install ".[gen,sim,dev]"
uv pip check
```

The `gen` extra contains generation dependencies, `sim` contains simulation and evaluation dependencies, and `dev` contains test tools.

`uv pip` reads the selected extras from `pyproject.toml` and installs them into the active Conda environment. The manifest pins direct dependency versions. Run the entry points from the repository root so Python can resolve the local `env` and `llm` packages.

## 4. Provider credentials

Credentials are not required to inspect downloaded JSON, run evaluation over downloaded simulations, or use a simulation dry run. They are required only for commands that contact external model providers.

### Direct secret parameters

This guide documents only direct CLI secret parameters. Do not create credential files or place real secret values in Markdown, source files, commits, or archives. Append only the parameter required by the selected provider:

| Provider | Direct parameter or parameters | Generation | Simulation |
|---|---|---|---|
| OpenAI | `--openai_api_key <OPENAI_API_KEY>` | Supported | Parsed but not forwarded |
| Anthropic | `--anthropic_api_key <ANTHROPIC_API_KEY>` | Supported | Parsed but not forwarded |
| Gemini | `--gemini_api_key <GEMINI_API_KEY>` | Supported | Parsed but not forwarded |
| Fireworks | `--fireworks_api_key <FIREWORKS_API_KEY>` | Supported | Parsed but not forwarded |
| AWS Bedrock | `--aws_access_api_key <AWS_ACCESS_KEY_ID> --aws_secret_api_key <AWS_SECRET_ACCESS_KEY>` | Supported | Supported |

Add `--aws_region <AWS_REGION>` for an AWS Bedrock run. Replace each placeholder with the literal value only when executing the command.

Generation honors all direct parameters in the table. The current simulation loader only forwards the direct AWS access/secret pair; its direct non-AWS parameters cannot authenticate live simulations in this snapshot. The named simulation pipeline does not accept direct secret parameters, so use downloaded simulations for its offline review path or run an individual AWS-backed simulation.

The run argument filters classify these fields as sensitive and omit them from persisted run configurations. Direct parameters therefore avoid repository credential files, but they do not guarantee that a secret is never stored outside the artifact: shell history, process listings, terminal capture, and job logs may expose literal command arguments. Execute live commands only in an appropriately controlled session and inspect logs before sharing results.

## 5. Verify the installation

Run the fast offline smoke test:

```text
python -m pytest tests/sim/swarm_constants_test.py -q
```

The expected result is `1 passed`.

Then check the entry points:

```text
python run_generation.py --help
python run_simulation.py --help
python run_evaluation.py --help
python run_pipeline.py --help
python run_operation.py --help
```

## 6. Storage, network, and platform expectations

- See the [data inventory](data.md#inventory). Allow extra space for evaluation files, logs and simulations.
- Local data inspection and replay-based evaluation are CPU-only and do not require network access.
- Model-backed generation and simulation require network access, active provider accounts, and sufficient usage quota. They may incur substantial cost.
- GPU settings apply only to locally served models; the documented API-backed paths do not require a local GPU.
- Use Linux or WSL for generation. Native Windows is suitable for simulation, evaluation, and data inspection, but current generation directory handling can fail there.

Continue with [the runbook](runbook.md).
