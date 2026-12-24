# Contributing to SOPBenchV2

SOPBenchV2 welcomes fixes and improvements to benchmark domains, task generation, simulation, evaluation, and documentation.

## Set up your checkout

1. Fork the repository if you need your own copy to push to. Clone it and create a branch from the default branch.
2. Set up Python 3.11.7 and install the `gen`, `sim`, and `dev` extras. Use Linux or WSL for task generation. [Setup guide](docs/setup.md)
3. Run commands from the repository root. The offline simulation example requires the [dataset download](README.md#dataset-download). [Runbook](docs/runbook.md#inspect-a-downloaded-simulation)

## Make and test a change

- Keep each pull request focused on one change. If it changes a CLI flag, data format, or scoring rule, update the corresponding example or definition in the docs. [Stage structure](docs/stage_structure.md) · [Data guide](docs/data.md)
- Run the tests for the affected area. Use a small synthetic fixture to cover a regression when the existing tests miss it.
- For changes to evaluation, replay a saved simulation into a separate output stage and report any metric changes. Keep the downloaded reference results available for comparison. [Reproducibility guide](docs/reproducibility.md)

Run the setup smoke test and, for evaluation changes, the evaluation tests.

```bash
python -m pytest tests/sim/swarm_constants_test.py -q
python -m pytest tests/eval -q
```

## Open an issue or pull request

- **Issue** — include the command, expected and observed behavior, Python version, operating system, and benchmark revision. Share the smallest redacted example that reproduces the problem.
- **Pull request** — explain what changed and why, link the issue if there is one, and include the verification commands and results. Call out changes to scoring, output formats, or existing run files so reviewers can check compatibility.

## Keep local outputs out of Git

- Keep credentials, local scripts with machine-specific settings, logs, development metrics, and resumable `*_dev.json` outputs local.
- Use a separate output stage for experiments. Keep test fixtures small and synthetic, and use the versioned data download for full benchmark datasets.
