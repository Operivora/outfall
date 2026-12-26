# docs

Current documentation for this repository. Two rules:

1. **A current doc describes the tree as it is.** If it disagrees with the code,
   the code wins and the doc is a bug.
2. **Every page in this folder is listed here**, and every repo path a current
   doc names in backticks must exist. Both are enforced by `python/tests/docs_test.py`.

The three files that stay outside this folder are [`../README.md`](../README.md)
(the front door), [`../AGENTS.md`](../AGENTS.md) (the codebase map), and
[`../python/README.md`](../python/README.md) (the package description named by
`pyproject.toml`).

## What it is

[`WHAT-IS-OUTFALL.md`](WHAT-IS-OUTFALL.md) is the product in plain language.

## Read in this order

- [`WHAT-IS-OUTFALL.md`](WHAT-IS-OUTFALL.md) — the product in plain language and the stage plan
- [`WORKER-MODES.md`](WORKER-MODES.md) — the two modes and the invariant that the worker authors everything that leaves
- [`ARCHITECTURE-LENS.md`](ARCHITECTURE-LENS.md) — the ownership thesis, decision rules and architecture lens
- [`HARNESS-INTEGRATION.md`](HARNESS-INTEGRATION.md) — the contract a harness codes against: /v1/capabilities, honoured fields, proving the gate is on the path
- [`HARNESS-ARCHITECTURE.md`](HARNESS-ARCHITECTURE.md) — one router, three wire surfaces, the layer stack, and transparent tool-turn delegation
- [`WORKER-CONTRACT.md`](WORKER-CONTRACT.md) — the worker's wire format, the dataset contract, and the measurements behind them
- [`MODEL-RUNNERS.md`](MODEL-RUNNERS.md) — the runner layer: vLLM and llama.cpp, Codespaces, model acquisition, the nCtx window
- [`DEMO.md`](DEMO.md) — run the demo locally, and what the real runs proved
- [`USER-JOURNEY.md`](USER-JOURNEY.md) — the one-command install and first run, as a contract

## Reference

- [`ASK-SPEC.md`](ASK-SPEC.md) — the ASK/teacher protocol (Mode 1) and the knowledge cache
- [`COLAB.md`](COLAB.md) — the Colab/T4 training narrative, serving path and troubleshooting
- [`FAILURES.md`](FAILURES.md) — traps the Kaggle train/publish path has already paid for, and the probes that guard them
- [`FINE-TUNE-RULES.md`](FINE-TUNE-RULES.md) — what a training row and a run are allowed to claim, and which rules are machine-checked
- [`RELATED-WORK.md`](RELATED-WORK.md) — prior local-cloud collaboration (Minions, RouteLLM, PAPILLON, Presidio, Songe) and how Outfall differs
- [`REWRITE-DATASET.md`](REWRITE-DATASET.md) — the dataset builder, validator and evaluator in python/tools/rewrite_dataset/
- [`TRAINING-SETUP.md`](TRAINING-SETUP.md) — Docker, devcontainer, local and WSL environments, the stages, and the artifacts a run produces
