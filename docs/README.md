# docs

Current documentation for this repository. Two rules:

1. **A current doc describes the tree as it is.** If it disagrees with the code,
   the code wins and the doc is a bug.
2. **Claims rest on the code and tests.** When a number or behaviour changes,
   the doc changes with it.

Both are enforced by `python/tests/docs_test.py`: relative links must resolve,
every page here must be indexed on this page, and every repository path a
current doc names in backticks must exist.

The three files that stay outside this folder are [`../README.md`](../README.md)
(the front door), [`../AGENTS.md`](../AGENTS.md) (the map an agent reads first),
and [`../python/README.md`](../python/README.md) (the package description named by
`pyproject.toml`).

## What it is

[`WHAT-IS-OUTFALL.md`](WHAT-IS-OUTFALL.md) is the product in plain language:
Outfall lets a company own the model trained on its own operations, with
frontier capability borrowed under company permissions. It is the page to give
someone who does not want the technical detail.

## Read in this order

| # | doc | what it answers |
|---|---|---|
| 1 | [`../AGENTS.md`](../AGENTS.md) | where everything lives, and the conventions |
| 2 | [`WHAT-IS-OUTFALL.md`](WHAT-IS-OUTFALL.md) | the position in plain language and the staged plan |
| 3 | [`WORKER-MODES.md`](WORKER-MODES.md) | the shipped modes and the invariant that the worker authors everything that leaves |
| 4 | [`ARCHITECTURE-LENS.md`](ARCHITECTURE-LENS.md) | why the architecture is shaped the way it is; read before changing routing, escalation, prompts or the gate |
| 5 | [`HARNESS-INTEGRATION.md`](HARNESS-INTEGRATION.md) | the contract a harness codes against: `/v1/capabilities`, honoured fields, proving the gate is on the path |
| 6 | [`HARNESS-ARCHITECTURE.md`](HARNESS-ARCHITECTURE.md) | one router, three wire surfaces, the layer stack, and transparent tool-turn delegation |
| 7 | [`KNOWLEDGE-BOX.md`](KNOWLEDGE-BOX.md) | the local Knowledge Box: layers, capture filter, review/rollback, CLI and `/api/knowledge/*` |

## Reference

| doc | what it covers |
|---|---|
| [`WORKER-CONTRACT.md`](WORKER-CONTRACT.md) | the worker's wire format, the dataset contract, and the measurements behind them |
| [`ASK-SPEC.md`](ASK-SPEC.md) | the ASK/teacher protocol (Mode 1) and the knowledge cache |
| [`MODEL-RUNNERS.md`](MODEL-RUNNERS.md) | the runner layer: llama.cpp, Codespaces, model acquisition, the nCtx window |
| [`RELATED-WORK.md`](RELATED-WORK.md) | prior local–cloud collaboration (Minions, RouteLLM, PAPILLON, Presidio, Songe) and how Outfall differs |
| [`USER-JOURNEY.md`](USER-JOURNEY.md) | the one-command install and first run, as a contract |
| [`DEMO.md`](DEMO.md) | run the demo locally, and what the real runs proved |
| [`FAILURES.md`](FAILURES.md) | every trap the Kaggle train/publish path has paid for, and the probe that now guards it |
| [`FINE-TUNE-RULES.md`](FINE-TUNE-RULES.md) | what a training row and a run are allowed to claim, and which rules are machine-checked |
| [`KNOWLEDGE-BOX.md`](KNOWLEDGE-BOX.md) | the local Knowledge Box: the memory layer that feeds training shifts |

## Training

| doc | what it covers |
|---|---|
| [`REWRITE-DATASET.md`](REWRITE-DATASET.md) | the dataset builder, validator and evaluator in `python/tools/rewrite_dataset/` |
| [`TRAINING-SETUP.md`](TRAINING-SETUP.md) | Docker, devcontainer, local and WSL environments, the stages, and the artifacts a run produces |
| [`COLAB.md`](COLAB.md) | the Colab/T4 training narrative, serving path and troubleshooting |

## For buyers, security and contributing

| doc | what it covers |
|---|---|
| [`FAQ.md`](FAQ.md) | plain answers to common questions, plus the glossary |
| [`PILOT.md`](PILOT.md) | enterprise pilot one-pager: what is verified, requirements, data path, pilot shape |
| [`SECURITY-AND-TRUST.md`](SECURITY-AND-TRUST.md) | the outbound boundary, what is pinned by tests, what is not claimed |
| [`RELEASING.md`](RELEASING.md) | versioning, pre-release checks, release steps, rollback |
| [`RELEASE-NOTES-0.3.2.md`](RELEASE-NOTES-0.3.2.md) | 0.3.2 hybrid boundary release: final 2026-12-27 results, what changed, verification fixes, before/after history |
| [`../CONTRIBUTING.md`](../CONTRIBUTING.md) | ground rules, development commands, proposing a change |
| [`../SECURITY.md`](../SECURITY.md) | private vulnerability reporting and scope |
| [`../CODE_OF_CONDUCT.md`](../CODE_OF_CONDUCT.md) | conduct expectations and reporting |
