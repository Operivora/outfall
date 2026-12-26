# Contributing

Thanks for helping Outfall. This repository is **pure Python** (no TypeScript,
no bundler, no Node toolchain in the product). Read
[`docs/WHAT-IS-OUTFALL.md`](docs/WHAT-IS-OUTFALL.md),
[`docs/ARCHITECTURE-LENS.md`](docs/ARCHITECTURE-LENS.md),
[`docs/WORKER-MODES.md`](docs/WORKER-MODES.md) and
[`docs/HARNESS-INTEGRATION.md`](docs/HARNESS-INTEGRATION.md) before changing
routing, escalation, prompts, the wire format, the ledger, the harness surface
or the training-data path.

## Ground rules

1. **Evidence before claims.** No invented APIs, metrics, sources or "done"
   without a check. A behavioural change needs a Python test that pins it.
2. **Never weaken the boundary.** The deterministic gate stays on the path; the
   worker authors everything that leaves; private and `model: "local"` turns
   never cross; a prepared crossing ledger row is written before every provider
   call; model text is inert and the router executes no tools.
3. **One language.** Dashboard changes edit the plain HTML/CSS/JS under
   `python/src/outfall/gateway/site/` in place; do not add a bundler or Node
   project. The marketing site lives in its own repository (`outfall-site`).
4. **No secrets, tokens or customer data** in the repo, tests, logs or issues.
   Config files are git-ignored; never commit `outfall.config.json`.
5. **Claims ladder.** Do not claim a scored tuned adapter, training-shift loop,
   Frontier Guard, model-to-model collaboration, unmeasured device support, or
   any cost/savings/revenue/customer number that is not in the dated evidence.
6. **History is not documentation.** Superseded docs move to
   `docs/history/`; current docs describe the tree as it is.

## Development

```bash
cd python
uv sync                             # set up the environment (uv is the tool)
uv run pytest -q                    # hermetic suite: no network, no daemon, no GitHub
uv run ruff check src tests tools   # lint
uv run mypy src                     # strict types
```

All three checks must be green before a change is proposed. The suite is
hermetic: build archives locally and use fake binaries; do not add a dependency
on the network or a running daemon.

Docs have their own guard: `python/tests/docs_test.py` checks that every
relative link resolves, every page in `docs/` is indexed by
`docs/README.md`, every history page is indexed by `docs/history/README.md`,
and every repo path named in backticks in a current doc exists. New pages go in
the index. Do not cite a path that is not in the tree.

## Proposing a change

- Open an issue first for a behaviour or boundary change; use the templates
  under `.github/ISSUE_TEMPLATE/`.
- Keep a change to one slice and name what it serves (a stage/milestone or a
  concrete bug). Do not start a later stage while an earlier gate is open.
- In the pull request, state: what changed, why, the commands you ran and their
  real output, and any doc updates. Use `.github/pull_request_template.md`.
- P0/P1 issues (leaks, crossings without a ledger row, private/local turns
  crossing, harness contract breaks) block release until fixed with a
  regression test.
- Never force-push or delete `main`/`master`; no secrets in history.

## Documentation and release policy

- Current docs live in `docs/` and are indexed by `docs/README.md`; the public
  front doors are `README.md`, `AGENTS.md` and `python/README.md`.
- Release steps and the versioning policy are in [`docs/RELEASING.md`](docs/RELEASING.md).
- Security reports follow [`SECURITY.md`](SECURITY.md); conduct follows
  [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).
