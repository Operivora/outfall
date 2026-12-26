## What changed

<!-- One slice. Name the stage/milestone or bug it serves. -->

## Why

<!-- User-visible outcome, not implementation detail. Link the issue if there is one. -->

## Checks

<!-- Paste real output; do not claim a check you did not run. -->

- [ ] `cd python && uv run pytest -q` (hermetic suite)
- [ ] `cd python && uv run ruff check src tests tools`
- [ ] `cd python && uv run mypy src`

## Boundary check

- [ ] Deterministic gate stays on the path; prepared crossing ledger row is
      still written before every provider call.
- [ ] Private and `model: "local"` turns still produce zero sanitizer / teacher /
      provider / crossing / audit rows.
- [ ] The harness conversation still never crosses; the router executes no
      tools; model text is inert.
- [ ] No secrets, tokens or private/customer data in code, tests, logs or docs.

## Docs

- [ ] Docs updated where behaviour or commands changed; new `docs/` pages are
      indexed in `docs/README.md`; `python/tests/docs_test.py` passes.
- [ ] No claim beyond the evidence ladder (shipped / in construction /
      direction); numbers carry a date and denominator.

## Notes for reviewers

<!-- Any known gap, accepted residual, or open question. -->
