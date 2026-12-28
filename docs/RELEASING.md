# Releasing Outfall

How versions are cut, what must be true before a release, and how to roll back.
Dates and final go/no-go belong to the maintainer; the independent QA verdict
is the release check.

## Versioning

- **Semantic versioning on 0.x.** While the major version is 0, a minor bump
  (`0.Y.0`) may include breaking changes; a patch (`0.Y.Z`) carries fixes only.
  Breaking changes expected before 1.0 are stated in the release notes.
- **What counts as the contract:** the three wire surfaces (OpenAI Chat, OpenAI
  Responses, Anthropic Messages), `GET /v1/capabilities` (the authoritative
  honoured-field list), CLI command names and the config file shape. A change
  that breaks one of these is a minor bump at least.
- **No silent drops.** An unsupported request field is rejected with a 400
  naming the field; unknown config keys are accepted or ignored only where
  documented for compatibility.

## Before a release (all must be true)

1. `uv run pytest -q` green (hermetic: no network, no daemon, no GitHub).
2. `uv run ruff check src tests tools` clean; `uv run mypy src` strict clean.
3. `python/tests/docs_test.py` green (links, index, backticked paths).
4. Privacy corpus still **0/23 leaks, 0/25 over-redactions**, asserted at zero.
5. Prepared crossing ledger before every provider call; private /
   `model: "local"` zero crossings; harness conversation never crosses; router
   executes no tools — all pinned by tests.
6. Independent QA verdict **SHIP** with no open P0/P1; any accepted P2/P3
   residuals are listed in the release note.
7. Wheel and sdist pass `twine check` and a clean-venv install smoke; metadata
   version and licence (`Apache-2.0`) match the tag.
8. A release note lists what shipped, verified numbers with dates and
   denominators, what is still not shipped, and known gaps. No claim beyond the
   evidence.

## Cutting a release

1. Update the version in `python/pyproject.toml` and any package
   `__version__`; confirm `README.md` and `python/README.md` status text matches
   reality.
2. Run the checks above; build the artifacts (`uv build`) and verify
   `twine check dist/*`.
3. Commit on the release branch and tag `vX.Y.Z`.
4. Publish the GitHub release with the verified wheel and sdist attached.
5. PyPI publish runs through the repository workflow once the trusted publisher
   is configured on PyPI for owner `Operivora`, repository `outfall`, workflow
   `release.yml`, environment `pypi`. Push the release tag to the public
   repository to trigger `release.yml`. Until the publisher is configured,
   GitHub release assets are the install path.
6. Verify from a clean environment: install the published artifact and run
   `outfall --help`; record the result.

## Release notes

Release notes are the changelog: one note per version covering what shipped,
what is verified with its date, what is not shipped and what to watch. Keep the
claims ladder: shipped → in construction → direction. Never describe an
unmeasured device, an untuned model as personalized, or a single character ratio
as a savings figure.

## Rollback

- **Code:** move the release tag (or publish a patch from the previous good
  tag). If a release is wrong on PyPI, yank it and publish a fixed patch; the
  install URL/patch note goes in the release note.
- **Worker adapters (when shipped):** promotion is one-step reversible and
  rollback restores the previous adapter version; a candidate that does not beat
  base on held-out and own-moment tasks is not promoted.
- **State:** package upgrades must not delete local state (config, Knowledge
  Box, audit, crossing ledger, request log). Back up `~/.outfall/` before an
  upgrade.

## Current state

- **PyPI `outfall`** — has **0.3.0 only** (published 2026-12-15, not yanked).
  0.3.1 was never published to PyPI; 0.3.2 is not published yet.
- **0.3.1** — published via GitHub release assets (Apache-2.0); PyPI publish
  blocked on the trusted-publisher fix.
- **0.3.2** — hybrid boundary release on the v0.3.1 line; tested, QA SHIP
  (2,486 tests).
- **Later scope** — learning/training work, not released. Training is parked
  until a 24 GB+ GPU is available for the 35B base; the current 8 GB test box
  is for hybrid and small-model benchmarks only.
