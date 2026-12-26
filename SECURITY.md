# Security policy

Outfall is an open-source project. Please report suspected vulnerabilities
privately so they can be fixed before public disclosure.

## Reporting a vulnerability

Use GitHub's private vulnerability reporting: open the repository's **Security**
tab and choose **Report a vulnerability**. Do not open a public issue for a
security problem.

Include, as far as you can:

- what you tested (version/commit, branch, configuration);
- the affected surface (gateway endpoint, CLI, dashboard, privacy gate, crossing
  ledger, worker/training path, packaging);
- reproduction steps or a proof of concept, and the observed vs expected
  behaviour;
- whether any real credentials or private data were exposed; redact secrets.

There is no bug bounty programme and no dedicated security email. If GitHub
private reporting is unavailable to you, open a minimal public issue asking for
a private channel **without including exploit details or sensitive data**.

## Supported versions

- **0.3.1** — current published release (tag `v0.3.1`, GitHub release assets;
  Apache-2.0). Security fixes land on `main` and are released from here.
- **0.3.0** — yanked; do not deploy it.
- Development work on the 0.4.0/0.5.0 line is not tagged or published and has
  no support claim.

## Scope

In scope: the Outfall package in this repository — gateway and wire surfaces,
CLI, dashboard, deterministic privacy gate and sanitizer, crossing ledger and
audit, routing and request path, worker/training tooling, and packaging.

Out of scope: the separate marketing site repository (`outfall-site`),
third-party model providers and their services, and your own harness or client
software. A rented or shared worker host is a trust boundary, not a laptop.

## What we do with a report

We acknowledge the report privately as soon as practical, investigate in a
private channel, and coordinate a fix and a disclosure timeline with you. Fixed
critical/high issues require a regression test before anything else proceeds.
We do not promise a fixed response time or a bounty.

## Known limits (not vulnerabilities)

- The deterministic gate catches patterns, not semantics; the security story is
  the whole system (worker authorship, private/local absolute, prepared ledger,
  audit) — see [`docs/WORKER-MODES.md`](docs/WORKER-MODES.md) and
  [`docs/ARCHITECTURE-LENS.md`](docs/ARCHITECTURE-LENS.md).
- A rented worker host is a trust boundary; "a host you control", not a laptop.
- 0.3.1 is single-operator, file-based state, with no multi-user/SSO/hosted
  service; the worker is text-only and MCP is not built.
