# Security policy

## Reporting a vulnerability

Please report suspected security vulnerabilities **privately** through GitHub's
private vulnerability reporting: open the repository's **Security** tab and
choose **Report a vulnerability**. Do not open a public issue for a security
problem.

Include, as far as you can:

- what you tested (version/commit, branch, configuration);
- the affected surface (gateway endpoint, CLI, dashboard, privacy gate, crossing
  ledger, Knowledge Box, worker/training path);
- reproduction steps or a proof of concept, and the observed vs expected
  behaviour;
- whether any real credentials or private data were exposed; redact secrets.

There is no bug bounty programme today. There is no dedicated security email
published; if GitHub private reporting is unavailable to you, open a minimal
public issue asking for a private channel **without including exploit details or
sensitive data**.

## Scope

In scope: the Outfall package in this repository — gateway and wire surfaces,
CLI, dashboard, privacy gate and sanitizer, crossing ledger and audit, request
path and routing, Knowledge Box, worker/training tooling, packaging.

Out of scope for this repository: the separate marketing site repository
(`outfall-site`), third-party model providers and their services, and your own
harness or client software.

## Supported versions

- `0.4.0` — built and QA SHIP on branch `release/0.4.0`; founder owns the
  tag/release. Security fixes land here first.
- `0.3.1` — current published release (GitHub release assets; Apache-2.0).
- `0.3.0` is yanked; do not deploy it.

## What we do with a report

We will acknowledge the report privately as soon as practical, investigate in a
private channel, and coordinate a fix and a disclosure timeline with you. Fixed
P0/P1 issues require a regression test before anything else proceeds. We do not
promise a fixed response time or a bounty.

## Known limits (not vulnerabilities)

- The deterministic gate catches patterns, not semantics; the security story is
  the whole system (worker authorship, private/local absolute, prepared ledger,
  audit) — see [`docs/SECURITY-AND-TRUST.md`](docs/SECURITY-AND-TRUST.md).
- A rented worker host is a trust boundary; a host you do not control is not a
  laptop.
- The product is single-operator, file-state, no multi-user/SSO/hosted service
  yet.
