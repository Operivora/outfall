# Security and trust

What Outfall protects, how the outbound boundary works, and what it does not
claim. For the product story see [`WHAT-IS-OUTFALL.md`](WHAT-IS-OUTFALL.md).
To report a vulnerability, follow [`../SECURITY.md`](../SECURITY.md).

## The boundary in one paragraph

A worker model runs on company hardware or a controlled host and answers and
works locally first. When a task needs frontier capability, **only a
worker-authored brief crosses** — never the harness conversation, never the
original document. Before the provider call, a deterministic gate (generalise
machine context → redact credential-shaped values → rescan → block critical
findings) runs, and the exact sanitized payload, provider and reason are written
to a prepared crossing ledger. An unwritable ledger blocks the call. Private and
`model: "local"` turns never cross at all.

## What is enforced and pinned by tests

| Property | Behaviour | Where pinned |
|---|---|---|
| Deterministic gate on every outbound payload | generalise → redact → rescan → block critical; no model involved | `python/tests/privacy_corpus_test.py`, `python/tests/crossing_test.py` |
| Prepared crossing ledger before every provider call | exact payload + provider + reason written first; unwritable ledger blocks the call | `python/tests/crossing_test.py` |
| Worker authorship | empty, whole-task and over-4,000-character handovers refused; material-dependent briefs repaired or refused | `python/tests/handover_test.py`, `python/tests/brief_test.py` |
| Private / local-only is absolute | no sanitizer, teacher, provider, crossing or audit row; `guide` on private is 400 before SSE | `python/tests/handover_test.py`, `python/tests/ask_test.py`, `python/tests/consult_tool_test.py`, `python/tests/harness_surface_test.py` |
| Model text is inert | no tool executor, registry, allow-list or text protocol; the router relays structured calls only; remote tools target is 400 | `python/tests/harness_surface_test.py` |
| Harness conversation never crosses | a tool turn sends the harness conversation nowhere; only a worker-authored plan brief may be borrowed by a stuck worker (disabled for private/local) | `python/tests/tool_plan_test.py`, `python/tests/tool_plan_decision_test.py` |
| Local state is owner-only | config, quota, audit, crossing ledger, request log, Knowledge Box files written `0600` under `0700` dirs | `python/tests/knowledge_box_test.py`, `python/tests/knowledge_test.py` |
| Secrets are not echoed | provider keys masked in API responses and `outfall config`; auth via header, never query-string tokens for API calls | `python/tests/dashboard_test.py`, `python/tests/gateway_test.py` |
| Knowledge Box separation | private, `model: "local"` and raw crossing payloads never become lessons; critical hits drop candidates; promoted-only retrieval never enters outbound payloads | `python/tests/knowledge_box_test.py`, `python/tests/knowledge_test.py` |

Measured baseline (2026-12-16 snapshot): privacy corpus **0/23 leaks** and
**0/25 over-redactions**, both asserted at zero. A pattern change that hides
more context or starts mangling prose fails the suite.

## What Outfall does not claim

- **Not leak-proof, not "zero data leaves", not "cannot leak".** A deterministic
  gate catches patterns, not semantics. The guarantee is the system: worker
  authorship, private/local rules, company permissions, prepared ledger and
  audit record.
- **Not a legal shield.** Outbound custody is a communication role; the company
  remains the principal and carries legal responsibility.
- **No compliance certification.** No SOC 2, ISO 27001, HIPAA or similar
  certification or audit report is claimed.
- **A rented worker host is a trust boundary.** A cloud GPU host is "a host
  you control", not a laptop: use approved/synthetic data, keep auth on, and
  stop/delete the host when done.
- **Not multi-tenant.** State is single-process and file-based; there are no
  multi-user keys, SSO, approval workflows or per-team budgets yet.
- **No bounty or SLA.** See [`../SECURITY.md`](../SECURITY.md) for the disclosure
  process.

## Threat model and review trail

The architecture-level threat model is kept with the team's local working notes
(outside the public repo); the public decision rules are in
[`ARCHITECTURE-LENS.md`](ARCHITECTURE-LENS.md), and the mechanism is in
[`WORKER-MODES.md`](WORKER-MODES.md) and
[`HARNESS-INTEGRATION.md`](HARNESS-INTEGRATION.md).

## How to verify in your own environment

```bash
cd python
uv run pytest -q                     # hermetic suite: no network, no daemon, no GitHub
uv run outfall serve --port 8787 --api-key <token> --read-only
uv run outfall crossings             # prepared + result ledger rows
uv run outfall audit --limit 20      # gate outcomes
```

Point a request with a planted marker at the gateway and confirm the marker
never appears in the outbound payload; mark the request private and confirm
zero crossings and zero audit rows are created.
