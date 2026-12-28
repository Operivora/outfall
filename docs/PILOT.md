# Enterprise pilot — one page

**What it is.** A first, bounded pilot of Outfall's hybrid mode: a worker model
you run on your own hardware or a host you control handles a real company task
locally, borrows a frontier specialist only if the task needs it, and produces a
receipt for everything that left. One task, one operator, approved data.

**What you are testing.** Whether a company-owned worker plus a gated frontier
specialist can do real work with evidence: what stayed local, what crossed, the
exact brief, the ledger receipt and the result quality.

## What is verified today (2026-12-27)

- Worker-first gateway for OpenAI Chat, OpenAI Responses and Anthropic Messages;
  any compatible harness points at one base URL.
- Deterministic gate (generalise → redact → rescan → block) and a prepared
  crossing ledger written before every provider call; an unwritable ledger
  blocks the call. Privacy corpus 0/23 leaks, 0/25 over-redactions.
- Private and `model: "local"` turns never cross; the harness conversation never
  crosses; the router never executes tools.
- Local Knowledge Box (facts, procedures, episodes, packs) with review, rollback,
  forget and bounded cited retrieval; promoted-only, never enters outbound
  payloads.
- `outfall train` pipeline from a source checkout and a validated 1,050-row
  Qwen4 dataset; **no scored tuned adapter ships yet**.
- **Final hybrid proof (2026-12-27, 50 daily+complex tasks, Granite-4.2-3B Q4
  worker + SubQ frontier): 40/50 usable (80.0%)** — 10 local + 30 remote;
  daily 27/30 (90%), complex 13/20 (65%); 10 guard refusals; **0 frontier
  failures, 0 timeouts**.
- **Final response quality (50-task rubric benchmark, 3 workers × 50):**
  Qwen3.5-4B 44/50 usable, 30/50 rubric pass (211/265 checks); Granite-4.2-3B
  40/50 usable, 31/50 rubric pass (196/265 checks); Granite-4.0-1B 33/50
  usable, 17/50 rubric pass (145/265 checks); frontier answers pass 84–94% of
  checks vs 82–90% local; 0 frontier-no-usable. Session checks: 296 completed
  response texts scanned, 0 template-token hits; across the three full 50-task
  rubric runs, 59/59 prepared crossings recorded `maxOutputTokens: null`.
- Measured cloud worker (0.3.1 scorecard): `Qwen4-35B-A3B-FP8` on one 80 GB
  GPU host with vLLM, 262,144 served context, `six_tool_call%` 87.5 (n=32,
  bar ≥ 80).
- Suite: 2,486 passed, ruff and mypy strict clean (98 source files); release
  line 0.3.2 (hybrid boundary).

## What you need

| Item | Requirement |
|---|---|
| Worker hardware | Your choice of tier: an 80 GB GPU host for the measured 35B worker, or a smaller 0.5B–7B worker via llama.cpp/Ollama on a workstation/Mac Mini/small GPU. A controlled host is valid — it is a trust boundary, not a laptop. |
| Harness | Any OpenAI- or Anthropic-compatible client you already use; no fork. |
| Operator | One operator for the pilot (single-process, file-based state today). |
| Data | Approved, non-live data for the pilot task; synthetic where possible. |
| Frontier (optional) | Provider key(s) and opt-in budget caps/quotas (uncapped by default); with no providers the worker handles everything locally. |

## What happens to your data

- Private and `model: "local"` work stays local: zero crossings, zero audit rows.
- A delegated turn sends only the worker-authored brief (and a bounded slice if
  the brief depends on material) after the deterministic gate; the exact payload,
  provider and reason are recorded in the prepared crossing ledger before the
  call.
- The harness conversation never crosses. Retrieved Knowledge Box knowledge
  never enters an outbound payload.
- The worker host is a trust boundary: use approved/synthetic data there, keep
  auth on, stop/delete a rented host after the pilot.
- Everything is exportable: weights/adapters, Knowledge Box, rules, config,
  evaluation data and receipts.

## Pilot shape (proposed, 4 steps)

1. **Set up** the worker on your host, point one existing harness at the base
   URL, verify `GET /v1/capabilities` and `outfall status`.
2. **Baseline** one real task without the frontier (worker-only or private):
   confirm local handling and zero crossings.
3. **Run** the same task in hybrid mode: the worker authors a brief if needed;
   review the crossing ledger and audit row; apply the result locally.
4. **Report**: a case report with share handled locally (state character or
   token basis), frontier calls per task, task success, cost, latency, private/
   local turns with zero crossings, and 100% crossings with a ledger row.
   Character ratios are reported as ratios, never as savings percentages.

## What this pilot does not include

- Multi-user keys, SSO, approval committees, per-team budgets or a hosted
  multi-tenant service (later stages, not built).
- A scored tuned adapter or training shifts as a scheduled product cycle
  (later learning scope; training is parked until a 24 GB+ GPU is available —
  the current 8 GB test box cannot train the 35B base).
- Frontier Guard or model-to-model collaboration (not built).
- MCP, vision or file inputs (the worker is text-only).
- Any cost, revenue, adoption or savings claim; no customer name, revenue or
  savings may be attributed to this pilot without written permission.

## How to start

Open an issue or discussion on the public repository with the task class,
hardware tier and whether a frontier provider is available. A pilot is a real
company task on approved data with an independent review of the receipt — it is
not a demo.

Evidence for everything above is in the code and tests.
