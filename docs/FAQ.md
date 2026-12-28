# FAQ and glossary

Plain answers about Outfall, its boundaries, and what is verified today. The
product in plain language is [`WHAT-IS-OUTFALL.md`](WHAT-IS-OUTFALL.md); the
code and tests win.

## FAQ

**What is Outfall?**

Outfall lets a company own the model trained on its own operations. A worker
model runs on company hardware or a controlled host, answers and works locally
first, learns from reviewed company work through training shifts the company
schedules, and is the author and handler of everything that leaves. When a task
needs frontier-level capability, the worker borrows a frontier specialist
through a deterministic gate and a prepared crossing ledger written before the
call.

**Is Outfall an agent, a router, a gateway, a RAG layer or a privacy filter?**

No — those are components or neighbours. Outfall ships as a pure-Python library,
an OpenAI/Anthropic-compatible gateway, a CLI and a dashboard, but the product
is the owned company model and the control plane around it. The outbound gate
and ledger are its foundation, not its headline.

**Does Outfall execute tools?**

No. The harness driving Outfall owns the agent loop, sessions and tool
execution. Outfall relays tool definitions and structured `tool_calls` to and
from the local worker and executes none. A remote tools target is a `400`.

**What happens when the worker cannot do the work?**

The worker either answers directly, asks a teacher for a procedure (Guide), or
writes a self-contained brief (`DELEGATE <brief>`) that the deterministic gate
and prepared crossing ledger carry to a frontier specialist (Delegation). Empty,
whole-task, oversized and material-dependent briefs are refused or repaired.

**What does "private" mean?**

A request marked private (`x-outfall-private: true`, or body marker
`{"outfall": {"private": true}}`, or `privacy.defaultPrivate`), or a turn using
`model: "local"`, never crosses: no sanitizer, teacher, provider, crossing or
audit row — even when the worker fails, emits `DELEGATE`/`ASK`, or a tool turn
fails.

**Is the model already trained on my company's work?**

No. Training tooling exists (`outfall train`: plan → dataset → train → eval →
export), the Qwen4 dataset validated 1,050/1,050 rows, and own-GPU adapter work
is the current stage — but no scored tuned adapter ships yet. Today's worker
quality is the stock model you run; the measured cloud worker
(`Qwen4-35B-A3B-FP8`, one 80 GB GPU host, vLLM) scored `six_tool_call%` 87.5
(n=32, bar ≥ 80). Final 0.3.2 results (2026-12-27): 50-task hybrid
(Granite-4.2-3B worker + SubQ) **40/50 usable (80%)** with 0 frontier failures;
50-task rubric benchmark — Qwen3.5-4B **44/50 usable, 30/50 rubric pass**
(211/265 checks), Granite-4.2-3B **40/50 usable, 31/50 pass** (196/265),
Granite-4.0-1B 33/50 usable, 17/50 pass (145/265); frontier answers pass
84–94% of checks vs 82–90% local. Do not treat a stock model as personalized.

**What hardware does the worker need?**

The company chooses a tier. The measured 35B tier is one 80 GB GPU host with
vLLM and a 262,144-token served context. Smaller models (0.5B–7B) run through
llama.cpp/Ollama on smaller GPUs, workstations and Mac Minis. A rented or
on-prem host the company controls is also a valid worker host. Outfall does not
claim a 35B model runs on a laptop; 24 GB is the 4-bit QLoRA floor for the 35B
base, and the measured FP8 serving tier is 80 GB.

**Can I keep the frontier out entirely?**

Yes. With no providers configured, the worker handles everything: the prompt
drops the delegation paragraph, and a dead end returns a normal 200 completion
plus a `fallback` event rather than an error. Private turns are always
local-only.

**What exactly leaves when a task is delegated?**

The worker's brief — a self-contained task description — plus, if the brief
depends on material, a bounded slice attached by the router, after the
deterministic gate generalises machine context, redacts credential-shaped
values, rescans and blocks on critical findings. The exact payload, provider
and reason are written to the prepared crossing ledger before the call; an
unwritable ledger blocks the call. The harness conversation never crosses, and
retrieved Knowledge Box content never enters an outbound payload.

**Is the gate leak-proof?**

No, and the docs do not claim it. A deterministic gate catches patterns, not
semantics. The guarantee is the system: worker authorship, private/local rules,
company permissions, the prepared crossing ledger and the audit record. See
[`SECURITY-AND-TRUST.md`](SECURITY-AND-TRUST.md).

**Can I use my existing harness?**

Any OpenAI Chat, OpenAI Responses or Anthropic Messages compatible client can
point at Outfall's base URL with no fork; the exact honoured fields are at
`GET /v1/capabilities`. Pi is an optional reference client
(`outfall connect pi`), not a requirement. Other harnesses stay "Recipe" until
a recorded live certification run exists.

**What about multi-user, SSO, approvals and hosted service?**

Not built. Outfall is a single-operator, single-process, file-state install
today. Multi-user keys, SSO, approval workflows, per-team budgets and a hosted
multi-tenant service are later stages and are not built today.

**What are the stages?**

Foundation (shipped, 0.3.1) → Hybrid (current; 0.3.2 hybrid boundary release,
QA SHIP) → Frontier Guard (next; not built) → Model-to-model collaboration
(direction). Phase 4
enterprise controls are not started. See the stages section of
[`WHAT-IS-OUTFALL.md`](WHAT-IS-OUTFALL.md).

**What is the licence and release status?**

Apache-2.0. `0.3.1` is the published release via GitHub release assets
(wheel + sdist); PyPI publishing is pending. **`0.3.2`** (hybrid boundary
release on the v0.3.1 line) is the tested 0.3.2 release at 2,486 tests.

**Can I claim cost savings or that everything stays local?**

Do not. A single-run character ratio (e.g. 90.56 % of one 4,574-character task
kept local) is a ratio from one task, not a savings claim. No cost, revenue,
adoption or customer claim is verified.

## Glossary

| Term | Meaning |
|---|---|
| **Worker** | The company's language model on local or controlled hardware; receives the first attempt on every request. Multiple worker tiers and models are supported. |
| **Company model** | The worker together with its trained adapters, Knowledge Box, rules and receipts. The owned asset; exportable. |
| **Training shift** | A company-scheduled cycle: reviewed company work → practice scenes → tune → evaluate on held-out and own-moment tasks → promote or roll back. Later scope; not shipped. |
| **Knowledge Box** | Local, human-inspectable memory (facts/profile, procedures, episodes, document packs) with provenance, review/promotion, rollback and forget. |
| **Guide** | The worker asks a teacher (a frontier model) for a procedure only, then applies it locally. The frontier never sees the task material. |
| **Delegation** | The worker writes a self-contained brief; a frontier specialist executes the hard task; the result is applied locally. |
| **Handback** | Optional `delegation.handback: true`: the worker gets one short turn to read the specialist's answer back under `**Worker's read**`. |
| **Outbound custody** | The worker authors and handles every byte that leaves. A communication role — the company is principal and legally responsible. |
| **Deterministic gate** | No model in the loop: generalise machine context → redact credential-shaped values → rescan → block critical findings. The floor beneath worker authorship. |
| **Prepared crossing ledger** | The exact sanitized payload, provider and reason written before the provider call; an unwritable ledger blocks the call. |
| **Crossing** | A provider (or teacher) call whose payload was prepared and recorded. `outfall crossings` and `/api/crossings` show them. |
| **Private / local-only** | A private request or `model: "local"` turn: zero crossings, even on failure. |
| **Brief** | The worker-authored description that crosses on a delegated turn; a task, not a conversation. |
| **Base URL** | The one integration surface: OpenAI Chat, OpenAI Responses and Anthropic Messages compatible endpoints on the same gateway. |
| **Harness** | The external client/agent that drives the model and owns the loop, sessions and tool execution. |
| **Frontier Guard** | Planned controlled outbound environment: the frontier only ever sees a constructed, permitted artifact. Working name; not built. |
| **Model-to-model collaboration** | Planned role-based interface for owned worker and frontier specialists under worker authorship and company permissions. Guide/Delegation are shipped seeds. |
| **Own-moment task** | A task drawn from the company's own work used to evaluate a tuned adapter, alongside held-out tasks. Definition and method are pending Phase 1. |
