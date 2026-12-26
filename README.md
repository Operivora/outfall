# outfall

**Own your intelligence and data. Use the frontier on your terms.**

> **Beta** — the foundation is shipped and tested; the hybrid proof is the current
> stage and minor breaking changes are expected before 1.0.

**Outfall lets a company own the model trained on its own operations.** A worker
model runs on the company's hardware or a host it controls. It answers and works
locally first, learns from the company's reviewed work through training shifts
the company schedules, and is the author and handler of everything that leaves.
When a task needs frontier-level capability, the worker borrows a frontier
specialist under company permissions — through a deterministic gate and a
prepared crossing ledger written before the call.

Outfall is **not** an agent runtime, a RAG/memory layer, a graph, a router, a
gateway, a firewall or a privacy filter. Those are components and neighbours.
The product is the owned, personal model for the company and the control plane
around it. It ships as a pure-Python library, a gateway for three wire surfaces,
a CLI, and a bundled dashboard (no Node toolchain, no build step).

> **Locked release: 0.3.1.** This repository's public release and Paper 1
> artifact is **v0.3.1** — tag `v0.3.1`, commit `e01327f` (2026-12-16),
> **1,131 hermetic tests**, **90 source files**, Apache-2.0. GitHub release
> `v0.3.1` carries the verified wheel and sdist; PyPI publish is pending the
> founder's trusted-publisher fix. Later 0.4.0/0.5.0-line work is on development
> branches and the uncommitted working tree: it is not a tagged/public release
> and is not claimed on this page. The stage order below is the founder-locked
> product plan (2026-12-21).

## Why

- **Everyone rents the same brain with a different prompt.** A prompt is a note
  taped to someone else's model; the model reflects nothing about the company.
- **Company expertise never enters the weights.** Processes, terminology,
  customers, corrections and decisions stay outside the model.
- **The compounding stays with the provider.** Every prompt and correction sent
  to a frontier model improves the provider's model; the company gets answers.
- **Companies still need the frontier for heavy work.** Sending everything to
  the frontier is the costly, exposed path; staying purely local is the limited
  path. Outfall gives both: the company's own model for volume and knowledge,
  frontier specialists for hard tasks.
- **Making the model yours should not make it worse.** Learning comes through
  reviewed work, held-out evaluation, a fixed scorecard and one-step rollback —
  not by shipping an unmeasured tune.

The outcome the company owns: a proprietary model asset, hybrid capability
without surrender, original data staying home, a compounding asset (training
shifts, reviewed lessons, corrections), a controlled outbound boundary with
evidence, no lock-in (model, harness, frontier swappable; context and receipts
exportable), and a reproducible architecture as a research contribution.

## Stages

The founder-locked order (2026-12-21): prove the hybrid model architecture, then
the Knowledge Box, then the learning mode for models, then fine tuning. The
earlier proposed 0.5.0 scope is superseded by this order; training is not the
first step.

| Stage | What it is | State |
|---|---|---|
| **0. Foundation** | Worker-first control plane, outbound gate, prepared crossing ledger, three wire surfaces, dashboard, training tooling prototype. | Shipped; locked published artifact **0.3.1**. |
| **1. Hybrid proof** | Company worker plus frontier specialist; worker-authored brief, outbound rule and record; prove the architecture on a real company workflow. | **Current.** |
| **2. Knowledge Box** | Company local memory in daily use: facts, procedures, episodes, packs; review, promote, rollback, forget; bounded retrieval. | Built on the 0.4.0 development branch; not in 0.3.1; company proof next. |
| **3. Learning mode** | Reviewed company work becomes durable local learning: lessons, procedures and practice scenes with provenance, evaluation and rollback. No weight change. | Next; not built. |
| **4. Fine tuning** | Rebuild the training pipeline first in this phase, then the owned worker adapter on owned hardware with evaluation, promotion and rollback. | Later; not built. |
| **5. Frontier Guard** | The controlled outbound environment: the frontier only ever sees a constructed, permitted artifact. | Later; not built. |
| **6. Model-to-model collaboration** | Worker and frontier specialists as roles under the worker's authorship and company permissions. | Direction; not built. |
| **7. Enterprise controls** | Multi-user keys, SSO, approvals, team budgets, hosted option. | Direction; only on founder decision. |

## The invariant

> **The worker authors every byte that leaves the machine.**

| | **Guide** | **Delegated** |
|---|---|---|
| Who works | the **worker**, using a teacher's procedure | a **frontier specialist** executes the hard task |
| What leaves | a goal-shaped envelope only (never the task) | the worker's **brief** — a task, not a conversation |
| Use it when | the worker needs a procedure | the work genuinely needs stronger reasoning |

- **Guide** has explicit entry points (`model: "guide"`, `?ask …`, `target:
  {mode: "ask"}`) plus bounded paths: a worker-emitted `ASK {...}` on a prose
  turn gets one recovery turn when a teacher is configured; a relay turn can
  auto-ask on a failed tool result when `teacher.autoAsk` is set
  (`"on-tool-error"`, off by default); and the router can offer its own
  `outfall_consult` tool on a local tool turn when a frontier is available.
- **Delegated** work crosses only as a thin handover the worker wrote. Empty,
  whole-task and over-4,000-character handovers are refused; a brief that
  depends on material carries a bounded slice (or gets one corrective turn). A
  specialist answer is never rewritten — optional `delegation.handback: true`
  gives the worker one short read-back under `**Worker's read**`.
- **Private and local-only are absolute.** `x-outfall-private: true`, the body
  marker `{"outfall": {"private": true}}`, or `privacy.defaultPrivate` means no
  sanitizer, teacher, provider, crossing or audit row. `model: "local"` (and the
  worker's model id) never crosses either — including on `DELEGATE`, `ASK`,
  failed-tool auto-ask, consult and tool turns.
- **The gate is the floor, not the feature.** The worker authors the outbound
  text; the deterministic four-stage gate (generalise machine context → redact
  credential shapes → rescan → block critical) runs regardless of what it
  wrote, and a prepared crossing record with the exact sanitized payload is
  written before every provider call. An unwritable ledger blocks the crossing.
  Full detail: [`docs/WORKER-MODES.md`](docs/WORKER-MODES.md).

## How it fits together

```
company work / users / existing harnesses
        │  one base URL (OpenAI Chat, OpenAI Responses, Anthropic Messages)
        ▼
Outfall control plane  ── auth ── routes ── events ── dashboard
        │
        ├─► worker model (company hardware or controlled host)
        │       ├─ answers and works locally          ← common case; nothing leaves
        │       ├─ needs a procedure        → guide: borrow a procedure, apply locally
        │       └─ needs frontier-level work → worker authors the brief
        │                                        → deterministic gate
        │                                        → prepared crossing ledger
        │                                        → frontier specialist (brief only)
        │                                        → result applied on company systems
        └─► everything else stays local: private work, local-only turns,
            harness conversations and tool turns
```

Outfall owns the privacy gate, routing decision, guard behaviour and crossing
record. **The calling harness owns the agent loop, sessions and tool execution.**
Model text is inert here: the router relays structured `tool_calls` and never
executes a tool. A private turn or `model: "local"` turn never crosses,
including on tool turns; a remote tools target is a 400.

## What is shipped in 0.3.1 (verified)

Verified at the locked `v0.3.1` artifact (`e01327f`, 2026-12-16); code and
[`docs/STATUS.md`](docs/STATUS.md) win on fact:

- **Suite and packaging:** 1,131 hermetic tests passing, `ruff` and
  `mypy --strict` clean on 90 source files; wheel and sdist install; metadata
  Apache-2.0; pure Python (`requires-python >= 3.12`).
- **Worker-first control plane:** Guide and Delegated modes; handover guard and
  optional handback; three wire surfaces with tool relay; private and
  `model: "local"` never cross.
- **Deterministic gate and ledger:** generalise → redact → rescan → block;
  prepared crossing record before every provider call, with an unwritable ledger
  blocking the call; privacy corpus **0/23 leaks** and **0/25 over-redactions**,
  asserted at zero.
- **Guide path and tool turns:** user-invoked `model: "guide"`/`?ask`, worker
  `ASK` with bounded recovery, router-offered `outfall_consult` tool on a local
  tool turn, opt-in failed-tool auto-guide; tool turns relayed locally, no
  server-side executor; one gated plan borrow per stuck tool turn.
- **Measured cloud worker:** `Qwen4-35B-A3B-FP8` on one 80 GB GPU host with
  vLLM, 262,144 served context: `six_tool_call%` **87.5** (n=32),
  `structured_call%` 100 (n=44), `no_tool_needed%` 100 (n=24), `tool_absent%`
  100 (n=4), `overall%` 75.0 (n=96); **258,793 prompt tokens** answered in
  8.95 s with no OOM. A stock phi4-mini Q4_K_M baseline on a 16 GB codespace
  reached 37.5% six-tool — worker quality depends on the local model.
- **Payload trace:** one synthetic delegated task kept **90.56%** of a
  4,574-character task local (432 characters crossed, 9.4%) — a single-run
  character ratio, not a savings claim.
- **Training tooling (prototype):** `outfall train` plan → dataset → train →
  eval → export from a source checkout; dataset validator; evaluator. No scored
  tuned adapter ships.

## What is not in 0.3.1 / not shipped yet

- **Knowledge Box** — built on the 0.4.0 development branch; **not in the 0.3.1
  artifact**; company workflow proof is next.
- **A scored, tuned worker adapter**; a reliable end-to-end training pipeline
  (rebuilding it is the first milestone of the fine-tuning phase, after hybrid
  proof, Knowledge Box and learning mode); training shifts as a scheduled,
  evaluated product cycle; learning mode for models (next phase).
- **Frontier Guard** as a built mechanism; **model-to-model collaboration**
  beyond Guide and Delegation.
- **Multi-user keys, SSO, approvals, team budgets, hosted multi-tenant service.**
- **MCP, vision and file inputs** (the worker is text-only today).
- **No cost, revenue, adoption or savings claim**, and no “the model learns your
  business” claim.

## Install

**Locked release: 0.3.1** (Apache-2.0; 0.3.0 is yanked). GitHub release
`v0.3.1` carries the verified wheel and sdist assets; until 0.3.1 is published
to PyPI, install the release wheel directly:

```bash
pip install https://github.com/Operivora/outfall/releases/download/v0.3.1/outfall-0.3.1-py3-none-any.whl
```

From a checkout of the tag:

```bash
git clone https://github.com/Operivora/outfall.git
cd outfall
git checkout v0.3.1
cd python
uv sync                      # or: pip install -e .
uv run outfall --help
uv run pytest -q             # 1,131 passed at v0.3.1, no network needed
```

Once 0.3.1 is live on PyPI:

```bash
uv tool install outfall      # or: pipx install outfall / pip install outfall
outfall --help
```

## 60-second quickstart

```bash
outfall init                 # set up a local worker (Ollama if present, or --llama-cpp)
outfall serve --port 8787 --api-key sk-local   # gateway + dashboard
outfall chat "summarise this in one sentence: the deploy failed after the tests passed"
```

`outfall init` proves the worker and writes `outfall.config.json` beside you.
`outfall serve` starts the API and dashboard on `127.0.0.1:8787`. Point any
harness at the base URL — Pi is not required:

```bash
# OpenAI Chat / Responses-compatible clients and SDKs
# base_url = http://127.0.0.1:8787/v1   api_key = <gateway token>   model = router
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
export OPENAI_API_KEY=sk-local

# Anthropic Messages-compatible clients (Claude Code, Anthropic SDKs)
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
export ANTHROPIC_API_KEY=sk-local
# model = router
```

The exact honoured fields are at `GET /v1/capabilities`; per-harness recipes
and certification status are in
[`docs/HARNESS-INTEGRATION.md`](docs/HARNESS-INTEGRATION.md) and
[`docs/HARNESS-ARCHITECTURE.md`](docs/HARNESS-ARCHITECTURE.md).

## Gateway — OpenAI + Anthropic compatible

| Endpoint | Protocol | Notes |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI Chat | SSE; tools relayed to the local worker |
| `POST /v1/responses` | OpenAI Responses (stateless) | SSE; Codex-style clients; function/custom tools |
| `POST /v1/messages` | Anthropic Messages | SSE; `tool_use` / `tool_result` |
| `POST /v1/messages/count_tokens` | Anthropic | advisory estimate |
| `GET /v1/models` | OpenAI / Anthropic shapes | includes `router`, `local`, `guide` and configured providers |
| `GET /v1/capabilities` | JSON | the exact harness field contract |
| `GET /health`, `GET /healthz` | plain | liveness |

Auth is `Authorization: Bearer <token>` or `x-api-key`; `--api-key` is full
scope. Query-string tokens are not an API auth method — the dashboard reads
`?token=` once, moves it to a header and strips it from the URL.

### Choosing a route with `model`

| `model` | Behaviour |
|---|---|
| `router` (default / empty) | Worker first; a prose turn may delegate via the worker-authored brief. Tool turns stay local. |
| `local` or the worker's model id | Worker only: never delegates or calls a teacher; a dead end returns a normal 200 completion + `fallback`, never a crossing or 500. |
| `guide` (alias `ask`) | Teacher path: local knowledge cache first, then one frontier procedure with an `ask` ledger row. Private requests get **400** before SSE. |
| anything else | Worker first (auto resolution). |

**Private mode** wins over every teacher/remote path. Send
`x-outfall-private: true` (or `{"outfall": {"private": true}}`) and nothing
crosses. Unsupported request fields are rejected with a 400 naming the field
rather than silently dropped.

## Worker engines and configuration

Outfall's managed engine order is **vLLM first** (`local.provider: "openai"`,
servers / cloud GPU boxes) and **llama.cpp second** (`local.provider:
"completions"`, laptops / local machines). Ollama remains `outfall init`'s
zero-install compatibility host. A worker host is a trust boundary: a rented GPU
box is "a host you control", not a laptop; use synthetic/approved data, keep
auth on, and stop/delete the host when done. See
[`docs/MODEL-RUNNERS.md`](docs/MODEL-RUNNERS.md).

`outfall.config.json` (gitignored) is searched in the working directory, then
`~/.outfall/config.json` or `.outfallrc`, or pass `--config <path>`. A full
shape (providers, delegation targets/fallbacks, privacy, logging) is in
[`outfall.config.example.json`](outfall.config.example.json):

```jsonc
"local": {
  "provider": "openai",              // or "completions" for llama.cpp
  "modelPath": "qwen4-35b-a3b",
  "nCtx": 262144,
  "baseUrl": "https://<worker-host>/v1",
  "apiKey": "<vLLM or tunnel token>"
},
"providers": [
  {
    "type": "openai-compat",         // or "anthropic"
    "name": "deepseek",
    "apiKey": "sk-...",
    "baseUrl": "https://api.deepseek.com/v1",
    "models": ["deepseek-chat"],
    "defaultModel": "deepseek-chat",
    "enabled": true
  }
],
"delegation": {
  "targets": [],
  "fallback": [{ "provider": "deepseek", "model": "deepseek-chat" }],
  "defaults": { "maxIterations": 3, "timeoutSec": 120 }
},
"privacy": {
  "enabled": true,
  "mode": "redact",
  "blockOnCritical": true,
  "auditLogPath": "~/.outfall/audit.jsonl"
}
```

Provider keys are masked in responses and never printed by the CLI; keep real
keys out of git. Provider accounts, fallback chains, style directives, request
logging and the shadow decision log are described in
[`docs/STATUS.md`](docs/STATUS.md) and [`docs/MODEL-RUNNERS.md`](docs/MODEL-RUNNERS.md).

## CLI and dashboard

```bash
outfall init                         # set up and prove a worker
outfall serve --port 8787 --api-key sk-local   # gateway + dashboard
outfall chat "write a haiku about databases"   # one-shot or interactive REPL
outfall status                       # worker / remotes / privacy / quotas / cost
outfall connect pi                   # merge provider block into pi's models.json (optional)
outfall crossings                    # prepared + result crossing ledger
outfall audit --limit 20 --outcome blocked     # privacy audit tail
outfall usage                        # per-provider spend + 14-day trend
outfall config --json                # merged config, secrets redacted
outfall validate                     # config diagnostics
outfall kill                         # stop serve instances (TERM → KILL)
```

`outfall serve` serves the dashboard at `/dashboard` — a plain vanilla
HTML/CSS/JS SPA under `python/src/outfall/gateway/site/` with no build step.
Views cover status and request diagram, chat, models, runtimes, worker control,
provider keys, live events, usage, privacy audit, crossings, shadow decisions,
the Connect-a-harness panel and config. Configure `serve --read-only` to lock
control-plane writes; danger actions need explicit confirmation.

## Demo

For a five-minute, no-key, no-download walkthrough, run the offline scripted
demo. The worker and frontier replies are scripted; the gateway, router, privacy
gate, vault, audit log, crossing ledger and dashboard are the real
implementation.

```bash
cd python
uv run python tools/demo_offline.py
```

Paste a prompt containing a path or email (for example
`Refactor /home/you/project/auth.py and email alice@corp.com`) in the dashboard
Chat. The terminal prints the exact outbound brief (`[file]`, `[email]`) while
the answer restores the original values locally. For the real local/model demo
(llama.cpp or Ollama), follow [`docs/DEMO.md`](docs/DEMO.md).

## Scope and non-goals

- **Not an agent loop.** Outfall does not execute tools. The harness owns the
  loop, sessions and tool execution; Outfall relays tool definitions and calls
  to and from the **local** worker. Tool turns never take the remote path. On
  tool turns, `model: "local"` disables even the plan-borrowing path; a remote
  tool target is a 400.
- **Not a hosted service or multi-tenant product.** State (quota, audit,
  crossing ledger, request log, decision log) is single-process, file-based;
  there is no SSO, approval flow or fleet management.
- **Not vision or file-input capable yet.** The worker is text-only; image,
  audio and file inputs are refused rather than silently dropped. MCP is
  planned, not built.
- **No price or "100% local" guarantee.** The kept-fraction figure is a
  character ratio from a run, not a savings claim. A rented worker host is a
  trust boundary: "a host you control", not a laptop.
- **Not a privacy filter or a router.** Those are components beneath the
  product — the owned model and its control plane.

## Development

```bash
cd python
uv run pytest -q                    # hermetic tests (no network/daemon/GitHub)
uv run ruff check src tests tools   # lint
uv run mypy src                     # strict types
uv sync --frozen && uv build        # wheel + sdist
uvx twine check dist/*
```

The product is **pure Python** (`requires-python >= 3.12`): FastAPI + uvicorn,
pydantic, asyncio, httpx. There is no bundler, no Node toolchain and no generated
frontend; the dashboard is static assets under
`python/src/outfall/gateway/site/`. The package source lives in
`python/src/outfall/`; hermetic tests in `python/tests/`; tooling/evaluation
helpers in `python/tools/`. The marketing site is a separate Next.js repository,
deliberately not in this tree.

## Documentation

This README describes the locked `0.3.1` release and the founder-locked product
plan. Canonical positioning/product/roadmap files are founder-owned local
workspace docs; the public expressions are
[`docs/WHAT-IS-OUTFALL.md`](docs/WHAT-IS-OUTFALL.md) and
[`docs/STATUS.md`](docs/STATUS.md). Everything else is indexed in
[`docs/README.md`](docs/README.md). Start with:

- [`docs/WHAT-IS-OUTFALL.md`](docs/WHAT-IS-OUTFALL.md) — the product in plain language and its stages
- [`docs/STATUS.md`](docs/STATUS.md) — dated engineering snapshot: what works, what is measured, what is next
- [`docs/WORKER-MODES.md`](docs/WORKER-MODES.md) — Guide/Delegated modes and the authorship invariant
- [`docs/ARCHITECTURE-LENS.md`](docs/ARCHITECTURE-LENS.md) — ownership thesis and decision rules
- [`docs/HARNESS-INTEGRATION.md`](docs/HARNESS-INTEGRATION.md) — the contract a harness codes against
- [`docs/WORKER-CONTRACT.md`](docs/WORKER-CONTRACT.md) — worker wire format and measurements
- [`docs/MODEL-RUNNERS.md`](docs/MODEL-RUNNERS.md) — vLLM vs llama.cpp worker engines
- [`docs/DEMO.md`](docs/DEMO.md) — run the demo; what real runs proved
- [`docs/RELATED-WORK.md`](docs/RELATED-WORK.md) — prior local–cloud collaboration (Minions, RouteLLM, PAPILLON) and how Outfall differs

## License

Apache-2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). The 0.3.0 release
was MIT and is yanked.
