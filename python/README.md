# outfall

**Own your intelligence and data. Use the frontier on your terms.**

**Outfall lets a company own the model trained on its own operations.** A worker
model runs on the company's hardware or a host it controls. It answers and works
locally first, learns from the company's reviewed work through training shifts
the company schedules, and is the author and handler of everything that leaves.
When a task needs frontier-level capability, the worker borrows a frontier
specialist under company permissions — through a deterministic gate and a
prepared crossing ledger written before the call.

> **The invariant:** the worker authors every byte that leaves, and every
> crossing is recorded *before* it happens. "What left this machine" is an audit
> trail, not a promise.

## Why

Every company using AI today rents the same brain with a different prompt. Its
processes, terminology, corrections and judgment never enter the weights, and
the compounding stays with the provider. Sending everything to the frontier is
expensive and exposed; staying local is limited. Outfall gives the company its
own model for volume and knowledge, and frontier specialists for hard work —
with original data staying home.

```text
                     ┌────────── company hardware / controlled host ──────────┐
 request ──► worker ─┤ answers and works locally                              │
                     │ reviewed work ──► training shift ──► owned model      │
                     │ needs a procedure? ──► guide (applied locally)         │
                     │ needs frontier work? ──► DELEGATE (the brief crosses) │
                     └───────────────────────┬────────────────────────────────┘
                                             │  deterministic gate → prepared ledger
                                             ▼
                                 frontier specialist (brief only)
```

## Install

`0.3.1` is the locked published release and the Paper 1 artifact (GitHub
release `v0.3.1`, tag `v0.3.1`, commit `e01327f`; Apache-2.0). Until it is
published to PyPI (trusted-publisher fix pending), install the release wheel
directly:

```bash
pip install https://github.com/Operivora/outfall/releases/download/v0.3.1/outfall-0.3.1-py3-none-any.whl
```

From a checkout of the current tree:

```bash
cd python
uv sync                      # or: pip install -e .
uv run outfall --help
```

Once 0.3.1 is live on PyPI:

```bash
uv tool install outfall      # or: pipx install outfall / pip install outfall
```

The artefact is a wheel, so every installer gets identical code.

## 60-second quickstart

```bash
outfall init            # a worker: Ollama if present, or `--llama-cpp` to fetch one
outfall                 # start the gateway, print the token and dashboard URL
```

Run both in the same directory: `init` writes `outfall.config.json` beside you
and `outfall` reads it from there.

Then either talk to it directly:

```bash
outfall chat "summarise this in one sentence: the deploy failed after the tests passed"
```

…or hand it to a harness you already use (any OpenAI- or Anthropic-compatible
client works):

```bash
outfall connect pi                  # writes pi's provider block, owner-only
pi --provider outfall --model router "design an exactly-once settlement ledger"
```

`model: router` is the default: the worker tries first and borrows frontier
capability when it must. `model: local` forces the worker and never leaves the
machine — even when the worker emits `DELEGATE`, `ASK`, or a tool turn fails
with `teacher.autoAsk` set. `model: guide` consults a frontier teacher for a
procedure, and the worker applies it locally.

## What you get

| | |
|---|---|
| **Company-owned worker** | vLLM on a GPU server (`local.provider: "openai"`) or llama.cpp on a laptop (`completions`); Ollama stays the zero-install `outfall init` host; the worker model is swappable |
| **Two shipped modes** | *guide* — the worker borrows instruction and does the work; *delegate* — the worker writes the brief and a frontier specialist executes it |
| **Deterministic gate** | generalise paths/hosts/repos → redact credentials → rescan → block. No model involved, so untrusted text cannot influence what is forwarded |
| **Crossing ledger** | the exact payload is written *before* the provider call; an unwritable record blocks the call (`outfall crossings`, `GET /api/crossings`) |
| **Audit log** | every gate outcome, JSONL, `outfall audit` |
| **Knowledge Box** | built on the 0.4.0 development branch; **not in the 0.3.1 artifact** — local memory (facts, procedures, episodes, packs) with review, rollback, forget and bounded cited retrieval |
| **Training tooling** | `outfall train`: plan → dataset → train → eval → export from a source checkout; no scored tuned adapter shipped yet |
| **Dashboard** | status, events, crossings, decisions, knowledge, config at `/dashboard` |

## What it deliberately is **not**

- **Not an agent loop.** Tool calling belongs to your harness. Outfall
  **relays** tool definitions and tool calls to and from the local worker; it
  never executes one, and the harness conversation never crosses. A stuck worker
  may borrow a plan with a brief it wrote (`model: local` disables that).
- **Not a RAG layer, router, gateway, firewall or privacy filter.** Those are
  components or neighbours; the product is the owned model and its control
  plane.
- **Not a hosted multi-tenant service.** Single operator, single process,
  file-based state; no SSO, multi-user keys or per-team budgets yet.
- **Not a promise a filter cannot keep.** The guarantee is the system: worker
  authorship, private/local rules, permissions, deterministic gate and record.

## Status

**Release lock:** `0.3.1` is the locked published release and Paper 1 artifact
(GitHub release `v0.3.1`, tag `v0.3.1`, commit `e01327f`, 2026-12-16;
**1,131 hermetic tests**, **90 source files**, Apache-2.0, pure Python,
`requires-python >= 3.12`, ruff + mypy strict clean). Later 0.4.0/0.5.0-line
work is on development branches and the uncommitted working tree; it is not a
tagged/public release and is not claimed here.

Verified end to end with pi: local answers, gated delegation (one recorded run
on one synthetic task kept 90.56 % of a 4,574-character dossier local, 432
characters crossed — a character ratio, not a savings claim), worker-borrowed
instructions on a failed tool, and a crossing ledger written before every call.
Measured cloud worker: `Qwen4-35B-A3B-FP8` on one H100 80 GB with vLLM,
262,144 served context, `six_tool_call%` 87.5 (n=32, bar ≥ 80).

The worker fine-tune is in construction, not shipped: today's quality is
whatever worker model you point it at. The founder-locked stage order is:
**Hybrid proof now; Knowledge Box built; Learning mode next; Fine tuning
later; Frontier Guard and model-to-model collaboration are directions** —
summarised in `docs/WHAT-IS-OUTFALL.md` and the local product docs, with
`docs/STATUS.md` as the dated engineering snapshot.

## Documentation

The founder-owned product position (locked 2026-12-20) governs the product and
is kept local, outside the public repository. Public summaries live in `docs/`:

- `WHAT-IS-OUTFALL.md` — the product in plain language and its stages
- `STATUS.md` — what works and is measured today, and what is next
- `README.md` — the documentation index

From a source checkout the same material is in `docs/`, indexed by
`docs/README.md`:

- `STATUS.md` — what works, what is measured, what is next
- `WHAT-IS-OUTFALL.md` — the product in plain language
- `WORKER-MODES.md` — the shipped modes and the authorship invariant
- `ARCHITECTURE-LENS.md` — ownership thesis and decision rules
- `HARNESS-INTEGRATION.md` — the contract a harness codes against (`/v1/capabilities`)
- `KNOWLEDGE-BOX.md` — the local memory store and how it feeds training shifts
- `DEMO.md` — run the demo, and what the real runs proved
- `FAILURES.md` — what has already gone wrong on the training path, and the probe that guards it

## License

Apache-2.0. The license ships with the package (`LICENSE`).
