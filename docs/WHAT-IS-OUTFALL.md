# Outfall

## Own your intelligence and data. Use the frontier on your terms.

**Outfall lets a company own the model trained on its own operations.**

Every company using AI is renting the same brain with a different prompt. Its
processes, terminology, corrections and judgment never enter the weights, and
the compounding — every prompt, correction and workflow — stays with the model
provider. The company gets answers. The provider keeps the relationship, the
memory and the improving model.

Outfall is the other way. A worker model runs on the company's hardware or a
host it controls. It answers and works locally first, learns from the company's
reviewed work through training shifts the company schedules, and is the author
and handler of everything that leaves. When a task genuinely needs frontier
capability, the worker borrows a frontier specialist — on the company's terms,
through a deterministic gate and a prepared crossing ledger written before the
call. The model that holds the company's context is never the model that
receives it.

This page is the public product story: the stages and claims below describe this
release, and the code and tests win on fact.

---

## The problem

1. **Everyone rents the same brain with a different prompt.** A prompt is a
   note taped to someone else's model. At some level answers differ; the model
   itself reflects nothing about the company.
2. **Company expertise never enters the weights.** Industries are full of deep,
   specific knowledge — processes, terminology, customers, corrections,
   decisions. The general model was trained for mankind, not for this company.
   Training that knowledge into a model is hard, and current tools assume a
   research team, not an IT department.
3. **The compounding stays with the provider.** Every prompt, correction and
   workflow sent to a frontier model improves the provider's model. The company
   gets answers; the provider keeps the relationship, the memory, the pattern
   and the improving weights.
4. **The company still needs the frontier for heavy work.** Sending everything
   to the frontier is the expensive, exposed path. Doing everything locally is
   the limited path. Companies need both: their own model for volume and
   knowledge, frontier models for the heavy lifting.

---

## Who this is for

**Primary buyer:** enterprises, industries and companies that want to run their
own model on their own operations and still use frontier capability for hard
work. The buyer is the company; power users already using agent harnesses are
the adoption wedge inside it.

| Role | Why they care |
|---|---|
| **CTO / CIO / Head of AI** | The company's AI runs on the same public brain as its competitors. They want a model trained on company operations and an asset on their side of the balance sheet. |
| **Security / platform owner** | Original data stays on company systems; everything that leaves is authored by the worker, gated, permitted and recorded. |
| **Domain operations leaders** | The model learns the company's terminology, procedures, corrections and judgment — not just the world's. |
| **Engineering / AI team** | One base URL that works with the harnesses they already use; a real training pipeline; no lock-in. |

Not yet served: teams requiring multi-user keys, SSO, approval committees or a
hosted multi-tenant service.

---

## How it works

```
company work / users / existing harnesses
        │  one base URL (OpenAI Chat, OpenAI Responses, Anthropic Messages)
        ▼
Outfall control plane
        │
        ├─► worker model (company hardware or controlled host)
        │       ├─ answers and works locally          ← common case; nothing leaves
        │       ├─ learns from reviewed company work
        │       │     └─ training shift (company-chosen cadence) → owned model improves
        │       ├─ needs a better procedure        → guide: borrow a procedure, apply locally
        │       └─ needs frontier-level work        → worker authors the brief
        │                                              → deterministic gate
        │                                              → permission + prepared crossing ledger
        │                                              → frontier specialist (brief only)
        │                                              → result applied on company systems
        └─► everything else stays local: private work, local-only turns, harness conversations
```

- **Worker first.** The worker is the default, not the fallback. The harness
  driving the worker owns the agent loop and tool execution; Outfall relays
  tool calls and executes none — the harness conversation never crosses.
- **Outbound custody.** Everything that leaves is written and handled by the
  worker. Private or `model: "local"` turns never cross. A deterministic gate
  generalises machine context → redacts credentials → rescans → blocks critical
  findings; a prepared crossing ledger records the exact payload before the
  provider call, and an unwritable ledger blocks the call. Custody is a
  communication role; the company remains the principal and legally
  responsible.
- **The frontier is a supplier and a specialist, not the landlord.** The company
  buys frontier capability for hard tasks, or borrows a procedure (Guide). The
  original data stays home; what leaves is a derived, permitted artifact.
- **Memory and learning.** The local Knowledge Box (facts/profile, procedures,
  episodes, document packs) is human-inspectable, reviewed before promotion,
  with provenance, rollback and forget. The learning ladder: retrieval → quick
  learning from promoted lessons → routing priors from outcomes → adapter
  training (`outfall train`) from practice scenes → evaluate on the company's
  own held-out moments → promote only if it wins and does not regress →
  one-step rollback. Training shifts are the next proof, not a shipped claim.
- **Ownership is concrete.** The company can export and take the model
  weights/adapters, memory and knowledge, rules, receipts, config and evaluation
  data. The harness and the frontier remain swappable; the context stays with
  the company.

---

## What the company ends up owning

1. **A proprietary model asset** — the model learns the company's operations,
   terminology, decisions and judgment.
2. **Hybrid capability without surrender** — bulk and sensitive work stay
   local; the hardest tasks borrow frontier models under company permissions
   and records.
3. **Original data stays home** — frontier labs receive only the
   company-permitted, derived artifact, never the original.
4. **A compounding asset** — every training shift, reviewed lesson and
   corrected answer makes the owned model more useful to the company.
5. **A controlled outbound boundary** — everything that leaves is written and
   handled by the worker, gated, permitted and recorded; security gets
   evidence, not assurances.
6. **No lock-in** — the model is swappable, the harness stays the company's, the
   frontier is interchangeable, and the context can be exported and moved.
7. **A research contribution** — a reproducible, measurable architecture for
   owned personalized models (planned paper).

---

## The stages

The product stage order: prove the hybrid model architecture, then the
Knowledge Box, then the learning mode for models, then fine tuning. The earlier
proposed later learning scope is superseded by this order; training is not the
first step.

| Stage | What it is | State |
|---|---|---|
| **0. Foundation** | Worker-first control plane, outbound gate, prepared crossing ledger, three wire surfaces, dashboard, training tooling prototype. | Shipped; locked published artifact 0.3.1. |
| **1. Hybrid proof** | Company worker plus frontier specialist; worker-authored brief, outbound rule and record; prove the architecture on a real company workflow. | **Current.** |
| **2. Knowledge Box** | Company local memory in daily use: facts, procedures, episodes, packs; review, promote, rollback, forget; bounded retrieval. | In the 0.3.2 tree; not in 0.3.1; company proof next. |
| **3. Learning mode** | Reviewed company work becomes durable local learning: lessons, procedures and practice scenes with provenance, evaluation and rollback. No weight change. | Next; not built. |
| **4. Fine tuning** | Rebuild the training pipeline first in this phase, then the owned worker adapter on owned hardware with evaluation, promotion and rollback. | Later; not built. |
| **5. Frontier Guard** | The controlled outbound environment: the frontier only ever sees a constructed, permitted artifact. | Later; not built. |
| **6. Model-to-model collaboration** | Worker and frontier specialists as roles under the worker's authorship and company permissions. | Direction; not built. |
| **7. Enterprise controls** | Multi-user keys, SSO, approvals, team budgets, hosted option. | Direction; only on founder decision. |

**Phase 1 (Hybrid proof) exits** when the hybrid architecture is proven in one
real company workflow (H2), the worker hardware target and harness status are
stated plainly, and private/local turns cross nothing with every crossing
recorded. No tuned-adapter claim at this stage. **Phase 2 (Knowledge Box)
exits** when a company's reviewed facts and procedures are captured, promoted,
used and reversible in its workflow with no leakage. **Phase 3 (Learning mode)
exits** when one company's learning mode improves its own held-out/own-moment
results without regression and is reviewed and reversible. **Phase 4 (Fine
tuning)** begins by rebuilding the training pipeline; a tuned adapter ships only
after it wins its bar with rollback proven.

---

## What is shipped today (verified)

Verified at the locked `v0.3.1` artifact (tag `v0.3.1`, commit `79c1347`,
2026-12-16) — the code and tests are the authority:

- Pure Python library, OpenAI Chat / Responses and Anthropic Messages gateway,
  CLI and bundled dashboard; **1,131 hermetic tests** at `v0.3.1` (90 source
  files), ruff and mypy strict clean. Current release **0.3.2** (hybrid boundary,
  tested 2026-12-27): **2,486 hermetic tests**, **98 source files**.
- **Final hybrid proof (2026-12-27, 50 daily+complex tasks, Granite-4.2-3B Q4
  worker + SubQ frontier): 40/50 usable (80.0%)** — 10 local + 30 remote;
  daily **27/30 (90%)**, complex **13/20 (65%)**; 10 handover-guard refusals;
  **0 frontier failures, 0 timeouts**.
- **Final response quality (50-task rubric benchmark, 3 workers × 50):**
  Qwen3.5-4B **44/50 usable (88%)**, **30/50 rubric pass**, 211/265 checks;
  Granite-4.2-3B **40/50 usable (80%)**, **31/50 rubric pass**, 196/265 checks;
  Granite-4.0-1B 33/50 usable (66%), 17/50 rubric pass, 145/265 checks. Frontier
  answers pass **84–94%** of checks vs **82–90%** local; rubric pass on crossed
  tasks **42/54 (78%)** vs **36/63 (57%)** local; 0 frontier-no-usable. LFM3-1.7B
  needs a newer llama.cpp build; screening history is in the 0.3.2 release notes.
- **Session checks (2026-12-27):** 296 completed response texts scanned, 0
  template-token hits; across the three full 50-task rubric runs, 59/59 prepared
  crossings recorded `maxOutputTokens: null`.
- Worker-first routing; Guide and Delegation; handover guard and optional
  handback; three harness surfaces with tool relay; private and
  `model: "local"` never cross.
- Deterministic gate and prepared crossing ledger before every provider call;
  privacy corpus **0/23 leaks, 0/25 over-redactions**.
- Local Knowledge Box (in the 0.3.2 tree; **not in the 0.3.1 artifact**): facts/profile, procedures, episodes, packs; deterministic
  capture filter, review/promotion, rollback/forget, bounded retrieval, CLI and
  API.
- Training tooling (`outfall train` plan → dataset → train → eval → export),
  dataset validator and evaluator; Qwen4 dataset **1,050/1,050 rows validated**
  (840 train / 210 held-out).
- Measured cloud worker: `Qwen4-35B-A3B-FP8` on one 80 GB GPU host with vLLM,
  262,144 served context; `six_tool_call%` **87.5** (n=32, bar ≥ 80),
  `structured_call%` 100, `no_tool_needed%` 100, `tool_absent%` 100,
  `overall%` 75.0 (n=96); 256k proof 258,793 prompt tokens in 8.95 s.
- One demo task kept **90.56 %** of a 4,574-character task local (432 crossed)
  — a single-run character ratio, not a savings claim.
- Release lock: **0.3.1** is the published GitHub release and reference
  artifact (tag `v0.3.1`, commit `79c1347`, 2026-12-16; Apache-2.0; 1,131 tests
  at that tag; PyPI pending). **Paper 1 reports the 0.3.2 hybrid-boundary
  release** (version 0.3.2, tested 2026-12-27; 2,486 tests, 98 source files);
  the earlier proposed learning scope is superseded by the stage order above.

**Not shipped yet:** a scored tuned adapter; a reliable end-to-end training
pipeline (rebuilt first inside the fine-tuning phase); training shifts as a
scheduled product cycle; learning mode for models (next phase); Frontier Guard
as a built mechanism; model-to-model collaboration beyond Guide/Delegation;
multi-user keys, SSO, approvals, team budgets, hosted multi-tenant service; MCP,
vision and file inputs. No cost, revenue, adoption or savings claim is
verified.

---

## What Outfall is not

- **Not an agent runtime or a chatbot.** The harness owns the loop, sessions
  and tool execution; Outfall is the owned model and the control plane around
  it.
- **Not a RAG/memory layer, graph, router, gateway, firewall or privacy
  filter.** Those are components or neighbours. The Knowledge Box is one owned
  layer, not the position.
- **Not a model factory or hosted SaaS.** The company's model runs on hardware
  it controls; the frontier is a supplier, not the home of the company's
  intelligence.
- **Not a "send everything and clean it up" tool.** The worker writes what
  leaves; the private conversation is never what gets sent.
- **Not a promise a filter cannot keep.** A deterministic gate catches
  patterns, not semantics. The guarantee is the system: worker authorship,
  private/local rules, permissions, gate and record together.

---

## Stated limits

- **The model is not tuned yet.** The foundation is shipped and proven; the
  hybrid proof is the current stage, learning mode is next, and fine tuning
  (with a rebuilt pipeline and a scored adapter) comes later. A stock model is
  not called "personalized".
- **The worker is not one size.** The 35B class is measured on one 80 GB GPU
  host; smaller models (0.5B–7B ladder) run on smaller GPUs, workstations and
  Mac Minis; a controlled host is also a valid worker host. We do not claim a
  35B model on a laptop, and a Mac Mini or DGX Spark class machine is the
  target worker hardware, not a claimed score yet.
- **The worker is not legally responsible.** Custody is communication, not
  liability: the company is the principal and the responsible party, and the
  worker is the only author and handler of outbound communication under the
  company's rule.
- **Frontier Guard and model-to-model collaboration are directions, not shipped
  features.** Their contracts and mechanisms come in later stages.

---

## Where the truth lives

| Question | Authoritative file |
|---|---|
| Why Outfall, for whom, what it is not, how to talk about it | this page; `docs/README.md` |
| Phases, milestones, metrics, gates | this page ("The stages") |
| What the product is and how it behaves | this page; `docs/WORKER-MODES.md` |
| What is verified right now and its numbers | the code and tests |
| Mechanisms | `docs/WORKER-MODES.md`, `docs/KNOWLEDGE-BOX.md`, `docs/ARCHITECTURE-LENS.md`, `docs/RELATED-WORK.md` |
| Reality | the code and tests |

For the technical detail behind this story, see the
[documentation index](README.md).
