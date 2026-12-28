# Related work and prior art

Outfall sits in an existing line of work on **local–frontier collaboration**:
a small on-device model and a large cloud model working together so that long
or private context can stay local. We name the closest prior systems here so
the contribution is read against them, not against a blank slate.

## Minions — the closest local–cloud collaboration base

**Minions** (Narayan et al., *Minions: Cost-efficient Collaboration Between
On-device and Cloud Language Models*, arXiv:2502.15964; repo
[`HazyResearch/minions`](https://github.com/HazyResearch/minions)) is the
clearest precursor for hybrid local/cloud work.

- **What it establishes.** A small local model can read a long document while a
  frontier model never sees it; the cloud model supervises by asking focused
  questions or decomposing work into chunk jobs, and only compact structured
  answers/citations flow back to it. The paper reports up to ~5.7× average cost
  reduction at ~97.9% of remote-only performance on its long-document suite.
- **How Minions is shaped.** A remote **supervisor** owns the plan and asks a
  local **worker** for information (a pull loop), or writes decomposition code
  and per-chunk jobs that run locally. Its privacy mode is optional and uses
  PII extraction plus a local LLM rewrite prompt; its `exec` of
  supervisor-authored Python and supervisor-requested local tool actions put
  execution authority on the remote side. Secure Minions adds end-to-end
  encryption and confidential-VM/GPU attestation as a transport/trust layer
  (described by its authors as an unaudited research prototype).

### How Outfall differs

| | Minions | Outfall |
|---|---|---|
| Direction | Cloud supervisor asks local worker (pull) | Local worker answers first, decides to escalate, and **authors the outbound brief** (push) |
| Control plane | Remote supervisor plans and supervises | Worker and user; the harness owns the loop and tools |
| Boundary | Optional LLM privacy rewrite; no pre-send record | Default deterministic gate (generalise → redact → rescan → block) + fail-closed prepared crossing ledger before every frontier call |
| Execution | Supervisor-authored code can execute locally; supervisor can request local tools/actions | Relay only — the router never executes model text; remote tool relay is refused; at most one worker-authored plan borrow per tool turn |
| Model/worker | Specific local clients bundled with the repo | Any worker host/harness (vLLM or llama.cpp; OpenAI/Anthropic-compatible surfaces); frontier providers are swappable |
| Private/local turns | Not a hard boundary claim | Private and `model: local` turns cross nothing |
| Learning | Not the paper's focus | Knowledge Box and reviewed training shifts are the separate second-paper roadmap |

Minions is therefore a **foundation and a contrast**: it shows the local/cloud
collaboration category works and is economically meaningful, while Outfall
turns the boundary into an enforceable invariant under the company's control.

## Other adjacent work

- **RouteLLM, FrugalGPT, Hybrid LLM, AutoMix** — route or cascade between
  models, but the selected model receives the original request; they change
  *who answers*, not *what is allowed to leave*.
- **PAPILLON** — a local model rewrites a query for privacy; closest to
  worker-authored outbound text, but without a deterministic floor or a
  pre-send record.
- **Presidio / DLP-style redactors** — pattern/NER scrubbing on the way out;
  useful components, not an authorship or ledger boundary.
- **Songe** — local continual-learning proxy; Outfall's Knowledge Box and
  training-shift roadmap address learning separately under human review.
- **Apple Private Cloud Compute and confidential-computing attestation** —
  provider-side trust and attestation; complementary to, not a substitute for,
  a local authoring/gating boundary.

## Status in the paper

Paper 1 (the hybrid-boundary paper, reported on the 0.3.2 hybrid-boundary release) cites
Minions (arXiv:2502.15964) in its related-work and control-plane comparison.
This page is the repository-side pointer so readers can see both the shared
base and the different supervision, direction and boundary.
