# Outfall 0.3.2 release notes — hybrid boundary release

**What 0.3.2 proves (hybrid-mode first proof, GPT-1):** a small local worker
on a single 8 GB GPU, behind a deterministic outbound gate and prepared crossing
ledger, can complete real tasks end-to-end — answering locally when it can,
refusing bad handovers safely, and escalating with a worker-authored brief to a
frontier specialist when it cannot. 50-task hybrid run: **40/50 usable (80%)**,
0 frontier failures; 50-task rubric benchmark: 3–4B workers reach 30–31/50
rubric pass, frontier answers pass 84–94% of checks.
This is a proof of the hybrid mechanism and its first quality signal; it does
not claim the broader product is finished, nor that hybrid beats frontier-only
or local-only (that control comparison is next).

**Version 0.3.2** is the hybrid-boundary release on the 0.3.x line. It is the
tested hybrid-boundary tree: the hybrid work is the headline, not the Knowledge
Box. `v0.3.1` remains the published GitHub release (tag `v0.3.1`, commit
`79c1347`). **Paper 1 reports the 0.3.2 hybrid-boundary release.**

## Final results (2026-12-27, post-test)

**Hybrid proof — 50 daily + complex tasks, Granite-4.2-3B Q4 worker + SubQ
frontier: 40/50 usable (80.0%).** 10 local + 30 remote; daily 27/30 (90%),
complex 13/20 (65%); 10 handover-guard refusals; **0 frontier failures, 0
timeouts**.

**Session checks (2026-12-27):** 296 completed response texts scanned, 0
template-token hits; across the three full 50-task rubric runs, 59/59 prepared
crossings recorded `maxOutputTokens: null` (ADR-016).

**Response quality — 50-task rubric benchmark, final (3 workers × 50 tasks):**

| worker | usable | rubric pass | checks | remote answers |
|---|---:|---:|---|---:|
| Qwen3.5-4B | 44/50 (88%) | 30/50 (60%) | 211/265 (80%) | 17 (27 local) |
| Granite-4.2-3B | 40/50 (80%) | 31/50 (62%) | 196/265 (74%) | 31 (9 local) |
| Granite-4.0-1B | 33/50 (66%) | 17/50 (34%) | 145/265 (55%) | 6 (27 local) |

Across the final runs, frontier answers pass **84–94%** of rubric checks vs
**82–90%** local; rubric pass on crossed tasks **42/54 (78%)** vs **36/63
(57%)** answered locally; **0 frontier-no-usable**, 0 timeouts/errors.

**Gate:** 2,486 hermetic tests passing, ruff + mypy strict clean (98 source
files), docs link check green, dashboard JS check green, privacy corpus 0/23
leaks / 0/25 over-redactions; independent QA verdict **SHIP**.

## What changed (0.3.2 highlights)

- **Hybrid engine** — llama.cpp pinned engine with all-OS/hardware asset matrix,
  vendor/driver/CUDA-major and compute-capability probe (**CC < 7.5 → CUDA 12
  build**, explicit `cuda-13` strict), free-VRAM planner, device proof; **no
  artificial frontier limits** by default (ADR-016).
- **Handover and worker prompt** — rewrite-not-copy brief, generalisation list,
  expert-brief fields, bad/good example, no prompt length limit; shared 2-turn
  corrective budget; structural token-decomposition placeholder/example guard.
- **Output hygiene** — shared template-token / turn-end grammar; content tags
  preserved, turn markers cut, `</s>` trailing-only, `<|…|>` stripped;
  call-before-cut so tool-call JSON arguments survive; split-invariant streaming
  with `"".join(on_token) == result.text`; linear/amortized scans on untrusted
  text.
- **Provider safety** — provider-pinned temperature wins over caller; parsed,
  bounded provider error bodies; 4xx `other` no longer cools an account down;
  configured keys scrubbed before and after detector redaction; discovery and
  provider-test errors scrubbed; detector covers real key prefixes without
  redacting mixed-case model/identifier names.
- **Config / diagnostics** — `delegation.crossingLogPath`, `decisions`,
  `knowledge.path` aliases with stderr warnings; compute capability shown by
  `outfall init` and the dashboard; launch errors include the last bounded
  `llama-server` log line.
- **In-tree secondary work** — base-URL/harness conformance and the Knowledge
  Box; adapters remain a read-only placeholder (no adapter training).

## Verification fixes and benchmark tooling

The 2026-12-27 verification run produced these product fixes and benchmark
tooling changes; all are in the 0.3.2 tree and `python/tools/`:

- **Product fixes** — CUDA compute-capability tier, shared template-token
  hygiene + stream parity, parser tolerance, handover prompt + structural
  guard, pinned provider temperature + bounded error body + no 4xx cooldown +
  key scrubbing, config aliases, launch diagnostics, linear scans, 2,486-test
  suite and rebuilt wheel/sdist. Verified end-to-end on Windows / Quadro M4000:
  **0 template-token leaks in 296 responses**, all full-run crossings
  `maxOutputTokens: null`, **0 frontier-no-usable** in final runs, no provider
  400 or account backoff.
- **Benchmark harness patches (adopted into `python/tools/`):**
  - **No frontier `max_tokens`** — runners omit the caller cap by default
    (`python/tools/run_eval.py` now sends `max_tokens` only when `--max-tokens`
    is passed; new `python/tools/hybrid_bench.py` never sends it).
  - **900 s timeout + resume** — the paper runner's timeout is 900 s (was 420 s)
    and per-task results are written as they complete so missing/timed-out tasks
    can be rerun and merged.
  - **Fresh ports + clean process lifecycle** — each run picks free ports,
    starts its own llama-server and gateway, terminates both process trees in a
    `finally`, and deletes the run config (which references the provider key)
    after the run.
  - **Deterministic rubric + tasks** — the 50-task rubric suite and evaluator
    (`python/tools/hybrid_bench.py --tasks python/tools/hybrid_tasks50.json`)
    with `min_words`, `max_words`, `must_match` regex groups and `must_not`
    checks.
  - **Summary/report tooling** — `summary.json` / `summary.md` per run and
    aggregate tables; sanitized evidence (no `apiKey` values in result files).

## Before → after (history; not current numbers)

- **Caller cap on reasoning models:** the initial 50-task hybrid runner sent
  `max_tokens: 1200`; SubQ Savant spent it on hidden reasoning and returned
  empty content (`reasoning_only: empty answer …`), cascading 1.5 → 1.4 →
  latest. Removing the caller cap recovered **9 of 11** failed tasks; the
  initial **31/50 (62%)** became **40/50 (80%)** (complex tasks 4/20 → 13/20).
- **420 s harness timeouts:** Granite-4.2-3B's first full paper pass timed out
  on 5 tasks (P11, P19, P22, P23, P30) and stopped at P31; a 900 s resume pass
  finished all 50 (P19 usable, 4 refused), giving 0 timeouts.
- **Screening (10 representative tasks × 5 models, 420 s client timeout;
  counts from `summary_tables.json`):** Qwen3.5-4B 9/10 usable, 7/10 rubric
  pass (43/52 checks); Granite-4.2-3B 8/10 usable, 6/10 rubric pass (40/52);
  Granite-4.0-1B 7/10 usable, 4/10 rubric pass (30/52); Ministral-3-8B 9/10
  usable, 4/10 rubric pass (35/52); Qwen3.5-2B 7/10 usable, 2/10 rubric pass
  (28/52). Screening selected Qwen3.5-4B, Granite-4.2-3B and Granite-4.0-1B
  for the final 50-task runs. LFM3-1.7B did not load on llama.cpp b11724
  (`lfm3` architecture).
- **Earlier partial snapshots** (Granite-4.0-1B full 33 usable / 17 rubric
  pass; Granite-4.2-3B 9/10 usable, 4/10 pass) are superseded by the final
  tables above.
- **Test-run environment:** Windows, Quadro M4000 8 GB (CC 5.2, driver 582.99),
  llama.cpp b11724 CUDA 12 build; rubric checks are deterministic
  keyword/regex/length checks, not an LLM judge; the model label in older
  size-matrix result JSONs is stale (the `llama.log` in each run names the real
  loaded model). The complete per-task results accompany the benchmark
  evidence.

## Paper 1

Paper 1 reports the **0.3.2 hybrid-boundary release**. Every 0.3.2 number in
this note is traced to the 2026-12-27 benchmark evidence; the v0.3.1 numbers
(scorecard, 256k probe, one 2026-10-28 trace) are labelled v0.3.1 reference
only. `v0.3.1` (tag `v0.3.1`, commit `79c1347`, 1,131 tests, 90 source files)
remains the published GitHub release; `v0.3.2` is the hybrid-boundary release.
