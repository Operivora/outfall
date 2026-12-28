# Knowledge Box

**Status:** current — 0.4.0 (slice B). Local, human-inspectable memory for the
worker, with a deterministic privacy filter and one-step rollback. No adapter
training, embeddings or cloud sync in 0.4.0 (adapters are 0.5.0).

In the product (`docs/WHAT-IS-OUTFALL.md`), the Knowledge Box is the company's
owned memory layer: promoted facts, procedures, episodes and packs feed local
retrieval and — in the proposed 0.5.0 scope — practice scenes for training
shifts. It is not a transcript dump, it is not trained automatically, and
retrieved knowledge never enters an outbound brief, guide request or provider
payload (only the privacy gate lets text cross).

The box is a general-purpose store — not a coding-only loop and not a LoRA
trainer. It lives under `~/.outfall/knowledge/` (override `OUTFALL_KNOWLEDGE_DIR`
or `knowledge.dir`), is `0700` with `0600` files, and opens no socket.

## Layers

| Layer | What it holds | Default use |
|---|---|---|
| **Facts / Profile** | stable declarative facts, preferences, policies, entities | small curated context slice |
| **Procedures / Skills** | reusable how-to workflows with trigger, steps, pitfalls, verification | progressive disclosure; only when matched |
| **Episodes / Experience** | bounded outcome rows, provenance ids, results — not message lists | explicit search only |
| **Packs / Documents** | approved source docs with manifests and hashes | cited retrieval |
| **Adapters** | 0.5.0 placeholder — **no adapter training in 0.4.0** | — |

## On disk

Plain files are the source of truth; `index.sqlite` is derived and rebuilt from
them on a schema, missing-index or content-hash mismatch.

| Path | Contents |
|---|---|
| `facts.jsonl` | facts / profile entries |
| `procedures/<slug>.md` | SKILL.md-shaped procedures |
| `episodes.jsonl` | episode entries |
| `packs/<slug>/manifest.json` + docs | document packs |
| `history/<id>.jsonl` | every version of an entry (append-only) |
| `tombstones.jsonl` | forgotten ids only (`id`, `forgottenAt`) |
| `manifest.json` | store `schemaVersion` and metadata |
| `index.sqlite` | derived search index |

Every entry carries the same envelope: `id` (`kb_<sha256[:16]>`, deterministic),
`layer`, `scope` (`global` or `project:<hash>`), `review`
(`candidate` / `promoted` / `rejected` / `retired`), `version`, `sensitivity`
(`public` / `internal` / `private`), `provenance` (source + task/request/crossing
ids), `contentHash`, optional `expiresAt`, `protected`. Content is capped at
8 KB.

## Capture filter — deterministic, no model

A candidate is stored only when all of these hold:

- the source turn is not private, not `model: "local"`, and not a raw crossing
  payload — even when that turn succeeded;
- `detect_critical_info` finds no `critical` hit (a hit drops the candidate);
- any `high` hit is redacted before storage;
- the normalised content hash is new — a duplicate only bumps `seenCount` and
  `lastSeenAt`;
- the entry is outcome-linked (a task, request or crossing id is present; manual
  `add` and pack `import` are the explicit exceptions).

Imported procedures and packs are marked untrusted data: they are never system
authority, never part of a brief, and cannot execute anything.

## Review, rollback, forget

- New captures start as `candidate`. Promotion is a reviewed transition;
  `knowledge.autoPromote` defaults to `false`, and the worker can propose but
  never promote.
- `protected` entries are read-only; a change must be proposed.
- Rollback is one step and is written as a **new, higher** version — history is
  append-only.
- Forget removes the content, index row and history and leaves only a tombstone
  id; recapturing the same content is refused.
- Export contains promoted, non-private entries only; import validates the
  manifest and hashes and is idempotent.

## Retrieval — bounded and local-only

A turn gets one frozen snapshot: facts first, then trigger-matched procedures,
then matched packs, cited `[kb:<id>]`. The slice is capped by `knowledge.share`
(default `0.10` of the fit budget, range `0–0.20`) and `knowledge.maxEntries`
(default 8). Episodes are returned only by explicit search. Retrieved knowledge
is not part of any `DELEGATE` brief, guide request or other outbound payload —
only the privacy gate lets text cross.

## CLI

```bash
outfall knowledge list [--layer L] [--review R] [--limit N] [--json]
outfall knowledge search <query>
outfall knowledge show <id>
outfall knowledge add --layer fact --content "..." [--title T]
outfall knowledge import <path|->         # pack manifest + entries
outfall knowledge export [--layer L] [--out PATH]
outfall knowledge promote <id>
outfall knowledge reject <id>
outfall knowledge diff <id> [--from N] [--to N]
outfall knowledge rollback <id> [--to N]
outfall knowledge forget <id>
```

The CLI and the control plane call the same module, so their counts and rows
agree.

## HTTP control plane

All `/api/knowledge/*` routes are auth-gated like every other `/api/*` route.

| Method | Path |
|---|---|
| GET | `/api/knowledge/status` |
| GET | `/api/knowledge/entries?layer=&review=&q=&limit=&offset=` |
| GET | `/api/knowledge/entries/{id}` |
| POST | `/api/knowledge/entries/{id}/promote` |
| POST | `/api/knowledge/entries/{id}/reject` |
| POST | `/api/knowledge/entries/{id}/rollback` (needs `x-confirm-danger: true`) |
| POST | `/api/knowledge/entries/{id}/forget` (needs `x-confirm-danger: true`) |
| POST | `/api/knowledge/add` |
| POST | `/api/knowledge/import` |
| GET | `/api/knowledge/export?layer=` |

A read-only gateway returns **403** on every write path. Invalid transitions are
**409** naming the current state; an unknown entry is **404**; a manifest hash
mismatch is **400**. A corrupt index is rebuilt and reported in the status
response.

Events emitted: `knowledge_captured`, `knowledge_promoted`,
`knowledge_rejected`, `knowledge_forgotten`, `knowledge_rolled_back`,
`knowledge_retrieved`. They carry ids and counts, never entry text.

## Configuration

```jsonc
"knowledge": {
  "enabled": true,
  "dir": "~/.outfall/knowledge",
  "share": 0.10,        // 0.0–0.20 of the fit budget
  "maxEntries": 8,
  "autoPromote": false, // promotion is always a reviewed transition
  "capture": true
}
```

Every default is local and opens no socket.

## Evaluation

`python/tools/knowledge_eval.py` is the hermetic, domain-general evaluation lane
(research / operations / support / finance / writing) with deterministic
metrics and denominators; the baseline it computes is recorded in
`python/tools/knowledge_eval_baseline.json`. It does not claim model-level
quality and fabricates no numbers.

See [`WORKER-MODES.md`](WORKER-MODES.md) for the product invariant and
[`ARCHITECTURE-LENS.md`](ARCHITECTURE-LENS.md) for why the store is a lesson
layer rather than the boundary.
