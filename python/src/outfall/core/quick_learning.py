"""Quick learning (L1) helpers + a pure routing-prior stub (L2).

L1 changes no weights: a guide, decision, handback or correction lesson is
captured as a Knowledge Box candidate, promoted through the reviewed
transition, and then served by local retrieval with zero provider calls.
`outfall knowledge promote/rollback/forget` (and the HTTP API) operate on the
same entries, so every change is inspectable, versioned and reversible.

L2 (routing priors) is deliberately a pure summary stub for 0.4.0: it reports
how outcome records split by decision/outcome so a later slice can evaluate a
prior offline. Nothing here changes routing, and no prior ever overrides a user
boundary or the privacy gate.
"""

from __future__ import annotations

from typing import Any

from outfall.core.knowledge_box import CaptureResult, KnowledgeBox, RetrievalSnapshot

L1_SOURCES = frozenset({"guide", "decision", "handback", "correction", "manual", "request_log"})


def capture_lesson(
    box: KnowledgeBox,
    *,
    layer: str,
    lesson: str,
    source: str = "guide",
    task_id: str | None = None,
    request_id: str | None = None,
    crossing_id: str | None = None,
    turn_index: int | None = None,
    scope: str = "global",
    title: str | None = None,
    trigger: str | None = None,
    tags: list[str] | None = None,
    sensitivity: str = "internal",
    expires_at: str | None = None,
) -> CaptureResult:
    """Capture one L1 lesson candidate. Promotion stays an explicit review step."""
    if source not in L1_SOURCES:
        raise ValueError(f"L1 lesson source must be one of {sorted(L1_SOURCES)}, got {source!r}")
    if layer not in ("fact", "procedure"):
        raise ValueError("L1 quick learning writes facts and procedures only")
    return box.capture(
        layer=layer,
        content=lesson,
        source=source,
        task_id=task_id,
        request_id=request_id,
        crossing_id=crossing_id,
        turn_index=turn_index,
        scope=scope,
        title=title,
        trigger=trigger,
        tags=tags,
        sensitivity=sensitivity,
        expires_at=expires_at,
    )


def promote_lesson(box: KnowledgeBox, entry_id: str) -> str:
    """Promote a candidate so local retrieval can serve it; returns review state."""
    entry = box.promote(entry_id)
    return entry.review


def serve_local(box: KnowledgeBox, query: str, *, budget_tokens: int) -> RetrievalSnapshot:
    """L1 reuse: one local frozen retrieval snapshot, no model or provider call."""
    return box.begin_turn(query, budget_tokens=budget_tokens)


def routing_priors(records: list[dict[str, Any]]) -> dict[str, Any]:
    """L2 stub: pure outcome counts, never applied to routing in 0.4.0."""
    modes = {"answer": 0, "help": 0, "delegate": 0, "unknown": 0}
    outcomes: dict[str, int] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        decision = record.get("decision") or {}
        mode = decision.get("mode") if isinstance(decision, dict) else "unknown"
        if mode not in modes:
            mode = "unknown"
        modes[mode] += 1
        outcome = record.get("outcome") or {}
        kind = outcome.get("kind") if isinstance(outcome, dict) else "unknown"
        key = str(kind or "unknown")
        outcomes[key] = outcomes.get(key, 0) + 1
    return {
        "applied": False,
        "note": "0.4.0 records priors only; routing is unchanged and no boundary is overridden",
        "records": sum(modes.values()),
        "modes": modes,
        "outcomes": dict(sorted(outcomes.items())),
    }


__all__ = [
    "L1_SOURCES",
    "capture_lesson",
    "promote_lesson",
    "routing_priors",
    "serve_local",
]
