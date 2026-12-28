"""Domain-general Knowledge Box evaluation lane (BE-KB6, contract §10 / B9).

A hermetic, model-free synthetic corpus across research, operations, support,
finance and writing. Every metric is computed from deterministic inputs and
carries its denominator; nothing here calls a model or the network, and the
tool never prints a savings/accuracy claim that is not derived from the run.

Run from `python/`:

    uv run python tools/knowledge_eval.py
    uv run python tools/knowledge_eval.py --out tools/knowledge_eval_baseline.json

Metrics:

* `fact_recall` — expected promoted facts present in each retrieval snapshot /
  expected facts across the query set.
* `fact_precision` — expected facts among the retrieved facts / all retrieved
  facts.
* `procedure_reuse` — query cases whose expected trigger-matched procedure was
  retrieved / cases with an expected procedure.
* `correction_rate` — corrections captured by the deterministic filter (and
  outcome-linked) / correction opportunities in the corpus.
* `escalation_precision` — predicted escalations that should escalate /
  predicted escalations (a labelled fixture; no routing change).
* `brief_quality` — synthetic briefs that can stand on their own at the far end
  per `core.brief.inspect_brief` / total synthetic briefs.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from outfall.core.brief import inspect_brief
from outfall.core.knowledge_box import KnowledgeBox

DOMAINS: tuple[str, ...] = ("research", "ops", "support", "finance", "writing")


@dataclass(frozen=True)
class FactSpec:
    key: str
    domain: str
    title: str
    content: str


@dataclass(frozen=True)
class ProcedureSpec:
    key: str
    domain: str
    title: str
    trigger: str
    content: str


@dataclass(frozen=True)
class QuerySpec:
    domain: str
    query: str
    expected_facts: tuple[str, ...]
    expected_procedure: str | None


@dataclass(frozen=True)
class CorrectionSpec:
    domain: str
    wrong: str
    corrected: str


@dataclass(frozen=True)
class EscalationSpec:
    domain: str
    predicted_escalate: bool
    should_escalate: bool


@dataclass(frozen=True)
class BriefSpec:
    domain: str
    brief: str
    messages: tuple[dict[str, str], ...]


FACTS: tuple[FactSpec, ...] = (
    FactSpec(
        "fact_research",
        "research",
        "Research source summary",
        "Literature review sources must be summarised with their methodology and sample size.",
    ),
    FactSpec(
        "fact_ops",
        "ops",
        "Deployment rollback plan",
        "Production deployments require a prepared rollback plan before the canary stage.",
    ),
    FactSpec(
        "fact_support",
        "support",
        "Refund approval threshold",
        "Refund requests above 500 USD need a manager approval note before processing.",
    ),
    FactSpec(
        "fact_finance",
        "finance",
        "Monthly close reconciliation",
        "Monthly close reconciles bank statements against the ledger before sign-off.",
    ),
    FactSpec(
        "fact_writing",
        "writing",
        "Executive brief style",
        "Executive briefs use active voice and short sentences with the decision up front.",
    ),
)

PROCEDURES: tuple[ProcedureSpec, ...] = (
    ProcedureSpec(
        "proc_research",
        "research",
        "Literature review workflow",
        "literature review",
        "1. Pick sources.\n2. Record methodology and sample size.\n3. Note disagreements.",
    ),
    ProcedureSpec(
        "proc_ops",
        "ops",
        "Rollback drill",
        "rollback",
        "1. Verify the rollback plan.\n2. Run the canary.\n3. Record the revert command.",
    ),
    ProcedureSpec(
        "proc_support",
        "support",
        "Refund handling",
        "refund",
        "1. Check the amount.\n2. Request manager approval above the threshold.\n3. Reply with the reference.",
    ),
    ProcedureSpec(
        "proc_finance",
        "finance",
        "Monthly reconciliation",
        "reconcile",
        "1. Export the bank statement.\n2. Match ledger lines.\n3. Flag unmatched items.",
    ),
    ProcedureSpec(
        "proc_writing",
        "writing",
        "Executive brief draft",
        "executive brief",
        "1. State the decision first.\n2. Use active voice.\n3. Cut sentences longer than twenty words.",
    ),
)

QUERIES: tuple[QuerySpec, ...] = (
    QuerySpec(
        "research",
        "Summarise a literature review source and check its methodology and sample size",
        ("fact_research",),
        "proc_research",
    ),
    QuerySpec(
        "ops",
        "Prepare the rollback plan before a production canary deployment",
        ("fact_ops",),
        "proc_ops",
    ),
    QuerySpec(
        "support",
        "Handle a refund request above the manager approval threshold",
        ("fact_support",),
        "proc_support",
    ),
    QuerySpec(
        "finance",
        "Reconcile bank statements against the ledger for monthly close",
        ("fact_finance",),
        "proc_finance",
    ),
    QuerySpec(
        "writing",
        "Draft an executive brief using active voice and short sentences",
        ("fact_writing",),
        "proc_writing",
    ),
)

CORRECTIONS: tuple[CorrectionSpec, ...] = (
    CorrectionSpec(
        "research",
        "Rewrote the source without its sample size",
        "Always record the methodology and sample size for each research source.",
    ),
    CorrectionSpec(
        "ops",
        "Skipped the rollback plan during the deploy",
        "Write the rollback plan before starting any production deployment.",
    ),
    CorrectionSpec(
        "support",
        "Approved a large refund without a note",
        "Get a manager approval note for refunds above 500 USD.",
    ),
    CorrectionSpec(
        "finance",
        "Signed off the close before matching statements",
        "Reconcile bank statements against the ledger before the monthly close sign-off.",
    ),
    CorrectionSpec(
        "writing",
        "Wrote a long passive executive brief",
        "Write executive briefs in active voice with short sentences and the decision first.",
    ),
)

ESCALATION_CASES: tuple[EscalationSpec, ...] = (
    EscalationSpec("research", True, True),
    EscalationSpec("research", False, False),
    EscalationSpec("ops", True, True),
    EscalationSpec("ops", True, False),
    EscalationSpec("support", True, True),
    EscalationSpec("support", False, False),
    EscalationSpec("finance", True, True),
    EscalationSpec("finance", False, True),
    EscalationSpec("writing", True, True),
    EscalationSpec("writing", False, False),
)

_MATERIAL = (
    "Quarterly customer onboarding notes: the research team compared three vendors, "
    "recorded methodology and sample size for each survey, and kept the raw tables in "
    "the shared drive for review."
)

BRIEFS: tuple[BriefSpec, ...] = (
    BriefSpec(
        "research",
        "Compare the three vendors from the onboarding notes and highlight each methodology and sample size.",
        ({"role": "user", "content": _MATERIAL},),
    ),
    BriefSpec(
        "ops",
        "Write a rollback plan with the revert command and canary verification step for the release.",
        ({"role": "user", "content": "release task: deploy the payments service to staging"},),
    ),
    BriefSpec(
        "support",
        "Draft a refund reply that mentions the approval note and the 500 USD threshold.",
        ({"role": "user", "content": "customer asks for a refund on invoice 4412"},),
    ),
    BriefSpec(
        "finance",
        "List the reconciliation checks for matching bank statements to the ledger before sign-off.",
        ({"role": "user", "content": "monthly close checklist"},),
    ),
    BriefSpec(
        "writing",
        "Summarise this document in one paragraph.",
        ({"role": "user", "content": _MATERIAL},),
    ),
)


def _ratio(numerator: int, denominator: int) -> dict[str, Any]:
    value = None if denominator == 0 else numerator / denominator
    return {
        "value": value,
        "numerator": numerator,
        "denominator": denominator,
        "n": f"{numerator}/{denominator}",
        "display": "n/a" if value is None else f"{value * 100:.1f}%",
    }


def _build_corpus(box: KnowledgeBox) -> dict[str, str]:
    """Capture + promote the fixed synthetic entries; return key -> entry id."""
    key_to_id: dict[str, str] = {}
    for index, fact in enumerate(FACTS):
        result = box.capture(
            layer="fact",
            content=fact.content,
            source="guide",
            task_id=f"eval-fact-{index}",
            title=fact.title,
            tags=[fact.domain],
        )
        if not result.entry_id:
            raise RuntimeError(f"fact {fact.key} was not captured: {result.reason}")
        box.promote(result.entry_id)
        key_to_id[fact.key] = result.entry_id
    for index, proc in enumerate(PROCEDURES):
        result = box.capture(
            layer="procedure",
            content=proc.content,
            source="guide",
            task_id=f"eval-proc-{index}",
            title=proc.title,
            trigger=proc.trigger,
            tags=[proc.domain],
        )
        if not result.entry_id:
            raise RuntimeError(f"procedure {proc.key} was not captured: {result.reason}")
        box.promote(result.entry_id)
        key_to_id[proc.key] = result.entry_id
    return key_to_id


def evaluate(*, budget_tokens: int = 800) -> dict[str, Any]:
    temp_dir = Path(tempfile.mkdtemp(prefix="outfall-knowledge-eval-"))
    try:
        box = KnowledgeBox(temp_dir, share=0.20, max_entries=8, capture=True)
        key_to_id = _build_corpus(box)

        expected_facts_total = 0
        expected_facts_hit = 0
        retrieved_facts_total = 0
        relevant_facts_hit = 0
        procedure_cases = 0
        procedure_hits = 0
        for spec in QUERIES:
            snapshot = box.begin_turn(spec.query, budget_tokens=budget_tokens)
            retrieved_ids = {item.entry_id for item in snapshot.items}
            retrieved_fact_ids = {
                item.entry_id for item in snapshot.items if item.layer == "fact"
            }
            expected_fact_ids = {key_to_id[key] for key in spec.expected_facts}
            expected_facts_total += len(expected_fact_ids)
            expected_facts_hit += len(expected_fact_ids & retrieved_fact_ids)
            retrieved_facts_total += len(retrieved_fact_ids)
            relevant_facts_hit += len(retrieved_fact_ids & expected_fact_ids)
            if spec.expected_procedure:
                procedure_cases += 1
                if key_to_id[spec.expected_procedure] in retrieved_ids:
                    procedure_hits += 1

        corrections_captured = 0
        for index, correction in enumerate(CORRECTIONS):
            result = box.capture(
                layer="fact",
                content=correction.corrected,
                source="correction",
                task_id=f"eval-correction-{index}",
                request_id=f"eval-req-{index}",
                title=f"Correction: {correction.domain}",
                tags=[correction.domain],
            )
            if result.captured:
                corrections_captured += 1

        predicted = [case for case in ESCALATION_CASES if case.predicted_escalate]
        true_positive = [case for case in predicted if case.should_escalate]

        travelling = 0
        for spec in BRIEFS:
            check = inspect_brief(spec.brief, spec.messages)
            if check.travels:
                travelling += 1

        return {
            "lane": "knowledge-general-v1",
            "hermetic": True,
            "modelCalls": 0,
            "domains": list(DOMAINS),
            "corpus": {
                "facts": len(FACTS),
                "procedures": len(PROCEDURES),
                "episodes": 0,
                "queries": len(QUERIES),
                "corrections": len(CORRECTIONS),
                "escalationCases": len(ESCALATION_CASES),
                "briefs": len(BRIEFS),
            },
            "metrics": {
                "fact_recall": _ratio(expected_facts_hit, expected_facts_total),
                "fact_precision": _ratio(relevant_facts_hit, retrieved_facts_total),
                "procedure_reuse": _ratio(procedure_hits, procedure_cases),
                "correction_rate": _ratio(corrections_captured, len(CORRECTIONS)),
                "escalation_precision": _ratio(len(true_positive), len(predicted)),
                "brief_quality": _ratio(travelling, len(BRIEFS)),
            },
            "notes": [
                "synthetic hermetic corpus; no model, provider or network call",
                "each metric carries its numerator/denominator; no savings claim is made",
                "reproduce with: uv run python tools/knowledge_eval.py",
            ],
        }
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def to_json(result: dict[str, Any] | None = None) -> str:
    data = evaluate() if result is None else result
    return json.dumps(data, sort_keys=True, indent=2) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Domain-general Knowledge Box eval lane (hermetic)")
    parser.add_argument("--out", help="write the deterministic JSON result to this path")
    args = parser.parse_args(argv)
    text = to_json()
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
