"""BE-KB6 domain-general evaluation lane scaffold — hermetic, deterministic."""

from __future__ import annotations

import json
from pathlib import Path

import knowledge_eval


def test_corpus_covers_five_domains_and_all_metrics_have_denominators() -> None:
    result = knowledge_eval.evaluate()
    assert result["hermetic"] is True
    assert result["modelCalls"] == 0
    assert set(result["domains"]) == {"research", "ops", "support", "finance", "writing"}
    expected_metrics = {
        "fact_recall",
        "fact_precision",
        "procedure_reuse",
        "correction_rate",
        "escalation_precision",
        "brief_quality",
    }
    assert set(result["metrics"]) == expected_metrics
    for name, metric in result["metrics"].items():
        assert metric["denominator"] > 0, name
        assert metric["numerator"] <= metric["denominator"], name
        assert 0.0 <= metric["value"] <= 1.0, name
        assert "/" in metric["n"]


def test_evaluation_is_deterministic_and_matches_recorded_baseline() -> None:
    first = knowledge_eval.to_json()
    second = knowledge_eval.to_json()
    assert first == second
    baseline_path = Path(knowledge_eval.__file__).with_name("knowledge_eval_baseline.json")
    assert baseline_path.exists()
    assert first == baseline_path.read_text(encoding="utf-8")
    data = json.loads(first)
    # No unsupported savings/time claim is emitted by the scaffold.
    assert "time_saved" not in data["metrics"]
    assert "tokens_saved" not in data["metrics"]
