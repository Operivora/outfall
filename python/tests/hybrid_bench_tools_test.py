"""Tests for the hybrid benchmark tooling adopted from the 2026-12-27 test run."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import hybrid_bench  # noqa: E402
import run_eval  # noqa: E402


def test_run_eval_omits_caller_max_tokens_by_default(monkeypatch: Any) -> None:
    seen: list[dict[str, Any]] = []

    def fake_post(url: str, token: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        seen.append(dict(body))
        return {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "outfall": {"taskId": "t1", "route": "worker", "crossed": False},
        }

    monkeypatch.setattr(run_eval, "_post", fake_post)
    tasks = [{"id": "E1", "kind": "trivial", "prompt": "hello"}]
    rows = run_eval.run("http://127.0.0.1:1", "tok", tasks, 900.0)
    assert rows and rows[0]["ok"] is True
    assert "max_tokens" not in seen[0]
    run_eval.run("http://127.0.0.1:1", "tok", tasks, 900.0, 512)
    assert seen[1]["max_tokens"] == 512


def test_hybrid_bench_rubric_and_classification() -> None:
    checks = {"min_words": 3, "must_match": [["alpha", "beta"]], "must_not": ["forbidden"]}
    ok = hybrid_bench.evaluate("alpha two three", checks)
    assert ok["checks_passed"] == 3
    assert ok["checks_total"] == 3
    assert ok["checks_ok"] is True

    bad = hybrid_bench.evaluate("forbidden", checks)
    assert bad["checks_ok"] is False
    assert any(f.startswith("min_words") for f in bad["failures"])
    assert any(f.startswith("forbidden") for f in bad["failures"])

    assert hybrid_bench.classify({"status": 500}) == "timeout_or_error"
    assert hybrid_bench.classify({"status": 200, "content": "  "}) == "empty"
    assert (
        hybrid_bench.classify({"status": 200, "content": "Nothing was sent to a specialist: x"})
        == "refused_handover"
    )
    assert (
        hybrid_bench.classify({"status": 200, "content": "No specialist returned a usable answer"})
        == "frontier_no_usable"
    )
    assert hybrid_bench.classify({"status": 200, "content": "Answer"}) == "usable"
