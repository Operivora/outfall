"""Reasoning-budget handling for remote models (BE-H2, ADR-016).

A reasoning model can spend its entire output budget mid-thought and return
HTTP 200 with empty content. That is classified as `reasoning_only` everywhere,
never recorded as a winner. Without an explicit caller `max_tokens` the request
is uncapped; when the provider/model default runs dry the same target gets one
bounded retry at `REASONING_RETRY_CEILING` (recorded truthfully as the actual
cap sent). With an explicit cap the caller's value is respected and the error
names it. The teacher path follows the same rule and has no default output cap.
"""

from __future__ import annotations

import json

from outfall.core.policy import (
    REASONING_RETRY_CEILING,
    budget_for,
    reasoning_retry_cap,
)
from outfall.core.router import ChatMessagesOptions, Outfall, RouterDeps
from outfall.privacy.crossing import read_crossings
from outfall.providers.remote.base import (
    IRemoteProvider,
    ProviderCallOptions,
    ProviderCallResult,
)

from .helpers import FakeLocal, FakeRemote


class BudgetedReasoner(IRemoteProvider):
    """Answers only when the requested output budget is large enough."""

    type = "openai-compat"

    def __init__(
        self,
        name: str,
        *,
        need_tokens: int,
        content: str = "the complete reasoned answer",
        cost: float = 0.0,
    ) -> None:
        self.name = name
        self.need_tokens = need_tokens
        self.content = content
        self.cost = cost
        self.calls = 0
        self.options: list[ProviderCallOptions | None] = []

    async def call(
        self,
        model: str,
        messages: list[dict],
        options: ProviderCallOptions | None = None,
    ) -> ProviderCallResult:
        self.calls += 1
        self.options.append(options)
        cap = options.max_tokens if options is not None and options.max_tokens is not None else 0
        if cap >= self.need_tokens:
            return ProviderCallResult(
                content=self.content,
                model=model,
                tokens_in=100,
                tokens_out=min(cap, 200),
                cost=self.cost,
                latency_ms=5,
            )
        return ProviderCallResult(
            content="",
            model=model,
            tokens_in=100,
            tokens_out=cap,
            cost=self.cost,
            latency_ms=7,
        )


def _cfg_path(
    tmp_path,
    *,
    provider: dict | None = None,
    extra: dict | None = None,
) -> str:
    provider = provider or {
        "name": "reasoner",
        "type": "openai-compat",
        "models": ["r"],
        "apiKey": "sk-x",
        "enabled": True,
    }
    body = {
        "providers": [provider],
        "knowledge": {"dir": str(tmp_path / "knowledge")},
        "privacy": {
            "enabled": True,
            "mode": "redact",
            "blockOnCritical": True,
            "auditLogPath": str(tmp_path / "audit.jsonl"),
            "crossingLogPath": str(tmp_path / "crossings.jsonl"),
        },
        "requestLog": {"enabled": True, "path": str(tmp_path / "requests.jsonl")},
        **(extra or {}),
    }
    p = str(tmp_path / "config.json")
    with open(p, "w", encoding="utf-8") as handle:
        json.dump(body, handle)
    return p


def _crossing_rows(tmp_path) -> list[dict]:
    path = tmp_path / "crossings.jsonl"
    if not path.exists():
        return []
    return read_crossings(str(path), limit=100)


def _log_rows(tmp_path) -> list[dict]:
    path = tmp_path / "requests.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _worker() -> FakeLocal:
    return FakeLocal(["DELEGATE write a complete migration plan for the service"])


def test_retry_policy_is_bounded_and_pure() -> None:
    unpriced = budget_for(max_cost=0.1, pricing=None, est_input_tokens=10)
    assert unpriced is not None and unpriced.token_cap is None
    assert unpriced.retry_cap(None, None) == REASONING_RETRY_CEILING
    assert unpriced.retry_cap(None, 4096) == REASONING_RETRY_CEILING
    # An explicit caller cap is never silently exceeded.
    assert unpriced.retry_cap(200, None) is None
    assert unpriced.retry_cap(200, 4096) is None
    # A priced budget limits the retry to what it can afford.
    priced = budget_for(max_cost=0.006, pricing=(0.0, 1.0), est_input_tokens=0)
    assert priced is not None and priced.token_cap == 6000
    assert priced.retry_cap(None, 4096) == 6000  # 2x 4096 = 8192 > $0.006
    assert priced.retry_cap(None, 6000) is None  # already at the affordable cap
    small = budget_for(max_cost=0.002, pricing=(0.0, 1.0), est_input_tokens=0)
    assert small is not None and small.token_cap == 2000
    assert small.retry_cap(None, 2000) is None  # budget-limited cap, cannot grow
    assert reasoning_retry_cap(800, allow=True) == 4096
    assert reasoning_retry_cap(None, allow=True) == REASONING_RETRY_CEILING
    assert reasoning_retry_cap(9000, allow=True) is None


async def test_uncapped_empty_reasoning_retries_once_and_wins(tmp_path) -> None:
    remote = BudgetedReasoner("reasoner", need_tokens=5000)
    router = await Outfall.init(
        _cfg_path(tmp_path),
        RouterDeps(local=_worker(), remotes=[remote]),
    )
    try:
        result = await router.chat_messages([{"role": "user", "content": "design a distributed migration"}])
        await router.request_log.flush()

        assert result.text == "the complete reasoned answer"
        assert result.crossed is True
        assert remote.calls == 2
        caps = [o.max_tokens if o else None for o in remote.options]
        assert caps == [None, REASONING_RETRY_CEILING]
        assert not any(e.type == "fallback" for e in result.events)

        rows = _crossing_rows(tmp_path)
        assert [(r["event"], r["attempt"]) for r in rows] == [
            ("prepared", 1),
            ("result", 1),
            ("prepared", 2),
            ("result", 2),
        ]
        assert [r["maxOutputTokens"] for r in rows if r["event"] == "prepared"] == [
            None,
            REASONING_RETRY_CEILING,
        ]
        first_result, second_result = [r for r in rows if r["event"] == "result"]
        assert first_result["ok"] is False
        assert "reasoning_only" in (first_result["error"] or "")
        assert "max_tokens unset (no Outfall cap)" in (first_result["error"] or "")
        assert second_result["ok"] is True

        logs = _log_rows(tmp_path)
        remote_rows = [r for r in logs if r["kind"] == "remote"]
        assert [(r["ok"], r["provider"], r["model"]) for r in remote_rows] == [
            (False, "reasoner", "r"),
            (True, "reasoner", "r"),
        ]
        assert "reasoning_only" in (remote_rows[0]["error"] or "")
        assert "max_tokens unset (no Outfall cap)" in (remote_rows[0]["error"] or "")
        assert remote_rows[0]["cost"] == 0
        assert remote_rows[0]["tokensOut"] == 0
        assert remote_rows[1]["tokensIn"] == 100
    finally:
        await router.stop()


async def test_explicit_small_max_tokens_is_respected_with_a_clear_error(tmp_path) -> None:
    remote = BudgetedReasoner("reasoner", need_tokens=1000)
    router = await Outfall.init(
        _cfg_path(tmp_path),
        RouterDeps(local=_worker(), remotes=[remote]),
    )
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "design a distributed migration"}],
            ChatMessagesOptions(max_tokens=200),
        )
        await router.request_log.flush()

        assert remote.calls == 1
        assert remote.options[0] is not None and remote.options[0].max_tokens == 200
        assert result.crossed is False
        assert "stayed on this" in result.text
        assert "reasoning_only" in result.text
        assert "empty answer" in result.text
        assert "max_tokens=200" in result.text
        assert "raise" in result.text.lower()

        rows = _crossing_rows(tmp_path)
        assert len(rows) == 2
        assert rows[1]["ok"] is False
        assert "max_tokens=200" in (rows[1]["error"] or "")

        remote_rows = [r for r in _log_rows(tmp_path) if r["kind"] == "remote"]
        assert len(remote_rows) == 1
        assert remote_rows[0]["ok"] is False
        assert remote_rows[0]["error"] and "max_tokens=200" in remote_rows[0]["error"]
        assert remote_rows[0]["tokensOut"] == 200
    finally:
        await router.stop()


async def test_normal_answer_is_not_retried(tmp_path) -> None:
    remote = FakeRemote("reasoner", result="plain answer")
    router = await Outfall.init(
        _cfg_path(tmp_path),
        RouterDeps(local=_worker(), remotes=[remote]),
    )
    try:
        result = await router.chat_messages([{"role": "user", "content": "design a distributed migration"}])
        assert result.text == "plain answer"
        assert len(remote.calls) == 1
        assert remote.options[0] is not None and remote.options[0].max_tokens is None
    finally:
        await router.stop()


async def test_priced_budget_caps_the_call_within_what_it_can_afford(tmp_path) -> None:
    """A priced budget caps the call at what it can afford and cannot retry past it."""
    remote = BudgetedReasoner("reasoner", need_tokens=6000)
    provider = {
        "name": "reasoner",
        "type": "openai-compat",
        "models": ["r"],
        "apiKey": "sk-x",
        "enabled": True,
        "pricing": {"inputPerMtok": 0.0, "outputPerMtok": 1.0},
    }
    cfg = _cfg_path(
        tmp_path,
        provider=provider,
        extra={"delegation": {"defaults": {"maxCost": 0.005}}},
    )
    router = await Outfall.init(cfg, RouterDeps(local=_worker(), remotes=[remote]))
    try:
        result = await router.chat_messages([{"role": "user", "content": "design a distributed migration"}])
        assert remote.calls == 1
        caps = [o.max_tokens if o else None for o in remote.options]
        assert caps == [5000]
        assert "reasoning_only" in result.text
        assert "max_tokens=5000" in result.text
        prepared = [r for r in _crossing_rows(tmp_path) if r["event"] == "prepared"]
        assert prepared and prepared[0]["maxOutputTokens"] == 5000
    finally:
        await router.stop()


async def test_uncapped_teacher_retries_reasoning_only_once(tmp_path) -> None:
    remote = BudgetedReasoner("deepseek", need_tokens=3000, content="call web_search with the city name")
    cfg = _cfg_path(
        tmp_path,
        provider={
            "name": "deepseek",
            "type": "openai-compat",
            "models": ["deepseek-chat"],
            "apiKey": "sk-x",
            "enabled": True,
        },
        extra={
            "teacher": {
                "targets": [{"provider": "deepseek", "model": "deepseek-chat"}],
                "maxAsksPerTask": 2,
            }
        },
    )
    router = await Outfall.init(cfg, RouterDeps(local=FakeLocal(["never"]), remotes=[remote]))
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "find weather in berlin"}],
            ChatMessagesOptions(target={"mode": "ask"}),
        )
        await router.request_log.flush()

        assert result.text.startswith("[teacher deepseek/deepseek-chat]")
        assert remote.calls == 2
        caps = [o.max_tokens if o else None for o in remote.options]
        assert caps == [None, REASONING_RETRY_CEILING]
        ask_rows = [r for r in _crossing_rows(tmp_path) if r["kind"] == "ask"]
        assert [(r["event"], r["maxOutputTokens"]) for r in ask_rows] == [
            ("prepared", None),
            ("result", None),
            ("prepared", REASONING_RETRY_CEILING),
            ("result", REASONING_RETRY_CEILING),
        ]
        first_result, second_result = [r for r in ask_rows if r["event"] == "result"]
        assert first_result["ok"] is False
        assert "reasoning_only" in (first_result["error"] or "")
        assert "max_tokens unset (no Outfall cap)" in (first_result["error"] or "")
        assert second_result["ok"] is True

        remote_rows = [r for r in _log_rows(tmp_path) if r["kind"] == "remote"]
        assert [(r["ok"], r["provider"]) for r in remote_rows] == [
            (False, "deepseek"),
            (True, "deepseek"),
        ]
        assert "reasoning_only" in (remote_rows[0]["error"] or "")
    finally:
        await router.stop()
