"""Backend hardening regressions (handoff P2/P3 + ADR-012 HW-3 wiring).

Pins the behaviours QA reported:

* `max_tokens: 0` / malformed caps are refused at every wire ingress and an
  explicit provider cap is never replaced by a default; omitted is uncapped.
* A failed reasoning-only attempt reports the provider's real cost/tokens and
  settles the quota hold instead of pretending the call was free.
* An operator-configured `teacher.maxOutputTokens` is explicit (no reasoning
  retry beyond it) and teacher calls obey the same priced budget as delegation.
* Cancelling an in-flight remote call releases the quota hold, closes the
  crossing record and writes one failed remote request-log row.
* Relayed tool calls obey `tool_choice` / `parallel_tool_calls` at the router
  and gateway boundary, and the router's consult affordance respects them.
* P3 fixes: `route_summary.gated` stays true with `legacyDelegation`, a
  placeholder brief with trailing punctuation is still refused, a retry whose
  ledger write fails says an earlier attempt crossed, and pi config is read
  with a UTF-8 BOM.
* HW-3 wiring: `local.gpuLayersExplicit` round-trips, `/api/status` carries the
  richer hardware dict, the launch endpoint passes through the plan fields, and
  the dashboard renders hardware + the applied plan.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
import respx

from outfall.cli import serve
from outfall.cli.connect import read_models
from outfall.contracts import LocalModelConfig
from outfall.core.config import ConfigManager
from outfall.core.handover import check_handover
from outfall.core.router import AUDIT_UNRECORDED, ChatMessagesOptions, Outfall, RouterDeps
from outfall.gateway.api import validate_patch
from outfall.gateway.gateway import LlmGateway
from outfall.privacy.crossing import CrossingLogError, read_crossings
from outfall.providers.local.base import GenerateResult
from outfall.providers.remote.anthropic import ANTHROPIC_BASE, AnthropicConfig, AnthropicProvider
from outfall.providers.remote.base import (
    IRemoteProvider,
    ProviderCallOptions,
    ProviderCallResult,
)
from outfall.providers.remote.openai_compat import (
    OpenAICompatConfig,
    OpenAICompatProvider,
)

from .helpers import FakeLocal, FakeRemote

AUTH = {"Authorization": "Bearer test-token", "Content-Type": "application/json"}
ANTHROPIC_AUTH = {"x-api-key": "test-token", "anthropic-version": "2023-06-01"}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a command",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
        },
    },
]


def _call(name: str, call_id: str = "call_1") -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": "{}"},
    }


def _cfg(tmp_path, *, providers: list[dict] | None = None, extra: dict | None = None) -> str:
    body = {
        "providers": providers
        if providers is not None
        else [
            {
                "name": "subq",
                "type": "openai-compat",
                "models": ["m"],
                "apiKey": "sk-x",
                "enabled": True,
            }
        ],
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
    path = str(tmp_path / "config.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(body, handle)
    return path


def _crossings(tmp_path) -> list[dict]:
    path = tmp_path / "crossings.jsonl"
    if not path.exists():
        return []
    return read_crossings(str(path), limit=100)


def _logs(tmp_path) -> list[dict]:
    path = tmp_path / "requests.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def _gateway(tmp_path, *, local=None, remotes=None, providers=None, extra=None):
    router = await Outfall.init(
        _cfg(tmp_path, providers=providers, extra=extra),
        RouterDeps(local=local or FakeLocal(["ok"]), remotes=remotes or []),
    )
    gw = LlmGateway(router, port=0, auth_token="test-token")
    await gw.start()
    return gw, router, gw.url


# ---------------------------------------------------------------------------
# P2-1: max_tokens validation and explicit provider caps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "body", "param"),
    [
        (
            "/v1/chat/completions",
            {"model": "router", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
            "max_tokens",
        ),
        (
            "/v1/chat/completions",
            {"model": "router", "messages": [{"role": "user", "content": "hi"}], "max_tokens": -5},
            "max_tokens",
        ),
        (
            "/v1/chat/completions",
            {"model": "router", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1.5},
            "max_tokens",
        ),
        (
            "/v1/chat/completions",
            {"model": "router", "messages": [{"role": "user", "content": "hi"}], "max_tokens": True},
            "max_tokens",
        ),
        (
            "/v1/chat/completions",
            {
                "model": "router",
                "messages": [{"role": "user", "content": "hi"}],
                "max_completion_tokens": 0,
            },
            "max_completion_tokens",
        ),
        (
            "/v1/responses",
            {"model": "router", "input": "hi", "max_output_tokens": 0},
            "max_output_tokens",
        ),
    ],
)
async def test_gateway_refuses_non_positive_or_malformed_max_tokens(
    tmp_path, path: str, body: dict, param: str
) -> None:
    local = FakeLocal(["must not be called"])
    gw, router, base = await _gateway(tmp_path, local=local)
    try:
        async with httpx.AsyncClient() as client:
            res = await client.post(
                f"{base}{path}",
                headers=AUTH,
                content=json.dumps(body),
            )
        assert res.status_code == 400, res.text
        assert param in res.text
        assert local.prompt_history == [], "a malformed cap must not reach the worker"
    finally:
        await gw.close()


async def test_anthropic_messages_refuses_zero_max_tokens(tmp_path) -> None:
    local = FakeLocal(["must not be called"])
    gw, router, base = await _gateway(tmp_path, local=local)
    try:
        async with httpx.AsyncClient() as client:
            res = await client.post(
                f"{base}/v1/messages",
                headers={**ANTHROPIC_AUTH, "Content-Type": "application/json"},
                content=json.dumps(
                    {
                        "model": "router",
                        "max_tokens": 0,
                        "messages": [{"role": "user", "content": "hi"}],
                    }
                ),
            )
        assert res.status_code == 400, res.text
        assert "max_tokens" in res.text
        assert local.prompt_history == []
    finally:
        await gw.close()


async def test_absent_max_tokens_stays_the_default(tmp_path) -> None:
    local = FakeLocal(["fine"])
    gw, router, base = await _gateway(tmp_path, local=local)
    try:
        async with httpx.AsyncClient() as client:
            res = await client.post(
                f"{base}/v1/chat/completions",
                headers=AUTH,
                content=json.dumps(
                    {"model": "router", "messages": [{"role": "user", "content": "hi"}]}
                ),
            )
        assert res.status_code == 200, res.text
        # Omitted max_tokens is uncapped for a remote; the local worker still
        # gets its own measured runaway-guard default.
        assert local.last_options is not None and local.last_options.max_tokens is not None
    finally:
        await gw.close()


@respx.mock
async def test_provider_does_not_replace_an_explicit_zero_cap_with_the_default() -> None:
    openai_route = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "m",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )
    )
    p = OpenAICompatProvider(OpenAICompatConfig(name="x", api_key="k"))
    try:
        await p.call("m", [{"role": "user", "content": "hi"}], ProviderCallOptions(max_tokens=0))
        assert json.loads(openai_route.calls.last.request.content)["max_tokens"] == 0
        await p.call("m", [{"role": "user", "content": "hi"}], ProviderCallOptions(max_tokens=7))
        assert json.loads(openai_route.calls.last.request.content)["max_tokens"] == 7
        await p.call("m", [{"role": "user", "content": "hi"}])
        # Uncapped: no artificial default ceiling is sent to an OpenAI-compatible
        # provider; the provider/model default applies (ADR-016).
        assert "max_tokens" not in json.loads(openai_route.calls.last.request.content)
    finally:
        await p.aclose()

    anthropic_route = respx.post(f"{ANTHROPIC_BASE}/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "claude",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )
    )
    a = AnthropicProvider(AnthropicConfig(name="a", api_key="k"))
    try:
        await a.call("claude", [{"role": "user", "content": "hi"}], ProviderCallOptions(max_tokens=0))
        assert json.loads(anthropic_route.calls.last.request.content)["max_tokens"] == 0
        await a.call("claude", [{"role": "user", "content": "hi"}], ProviderCallOptions(max_tokens=9))
        assert json.loads(anthropic_route.calls.last.request.content)["max_tokens"] == 9
        await a.call("claude", [{"role": "user", "content": "hi"}])
        # Anthropic requires the field; the provider sends its generous required
        # default (16384), not an Outfall spending ceiling.
        assert json.loads(anthropic_route.calls.last.request.content)["max_tokens"] == 16384
    finally:
        await a.aclose()


async def test_direct_remote_ledger_records_the_exact_cap_sent(tmp_path) -> None:
    remote = FakeRemote("subq", result="remote answer")
    gw, router, base = await _gateway(tmp_path, remotes=[remote])
    try:
        async with httpx.AsyncClient() as client:
            res = await client.post(
                f"{base}/v1/chat/completions",
                headers=AUTH,
                content=json.dumps(
                    {
                        "model": "subq/m",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 64,
                    }
                ),
            )
        assert res.status_code == 200, res.text
        assert remote.options[0] is not None and remote.options[0].max_tokens == 64
        prepared = [r for r in _crossings(tmp_path) if r["event"] == "prepared"]
        assert prepared and prepared[0]["maxOutputTokens"] == 64
    finally:
        await gw.close()


# ---------------------------------------------------------------------------
# P2-6: failed attempts with reported usage/cost are accounted truthfully
# ---------------------------------------------------------------------------


class _PricedEmptyRemote(IRemoteProvider):
    type = "openai-compat"

    def __init__(self, name: str, *, cost: float = 0.002, tokens_out: int = 4096) -> None:
        self.name = name
        self.cost = cost
        self.tokens_out = tokens_out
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
        return ProviderCallResult(
            content="",
            model=model,
            tokens_in=100,
            tokens_out=self.tokens_out,
            cost=self.cost,
            latency_ms=11,
        )


async def test_failed_reasoning_attempt_records_cost_and_settles_quota(tmp_path) -> None:
    remote = _PricedEmptyRemote("reasoner")
    provider = {
        "name": "reasoner",
        "type": "openai-compat",
        "models": ["r"],
        "apiKey": "sk-x",
        "enabled": True,
        "pricing": {"inputPerMtok": 0.0, "outputPerMtok": 1.0},
        "quota": {"window": "5h", "tokenLimit": 100000},
    }
    router = await Outfall.init(
        _cfg(
            tmp_path,
            providers=[provider],
            extra={"delegation": {"defaults": {"maxCost": 0.002}}},
        ),
        RouterDeps(
            local=FakeLocal(["DELEGATE write a complete migration plan for the service"]),
            remotes=[remote],
        ),
    )
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "design a distributed migration"}]
        )
        await router.request_log.flush()

        assert result.crossed is False
        assert remote.calls == 1, "cost 0.002 already spent the 0.002 budget; no retry"
        rows = _crossings(tmp_path)
        results = [r for r in rows if r["event"] == "result"]
        assert len(results) == 1
        assert results[0]["ok"] is False
        assert results[0]["cost"] == pytest.approx(0.002)
        assert results[0]["tokensOut"] == 4096
        assert "reasoning_only" in (results[0]["error"] or "")

        remote_rows = [r for r in _logs(tmp_path) if r["kind"] == "remote"]
        assert len(remote_rows) == 1
        assert remote_rows[0]["ok"] is False
        assert remote_rows[0]["cost"] == pytest.approx(0.002)
        assert remote_rows[0]["tokensIn"] == 100
        assert remote_rows[0]["tokensOut"] == 4096
        quota = router.quota.state("reasoner")
        assert quota is not None and quota.used == 100 + 4096
    finally:
        await router.stop()


async def test_failed_attempt_with_no_reported_usage_stays_free_and_releases_quota(
    tmp_path,
) -> None:
    class _BoomRemote(IRemoteProvider):
        type = "openai-compat"

        def __init__(self, name: str) -> None:
            self.name = name
            self.calls = 0

        async def call(
            self,
            model: str,
            messages: list[dict],
            options: ProviderCallOptions | None = None,
        ) -> ProviderCallResult:
            self.calls += 1
            raise RuntimeError("provider exploded")

    remote = _BoomRemote("reasoner")
    provider = {
        "name": "reasoner",
        "type": "openai-compat",
        "models": ["r"],
        "apiKey": "sk-x",
        "enabled": True,
        "quota": {"window": "5h", "tokenLimit": 100000},
    }
    router = await Outfall.init(
        _cfg(tmp_path, providers=[provider]),
        RouterDeps(
            local=FakeLocal(["DELEGATE write a complete migration plan for the service"]),
            remotes=[remote],
        ),
    )
    try:
        await router.chat_messages(
            [{"role": "user", "content": "design a distributed migration"}]
        )
        await router.request_log.flush()
        remote_rows = [r for r in _logs(tmp_path) if r["kind"] == "remote"]
        assert remote_rows[0]["cost"] == 0
        quota = router.quota.state("reasoner")
        assert quota is not None and quota.used == 0
    finally:
        await router.stop()


# ---------------------------------------------------------------------------
# P2-7: teacher explicit cap and priced budget
# ---------------------------------------------------------------------------


class _CapAwareTeacher(IRemoteProvider):
    type = "openai-compat"

    def __init__(self, name: str, *, need_tokens: int, content: str = "teacher instruction") -> None:
        self.name = name
        self.need_tokens = need_tokens
        self.content = content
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
                tokens_in=20,
                tokens_out=10,
                cost=0.001,
                latency_ms=3,
            )
        return ProviderCallResult(
            content="",
            model=model,
            tokens_in=20,
            tokens_out=cap,
            cost=0.0,
            latency_ms=3,
        )


async def test_explicit_teacher_cap_is_not_exceeded_by_a_retry(tmp_path) -> None:
    remote = _CapAwareTeacher("deepseek", need_tokens=3000)
    cfg = _cfg(
        tmp_path,
        providers=[
            {
                "name": "deepseek",
                "type": "openai-compat",
                "models": ["deepseek-chat"],
                "apiKey": "sk-x",
                "enabled": True,
            }
        ],
        extra={
            "teacher": {
                "targets": [{"provider": "deepseek", "model": "deepseek-chat"}],
                "maxOutputTokens": 500,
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

        assert remote.calls == 1
        assert remote.options[0] is not None and remote.options[0].max_tokens == 500
        assert "reasoning_only" in result.text
        assert "max_tokens=500" in result.text
        assert "teacher.maxOutputTokens" in result.text
        ask_rows = [r for r in _crossings(tmp_path) if r["kind"] == "ask"]
        assert [(r["event"], r["maxOutputTokens"]) for r in ask_rows] == [
            ("prepared", 500),
            ("result", 500),
        ]
    finally:
        await router.stop()


async def test_teacher_call_is_capped_by_its_priced_budget(tmp_path) -> None:
    remote = _CapAwareTeacher("deepseek", need_tokens=1, content="use web_search")
    cfg = _cfg(
        tmp_path,
        providers=[
            {
                "name": "deepseek",
                "type": "openai-compat",
                "models": ["deepseek-chat"],
                "apiKey": "sk-x",
                "enabled": True,
                "pricing": {"inputPerMtok": 0.0, "outputPerMtok": 1.0},
            }
        ],
        extra={
            "delegation": {"defaults": {"maxCost": 0.001}},
            "teacher": {
                "targets": [{"provider": "deepseek", "model": "deepseek-chat"}],
            },
        },
    )
    router = await Outfall.init(cfg, RouterDeps(local=FakeLocal(["never"]), remotes=[remote]))
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "find weather in berlin"}],
            ChatMessagesOptions(target={"mode": "ask"}),
        )
        assert result.text.startswith("[teacher deepseek/deepseek-chat]")
        assert remote.options[0] is not None and remote.options[0].max_tokens == 1000
        ask_rows = [r for r in _crossings(tmp_path) if r["kind"] == "ask"]
        assert ask_rows[0]["maxOutputTokens"] == 1000
    finally:
        await router.stop()


async def test_teacher_skips_with_an_honest_reason_when_unaffordable(tmp_path) -> None:
    remote = _CapAwareTeacher("deepseek", need_tokens=1)
    cfg = _cfg(
        tmp_path,
        providers=[
            {
                "name": "deepseek",
                "type": "openai-compat",
                "models": ["deepseek-chat"],
                "apiKey": "sk-x",
                "enabled": True,
                "pricing": {"inputPerMtok": 1000.0, "outputPerMtok": 1.0},
            }
        ],
        extra={
            "delegation": {"defaults": {"maxCost": 0.0001}},
            "teacher": {
                "targets": [{"provider": "deepseek", "model": "deepseek-chat"}],
            },
        },
    )
    router = await Outfall.init(cfg, RouterDeps(local=FakeLocal(["never"]), remotes=[remote]))
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "find weather in berlin"}],
            ChatMessagesOptions(target={"mode": "ask"}),
        )
        assert remote.calls == 0
        assert any(e.type == "budget_skip" for e in result.events)
        rejected = [e for e in result.events if e.type == "ask_rejected"]
        assert rejected and "budget-exhausted" in str(rejected[-1].data.get("reason") or "")
        assert _crossings(tmp_path) == []
    finally:
        await router.stop()


# ---------------------------------------------------------------------------
# P2-10: cancellation closes the hold, the crossing record and the log row
# ---------------------------------------------------------------------------


class _SlowRemote(IRemoteProvider):
    type = "openai-compat"

    def __init__(self, name: str, started: asyncio.Event) -> None:
        self.name = name
        self.started = started
        self.calls = 0

    async def call(
        self,
        model: str,
        messages: list[dict],
        options: ProviderCallOptions | None = None,
    ) -> ProviderCallResult:
        self.calls += 1
        self.started.set()
        await asyncio.sleep(60)
        raise AssertionError("unreachable")


async def test_cancelled_direct_remote_releases_quota_and_records_cancelled(tmp_path) -> None:
    started = asyncio.Event()
    remote = _SlowRemote("subq", started)
    provider = {
        "name": "subq",
        "type": "openai-compat",
        "models": ["m"],
        "apiKey": "sk-x",
        "enabled": True,
        "quota": {"window": "5h", "tokenLimit": 100000},
    }
    router = await Outfall.init(
        _cfg(tmp_path, providers=[provider]),
        RouterDeps(local=FakeLocal(["local"]), remotes=[remote]),
    )
    try:
        task = asyncio.create_task(
            router.chat_messages(
                [{"role": "user", "content": "answer remotely"}],
                ChatMessagesOptions(target={"mode": "remote", "provider": "subq", "model": "m"}),
            )
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await router.request_log.flush()

        rows = _crossings(tmp_path)
        assert [r["event"] for r in rows] == ["prepared", "result"]
        assert rows[-1]["ok"] is False
        assert "cancelled" in (rows[-1]["error"] or "")
        remote_rows = [r for r in _logs(tmp_path) if r["kind"] == "remote"]
        assert len(remote_rows) == 1
        assert remote_rows[0]["ok"] is False
        assert "cancelled" in (remote_rows[0]["error"] or "")
        quota = router.quota.state("subq")
        assert quota is not None and quota.used == 0
    finally:
        await router.stop()


async def test_cancelled_delegation_releases_quota_and_records_cancelled(tmp_path) -> None:
    started = asyncio.Event()
    remote = _SlowRemote("subq", started)
    provider = {
        "name": "subq",
        "type": "openai-compat",
        "models": ["m"],
        "apiKey": "sk-x",
        "enabled": True,
        "quota": {"window": "5h", "tokenLimit": 100000},
    }
    router = await Outfall.init(
        _cfg(tmp_path, providers=[provider]),
        RouterDeps(
            local=FakeLocal(["DELEGATE write a complete migration plan for the service"]),
            remotes=[remote],
        ),
    )
    try:
        task = asyncio.create_task(
            router.chat_messages([{"role": "user", "content": "design a distributed migration"}])
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await router.request_log.flush()

        rows = _crossings(tmp_path)
        assert [r["event"] for r in rows] == ["prepared", "result"]
        assert rows[-1]["ok"] is False
        assert "cancelled" in (rows[-1]["error"] or "")
        remote_rows = [r for r in _logs(tmp_path) if r["kind"] == "remote"]
        assert len(remote_rows) == 1 and remote_rows[0]["ok"] is False
        quota = router.quota.state("subq")
        assert quota is not None and quota.used == 0
    finally:
        await router.stop()


# ---------------------------------------------------------------------------
# P1-2: tool policy enforced on relayed calls, including the gateway surface
# ---------------------------------------------------------------------------


async def test_gateway_tool_choice_none_drops_relayed_calls(tmp_path) -> None:
    local = FakeLocal(
        [
            GenerateResult(
                text="",
                tool_calls=[_call("bash")],
                finish_reason="tool_calls",
                model_id="fake-1.5b",
            )
        ]
    )
    gw, router, base = await _gateway(tmp_path, local=local)
    try:
        async with httpx.AsyncClient() as client:
            res = await client.post(
                f"{base}/v1/chat/completions",
                headers=AUTH,
                content=json.dumps(
                    {
                        "model": "router",
                        "messages": [{"role": "user", "content": "summarise"}],
                        "tools": TOOLS,
                        "tool_choice": "none",
                    }
                ),
            )
        assert res.status_code == 200, res.text
        choice = res.json()["choices"][0]
        assert "tool_calls" not in choice["message"]
        assert choice["finish_reason"] != "tool_calls"
        assert choice["message"]["content"]
    finally:
        await gw.close()


async def test_gateway_named_tool_choice_keeps_only_the_forced_tool(tmp_path) -> None:
    local = FakeLocal(
        [
            GenerateResult(
                text="",
                tool_calls=[_call("write", "c1"), _call("bash", "c2")],
                finish_reason="tool_calls",
                model_id="fake-1.5b",
            )
        ]
    )
    gw, router, base = await _gateway(tmp_path, local=local)
    try:
        async with httpx.AsyncClient() as client:
            res = await client.post(
                f"{base}/v1/chat/completions",
                headers=AUTH,
                content=json.dumps(
                    {
                        "model": "router",
                        "messages": [{"role": "user", "content": "write it"}],
                        "tools": TOOLS,
                        "tool_choice": {"type": "function", "function": {"name": "write"}},
                    }
                ),
            )
        assert res.status_code == 200, res.text
        calls = res.json()["choices"][0]["message"]["tool_calls"]
        assert [c["function"]["name"] for c in calls] == ["write"]
    finally:
        await gw.close()


async def test_gateway_parallel_false_keeps_at_most_one_call(tmp_path) -> None:
    local = FakeLocal(
        [
            GenerateResult(
                text="",
                tool_calls=[_call("write", "c1"), _call("bash", "c2")],
                finish_reason="tool_calls",
                model_id="fake-1.5b",
            )
        ]
    )
    gw, router, base = await _gateway(tmp_path, local=local)
    try:
        async with httpx.AsyncClient() as client:
            res = await client.post(
                f"{base}/v1/chat/completions",
                headers=AUTH,
                content=json.dumps(
                    {
                        "model": "router",
                        "messages": [{"role": "user", "content": "do both"}],
                        "tools": TOOLS,
                        "parallel_tool_calls": False,
                    }
                ),
            )
        assert res.status_code == 200, res.text
        calls = res.json()["choices"][0]["message"]["tool_calls"]
        assert len(calls) == 1
        assert res.json()["choices"][0]["finish_reason"] == "tool_calls"
    finally:
        await gw.close()


async def test_tool_choice_none_does_not_execute_the_consult_affordance(tmp_path) -> None:
    from outfall.core.consult import CONSULT_TOOL_NAME

    consult_call = {
        "id": "c1",
        "type": "function",
        "function": {
            "name": CONSULT_TOOL_NAME,
            "arguments": json.dumps({"question": "how do I fix this?"}),
        },
    }
    local = FakeLocal(
        [
            GenerateResult(
                text="",
                tool_calls=[consult_call],
                finish_reason="tool_calls",
                model_id="fake-1.5b",
            )
        ]
    )
    teacher = FakeRemote("teacher", result="procedure")
    cfg = _cfg(
        tmp_path,
        providers=[
            {
                "name": "teacher",
                "type": "openai-compat",
                "models": ["t"],
                "apiKey": "sk-x",
                "enabled": True,
            }
        ],
        extra={"teacher": {"targets": [{"provider": "teacher", "model": "t"}]}},
    )
    router = await Outfall.init(cfg, RouterDeps(local=local, remotes=[teacher]))
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "summarise"}],
            ChatMessagesOptions(tools=TOOLS, tool_choice="none"),
        )
        assert teacher.calls == []
        assert not result.tool_calls
    finally:
        await router.stop()


# ---------------------------------------------------------------------------
# P3 fixes
# ---------------------------------------------------------------------------


async def test_route_summary_reports_gated_even_with_legacy_delegation(tmp_path) -> None:
    gw, router, base = await _gateway(tmp_path, extra={"legacyDelegation": True})
    try:
        async with httpx.AsyncClient() as client:
            res = await client.post(
                f"{base}/v1/chat/completions",
                headers=AUTH,
                content=json.dumps(
                    {"model": "router", "messages": [{"role": "user", "content": "hi"}]}
                ),
            )
        assert res.status_code == 200, res.text
        assert res.json()["outfall"]["gated"] is True
    finally:
        await gw.close()


def test_placeholder_brief_with_trailing_punctuation_is_refused() -> None:
    for brief in (
        "the task, written for someone who cannot see this machine.",
        "<The task, written for someone who cannot see this machine>!",
        '"the task, written for someone who cannot see this machine"',
    ):
        verdict = check_handover("build a landing page for our product", brief)
        assert verdict.refused and verdict.reason == "placeholder_brief"


async def test_ledger_failure_on_a_retry_says_an_earlier_attempt_crossed(tmp_path) -> None:
    class _AlwaysEmpty(IRemoteProvider):
        type = "openai-compat"

        def __init__(self, name: str) -> None:
            self.name = name
            self.calls = 0

        async def call(
            self,
            model: str,
            messages: list[dict],
            options: ProviderCallOptions | None = None,
        ) -> ProviderCallResult:
            self.calls += 1
            return ProviderCallResult(
                content="",
                model=model,
                tokens_in=50,
                tokens_out=4096,
                cost=0.0,
                latency_ms=2,
            )

    remote = _AlwaysEmpty("reasoner")
    router = await Outfall.init(
        _cfg(
            tmp_path,
            providers=[
                {
                    "name": "reasoner",
                    "type": "openai-compat",
                    "models": ["r"],
                    "apiKey": "sk-x",
                    "enabled": True,
                }
            ],
        ),
        RouterDeps(
            local=FakeLocal(["DELEGATE write a complete migration plan for the service"]),
            remotes=[remote],
        ),
    )
    original_write = router.crossings.write
    writes = 0

    async def flaky_write(record):
        nonlocal writes
        writes += 1
        if getattr(record, "event", None) == "prepared" and getattr(record, "attempt", 0) == 2:
            raise CrossingLogError("disk full")
        return await original_write(record)

    router.crossings.write = flaky_write  # type: ignore[method-assign]
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "design a distributed migration"}]
        )
        assert "earlier attempt had already crossed" in result.text
        assert "Nothing was sent" not in result.text
        assert remote.calls == 1
    finally:
        await router.stop()


def test_read_models_accepts_a_utf8_bom(tmp_path) -> None:
    path = tmp_path / "models.json"
    path.write_bytes(b'\xef\xbb\xbf{"providers": {"x": {"baseUrl": "http://x/v1"}}}')
    doc = read_models(path)
    assert doc["providers"]["x"]["baseUrl"] == "http://x/v1"


# ---------------------------------------------------------------------------
# HW-3: config / status / launch / dashboard wiring
# ---------------------------------------------------------------------------


async def test_gpu_layers_explicit_round_trips_through_config(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "local": {
                    "provider": "completions",
                    "modelPath": "m.gguf",
                    "nCtx": 4096,
                    "nGpuLayers": 0,
                    "gpuLayersExplicit": True,
                    "baseUrl": "http://127.0.0.1:8080/v1",
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = await ConfigManager.load(str(path))
    assert cfg.local.gpu_layers_explicit is True
    await cfg.save()
    reloaded = await ConfigManager.load(str(path))
    assert reloaded.local.n_gpu_layers == 0
    assert reloaded.local.gpu_layers_explicit is True

    default = LocalModelConfig(
        provider="completions",
        modelPath="m.gguf",
        nCtx=4096,
        baseUrl="http://127.0.0.1:8080/v1",
    )
    assert default.gpu_layers_explicit is False

    ok, err = validate_patch(
        {
            "local": {
                "provider": "completions",
                "modelPath": "m.gguf",
                "baseUrl": "http://127.0.0.1:8080/v1",
                "gpuLayersExplicit": "yes",
            }
        }
    )
    assert ok is False and "gpuLayersExplicit" in str(err)


@pytest.mark.parametrize(
    ("local_patch", "field"),
    [
        ({"nCtx": True}, "local.nCtx"),
        ({"nCtx": 4096.5}, "local.nCtx"),
        ({"nCtx": 4096.0}, "local.nCtx"),
        ({"nCtx": "4096"}, "local.nCtx"),
        ({"nCtx": None}, "local.nCtx"),
        ({"nCtx": 0}, "local.nCtx"),
        ({"nGpuLayers": True}, "local.nGpuLayers"),
        ({"nGpuLayers": 0.5}, "local.nGpuLayers"),
        ({"nGpuLayers": -2}, "local.nGpuLayers"),
        ({"nGpuLayers": "0"}, "local.nGpuLayers"),
        ({"nGpuLayers": None}, "local.nGpuLayers"),
        ({"gpuLayersExplicit": 1}, "local.gpuLayersExplicit"),
        ({"gpuLayersExplicit": "true"}, "local.gpuLayersExplicit"),
        ({"gpuLayersExplicit": None}, "local.gpuLayersExplicit"),
    ],
)
def test_config_patch_rejects_malformed_local_launch_fields(
    local_patch: dict, field: str
) -> None:
    ok, err = validate_patch(
        {
            "local": {
                "provider": "completions",
                "modelPath": "m.gguf",
                "baseUrl": "http://127.0.0.1:8080/v1",
                **local_patch,
            }
        }
    )
    assert ok is False
    assert field in str(err)


@pytest.mark.parametrize(
    ("local_patch", "expected"),
    [
        ({"nCtx": 1}, 1),
        ({"nCtx": 4096}, 4096),
        ({"nGpuLayers": -1}, -1),
        ({"nGpuLayers": 0}, 0),
        ({"nGpuLayers": 8}, 8),
        ({"gpuLayersExplicit": True}, True),
        ({"gpuLayersExplicit": False}, False),
    ],
)
def test_config_patch_accepts_valid_local_launch_fields(
    local_patch: dict, expected: int | bool
) -> None:
    ok, patch = validate_patch(
        {
            "local": {
                "provider": "completions",
                "modelPath": "m.gguf",
                "baseUrl": "http://127.0.0.1:8080/v1",
                **local_patch,
            }
        }
    )
    assert ok is True, patch
    assert isinstance(patch, dict)
    key = next(iter(local_patch))
    assert patch["local"][key] == expected


@pytest.mark.parametrize(
    ("local_patch", "field"),
    [
        ({"nCtx": True}, "local.nCtx"),
        ({"nCtx": 4096.5}, "local.nCtx"),
        ({"nGpuLayers": True}, "local.nGpuLayers"),
        ({"nGpuLayers": 0.5}, "local.nGpuLayers"),
        ({"gpuLayersExplicit": "yes"}, "local.gpuLayersExplicit"),
    ],
)
async def test_config_endpoint_refuses_malformed_local_launch_fields(
    tmp_path, local_patch: dict, field: str
) -> None:
    gw, router, base = await _gateway(tmp_path)
    before = router.config.local.model_dump(by_alias=True)
    try:
        async with httpx.AsyncClient() as client:
            res = await client.post(
                f"{base}/api/config",
                headers=AUTH,
                content=json.dumps(
                    {
                        "local": {
                            "provider": "openai",
                            "modelPath": "m",
                            **local_patch,
                        }
                    }
                ),
            )
        assert res.status_code == 400, res.text
        assert field in res.json()["error"]["message"]
        assert router.config.local.model_dump(by_alias=True) == before
    finally:
        await gw.close()


async def test_status_reports_the_rich_hardware_dict(tmp_path, monkeypatch) -> None:
    from outfall.core.runners import hardware as hw_mod
    from outfall.core.runners import manager as manager_mod

    rich = hw_mod.HardwareProbe(
        gpu=True,
        gpu_name="Quadro M4000",
        gpu_memory_gb=8.0,
        cpu_cores=8,
        cuda_available=True,
        mem_gb=32.0,
        gpu_backend="cuda",
        gpu_free_memory_gb=7.1,
        gpu_count=1,
        simd="avx2",
        cpu_model="Intel Xeon",
        physical_cores=4,
        gpu_vendor="nvidia",
        gpu_driver="580.65.06",
        cuda_major=13,
        accelerators=("cuda", "cuda-13", "cuda-12", "vulkan", "cpu"),
    )

    async def fake_probe(*args, **kwargs):
        return rich

    monkeypatch.setattr(hw_mod, "probe_async", fake_probe)
    monkeypatch.setattr(manager_mod, "probe_async", fake_probe)
    gw, router, base = await _gateway(tmp_path)
    try:
        async with httpx.AsyncClient() as client:
            res = await client.get(f"{base}/api/status", headers=AUTH)
            runners = await client.get(f"{base}/api/runners", headers=AUTH)
        assert res.status_code == 200, res.text
        hw = res.json()["hardware"]
        assert hw["gpuBackend"] == "cuda"
        assert hw["gpuFreeMemoryGb"] == 7.1
        assert hw["gpuCount"] == 1
        assert hw["physicalCores"] == 4
        assert hw["simd"] == "avx2"
        assert hw["cpuModel"] == "Intel Xeon"
        assert hw["gpuVendor"] == "nvidia"
        assert hw["gpuDriver"] == "580.65.06"
        assert hw["cudaMajor"] == 13
        assert hw["accelerators"] == ["cuda", "cuda-13", "cuda-12", "vulkan", "cpu"]
        assert runners.status_code == 200, runners.text
        runner_hw = runners.json()["hardware"]
        assert runner_hw["gpuVendor"] == "nvidia"
        assert runner_hw["gpuDriver"] == "580.65.06"
        assert runner_hw["cudaMajor"] == 13
        assert runner_hw["accelerators"] == ["cuda", "cuda-13", "cuda-12", "vulkan", "cpu"]
    finally:
        await gw.close()


async def test_status_and_dashboard_surface_cuda_compute_capability(
    tmp_path, monkeypatch
) -> None:
    """`cudaComputeCap` passes through /api/status and renders in the hardware panel."""
    from outfall.core.runners import hardware as hw_mod
    from outfall.core.runners import manager as manager_mod

    class _ComputeCapProbe:
        def to_dict(self) -> dict[str, object]:
            return {
                "gpu": True,
                "gpuName": "Quadro M4000",
                "gpuBackend": "cuda",
                "gpuVendor": "nvidia",
                "gpuDriver": "582.99",
                "cudaComputeCap": "5.2",
                "cudaMajor": 13,
                "accelerators": ["cuda", "cuda-13", "cuda-12", "vulkan", "cpu"],
            }

    async def fake_probe(*args, **kwargs):
        return _ComputeCapProbe()

    monkeypatch.setattr(hw_mod, "probe_async", fake_probe)
    monkeypatch.setattr(manager_mod, "probe_async", fake_probe)
    gw, router, base = await _gateway(tmp_path)
    try:
        async with httpx.AsyncClient() as client:
            res = await client.get(f"{base}/api/status", headers=AUTH)
            js = (await client.get(f"{base}/dashboard/app.js")).text
        assert res.status_code == 200, res.text
        assert res.json()["hardware"]["cudaComputeCap"] == "5.2"
        assert "cudaComputeCap" in js
        assert "compute capability" in js
    finally:
        await gw.close()


@pytest.mark.parametrize(
    "accelerator",
    [
        "cuda",
        "cuda-13",
        "cuda-13.5",
        "cuda-12",
        "cuda-12.8",
        "cuda-12.4",
        "sycl",
        "sycl-fp16",
        "sycl-fp32",
        "openvino",
        "rocm",
        "hip",
        "rocm-10.0",
        "opencl",
        "adreno",
        "opencl-adreno",
        "snapdragon",
        "vulkan",
        "metal",
        "cpu",
    ],
)
async def test_runtime_acquire_accepts_every_advertised_accelerator(
    tmp_path, accelerator: str
) -> None:
    seen: list[dict] = []

    class _StubRunners:
        async def acquire_runtime(self, params: dict, on_progress=None) -> dict:  # noqa: ANN001
            seen.append(dict(params))
            return {
                "ok": True,
                "binary": "/fake/llama-server",
                "source": "test",
                "accelerator": "cuda",
                "variant": "cuda-13.5",
                "requestedAccelerator": accelerator,
            }

    gw, router, base = await _gateway(tmp_path)
    gw.runners = _StubRunners()  # type: ignore[assignment]
    try:
        async with httpx.AsyncClient() as client:
            res = await client.post(
                f"{base}/api/runtime/acquire",
                headers=AUTH,
                content=json.dumps({"accelerator": accelerator, "download": False}),
            )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["variant"] == "cuda-13.5"
        assert body["accelerator"] == "cuda"
        assert body["requestedAccelerator"] == accelerator
        assert seen and seen[0]["accelerator"] == accelerator
        assert seen[0]["download"] is False
    finally:
        await gw.close()


async def test_runtime_acquire_allowlist_defers_to_the_llama_release_export(
    tmp_path, monkeypatch
) -> None:
    from outfall.core.runners import llama_release

    monkeypatch.setattr(
        llama_release, "SUPPORTED_ACCELERATORS", ("cuda", "custom-accel"), raising=False
    )
    seen: list[dict] = []

    class _StubRunners:
        async def acquire_runtime(self, params: dict, on_progress=None) -> dict:  # noqa: ANN001
            seen.append(dict(params))
            return {"ok": True, "accelerator": "cuda", "variant": "cuda-13.5"}

    gw, router, base = await _gateway(tmp_path)
    gw.runners = _StubRunners()  # type: ignore[assignment]
    try:
        async with httpx.AsyncClient() as client:
            accepted = await client.post(
                f"{base}/api/runtime/acquire",
                headers=AUTH,
                content=json.dumps({"accelerator": "custom-accel"}),
            )
            rejected = await client.post(
                f"{base}/api/runtime/acquire",
                headers=AUTH,
                content=json.dumps({"accelerator": "vulkan"}),
            )
        assert accepted.status_code == 200, accepted.text
        assert seen and seen[0]["accelerator"] == "custom-accel"
        assert rejected.status_code == 400, rejected.text
    finally:
        await gw.close()


async def test_runtime_acquire_rejects_an_unknown_accelerator(tmp_path) -> None:
    called = False

    class _StubRunners:
        async def acquire_runtime(self, params: dict, on_progress=None) -> dict:  # noqa: ANN001
            nonlocal called
            called = True
            return {"ok": True}

    gw, router, base = await _gateway(tmp_path)
    gw.runners = _StubRunners()  # type: ignore[assignment]
    try:
        async with httpx.AsyncClient() as client:
            res = await client.post(
                f"{base}/api/runtime/acquire",
                headers=AUTH,
                content=json.dumps({"accelerator": "tpu"}),
            )
        assert res.status_code == 400, res.text
        message = res.json()["error"]["message"]
        assert "accelerator must be one of" in message
        assert "cuda-13" in message and "hip" in message and "opencl-adreno" in message
        assert called is False
    finally:
        await gw.close()


async def test_launch_result_passes_through_plan_fields_and_explicit_marker(tmp_path) -> None:
    class _StubRunners:
        last: dict | None = None

        async def launch(self, model_id, runner_hint=None, n_ctx=None, n_gpu_layers=None, **extra):
            self.last = {
                "model": model_id,
                "runner": runner_hint,
                "nCtx": n_ctx,
                "nGpuLayers": n_gpu_layers,
                **extra,
            }
            return {
                "ok": True,
                "runner": "llama.cpp",
                "worker": model_id,
                "nCtx": 16384,
                "nGpuLayers": -1,
                "kvCacheType": "q8_0",
                "flashAttention": True,
                "note": "fits 8 GB free VRAM",
                "deviceWarning": None,
            }

    gw, router, base = await _gateway(tmp_path)
    stub = _StubRunners()
    gw.runners = stub  # type: ignore[assignment]
    try:
        async with httpx.AsyncClient() as client:
            res = await client.post(
                f"{base}/api/runner/launch",
                headers=AUTH,
                content=json.dumps(
                    {
                        "model": "granite.gguf",
                        "nCtx": 16384,
                        "nGpuLayers": 0,
                        "gpuLayersExplicit": True,
                    }
                ),
            )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["kvCacheType"] == "q8_0"
        assert body["flashAttention"] is True
        assert body["note"] == "fits 8 GB free VRAM"
        assert "deviceWarning" in body
        assert stub.last is not None and stub.last["gpu_layers_explicit"] is True
    finally:
        await gw.close()


async def test_dashboard_exposes_rich_hardware_and_applied_plan(tmp_path) -> None:
    gw, router, base = await _gateway(tmp_path)
    try:
        async with httpx.AsyncClient() as client:
            html = (await client.get(f"{base}/dashboard")).text
            js = (await client.get(f"{base}/dashboard/app.js")).text
        assert 'id="worker-plan"' in html
        for token in (
            "gpuBackend",
            "gpuFreeMemoryGb",
            "physicalCores",
            "renderWorkerPlan",
            "deviceWarning",
            "gpuLayersExplicit",
            # Explicit-0 fix: compare against the loaded value, not just "0".
            "loadedGpu",
            "w.kvCacheType",
            "w.flashAttention",
            # ADR-014 hardware identity + accelerator choices + asset variant.
            "gpuVendor",
            "gpuDriver",
            "cudaComputeCap",
            "cudaMajor",
            "accelerators",
            "variant",
            "runtime-accelerator",
            "runtime-acquire",
            "dataset.choices",
            "sel.focus()",
        ):
            assert token in js
        for token in ("runtime-accelerator", "runtime-acquire", "runtime-accelerators"):
            assert token in html
    finally:
        await gw.close()


# ---------------------------------------------------------------------------
# QA round 2 (Q2-6): teacher-cap explicitness, cancellation, launch API,
# plan surface, persisted explicit flag, audit wording
# ---------------------------------------------------------------------------


async def test_teacher_default_uncapped_keeps_bounded_retry_after_config_update(tmp_path) -> None:
    """A config edit re-validates serialized defaults; absent teacher cap stays uncapped and retryable."""
    remote = _CapAwareTeacher("deepseek", need_tokens=3000, content="teacher instruction")
    cfg = _cfg(
        tmp_path,
        providers=[
            {
                "name": "deepseek",
                "type": "openai-compat",
                "models": ["deepseek-chat"],
                "apiKey": "sk-x",
                "enabled": True,
            }
        ],
        extra={
            "teacher": {
                "targets": [{"provider": "deepseek", "model": "deepseek-chat"}],
                "maxAsksPerTask": 2,
            }
        },
    )
    router = await Outfall.init(cfg, RouterDeps(local=FakeLocal(["never"]), remotes=[remote]))
    try:
        await router.apply_config({"style": {"worker": "none"}})
        assert router._ask_cap_config() == (None, False)
        result = await router.chat_messages(
            [{"role": "user", "content": "find weather in berlin"}],
            ChatMessagesOptions(target={"mode": "ask"}),
        )
        assert remote.calls == 2, "uncapped teacher keeps one bounded reasoning retry"
        caps = [o.max_tokens if o else None for o in remote.options]
        assert caps == [None, 8192]
        assert result.text.startswith("[teacher deepseek/deepseek-chat]")
    finally:
        await router.stop()


async def test_explicit_teacher_cap_survives_config_update(tmp_path) -> None:
    remote = _CapAwareTeacher("deepseek", need_tokens=3000)
    cfg = _cfg(
        tmp_path,
        providers=[
            {
                "name": "deepseek",
                "type": "openai-compat",
                "models": ["deepseek-chat"],
                "apiKey": "sk-x",
                "enabled": True,
            }
        ],
        extra={
            "teacher": {
                "targets": [{"provider": "deepseek", "model": "deepseek-chat"}],
                "maxOutputTokens": 500,
            }
        },
    )
    router = await Outfall.init(cfg, RouterDeps(local=FakeLocal(["never"]), remotes=[remote]))
    try:
        await router.apply_config({"style": {"worker": "none"}})
        assert router._ask_cap_config() == (500, True)
        result = await router.chat_messages(
            [{"role": "user", "content": "find weather in berlin"}],
            ChatMessagesOptions(target={"mode": "ask"}),
        )
        assert remote.calls == 1
        assert remote.options[0] is not None and remote.options[0].max_tokens == 500
        assert "reasoning_only" in result.text and "max_tokens=500" in result.text
    finally:
        await router.stop()


async def test_cancelled_teacher_writes_failed_remote_row_and_releases_quota(tmp_path) -> None:
    started = asyncio.Event()
    remote = _SlowRemote("deepseek", started)
    provider = {
        "name": "deepseek",
        "type": "openai-compat",
        "models": ["deepseek-chat"],
        "apiKey": "sk-x",
        "enabled": True,
        "quota": {"window": "5h", "tokenLimit": 100000},
    }
    cfg = _cfg(
        tmp_path,
        providers=[provider],
        extra={"teacher": {"targets": [{"provider": "deepseek", "model": "deepseek-chat"}]}},
    )
    router = await Outfall.init(cfg, RouterDeps(local=FakeLocal(["never"]), remotes=[remote]))
    try:
        task = asyncio.create_task(
            router.chat_messages(
                [{"role": "user", "content": "find weather in berlin"}],
                ChatMessagesOptions(target={"mode": "ask"}),
            )
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await router.request_log.flush()

        rows = _crossings(tmp_path)
        assert [r["event"] for r in rows] == ["prepared", "result"]
        assert rows[-1]["ok"] is False
        assert "cancelled" in (rows[-1]["error"] or "")
        remote_rows = [r for r in _logs(tmp_path) if r["kind"] == "remote"]
        assert len(remote_rows) == 1
        assert remote_rows[0]["ok"] is False
        assert "cancelled" in (remote_rows[0]["error"] or "")
        quota = router.quota.state("deepseek")
        assert quota is not None and quota.used == 0
    finally:
        await router.stop()


@pytest.mark.parametrize(
    ("body", "param"),
    [
        ({"model": "g.gguf", "nCtx": 0}, "nCtx"),
        ({"model": "g.gguf", "nCtx": -1}, "nCtx"),
        ({"model": "g.gguf", "nCtx": 1.5}, "nCtx"),
        ({"model": "g.gguf", "nCtx": True}, "nCtx"),
        ({"model": "g.gguf", "nCtx": "8192"}, "nCtx"),
        ({"model": "g.gguf", "nCtx": None}, "nCtx"),
        ({"model": "g.gguf", "nGpuLayers": -2}, "nGpuLayers"),
        ({"model": "g.gguf", "nGpuLayers": True}, "nGpuLayers"),
        ({"model": "g.gguf", "nGpuLayers": 1.5}, "nGpuLayers"),
        ({"model": "g.gguf", "nGpuLayers": "0"}, "nGpuLayers"),
        ({"model": "g.gguf", "nGpuLayers": None}, "nGpuLayers"),
        ({"model": "g.gguf", "gpuLayersExplicit": "yes"}, "gpuLayersExplicit"),
        ({"model": "g.gguf", "gpuLayersExplicit": None}, "gpuLayersExplicit"),
    ],
)
async def test_launch_api_rejects_invalid_n_ctx_and_n_gpu_layers(
    tmp_path, body: dict, param: str
) -> None:
    gw, router, base = await _gateway(tmp_path)
    called = False

    class _NoLaunch:
        async def launch(self, *args: object, **kwargs: object) -> dict:
            nonlocal called
            called = True
            return {"ok": True}

    gw.runners = _NoLaunch()  # type: ignore[assignment]
    try:
        async with httpx.AsyncClient() as client:
            res = await client.post(
                f"{base}/api/runner/launch",
                headers=AUTH,
                content=json.dumps(body),
            )
        assert res.status_code == 400, res.text
        assert param in res.text
        assert called is False
    finally:
        await gw.close()


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"model": "g.gguf", "nGpuLayers": 0}, True),
        ({"model": "g.gguf", "nGpuLayers": -1}, True),
        ({"model": "g.gguf", "nGpuLayers": 0, "gpuLayersExplicit": False}, False),
        ({"model": "g.gguf", "nGpuLayers": 0, "gpuLayersExplicit": True}, True),
        ({"model": "g.gguf"}, False),
        ({"model": "g.gguf", "nCtx": 8192, "nGpuLayers": 0}, True),
    ],
)
async def test_launch_api_passes_gpu_layers_explicit(
    tmp_path, body: dict, expected: bool
) -> None:
    class _StubRunners:
        last: dict | None = None

        async def launch(self, model_id, runner_hint=None, n_ctx=None, n_gpu_layers=None, **extra):
            self.last = {
                "model": model_id,
                "runner": runner_hint,
                "nCtx": n_ctx,
                "nGpuLayers": n_gpu_layers,
                **extra,
            }
            return {"ok": True, "runner": "llama.cpp", "worker": model_id, "endpoint": "http://x/v1"}

    gw, router, base = await _gateway(tmp_path)
    stub = _StubRunners()
    gw.runners = stub  # type: ignore[assignment]
    try:
        async with httpx.AsyncClient() as client:
            res = await client.post(
                f"{base}/api/runner/launch",
                headers=AUTH,
                content=json.dumps(body),
            )
        assert res.status_code == 200, res.text
        assert stub.last is not None
        assert stub.last.get("gpu_layers_explicit") is expected
        if "nCtx" in body:
            assert stub.last["nCtx"] == body["nCtx"]
    finally:
        await gw.close()


async def test_status_and_snapshot_surface_applied_plan_and_warning(tmp_path) -> None:
    class _StubRunners:
        snapshot: dict | None = None

        async def launch(self, model_id, runner_hint=None, n_ctx=None, n_gpu_layers=None, **extra):
            return {
                "ok": True,
                "runner": "llama.cpp",
                "worker": model_id,
                "endpoint": "http://127.0.0.1:5555/v1",
                "nCtx": 16384,
                "nGpuLayers": -1,
                "kvCacheType": "q8_0",
                "flashAttention": True,
                "note": "fits 8 GB free VRAM",
                "deviceWarning": "GPU detected (M4000) but llama-server reports it is running on CPU",
            }

        async def snapshot_async(self) -> dict:
            return {
                "worker": {
                    "provider": "completions",
                    "modelPath": "g.gguf",
                    "nCtx": 4096,
                    "nGpuLayers": -1,
                    "baseUrl": "http://127.0.0.1:8080/v1",
                    "activeModel": "g.gguf",
                    "status": "loaded",
                    "alive": True,
                    "phase": "ready",
                },
                "models": [],
                "tasks": {},
                "runners": [],
                "hardware": {},
            }

    gw, router, base = await _gateway(
        tmp_path,
        extra={
            "local": {
                "provider": "completions",
                "modelPath": "g.gguf",
                "nCtx": 4096,
                "nGpuLayers": 0,
                "gpuLayersExplicit": True,
                "baseUrl": "http://127.0.0.1:8080/v1",
            }
        },
    )
    stub = _StubRunners()
    gw.runners = stub  # type: ignore[assignment]
    try:
        async with httpx.AsyncClient() as client:
            launched = await client.post(
                f"{base}/api/runner/launch",
                headers=AUTH,
                content=json.dumps({"model": "g.gguf", "nCtx": 16384, "nGpuLayers": -1}),
            )
            assert launched.status_code == 200, launched.text
            status = (await client.get(f"{base}/api/status", headers=AUTH)).json()
            snap = (await client.get(f"{base}/api/runners", headers=AUTH)).json()
        for container in (status["worker"], snap["worker"]):
            assert container["kvCacheType"] == "q8_0"
            assert container["flashAttention"] is True
            assert container["note"] == "fits 8 GB free VRAM"
            assert "running on CPU" in container["deviceWarning"]
            assert container["gpuLayersExplicit"] is True
        assert status["worker"]["nCtx"] == 16384
        assert status["worker"]["nGpuLayers"] == -1
        assert router._last_worker_plan is not None
    finally:
        await gw.close()


async def test_launch_result_syncs_gpu_layers_explicit_into_live_config(tmp_path) -> None:
    class _StubRunners:
        async def launch(self, model_id, runner_hint=None, n_ctx=None, n_gpu_layers=None, **extra):
            return {
                "ok": True,
                "runner": "llama.cpp",
                "worker": model_id,
                "endpoint": "http://x/v1",
                "nCtx": 4096,
                "nGpuLayers": 0,
                "gpuLayersExplicit": True,
            }

    gw, router, base = await _gateway(
        tmp_path,
        extra={
            "local": {
                "provider": "completions",
                "modelPath": "g.gguf",
                "nCtx": 4096,
                "nGpuLayers": 0,
                "gpuLayersExplicit": False,
                "baseUrl": "http://127.0.0.1:8080/v1",
            }
        },
    )
    gw.runners = _StubRunners()  # type: ignore[assignment]
    try:
        assert router.config.local.gpu_layers_explicit is False
        async with httpx.AsyncClient() as client:
            res = await client.post(
                f"{base}/api/runner/launch",
                headers=AUTH,
                content=json.dumps({"model": "g.gguf", "nGpuLayers": 0}),
            )
        assert res.status_code == 200, res.text
        assert router.config.local.gpu_layers_explicit is True
    finally:
        await gw.close()


def test_serve_persisted_gpu_layers_explicit_flag() -> None:
    legacy = LocalModelConfig(
        provider="completions",
        modelPath="m.gguf",
        nCtx=4096,
        nGpuLayers=0,
        baseUrl="http://127.0.0.1:8080/v1",
    )
    assert serve.persisted_gpu_layers_explicit(legacy) is False
    explicit = legacy.model_copy(update={"gpu_layers_explicit": True})
    assert serve.persisted_gpu_layers_explicit(explicit) is True
    auto = legacy.model_copy(update={"n_gpu_layers": -1})
    assert serve.persisted_gpu_layers_explicit(auto) is True
    gpu = legacy.model_copy(update={"n_gpu_layers": 8})
    assert serve.persisted_gpu_layers_explicit(gpu) is True


async def test_serve_launch_worker_passes_flag_and_prints_plan(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    class _Runners:
        def __init__(self) -> None:
            self.kwargs: dict | None = None
            self.result = {
                "ok": True,
                "runner": "llama.cpp",
                "worker": "m.gguf",
                "endpoint": "http://127.0.0.1:5555/v1",
                "nCtx": 8192,
                "nGpuLayers": 0,
                "kvCacheType": "q8_0",
                "flashAttention": True,
                "note": "CPU-only by request",
                "deviceWarning": "GPU detected (M4000) but this launch is CPU-only (nGpuLayers=0).",
            }

        async def launch(
            self, model_id, runner_hint=None, *, n_ctx=None, n_gpu_layers=None, **extra
        ):
            self.kwargs = {
                "model": model_id,
                "runner": runner_hint,
                "n_ctx": n_ctx,
                "n_gpu_layers": n_gpu_layers,
                **extra,
            }
            return self.result

    class _Gateway:
        def __init__(self, runners: _Runners) -> None:
            self.runners = runners

    legacy = LocalModelConfig(
        provider="completions",
        modelPath="m.gguf",
        nCtx=8192,
        nGpuLayers=0,
        baseUrl="http://127.0.0.1:8080/v1",
    )
    runners = _Runners()
    router = SimpleNamespace(_last_worker_plan=None)
    out = await serve.launch_worker(_Gateway(runners), router, legacy)
    assert out["ok"] is True
    assert runners.kwargs is not None
    assert runners.kwargs["gpu_layers_explicit"] is None
    assert runners.kwargs["from_persisted"] is True
    assert runners.kwargs["n_gpu_layers"] == 0
    err = capsys.readouterr().err
    assert "launch plan:" in err and "8192" in err and "q8_0" in err
    assert "launch note: CPU-only by request" in err
    assert "WARNING: GPU detected (M4000) but this launch is CPU-only" in err
    assert router._last_worker_plan["note"] == "CPU-only by request"
    assert router._last_worker_plan["deviceWarning"].startswith("GPU detected")

    # An explicit persisted CPU pin passes the marker through as explicit.
    explicit = legacy.model_copy(update={"gpu_layers_explicit": True})
    runners2 = _Runners()
    await serve.launch_worker(_Gateway(runners2), SimpleNamespace(_last_worker_plan=None), explicit)
    assert runners2.kwargs is not None and runners2.kwargs["gpu_layers_explicit"] is True
    assert runners2.kwargs["from_persisted"] is True


async def test_auto_ask_audit_refusal_surfaces_audit_unrecorded(tmp_path) -> None:
    """An unwritable audit log must say AUDIT_UNRECORDED, not NO_HANDOVER."""
    (tmp_path / "audit.jsonl").mkdir()
    ask = 'ASK {"goal":"find weather in berlin","tools":["web_search"],"attempt":null,"errorClass":null}'
    remote = FakeRemote("deepseek", result="teacher instruction")
    cfg = _cfg(
        tmp_path,
        providers=[
            {
                "name": "deepseek",
                "type": "openai-compat",
                "models": ["deepseek-chat"],
                "apiKey": "sk-x",
                "enabled": True,
            }
        ],
        extra={
            "teacher": {
                "targets": [{"provider": "deepseek", "model": "deepseek-chat"}],
                "maxAsksPerTask": 2,
            }
        },
    )
    router = await Outfall.init(cfg, RouterDeps(local=FakeLocal([ask]), remotes=[remote]))
    try:
        result = await router.chat("find weather in berlin")
        assert result.text == AUDIT_UNRECORDED
        assert "no handover" not in result.text.lower()
        assert remote.calls == []
        assert not (tmp_path / "crossings.jsonl").exists() or not (
            tmp_path / "crossings.jsonl"
        ).read_text(encoding="utf-8").strip()
        assert any(ev.type == "ask_rejected" for ev in result.events)
        assert any(
            ev.type == "crossing_skipped" and ev.data.get("reason") == "audit_unwritable"
            for ev in result.events
        )
    finally:
        await router.stop()


async def test_relay_guide_audit_refusal_emits_a_consistent_event(tmp_path) -> None:
    (tmp_path / "audit.jsonl").mkdir()
    teacher = FakeRemote("teacher", result="guide")
    cfg = _cfg(
        tmp_path,
        providers=[
            {
                "name": "teacher",
                "type": "openai-compat",
                "models": ["t"],
                "apiKey": "sk-x",
                "enabled": True,
            }
        ],
        extra={
            "teacher": {
                "targets": [{"provider": "teacher", "model": "t"}],
                "autoAsk": "on-tool-error",
            }
        },
    )
    local = FakeLocal(["recovered locally"])
    router = await Outfall.init(cfg, RouterDeps(local=local, remotes=[teacher]))
    messages = [
        {"role": "user", "content": "summarise the work so far"},
        {"role": "assistant", "content": "", "tool_calls": [_call("bash")]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Error: command not found"},
    ]
    try:
        result = await router.chat_messages(messages, ChatMessagesOptions(tools=TOOLS))
        assert result.text == "recovered locally"
        assert teacher.calls == []
        guide_events = [
            ev
            for ev in result.events
            if ev.type == "crossing_skipped" and ev.data.get("phase") == "guide"
        ]
        assert guide_events
        assert guide_events[0].data.get("reason") == "audit_unwritable"
        assert guide_events[0].data.get("text") == AUDIT_UNRECORDED
    finally:
        await router.stop()
