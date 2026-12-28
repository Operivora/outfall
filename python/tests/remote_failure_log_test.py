"""A failed remote attempt is visible in the request log (BE-H4).

The crossing ledger always recorded failures, but the request log — what
`outfall usage`, `/api/usage` and the dashboard read — had no `remote` row for
a failed non-stream call. Every failed attempt now writes one `ok=False` row
with the provider/model, estimated input tokens, known output tokens, cost 0
and the error; the existing mid-stream failure path keeps its single row.
"""

from __future__ import annotations

import json

from outfall.core.request_log import read_entries
from outfall.core.router import ChatMessagesOptions, Outfall, RouterDeps
from outfall.privacy.crossing import read_crossings
from outfall.providers.remote.base import (
    IRemoteProvider,
    ProviderCallOptions,
    ProviderCallResult,
)

from .helpers import FakeLocal

TOOL_BRIEF = "DELEGATE write a complete migration plan for the service"


class ErrorRemote(IRemoteProvider):
    type = "openai-compat"

    def __init__(self, name: str, message: str = "provider exploded") -> None:
        self.name = name
        self.message = message
        self.calls = 0

    async def call(
        self,
        model: str,
        messages: list[dict],
        options: ProviderCallOptions | None = None,
    ) -> ProviderCallResult:
        self.calls += 1
        raise RuntimeError(self.message)


class EmptyAlwaysRemote(IRemoteProvider):
    """Spends the whole output budget and always returns content=null."""

    type = "openai-compat"

    def __init__(self, name: str) -> None:
        self.name = name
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
        return ProviderCallResult(
            content="",
            model=model,
            tokens_in=80,
            tokens_out=cap,
            cost=0.0,
            latency_ms=9,
        )


class FailedThenOkRemote(IRemoteProvider):
    type = "openai-compat"

    def __init__(self, name: str, fail: bool) -> None:
        self.name = name
        self.fail = fail
        self.calls = 0

    async def call(
        self,
        model: str,
        messages: list[dict],
        options: ProviderCallOptions | None = None,
    ) -> ProviderCallResult:
        self.calls += 1
        if self.fail:
            raise RuntimeError("upstream 503")
        return ProviderCallResult(
            content=f"{self.name} answer",
            model=model,
            tokens_in=12,
            tokens_out=9,
            cost=0.002,
            latency_ms=11,
        )


class MidStreamRemote(IRemoteProvider):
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
        if options and options.on_token:
            for chunk in ("first ", "second"):
                maybe = options.on_token(chunk)
                if maybe is not None:
                    await maybe
        raise RuntimeError("connection reset by peer")


def _cfg_path(tmp_path, providers: list[dict]) -> str:
    body = {
        "providers": providers,
        "knowledge": {"dir": str(tmp_path / "knowledge")},
        "privacy": {
            "enabled": True,
            "mode": "redact",
            "blockOnCritical": True,
            "auditLogPath": str(tmp_path / "audit.jsonl"),
            "crossingLogPath": str(tmp_path / "crossings.jsonl"),
        },
        "requestLog": {"enabled": True, "path": str(tmp_path / "requests.jsonl")},
    }
    p = str(tmp_path / "config.json")
    with open(p, "w", encoding="utf-8") as handle:
        json.dump(body, handle)
    return p


def _provider(name: str, model: str = "m") -> dict:
    return {
        "name": name,
        "type": "openai-compat",
        "models": [model],
        "apiKey": "sk-x",
        "enabled": True,
    }


def _log_rows(tmp_path) -> list[dict]:
    path = tmp_path / "requests.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _crossing_rows(tmp_path) -> list[dict]:
    path = tmp_path / "crossings.jsonl"
    if not path.exists():
        return []
    return read_crossings(str(path), limit=100)


async def test_non_stream_provider_error_writes_one_failed_remote_row(tmp_path) -> None:
    remote = ErrorRemote("reasoner")
    router = await Outfall.init(
        _cfg_path(tmp_path, [_provider("reasoner", "r")]),
        RouterDeps(local=FakeLocal([TOOL_BRIEF]), remotes=[remote]),
    )
    try:
        result = await router.chat_messages([{"role": "user", "content": "design a distributed migration"}])
        await router.request_log.flush()

        assert result.crossed is False
        assert "stayed on this" in result.text
        assert "RuntimeError: provider exploded" in result.text
        assert remote.calls == 1

        rows = _log_rows(tmp_path)
        remote_rows = [r for r in rows if r["kind"] == "remote"]
        assert len(remote_rows) == 1
        row = remote_rows[0]
        assert row["ok"] is False
        assert row["provider"] == "reasoner" and row["model"] == "r"
        assert row["tokensIn"] > 0
        assert row["tokensOut"] == 0
        assert row["cost"] == 0
        assert row["latencyMs"] >= 0
        assert "RuntimeError: provider exploded" in (row["error"] or "")
        # The parsed view carries the error too, not only the raw JSONL line.
        parsed = next(e for e in read_entries(str(tmp_path / "requests.jsonl")) if e["kind"] == "remote")
        assert parsed["ok"] is False
        assert "provider exploded" in (parsed["error"] or "")

        crossing = [r for r in _crossing_rows(tmp_path) if r["event"] == "result"]
        assert len(crossing) == 1
        assert crossing[0]["ok"] is False
        assert "provider exploded" in (crossing[0]["error"] or "")
    finally:
        await router.stop()


async def test_reasoning_only_failures_write_one_row_per_attempt(tmp_path) -> None:
    remote = EmptyAlwaysRemote("reasoner")
    router = await Outfall.init(
        _cfg_path(tmp_path, [_provider("reasoner", "r")]),
        RouterDeps(local=FakeLocal([TOOL_BRIEF]), remotes=[remote]),
    )
    try:
        result = await router.chat_messages([{"role": "user", "content": "design a distributed migration"}])
        await router.request_log.flush()

        assert remote.calls == 2
        assert "reasoning_only" in result.text
        rows = [r for r in _log_rows(tmp_path) if r["kind"] == "remote"]
        assert len(rows) == 2
        assert [r["ok"] for r in rows] == [False, False]
        assert [r["tokensOut"] for r in rows] == [0, 8192]
        assert [r["cost"] for r in rows] == [0, 0]
        for row in rows:
            assert "reasoning_only" in (row["error"] or "")
            assert row["tokensIn"] > 0
            assert row["latencyMs"] == 9
        assert "max_tokens unset (no Outfall cap)" in rows[0]["error"]
        assert "max_tokens=8192" in rows[1]["error"]
        assert "bounded retry" in rows[1]["error"]

        crossing = [r for r in _crossing_rows(tmp_path) if r["event"] == "result"]
        assert len(crossing) == 2
        assert [r["ok"] for r in crossing] == [False, False]
    finally:
        await router.stop()


async def test_fallback_chain_writes_one_failed_row_per_attempt_plus_winner_row(tmp_path) -> None:
    primary = FailedThenOkRemote("primary", fail=True)
    secondary = FailedThenOkRemote("secondary", fail=True)
    backup = FailedThenOkRemote("backup", fail=False)
    router = await Outfall.init(
        _cfg_path(
            tmp_path,
            [_provider("primary", "p"), _provider("secondary", "s"), _provider("backup", "b")],
        ),
        RouterDeps(local=FakeLocal([TOOL_BRIEF]), remotes=[primary, secondary, backup]),
    )
    try:
        result = await router.chat_messages([{"role": "user", "content": "design a distributed migration"}])
        await router.request_log.flush()

        assert result.text == "backup answer"
        assert result.crossed is True
        rows = [r for r in _log_rows(tmp_path) if r["kind"] == "remote"]
        assert [(r["ok"], r["provider"], r["model"]) for r in rows] == [
            (False, "primary", "p"),
            (False, "secondary", "s"),
            (True, "backup", "b"),
        ]
        assert all((r["error"] or "").find("upstream 503") >= 0 for r in rows[:2])
        assert rows[0]["cost"] == 0 and rows[1]["cost"] == 0
        assert rows[2]["cost"] == 0.002
        assert rows[2]["tokensIn"] == 12 and rows[2]["tokensOut"] == 9
        assert rows[2]["error"] is None

        crossing_results = [r for r in _crossing_rows(tmp_path) if r["event"] == "result"]
        assert [(r["ok"], r["provider"]) for r in crossing_results] == [
            (False, "primary"),
            (False, "secondary"),
            (True, "backup"),
        ]
    finally:
        await router.stop()


async def test_midstream_failure_keeps_exactly_one_remote_row(tmp_path) -> None:
    remote = MidStreamRemote("primary")
    router = await Outfall.init(
        _cfg_path(tmp_path, [_provider("primary", "p")]),
        RouterDeps(local=FakeLocal([TOOL_BRIEF]), remotes=[remote]),
    )
    try:
        chunks: list[str] = []
        result = await router.chat_messages(
            [{"role": "user", "content": "design a distributed migration"}],
            ChatMessagesOptions(on_token=chunks.append),
        )
        await router.request_log.flush()

        assert result.status == 502
        assert chunks == ["first ", "second"]
        assert remote.calls == 1
        rows = [r for r in _log_rows(tmp_path) if r["kind"] == "remote"]
        assert len(rows) == 1
        row = rows[0]
        assert row["ok"] is False
        assert row["provider"] == "primary" and row["model"] == "p"
        assert row["tokensIn"] > 0
        assert row["tokensOut"] > 0
        assert row["cost"] == 0
        assert "connection reset by peer" in (row["error"] or "")
    finally:
        await router.stop()
