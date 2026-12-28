"""Direct remote model selection on prose turns (BE-H3).

`model: "<provider>"`, `"<provider>/<model>"` or a model id in an enabled
provider's list resolves to that remote. Before this fix the router still ran
the local worker first and only reached a provider after a DELEGATE line, so an
explicit remote selection silently answered locally. These tests pin the new
contract: no local worker call, the same privacy gate + prepared crossing
ledger + vault rehydration, a 400 before streaming when private, and an honest
non-crossing result when the named target is unavailable.
"""

from __future__ import annotations

import json
import re

import httpx
import pytest

from outfall.core.router import ChatMessagesOptions, Outfall, RouterDeps
from outfall.gateway.gateway import LlmGateway
from outfall.gateway.resolve import resolve_model, to_target
from outfall.privacy.crossing import read_crossings
from outfall.providers.remote.base import (
    IRemoteProvider,
    ProviderCallOptions,
    ProviderCallResult,
)

from .helpers import FakeLocal, FakeRemote

AUTH = {"Authorization": "Bearer test-token", "Content-Type": "application/json"}
ANTHROPIC_AUTH = {"x-api-key": "test-token", "anthropic-version": "2023-06-01"}

SUBQ = {
    "name": "subq",
    "type": "openai-compat",
    "models": ["subq-savant-1.4", "subq-savant-1.5"],
    "defaultModel": "subq-savant-1.5",
    "apiKey": "sk-x",
    "enabled": True,
    "temperature": 1.0,
}


class EchoRemote(IRemoteProvider):
    """Echo the sanitized task back, streaming in 2-char chunks when asked."""

    type = "openai-compat"

    def __init__(self, name: str = "subq") -> None:
        self.name = name
        self.calls: list[dict] = []
        self.options: list[ProviderCallOptions | None] = []

    async def call(
        self,
        model: str,
        messages: list[dict],
        options: ProviderCallOptions | None = None,
    ) -> ProviderCallResult:
        self.calls.append({"model": model, "messages": messages})
        self.options.append(options)
        text = str(messages[-1].get("content") or "")
        if options and options.on_token:
            for i in range(0, len(text), 2):
                maybe = options.on_token(text[i : i + 2])
                if maybe is not None:
                    await maybe
        return ProviderCallResult(
            content=text,
            model=model,
            tokens_in=10,
            tokens_out=max(1, len(text) // 4),
            cost=0.01,
            latency_ms=5,
        )


def _cfg_path(tmp_path, *, providers: list[dict] | None = None, extra: dict | None = None) -> str:
    body = {
        "providers": [dict(SUBQ)] if providers is None else providers,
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


async def _start(tmp_path, *, local=None, remotes=None, providers=None, extra=None):
    router = await Outfall.init(
        _cfg_path(tmp_path, providers=providers, extra=extra),
        RouterDeps(local=local or FakeLocal(["local must not answer"]), remotes=remotes or []),
    )
    gw = LlmGateway(router, port=0, auth_token="test-token")
    await gw.start()
    return gw, router, gw.url


async def _post(base: str, path: str, payload: dict, headers: dict | None = None) -> httpx.Response:
    async with httpx.AsyncClient(timeout=30) as client:
        return await client.post(
            f"{base}{path}",
            headers={**AUTH, **(headers or {})},
            content=json.dumps(payload),
        )


def _crossing_rows(tmp_path, name: str = "crossings.jsonl") -> list[dict]:
    path = tmp_path / name
    if not path.exists():
        return []
    return read_crossings(str(path), limit=100)


def _log_rows(tmp_path, name: str = "requests.jsonl") -> list[dict]:
    path = tmp_path / name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.parametrize("model_id", ["subq/subq-savant-1.4", "subq-savant-1.4"])
async def test_direct_remote_by_provider_model_and_bare_model_id_skips_the_worker(tmp_path, model_id: str) -> None:
    local = FakeLocal(["local must not answer"])
    remote = FakeRemote("subq", result="remote specialist answer")
    router = await Outfall.init(
        _cfg_path(tmp_path),
        RouterDeps(local=local, remotes=[remote]),
    )
    try:
        target = to_target(resolve_model(model_id, router))
        assert target == {"mode": "remote", "provider": "subq", "model": "subq-savant-1.4"}
        result = await router.chat_messages(
            [{"role": "user", "content": "design a migration plan"}],
            ChatMessagesOptions(target=target),
        )
        await router.request_log.flush()

        assert result.text == "remote specialist answer"
        assert local.prompt_history == []  # the local worker never ran
        assert len(remote.calls) == 1
        assert remote.calls[0]["model"] == "subq-savant-1.4"
        assert remote.calls[0]["messages"][-1]["content"] == "design a migration plan"
        assert result.crossed is True
        assert result.crossing is not None
        assert result.crossing["provider"] == "subq"
        assert any(e.type == "privacy_sanitized" for e in result.events)
        assert any(e.type == "crossing_recorded" for e in result.events)

        rows = _crossing_rows(tmp_path)
        assert [r["event"] for r in rows] == ["prepared", "result"]
        assert rows[0]["provider"] == "subq" and rows[0]["model"] == "subq-savant-1.4"
        assert rows[0]["reason"] == "direct remote selection: subq/subq-savant-1.4"
        assert rows[1]["ok"] is True

        logs = _log_rows(tmp_path)
        remote_rows = [r for r in logs if r["kind"] == "remote"]
        assert len(remote_rows) == 1 and remote_rows[0]["ok"] is True
        assert remote_rows[0]["provider"] == "subq"
        assert remote_rows[0]["model"] == "subq-savant-1.4"
        turn = next(r for r in logs if r["kind"] == "request")
        assert turn["outcome"] == "delegated"
    finally:
        await router.stop()


async def test_provider_name_uses_its_default_model(tmp_path) -> None:
    local = FakeLocal(["local must not answer"])
    remote = FakeRemote("subq", result="default model answer")
    router = await Outfall.init(
        _cfg_path(tmp_path),
        RouterDeps(local=local, remotes=[remote]),
    )
    try:
        target = to_target(resolve_model("subq", router))
        assert target == {"mode": "remote", "provider": "subq", "model": "subq-savant-1.5"}
        result = await router.chat_messages(
            [{"role": "user", "content": "summarise this design"}],
            ChatMessagesOptions(target=target),
        )
        assert result.text == "default model answer"
        assert local.prompt_history == []
        assert len(remote.calls) == 1
        assert remote.calls[0]["model"] == "subq-savant-1.5"
    finally:
        await router.stop()


async def test_unknown_model_still_resolves_to_auto(tmp_path) -> None:
    local = FakeLocal(["local answer"])
    remote = FakeRemote("subq", result="remote answer")
    router = await Outfall.init(
        _cfg_path(tmp_path),
        RouterDeps(local=local, remotes=[remote]),
    )
    try:
        assert to_target(resolve_model("not-a-real-model", router)) == {"mode": "auto"}
        result = await router.chat_messages(
            [{"role": "user", "content": "hello"}],
            ChatMessagesOptions(target={"mode": "auto"}),
        )
        assert result.text == "local answer"
        assert len(remote.calls) == 0
    finally:
        await router.stop()


async def test_direct_remote_on_chat_completions_wire(tmp_path) -> None:
    local = FakeLocal(["local must not answer"])
    remote = FakeRemote("subq", result="wire remote answer")
    gw, router, base = await _start(tmp_path, local=local, remotes=[remote])
    try:
        res = await _post(
            base,
            "/v1/chat/completions",
            {
                "model": "subq/subq-savant-1.4",
                "messages": [{"role": "user", "content": "design a queue"}],
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["choices"][0]["message"]["content"] == "wire remote answer"
        assert body["model"] == "subq-savant-1.4"
        assert body["outfall"]["route"] == "remote"
        assert body["outfall"]["provider"] == "subq"
        assert body["outfall"]["crossed"] is True
        assert local.prompt_history == []
        assert len(remote.calls) == 1
    finally:
        await gw.close()
        await router.stop()


async def test_direct_remote_streams_through_the_vault(tmp_path) -> None:
    """Streaming a direct remote turn still rehydrates placeholders per token."""
    local = FakeLocal(["local must not answer"])
    remote = EchoRemote("subq")
    gw, router, base = await _start(tmp_path, local=local, remotes=[remote])
    try:
        res = await _post(
            base,
            "/v1/chat/completions",
            {
                "model": "subq",
                "stream": True,
                "messages": [{"role": "user", "content": "write to alice@example.com about the plan"}],
            },
        )
        assert res.status_code == 200
        assert "text/event-stream" in res.headers["content-type"]
        chunks = [json.loads(m.group(1)) for m in re.finditer(r"^data: (\{.*\})$", res.text, re.MULTILINE)]
        content = "".join(str(c["choices"][0]["delta"].get("content") or "") for c in chunks if c.get("choices"))
        assert "alice@example.com" in content
        assert "[email]" not in content
        assert local.prompt_history == []
        # The remote walked the gate: it never saw the raw address.
        sent = json.dumps(remote.calls[0]["messages"])
        assert "alice@example.com" not in sent
        crossing_text = (tmp_path / "crossings.jsonl").read_text(encoding="utf-8")
        assert "alice@example.com" not in crossing_text
    finally:
        await gw.close()
        await router.stop()


SURFACES = {
    "chat": (
        "/v1/chat/completions",
        {"model": "subq/subq-savant-1.4", "messages": [{"role": "user", "content": "hello"}]},
        AUTH,
    ),
    "anthropic": (
        "/v1/messages",
        {
            "model": "subq/subq-savant-1.4",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hello"}],
        },
        ANTHROPIC_AUTH,
    ),
    "responses": (
        "/v1/responses",
        {"model": "subq/subq-savant-1.4", "input": "hello"},
        AUTH,
    ),
}


@pytest.mark.parametrize("surface", sorted(SURFACES))
@pytest.mark.parametrize("stream", [False, True])
async def test_private_direct_remote_is_a_json_400_with_no_crossing(tmp_path, surface: str, stream: bool) -> None:
    local = FakeLocal(["local must not answer"])
    remote = FakeRemote("subq", result="must not be called")
    gw, router, base = await _start(tmp_path, local=local, remotes=[remote])
    path, payload, headers = SURFACES[surface]
    try:
        res = await _post(
            base,
            path,
            {**payload, "stream": stream},
            headers={**headers, "x-outfall-private": "true"},
        )
        assert res.status_code == 400
        assert res.headers["content-type"].startswith("application/json")
        assert "private mode forbids selecting a remote model" in res.text
        assert remote.calls == []
        assert local.prompt_history == []
        assert _crossing_rows(tmp_path) == []
        assert [r for r in _log_rows(tmp_path) if r["kind"] == "remote"] == []
    finally:
        await gw.close()
        await router.stop()


async def test_router_private_remote_is_a_400_belt_and_braces(tmp_path) -> None:
    local = FakeLocal(["local must not answer"])
    remote = FakeRemote("subq", result="must not be called")
    router = await Outfall.init(
        _cfg_path(tmp_path),
        RouterDeps(local=local, remotes=[remote]),
    )
    try:
        target = to_target(resolve_model("subq/subq-savant-1.4", router))
        result = await router.chat_messages(
            [{"role": "user", "content": "hello"}],
            ChatMessagesOptions(target=target, private=True),
        )
        assert result.status == 400
        assert "private mode forbids selecting a remote model" in result.text
        assert remote.calls == []
        assert local.prompt_history == []
        assert _crossing_rows(tmp_path) == []
    finally:
        await router.stop()


async def test_default_private_refuses_direct_remote(tmp_path) -> None:
    local = FakeLocal(["local must not answer"])
    remote = FakeRemote("subq", result="must not be called")
    gw, router, base = await _start(
        tmp_path,
        local=local,
        remotes=[remote],
        extra={"privacy": {"enabled": True, "mode": "redact", "defaultPrivate": True}},
    )
    try:
        res = await _post(
            base,
            "/v1/chat/completions",
            {"model": "subq", "messages": [{"role": "user", "content": "hello"}]},
        )
        assert res.status_code == 400
        assert "private mode forbids selecting a remote model" in res.text
        assert remote.calls == []
        assert _crossing_rows(tmp_path) == []
    finally:
        await gw.close()
        await router.stop()


async def test_unreachable_named_target_is_an_honest_non_crossing_result(tmp_path) -> None:
    local = FakeLocal(["local must not answer"])
    # Provider is configured (so resolve_model sees it) but no adapter for
    # `subq` is registered.
    other = FakeRemote("other", result="must not be called")
    router = await Outfall.init(
        _cfg_path(tmp_path),
        RouterDeps(local=local, remotes=[other]),
    )
    try:
        target = to_target(resolve_model("subq/subq-savant-1.4", router))
        assert target["mode"] == "remote"
        result = await router.chat_messages(
            [{"role": "user", "content": "design a migration plan"}],
            ChatMessagesOptions(target=target),
        )
        assert result.crossed is False
        assert result.status is None
        assert "not available on this gateway" in result.text
        assert "stayed on this machine" in result.text
        assert local.prompt_history == []
        assert other.calls == []
        assert _crossing_rows(tmp_path) == []
        assert any(e.type == "crossing_skipped" for e in result.events)
        assert not any(e.type == "error" for e in result.events)
    finally:
        await router.stop()


async def test_tool_turn_with_explicit_remote_still_gets_the_retired_400(tmp_path) -> None:
    local = FakeLocal(["local must not answer"])
    remote = FakeRemote("subq", result="must not be called")
    router = await Outfall.init(
        _cfg_path(tmp_path),
        RouterDeps(local=local, remotes=[remote]),
    )
    try:
        target = to_target(resolve_model("subq/subq-savant-1.4", router))
        result = await router.chat_messages(
            [{"role": "user", "content": "read the file"}],
            ChatMessagesOptions(
                target=target,
                tools=[{"type": "function", "function": {"name": "read", "parameters": {}}}],
            ),
        )
        assert result.status == 400
        assert "Remote tool relay is retired" in result.text
        assert remote.calls == []
        assert local.prompt_history == []
        assert _crossing_rows(tmp_path) == []
    finally:
        await router.stop()


async def test_metadata_private_is_not_the_private_marker(tmp_path) -> None:
    local = FakeLocal(["local must not answer"])
    remote = FakeRemote("subq", result="remote answer")
    gw, router, base = await _start(tmp_path, local=local, remotes=[remote])
    try:
        anthropic = await _post(
            base,
            "/v1/messages",
            {
                "model": "subq/subq-savant-1.4",
                "max_tokens": 64,
                "metadata": {"private": True},
                "messages": [{"role": "user", "content": "hello"}],
            },
            headers=ANTHROPIC_AUTH,
        )
        assert anthropic.status_code == 200
        assert anthropic.json()["content"][0]["text"] == "remote answer"

        chat = await _post(
            base,
            "/v1/chat/completions",
            {
                "model": "subq/subq-savant-1.4",
                "metadata": {"private": True},
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        assert chat.status_code == 400
        assert "unsupported parameter" in chat.json()["error"]["message"]
        assert "metadata" in chat.json()["error"]["message"]
    finally:
        await gw.close()
        await router.stop()
