"""F12 regression — local worker turns have a default output cap.

Without a caller `max_tokens`, a 3B GGUF answered 2,050 tokens of repeated JSON
in 281 s on the CPU field box. A missing `max_tokens` now defaults to 1024 (the
completion host's own fallback); a caller's explicit value still wins up to the
worker ceiling and the room left in its context. The cap applies on prose and
tool-relay generations and on all three wire surfaces.
"""

from __future__ import annotations

import json

import httpx

from outfall.core.router import (
    DEFAULT_WORKER_MAX_TOKENS,
    MAX_WORKER_TOKENS,
    Outfall,
    RouterDeps,
    _worker_output_cap,
)
from outfall.gateway.gateway import LlmGateway
from outfall.providers.local.base import GenerateResult

from .helpers import FakeLocal

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
        },
    }
]


def test_output_cap_defaults_and_callers_win_within_bounds() -> None:
    assert DEFAULT_WORKER_MAX_TOKENS == 1024
    assert _worker_output_cap(None, 8000) == 1024
    assert _worker_output_cap(0, 8000) == 1024
    assert _worker_output_cap(256, 8000) == 256
    assert _worker_output_cap(1500, 8000) == 1500
    assert _worker_output_cap(32768, 8000) == MAX_WORKER_TOKENS
    assert _worker_output_cap(None, 400) == 400
    assert _worker_output_cap(4096, 300) == 300


async def _router(tmp_path, local: FakeLocal) -> Outfall:  # noqa: ANN001
    return await Outfall.init(str(tmp_path / "config.json"), RouterDeps(local=local))


async def test_prose_turn_without_max_tokens_gets_the_default_cap(tmp_path) -> None:  # noqa: ANN001
    local = FakeLocal(["hi"])
    router = await _router(tmp_path, local)
    try:
        await router.chat_messages([{"role": "user", "content": "hello"}])
        assert local.last_options is not None
        assert local.last_options.max_tokens == DEFAULT_WORKER_MAX_TOKENS
    finally:
        await router.stop()


async def test_prose_turn_honours_explicit_lower_and_caps_a_higher_request(tmp_path) -> None:  # noqa: ANN001
    from outfall.core.router import ChatMessagesOptions

    local = FakeLocal(["hi", "hi"])
    router = await _router(tmp_path, local)
    try:
        await router.chat_messages(
            [{"role": "user", "content": "hello"}], ChatMessagesOptions(max_tokens=256)
        )
        assert local.last_options is not None and local.last_options.max_tokens == 256

        await router.chat_messages(
            [{"role": "user", "content": "hello"}], ChatMessagesOptions(max_tokens=4096)
        )
        assert local.last_options is not None and local.last_options.max_tokens == MAX_WORKER_TOKENS
    finally:
        await router.stop()


async def test_tool_relay_turn_without_max_tokens_gets_the_default_cap(tmp_path) -> None:  # noqa: ANN001
    from outfall.core.router import ChatMessagesOptions

    local = FakeLocal([GenerateResult(text="", tool_calls=[])])
    router = await _router(tmp_path, local)
    try:
        await router.chat_messages(
            [{"role": "user", "content": "list files"}],
            ChatMessagesOptions(tools=TOOLS),
        )
        assert local.last_options is not None
        assert local.last_options.max_tokens == DEFAULT_WORKER_MAX_TOKENS

        local.responses = [GenerateResult(text="", tool_calls=[])]
        await router.chat_messages(
            [{"role": "user", "content": "list files"}],
            ChatMessagesOptions(tools=TOOLS, max_tokens=300),
        )
        assert local.last_options is not None and local.last_options.max_tokens == 300
    finally:
        await router.stop()


async def _gateway(tmp_path, local: FakeLocal) -> tuple[LlmGateway, Outfall, str]:  # noqa: ANN001
    router = await _router(tmp_path, local)
    gw = LlmGateway(router, port=0, auth_token="test-token")
    await gw.start()
    return gw, router, gw.url


def _auth(path: str) -> dict[str, str]:
    headers = {"Authorization": "Bearer test-token", "Content-Type": "application/json"}
    if path == "/v1/messages":
        headers["x-api-key"] = "test-token"
        headers["anthropic-version"] = "2023-06-01"
    return headers


async def _post(base: str, path: str, payload: dict) -> httpx.Response:
    async with httpx.AsyncClient(timeout=30) as client:
        return await client.post(
            f"{base}{path}", headers=_auth(path), content=json.dumps(payload)
        )


async def test_all_three_wire_surfaces_default_cap_local_worker(tmp_path) -> None:  # noqa: ANN001
    """OpenAI Chat, Responses and Anthropic Messages all reach the default cap."""
    local = FakeLocal(["ok", "ok", "ok"], context_max=32768)
    gw, router, base = await _gateway(tmp_path, local)
    try:
        r1 = await _post(
            base,
            "/v1/chat/completions",
            {"model": "router", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r1.status_code == 200
        assert local.last_options is not None
        assert local.last_options.max_tokens == DEFAULT_WORKER_MAX_TOKENS

        r2 = await _post(
            base,
            "/v1/responses",
            {"model": "router", "input": "hi"},
        )
        assert r2.status_code == 200
        assert local.last_options is not None
        assert local.last_options.max_tokens == DEFAULT_WORKER_MAX_TOKENS

        r3 = await _post(
            base,
            "/v1/messages",
            {"model": "router", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r3.status_code == 200, r3.text
        assert local.last_options is not None
        assert local.last_options.max_tokens == DEFAULT_WORKER_MAX_TOKENS
    finally:
        await gw.close()
        await router.stop()


async def test_streaming_and_explicit_max_tokens_on_the_wire(tmp_path) -> None:  # noqa: ANN001
    local = FakeLocal(["hello there", "hello there", "hello there"], context_max=32768)
    gw, router, base = await _gateway(tmp_path, local)
    try:
        # streaming with no max_tokens gets the default cap too
        streamed = await _post(
            base,
            "/v1/chat/completions",
            {
                "model": "router",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert streamed.status_code == 200
        assert local.last_options is not None
        assert local.last_options.max_tokens == DEFAULT_WORKER_MAX_TOKENS

        # explicit lower wins
        low = await _post(
            base,
            "/v1/chat/completions",
            {
                "model": "router",
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert low.status_code == 200
        assert local.last_options is not None and local.last_options.max_tokens == 128

        # explicit higher is bounded by the worker ceiling
        high = await _post(
            base,
            "/v1/messages",
            {
                "model": "router",
                "max_tokens": 32768,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert high.status_code == 200
        assert local.last_options is not None
        assert local.last_options.max_tokens == MAX_WORKER_TOKENS
    finally:
        await gw.close()
        await router.stop()
