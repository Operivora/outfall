"""Hermetic harness conformance fixtures (BE-H3 / BE-H4).

Each fixture is shaped like the request a real client sends, over one of the
three wire surfaces. It either gets a valid 200/SSE response or pins the exact
documented 400 that names the unsupported field. No network, no real provider.
"""

from __future__ import annotations

import json

import httpx
import pytest

from outfall.core.router import Outfall, RouterDeps
from outfall.gateway.gateway import LlmGateway
from outfall.gateway.onboarding import base_paths
from outfall.providers.local.base import GenerateResult

from .helpers import FakeLocal

AUTH = {"Authorization": "Bearer test-token", "Content-Type": "application/json"}
ANTHROPIC_AUTH = {
    "x-api-key": "test-token",
    "anthropic-version": "2023-06-01",
    "Content-Type": "application/json",
}


def _call(name: str = "bash", arguments: str = '{"command":"ls"}', call_id: str = "call_1") -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _openai_tool(name: str = "bash") -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "Run a command",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
        },
    }


async def _start(tmp_path, local=None):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"privacy": {"enabled": True, "mode": "redact"}}), encoding="utf-8")
    router = await Outfall.init(str(cfg), RouterDeps(local=local or FakeLocal(["ok"]), remotes=[]))
    gw = LlmGateway(router, port=0, auth_token="test-token")
    await gw.start()
    return gw, router, gw.url


async def _post(base: str, path: str, payload: dict, headers: dict | None = None) -> httpx.Response:
    async with httpx.AsyncClient(timeout=30) as client:
        return await client.post(
            f"{base}{path}", headers={**AUTH, **(headers or {})}, content=json.dumps(payload)
        )


def _sse_events(text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    event_name = "message"
    for block in text.replace("\r\n", "\n").split("\n\n"):
        if not block.strip():
            continue
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if not data_lines:
            continue
        raw = "\n".join(data_lines)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        events.append((event_name, data))
    return events


# ---------------------------------------------------------------------------
# Claude Code — Anthropic Messages
# ---------------------------------------------------------------------------


async def test_claude_code_anthropic_system_array_thinking_and_cache_control(tmp_path) -> None:
    local = FakeLocal(["Paris is the capital of France."])
    gw, router, base = await _start(tmp_path, local)
    try:
        res = await _post(
            base,
            "/v1/messages",
            {
                "model": "router",
                "max_tokens": 512,
                "stream": False,
                "system": [
                    {"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": "Follow the project rules."},
                ],
                "thinking": {"type": "enabled", "budget_tokens": 1024},
                "metadata": {"user_id": "user_abc"},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "What is the capital of France?",
                                "cache_control": {"type": "ephemeral"},
                            }
                        ],
                    }
                ],
            },
            headers=ANTHROPIC_AUTH,
        )
        assert res.status_code == 200, res.text
        data = res.json()
        assert data["type"] == "message"
        assert data["stop_reason"] == "end_turn"
        assert any(block["type"] == "text" and "Paris" in block["text"] for block in data["content"])
        assert "thinking" not in json.dumps(data["content"])
    finally:
        await gw.close()
        await router.stop()


async def test_claude_code_anthropic_tool_use_and_tool_result_history(tmp_path) -> None:
    local = FakeLocal([GenerateResult(text="", tool_calls=[_call("read_file", '{"path":"a.py"}')])])
    gw, router, base = await _start(tmp_path, local)
    try:
        res = await _post(
            base,
            "/v1/messages",
            {
                "model": "router",
                "max_tokens": 512,
                "stream": False,
                "system": [{"type": "text", "text": "You are Claude Code."}],
                "tools": [
                    {
                        "name": "read_file",
                        "description": "Read a file",
                        "input_schema": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                "messages": [
                    {"role": "user", "content": "Show a.py"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "Checking"},
                            {
                                "type": "tool_use",
                                "id": "toolu_1",
                                "name": "read_file",
                                "input": {"path": "a.py"},
                                "cache_control": {"type": "ephemeral"},
                            },
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_1",
                                "content": [
                                    {"type": "text", "text": "print(1)", "cache_control": {"type": "ephemeral"}}
                                ],
                                "is_error": False,
                            }
                        ],
                    },
                ],
            },
            headers=ANTHROPIC_AUTH,
        )
        assert res.status_code == 200, res.text
        data = res.json()
        assert data["stop_reason"] == "tool_use"
        call = next(block for block in data["content"] if block["type"] == "tool_use")
        assert call["name"] == "read_file"
        assert call["input"] == {"path": "a.py"}
        assert local.last_options is not None
        assert local.last_options.tools and local.last_options.tools[0]["function"]["name"] == "read_file"
        # tool_result survives as a worker tool message
        assert any("print(1)" in json.dumps(messages) for messages in local.prompt_history)
    finally:
        await gw.close()
        await router.stop()


async def test_claude_code_anthropic_streaming_and_count_tokens(tmp_path) -> None:
    local = FakeLocal(["Hello"])
    gw, router, base = await _start(tmp_path, local)
    try:
        res = await _post(
            base,
            "/v1/messages",
            {
                "model": "router",
                "max_tokens": 64,
                "stream": True,
                "system": [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}],
                "messages": [{"role": "user", "content": "Say hello"}],
            },
            headers=ANTHROPIC_AUTH,
        )
        assert res.status_code == 200
        events = _sse_events(res.text)
        names = [name for name, _ in events]
        assert "message_start" in names
        assert "content_block_delta" in names
        assert "message_stop" in names
        assert any(data.get("type") == "content_block_delta" for _, data in events)
        before = len(local.prompt_history)
        count = await _post(
            base,
            "/v1/messages/count_tokens",
            {
                "model": "router",
                "system": [{"type": "text", "text": "Be brief."}],
                "tools": [
                    {
                        "name": "read_file",
                        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
                    }
                ],
                "messages": [{"role": "user", "content": "Say hello"}],
            },
            headers=ANTHROPIC_AUTH,
        )
        assert count.status_code == 200
        assert count.json()["input_tokens"] >= 1
        assert len(local.prompt_history) == before
    finally:
        await gw.close()
        await router.stop()


# ---------------------------------------------------------------------------
# Codex CLI — OpenAI Responses
# ---------------------------------------------------------------------------


async def test_codex_responses_function_tools_store_false_and_previous_response_id(tmp_path) -> None:
    local = FakeLocal([GenerateResult(text="", tool_calls=[_call("shell", '{"command":"ls"}')])])
    gw, router, base = await _start(tmp_path, local)
    try:
        res = await _post(
            base,
            "/v1/responses",
            {
                "model": "router",
                "instructions": "You are Codex.",
                "store": False,
                "previous_response_id": "resp_previous",
                "stream": False,
                "reasoning": {"effort": "medium", "summary": "auto"},
                "include": ["reasoning.encrypted_content"],
                "prompt_cache_key": "repo-1",
                "text": {"format": {"type": "text"}},
                "max_output_tokens": 512,
                "parallel_tool_calls": False,
                "tool_choice": "auto",
                "tools": [
                    {
                        "type": "function",
                        "name": "shell",
                        "description": "Run a shell command",
                        "strict": False,
                        "parameters": {
                            "type": "object",
                            "properties": {"command": {"type": "string"}},
                            "required": ["command"],
                        },
                    },
                    {
                        "type": "custom",
                        "name": "apply_patch",
                        "description": "Apply a patch",
                        "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.+/"},
                    },
                ],
                "input": [
                    {
                        "type": "message",
                        "role": "developer",
                        "content": [{"type": "input_text", "text": "Follow the repo rules."}],
                    },
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "List files"}],
                    },
                    {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "shell",
                        "arguments": '{"command":"pwd"}',
                    },
                    {
                        "type": "function_call_output",
                        "call_id": "call_1",
                        "output": "/workspace",
                    },
                ],
            },
        )
        assert res.status_code == 200, res.text
        data = res.json()
        assert data["object"] == "response"
        call = next(item for item in data["output"] if item["type"] == "function_call")
        assert call["name"] == "shell"
        assert call["call_id"] == "call_1"
        assert local.last_options is not None
        assert local.last_options.tools is not None
        names = [tool["function"]["name"] for tool in local.last_options.tools]
        assert names == ["shell", "apply_patch"]
    finally:
        await gw.close()
        await router.stop()


async def test_codex_responses_custom_apply_patch_and_streaming(tmp_path) -> None:
    patch = "*** Begin Patch\n*** Add File: hello.py\n+print('hi')\n*** End Patch"
    local = FakeLocal(
        [GenerateResult(text="", tool_calls=[_call("apply_patch", json.dumps({"input": patch}))])]
    )
    gw, router, base = await _start(tmp_path, local)
    try:
        res = await _post(
            base,
            "/v1/responses",
            {
                "model": "router",
                "store": False,
                "stream": True,
                "input": [
                    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Add hello.py"}]}
                ],
                "tools": [
                    {"type": "custom", "name": "apply_patch", "description": "Patch files"},
                    {
                        "type": "function",
                        "name": "shell",
                        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
                    },
                ],
            },
        )
        assert res.status_code == 200
        events = _sse_events(res.text)
        names = [name for name, _ in events]
        assert "response.created" in names
        assert "response.custom_tool_call_input.delta" in names
        assert "response.completed" in names
        final = next(data for name, data in events if name == "response.completed")
        item = next(item for item in final["response"]["output"] if item["type"] == "custom_tool_call")
        assert item["name"] == "apply_patch"
        assert patch in item["input"]
    finally:
        await gw.close()
        await router.stop()


async def test_codex_responses_store_true_is_documented_400(tmp_path) -> None:
    gw, router, base = await _start(tmp_path)
    try:
        res = await _post(
            base,
            "/v1/responses",
            {"model": "router", "store": True, "input": "hello"},
        )
        assert res.status_code == 400
        err = res.json()["error"]
        assert err["param"] == "store"
        assert "store" in err["message"]
    finally:
        await gw.close()
        await router.stop()


# ---------------------------------------------------------------------------
# Chat Completions harnesses — Cline/Roo, Continue, Goose, OpenCode,
# Cursor/Zed, Aider, OpenHands (LiteLLM)
# ---------------------------------------------------------------------------

HARNESS_MATRIX: list[tuple[str, dict]] = [
    (
        "cline-roo",
        {
            "model": "router",
            "messages": [
                {"role": "system", "content": "You are Cline. Follow the task."},
                {"role": "user", "content": "List files"},
            ],
            "tools": [_openai_tool()],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    ),
    (
        "continue",
        {
            "model": "router",
            "messages": [
                {"role": "developer", "content": "You are Continue."},
                {"role": "user", "content": "List files"},
            ],
            "tools": [_openai_tool()],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    ),
    (
        "goose",
        {
            "model": "router",
            "messages": [
                {"role": "system", "content": "You are Goose."},
                {"role": "user", "content": "List files"},
            ],
            "tools": [_openai_tool()],
            "stream": False,
        },
    ),
    (
        "opencode",
        {
            "model": "router",
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "AGENTS.md context"}]},
                {"role": "user", "content": [{"type": "text", "text": "List files"}]},
            ],
            "tools": [_openai_tool()],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    ),
    (
        "cursor-zed",
        {
            "model": "router",
            "messages": [
                {"role": "developer", "content": "Editor rules."},
                {"role": "user", "content": "List files"},
            ],
            "tools": [_openai_tool()],
            "stream": True,
            "stream_options": {"include_usage": True},
            "user": "local-editor",
            "service_tier": "auto",
        },
    ),
    (
        "aider",
        {
            "model": "openai/router",
            "messages": [{"role": "user", "content": "List files"}],
            "tools": [_openai_tool()],
            "stream": False,
            "max_tokens": 512,
            "temperature": 0.0,
        },
    ),
    (
        "openhands-litellm",
        {
            "model": "openai/router",
            "messages": [
                {"role": "developer", "content": "You are OpenHands."},
                {"role": "user", "content": "List files"},
            ],
            "tools": [_openai_tool()],
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 512,
            "user": "litellm",
        },
    ),
]


@pytest.mark.parametrize(("harness", "payload"), HARNESS_MATRIX, ids=[h for h, _ in HARNESS_MATRIX])
async def test_chat_completions_harness_shapes(tmp_path, harness: str, payload: dict) -> None:
    local = FakeLocal([GenerateResult(text="", tool_calls=[_call("bash", '{"command":"ls"}')])])
    gw, router, base = await _start(tmp_path, local)
    try:
        res = await _post(base, "/v1/chat/completions", payload)
        assert res.status_code == 200, res.text
        if payload.get("stream"):
            events = _sse_events(res.text)
            chunks = [data for _name, data in events]
            assert any(
                chunk.get("choices") and chunk["choices"][0].get("delta", {}).get("tool_calls")
                for chunk in chunks
            ), harness
            final = [chunk for chunk in chunks if chunk.get("choices")]
            assert final[-1]["choices"][0]["finish_reason"] == "tool_calls"
            usage_chunks = [chunk for chunk in chunks if chunk.get("usage")]
            assert usage_chunks, harness
            assert "data: [DONE]" in res.text
        else:
            data = res.json()
            assert data["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "bash"
            assert data["choices"][0]["finish_reason"] == "tool_calls"
        assert local.last_options is not None and local.last_options.tools
        if any(
            isinstance(message.get("role"), str) and message["role"] == "developer"
            for message in payload["messages"]
        ):
            sent = json.dumps(local.prompt_history)
            assert any(text in sent for text in ("You are Continue.", "Editor rules.", "You are OpenHands."))
    finally:
        await gw.close()
        await router.stop()


# ---------------------------------------------------------------------------
# /v1/capabilities base_urls/surfaces + route drift test (BE-H4)
# ---------------------------------------------------------------------------


async def test_capabilities_lists_base_urls_and_surfaces_that_exist(tmp_path) -> None:
    gw, router, base = await _start(tmp_path)
    try:
        async with httpx.AsyncClient() as client:
            res = await client.get(f"{base}/v1/capabilities", headers=AUTH)
        assert res.status_code == 200
        data = res.json()
        assert data["base_urls"] == {
            "openai": base_paths()["openai"],
            "anthropic": base_paths()["anthropic"],
        }
        assert "http://" not in json.dumps(data["base_urls"])
        assert "http://" not in json.dumps(data["surfaces"])
        # Existing keys are still there.
        for key in ("service", "role", "chat_completions", "responses", "anthropic_messages", "tools"):
            assert key in data
        route_paths = {getattr(route, "path", None) for route in gw.app.routes}
        advertised = [
            data["chat_completions"]["path"],
            data["responses"]["path"],
            data["anthropic_messages"]["path"],
            *data["surfaces"].values(),
        ]
        for path in advertised:
            assert path in route_paths, f"capabilities advertises unregistered route {path}"
        for surface_name, path in data["surfaces"].items():
            if surface_name in ("health",):
                continue
            if surface_name.startswith("anthropic_"):
                assert path.startswith(data["base_urls"]["anthropic"] + "/v1/")
            else:
                assert path.startswith(data["base_urls"]["openai"] + "/")
    finally:
        await gw.close()
        await router.stop()
