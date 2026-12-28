"""Tests for M3: OpenAI-compat + Anthropic providers and the registry (respx-mocked)."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from outfall.contracts import ProviderConfig
from outfall.providers.health import parse_error_body, register_secret
from outfall.providers.registry import RemoteProviderRegistry
from outfall.providers.remote.anthropic import ANTHROPIC_BASE
from outfall.providers.remote.base import ProviderCallOptions
from outfall.providers.remote.openai_compat import (
    CONNECT_TIMEOUT_SEC,
    OpenAICompatConfig,
    OpenAICompatProvider,
)

OPENAI_BASE = "https://api.openai.com/v1"


@respx.mock
async def test_a_provider_can_pin_its_temperature() -> None:
    """SubQ requires temperature 1.0: provider config is a fixed constraint.

    It wins over any caller-supplied value; without a pin the caller value is
    sent and the default stays 0.1.
    """
    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "m",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )
    )
    pinned = OpenAICompatProvider(OpenAICompatConfig(name="x", api_key="k", temperature=1.0))
    try:
        await pinned.call("m", [{"role": "user", "content": "hi"}])
        assert json.loads(route.calls.last.request.content)["temperature"] == 1.0
        await pinned.call(
            "m", [{"role": "user", "content": "hi"}], ProviderCallOptions(temperature=0.2)
        )
        assert json.loads(route.calls.last.request.content)["temperature"] == 1.0
    finally:
        await pinned.aclose()

    plain = OpenAICompatProvider(OpenAICompatConfig(name="x", api_key="k"))
    try:
        await plain.call("m", [{"role": "user", "content": "hi"}])
        assert json.loads(route.calls.last.request.content)["temperature"] == 0.1
        await plain.call(
            "m", [{"role": "user", "content": "hi"}], ProviderCallOptions(temperature=0.2)
        )
        assert json.loads(route.calls.last.request.content)["temperature"] == 0.2
    finally:
        await plain.aclose()


@respx.mock
async def test_anthropic_temperature_is_pinned_when_configured_and_caller_otherwise() -> None:
    """Anthropic gets the same provider-pinned constraint semantics."""
    from outfall.providers.remote.anthropic import AnthropicConfig, AnthropicProvider

    route = respx.post(f"{ANTHROPIC_BASE}/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )
    )
    plain = AnthropicProvider(AnthropicConfig(name="claude", api_key="k"))
    try:
        await plain.call("claude-3", [{"role": "user", "content": "hi"}])
        assert "temperature" not in json.loads(route.calls.last.request.content)
        await plain.call(
            "claude-3", [{"role": "user", "content": "hi"}], ProviderCallOptions(temperature=0.4)
        )
        assert json.loads(route.calls.last.request.content)["temperature"] == 0.4
    finally:
        await plain.aclose()

    pinned = AnthropicProvider(AnthropicConfig(name="claude", api_key="k", temperature=1.0))
    try:
        await pinned.call("claude-3", [{"role": "user", "content": "hi"}])
        assert json.loads(route.calls.last.request.content)["temperature"] == 1.0
        await pinned.call(
            "claude-3", [{"role": "user", "content": "hi"}], ProviderCallOptions(temperature=0.2)
        )
        assert json.loads(route.calls.last.request.content)["temperature"] == 1.0
    finally:
        await pinned.aclose()

    # Registry passes ProviderConfig.temperature through to the Anthropic provider.
    reg = RemoteProviderRegistry()
    reg.register(
        ProviderConfig.model_validate(
            {
                "type": "anthropic",
                "name": "claude",
                "apiKey": "k",
                "models": ["claude-3"],
                "temperature": 1.0,
                "enabled": True,
            }
        )
    )
    try:
        await reg.call(
            "claude", "claude-3", [{"role": "user", "content": "hi"}], ProviderCallOptions(temperature=0.2)
        )
        assert json.loads(route.calls.last.request.content)["temperature"] == 1.0
    finally:
        await reg.aclose()


@respx.mock
async def test_registry_openai_compat_pins_when_configured_and_keeps_caller_otherwise() -> None:
    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "m",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )
    )
    pinned = RemoteProviderRegistry()
    pinned.register(
        ProviderConfig.model_validate(
            {
                "type": "openai-compat",
                "name": "subq",
                "apiKey": "k",
                "models": ["m"],
                "temperature": 1.0,
                "enabled": True,
            }
        )
    )
    try:
        await pinned.call(
            "subq", "m", [{"role": "user", "content": "hi"}], ProviderCallOptions(temperature=0.2)
        )
        assert json.loads(route.calls.last.request.content)["temperature"] == 1.0
    finally:
        await pinned.aclose()

    plain = RemoteProviderRegistry()
    plain.register(
        ProviderConfig.model_validate(
            {
                "type": "openai-compat",
                "name": "subq",
                "apiKey": "k",
                "models": ["m"],
                "enabled": True,
            }
        )
    )
    try:
        await plain.call(
            "subq", "m", [{"role": "user", "content": "hi"}], ProviderCallOptions(temperature=0.3)
        )
        assert json.loads(route.calls.last.request.content)["temperature"] == 0.3
    finally:
        await plain.aclose()


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (
            '{"error": {"message": "Unsupported value: \'temperature\' must be 1."}}',
            "Unsupported value: 'temperature' must be 1.",
        ),
        (
            '{"type": "error", "error": {"type": "invalid_request_error", '
            '"message": "max_tokens: must be greater than 0"}}',
            "max_tokens: must be greater than 0",
        ),
        ('{"error": "plain error string"}', "plain error string"),
        ('{"message": "top level message"}', "top level message"),
        ('{"detail": "detail string"}', "detail string"),
        ("plain text\nresponse", "plain text response"),
        ("", ""),
    ],
)
def test_parse_error_body_handles_openai_and_anthropic_shapes(body: str, expected: str) -> None:
    assert parse_error_body(body) == expected


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ('{"error": {"detail": "nested detail"}}', "nested detail"),
        ('{"error": {"error": {"message": "double nested"}}}', "double nested"),
        (
            '{"error": {"type": "invalid_request_error", "message": ""}, "message": "fallback"}',
            "fallback",
        ),
        ('{"error_description": "oauth failure"}', "oauth failure"),
    ],
)
def test_parse_error_body_handles_hidden_and_nested_json_fields(body: str, expected: str) -> None:
    assert parse_error_body(body) == expected


def test_parse_error_body_redacts_registered_unprefixed_key() -> None:
    """A configured key with no detector prefix is scrubbed from the body text."""
    key = "togetherKEYabcdefghijklmnopqrstuvwxyz0123"
    register_secret(key)
    out = parse_error_body(json.dumps({"error": {"message": f"bad key {key} supplied"}}))
    assert key not in out
    assert "[redacted]" in out


@pytest.mark.parametrize(
    "key",
    [
        "gsk_OTHERKEY1234567890ABCDEFGHIJKLMNOPQRST",
        "csk-SYNTHETICKEY1234567890ABCDEFGHIJKLMNOP",
        "xai-SYNTHETICKEY1234567890ABCDEFGHIJKLMNOP",
        "pplx-SYNTHETICKEY1234567890ABCDEFGHIJKLMNOP",
        "nvapi-SYNTHETICKEY1234567890ABCDEFGHIJKLMNOP",
        "fw_SYNTHETICKEY1234567890ABCDEFGHIJKLMNOP",
        "jina_SYNTHETICKEY1234567890ABCDEFGHIJKLMNOP",
        "r8_SYNTHETICKEY1234567890ABCDEFGHIJKLMNOP",
    ],
)
def test_parse_error_body_redacts_provider_key_prefix_shapes(key: str) -> None:
    out = parse_error_body(json.dumps({"error": {"message": f"Invalid API key: {key}"}}))
    assert key not in out
    assert "[REDACTED:api-key]" in out


@respx.mock
async def test_provider_error_body_echoing_credentials_is_redacted(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """OpenAI's 401 repeats the presented key; it must not reach a log or API."""
    key = "sk-proj-ABCDEFGHIJKLMNOPQRSTUV123456"
    bearer = "Bearer abcdefghijklmnop123456"
    respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(
            401,
            json={
                "error": {
                    "message": f"Incorrect API key provided: {key}. Sent {bearer}."
                }
            },
        )
    )
    reg = RemoteProviderRegistry()
    reg.register(
        ProviderConfig.model_validate(
            {
                "type": "openai-compat",
                "name": "x",
                "apiKey": key,
                "models": ["m"],
                "enabled": True,
            }
        )
    )
    try:
        with pytest.raises(httpx.HTTPStatusError) as exc:
            await reg.call("x", "m", [{"role": "user", "content": "hi"}])
        message = str(exc.value)
        assert "[REDACTED:api-key]" in message
        assert "[REDACTED:bearer-token]" in message
        assert key not in message and "abcdefghijklmnop123456" not in message
        health = reg.pool_health("x")
        assert health is not None
        last_error = health.accounts[0].last_error or ""
        assert key not in last_error
        assert "[REDACTED:api-key]" in last_error
        captured = capsys.readouterr()
        assert key not in captured.out and key not in captured.err
        assert "abcdefghijklmnop123456" not in captured.out
    finally:
        await reg.aclose()


@respx.mock
async def test_configured_key_is_scrubbed_even_without_a_known_shape(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Defense in depth: exact configured key values are scrubbed from errors.

    Some provider keys have no recognizable prefix (Mistral, Together, Cohere,
    private hosts), so the configured value itself is removed from the raised
    exception detail, the health record and the registry stdout log.
    """
    key = "m1str4lKEYabcdefghijklmnopqrstuv"
    respx.post(f"{ANTHROPIC_BASE}/messages").mock(
        return_value=httpx.Response(
            401,
            json={
                "type": "error",
                "error": {
                    "type": "authentication_error",
                    "message": f"invalid x-api-key {key}",
                },
            },
        )
    )
    reg = RemoteProviderRegistry()
    reg.register(
        ProviderConfig.model_validate(
            {
                "type": "anthropic",
                "name": "custom-anthropic",
                "apiKey": key,
                "models": ["m"],
                "enabled": True,
            }
        )
    )
    try:
        with pytest.raises(httpx.HTTPStatusError) as exc:
            await reg.call("custom-anthropic", "m", [{"role": "user", "content": "hi"}])
        message = str(exc.value)
        assert key not in message
        assert "HTTP 401: invalid x-api-key [redacted]" in message
        health = reg.pool_health("custom-anthropic")
        assert health is not None
        last_error = health.accounts[0].last_error or ""
        assert key not in last_error and "[redacted]" in last_error
        captured = capsys.readouterr()
        assert key not in captured.out and key not in captured.err
    finally:
        await reg.aclose()


@respx.mock
async def test_openai_compat_400_surfaces_provider_message_without_secrets() -> None:
    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(
            400,
            json={"error": {"message": "Unsupported value: 'temperature' must be 1."}},
        )
    )
    p = OpenAICompatProvider(OpenAICompatConfig(name="subq", api_key="sk-secret-key"))
    try:
        with pytest.raises(httpx.HTTPStatusError) as exc:
            await p.call(
                "subq-savant-1.5",
                [{"role": "user", "content": "hi"}],
                ProviderCallOptions(temperature=0.2),
            )
    finally:
        await p.aclose()
    assert route.called
    message = str(exc.value)
    assert "HTTP 400: Unsupported value: 'temperature' must be 1." in message
    assert "sk-secret-key" not in message
    assert "Authorization" not in message


@respx.mock
async def test_openai_compat_probe_error_carries_the_bounded_provider_message() -> None:
    respx.get(f"{OPENAI_BASE}/models").mock(
        return_value=httpx.Response(
            401,
            json={
                "error": {
                    "message": "Incorrect API key: sk-proj-ABCDEFGHIJKLMNOPQRSTUV123456"
                }
            },
        )
    )
    p = OpenAICompatProvider(OpenAICompatConfig(name="x", api_key="k"))
    try:
        err = await p.probe()
    finally:
        await p.aclose()
    assert err is not None
    assert err.startswith("HTTP 401: Incorrect API key:")
    assert "sk-proj-ABCDEFGHIJKLMNOPQRSTUV123456" not in err
    assert "[REDACTED:api-key]" in err


@respx.mock
async def test_openai_compat_streaming_400_body_is_bounded_and_sanitized() -> None:
    """Streaming errors read the bounded provider body before raising."""
    body = {"error": {"message": "bad\nrequest\t" + "x" * 2000}}
    respx.post(f"{OPENAI_BASE}/chat/completions").mock(return_value=httpx.Response(400, json=body))
    p = OpenAICompatProvider(OpenAICompatConfig(name="x", api_key="sk-secret-key"))
    try:
        with pytest.raises(httpx.HTTPStatusError) as exc:
            await p.call("m", [{"role": "user", "content": "hi"}], ProviderCallOptions(stream=True))
    finally:
        await p.aclose()
    message = str(exc.value)
    assert message.startswith("HTTP 400: bad request ")
    assert "x" * 100 in message
    assert len(message) < 600
    assert "\n" not in message and "\t" not in message
    assert "sk-secret-key" not in message


@respx.mock
async def test_anthropic_400_surfaces_provider_message_and_bounds_plain_text() -> None:
    from outfall.providers.remote.anthropic import AnthropicConfig, AnthropicProvider

    route = respx.post(f"{ANTHROPIC_BASE}/messages").mock(
        return_value=httpx.Response(
            400,
            json={
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "max_tokens: must be greater than 0",
                },
            },
        )
    )
    p = AnthropicProvider(AnthropicConfig(name="claude", api_key="sk-ant-secret"))
    try:
        with pytest.raises(httpx.HTTPStatusError) as exc:
            await p.call("claude-3", [{"role": "user", "content": "hi"}])
    finally:
        await p.aclose()
    assert route.called
    message = str(exc.value)
    assert "HTTP 400: max_tokens: must be greater than 0" in message
    assert "sk-ant-secret" not in message

    respx.post(f"{ANTHROPIC_BASE}/messages").mock(
        return_value=httpx.Response(502, text="upstream gateway error: " + "y" * 1200)
    )
    p2 = AnthropicProvider(AnthropicConfig(name="claude", api_key="k"))
    try:
        with pytest.raises(httpx.HTTPStatusError) as exc2:
            await p2.call("claude-3", [{"role": "user", "content": "hi"}], ProviderCallOptions(stream=True))
    finally:
        await p2.aclose()
    message2 = str(exc2.value)
    assert message2.startswith("HTTP 502: upstream gateway error:")
    assert len(message2) < 600


@respx.mock
async def test_pinned_provider_temperature_and_400_detail_reach_the_crossing(tmp_path) -> None:
    """SubQ root cause + error detail end to end through the router and ledger."""
    from outfall.core.router import ChatMessagesOptions, Outfall, RouterDeps
    from outfall.privacy.crossing import read_crossings

    from .helpers import FakeLocal

    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(
            400,
            json={"error": {"message": "Unsupported value: 'temperature' must be 1."}},
        )
    )
    config = {
        "providers": [
            {
                "name": "subq",
                "type": "openai-compat",
                "models": ["subq-savant-1.5"],
                "apiKey": "sk-secret-key",
                "temperature": 1.0,
                "enabled": True,
            }
        ],
        "privacy": {
            "enabled": True,
            "mode": "redact",
            "blockOnCritical": True,
            "auditLogPath": str(tmp_path / "audit.jsonl"),
            "crossingLogPath": str(tmp_path / "crossings.jsonl"),
        },
        "knowledge": {"dir": str(tmp_path / "knowledge")},
        "requestLog": {"enabled": True, "path": str(tmp_path / "requests.jsonl")},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    local = FakeLocal(["DELEGATE write a complete migration plan for the service"])
    router = await Outfall.init(
        str(path), RouterDeps(local=local)
    )
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "design a distributed migration"}],
            ChatMessagesOptions(temperature=0.2),
        )
        await router.request_log.flush()
    finally:
        await router.stop()

    assert route.called
    sent = json.loads(route.calls.last.request.content)
    assert sent["temperature"] == 1.0
    assert "Unsupported value: 'temperature' must be 1." in result.text
    assert "sk-secret-key" not in result.text
    results = [row for row in read_crossings(str(tmp_path / "crossings.jsonl"), limit=100) if row["event"] == "result"]
    assert len(results) == 1
    error = results[0]["error"] or ""
    assert results[0]["ok"] is False
    assert "HTTP 400" in error
    assert "Unsupported value: 'temperature' must be 1." in error
    assert "sk-secret-key" not in str(results)
    rows = [
        json.loads(line)
        for line in (tmp_path / "requests.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    failed = [row for row in rows if row["kind"] == "remote" and row["ok"] is False]
    assert failed
    assert "HTTP 400" in failed[0]["error"]
    assert "Unsupported value: 'temperature' must be 1." in failed[0]["error"]
    assert "sk-secret-key" not in (tmp_path / "requests.jsonl").read_text(encoding="utf-8")


@respx.mock
async def test_unpinned_provider_temperature_caller_wins_through_the_router(tmp_path) -> None:
    from outfall.core.router import ChatMessagesOptions, Outfall, RouterDeps

    from .helpers import FakeLocal

    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "m",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )
    )
    config = {
        "providers": [
            {
                "name": "subq",
                "type": "openai-compat",
                "models": ["m"],
                "apiKey": "sk-secret-key",
                "enabled": True,
            }
        ],
        "knowledge": {"dir": str(tmp_path / "knowledge")},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    router = await Outfall.init(
        str(path),
        RouterDeps(local=FakeLocal(["DELEGATE write a complete migration plan for the service"])),
    )
    try:
        await router.chat_messages(
            [{"role": "user", "content": "design a distributed migration"}],
            ChatMessagesOptions(temperature=0.35),
        )
    finally:
        await router.stop()
    assert route.called
    assert json.loads(route.calls.last.request.content)["temperature"] == 0.35


@respx.mock
async def test_the_openai_client_identifies_itself() -> None:
    """Groq/Cloudflare rejects the default httpx signature (1010); the product
    must send a real identity, not an empty one."""
    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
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
        await p.call("m", [{"role": "user", "content": "hi"}])
    finally:
        await p.aclose()
    req = route.calls.last.request
    assert req.headers["user-agent"].startswith("outfall/")
    assert req.headers["accept"] == "application/json"


@respx.mock
async def test_openai_non_stream() -> None:
    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "gpt-4o",
                "choices": [{"message": {"role": "assistant", "content": "Hello there"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )
    )
    p = OpenAICompatProvider(OpenAICompatConfig(name="x", api_key="k", pricing=(1.0, 2.0)))
    try:
        result = await p.call(
            "gpt-4o",
            [{"role": "user", "content": "hi"}],
            ProviderCallOptions(max_tokens=100, temperature=0.5),
        )
    finally:
        await p.aclose()
    assert route.called
    body = route.calls.last.request.content
    assert b'"model": "gpt-4o"' in body or b'"model":"gpt-4o"' in body
    assert result.content == "Hello there"
    assert result.model == "gpt-4o"
    assert result.tokens_in == 10
    assert result.tokens_out == 5
    assert abs(result.cost - (10 / 1e6 * 1.0 + 5 / 1e6 * 2.0)) < 1e-9
    assert result.latency_ms >= 0


def _sse(*events: str) -> str:
    return "".join(f"data: {e}\n\n" for e in events) + "data: [DONE]\n\n"


@respx.mock
async def test_reasoning_effort_is_opt_in() -> None:
    """A thinking worker/provider can be told not to burn its budget on hidden
    reasoning; nothing is sent unless configured.

    Ollama maps `reasoning_effort: "none"` to `think: false`. Without it a
    thinking model can spend the whole output budget reasoning and return empty
    `content` while the call looks successful — a delegated task then looks
    like "no specialist answered".
    """
    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "qwen3.5:0.8b",
                "choices": [{"message": {"role": "assistant", "content": "391"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            },
        )
    )
    # Provider-level default, caller-level override, and the no-field default.
    p = OpenAICompatProvider(OpenAICompatConfig(name="x", api_key="k", reasoning_effort="none"))
    try:
        await p.call("m", [{"role": "user", "content": "hi"}])
        assert json.loads(route.calls.last.request.content)["reasoning_effort"] == "none"

        await p.call("m", [{"role": "user", "content": "hi"}], ProviderCallOptions(reasoning_effort="low"))
        assert json.loads(route.calls.last.request.content)["reasoning_effort"] == "low"
    finally:
        await p.aclose()

    plain = OpenAICompatProvider(OpenAICompatConfig(name="x", api_key="k"))
    try:
        await plain.call("m", [{"role": "user", "content": "hi"}])
        assert "reasoning_effort" not in json.loads(route.calls.last.request.content)
    finally:
        await plain.aclose()


OPENAI_STREAM = _sse(
    '{"id":"1","model":"m","choices":[{"delta":{"content":"hel"}}]}',
    '{"id":"1","model":"m","choices":[{"delta":{"content":"lo"}}]}',
    '{"id":"1","model":"m","choices":[],"usage":{"prompt_tokens":7,"completion_tokens":2}}',
)


@respx.mock
async def test_openai_stream() -> None:
    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(return_value=httpx.Response(200, text=OPENAI_STREAM))
    tokens: list[str] = []
    p = OpenAICompatProvider(OpenAICompatConfig(name="x", api_key="k"))
    try:
        result = await p.call(
            "m", [{"role": "user", "content": "hi"}], ProviderCallOptions(stream=True, on_token=tokens.append)
        )
    finally:
        await p.aclose()
    assert route.called
    assert tokens == ["hel", "lo"]
    assert result.content == "hello"
    assert result.tokens_in == 7
    assert result.tokens_out == 2
    assert result.model == "m"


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


def _tool_chunk(delta: dict) -> str:
    return json.dumps({"id": "1", "model": "m", "choices": [{"delta": delta}]})


OPENAI_TOOL_STREAM = _sse(
    _tool_chunk(
        {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "bash", "arguments": ""}}]}
    ),
    _tool_chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"command"'}}]}),
    _tool_chunk({"tool_calls": [{"index": 0, "function": {"arguments": ': "ls"}'}}]}),
    '{"id":"1","model":"m","choices":[],"usage":{"prompt_tokens":7,"completion_tokens":2}}',
)


@respx.mock
async def test_openai_forwards_tools_and_returns_calls() -> None:
    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "gpt-4o",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_9",
                                    "type": "function",
                                    "function": {"name": "bash", "arguments": '{"command": "ls"}'},
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )
    )
    p = OpenAICompatProvider(OpenAICompatConfig(name="x", api_key="k"))
    try:
        result = await p.call(
            "gpt-4o",
            [{"role": "user", "content": "list files"}],
            ProviderCallOptions(tools=TOOLS, tool_choice="auto", max_tokens=100),
        )
    finally:
        await p.aclose()
    body = json.loads(route.calls.last.request.content)
    assert body["tools"] == TOOLS
    assert body["tool_choice"] == "auto"
    assert result.content == ""
    assert result.tool_calls == [
        {
            "id": "call_9",
            "type": "function",
            "function": {"name": "bash", "arguments": '{"command": "ls"}'},
        }
    ]


@respx.mock
async def test_openai_streams_tool_call_fragments_into_one_call() -> None:
    """Streamed fragments reassemble into one complete call; nothing executes."""
    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, text=OPENAI_TOOL_STREAM)
    )
    p = OpenAICompatProvider(OpenAICompatConfig(name="x", api_key="k"))
    try:
        result = await p.call(
            "m", [{"role": "user", "content": "list files"}], ProviderCallOptions(stream=True, tools=TOOLS)
        )
    finally:
        await p.aclose()
    assert route.called
    assert result.content == ""
    assert result.tool_calls == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "bash", "arguments": '{"command": "ls"}'},
        }
    ]


@respx.mock
async def test_anthropic_non_stream() -> None:
    route = respx.post(f"{ANTHROPIC_BASE}/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "Hello from Claude"}],
                "usage": {"input_tokens": 8, "output_tokens": 4},
            },
        )
    )
    from outfall.providers.remote.anthropic import AnthropicConfig, AnthropicProvider

    p = AnthropicProvider(AnthropicConfig(name="claude", api_key="k"))
    try:
        result = await p.call(
            "claude-3",
            [
                {"role": "system", "content": "be terse"},
                {"role": "user", "content": "hi"},
            ],
        )
    finally:
        await p.aclose()
    assert route.called
    req = route.calls.last.request
    assert req.headers["anthropic-version"] == "2023-06-01"
    body = req.content.decode()
    assert '"system"' in body
    assert '"be terse"' in body
    assert result.content == "Hello from Claude"
    assert result.tokens_in == 8
    assert result.tokens_out == 4


ANTHROPIC_STREAM = "".join(
    [
        'data: {"type":"message_start","message":{"usage":{"input_tokens":6,"output_tokens":0}}}\n\n',
        'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hel"}}\n\n',
        'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"lo"}}\n\n',
        'data: {"type":"message_delta","usage":{"output_tokens":2}}\n\n',
        "data: [DONE]\n\n",
    ]
)


@respx.mock
async def test_anthropic_stream() -> None:
    route = respx.post(f"{ANTHROPIC_BASE}/messages").mock(return_value=httpx.Response(200, text=ANTHROPIC_STREAM))
    from outfall.providers.remote.anthropic import AnthropicConfig, AnthropicProvider

    tokens: list[str] = []
    p = AnthropicProvider(AnthropicConfig(name="claude", api_key="k"))
    try:
        result = await p.call(
            "claude-3",
            [{"role": "user", "content": "hi"}],
            ProviderCallOptions(stream=True, on_token=tokens.append),
        )
    finally:
        await p.aclose()
    assert route.called
    assert tokens == ["Hel", "lo"]
    assert result.content == "Hello"
    assert result.tokens_in == 6
    assert result.tokens_out == 2


def _cfg(**overrides: object) -> ProviderConfig:
    base: dict = {
        "type": "openai-compat",
        "name": "deepseek",
        "apiKey": "sk-primary",
        "baseUrl": OPENAI_BASE,
        "models": ["deepseek-chat"],
        "enabled": True,
    }
    base.update(overrides)
    return ProviderConfig.model_validate(base)


@respx.mock
async def test_registry_multi_account_failover() -> None:
    respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        side_effect=[
            httpx.Response(500),
            httpx.Response(
                200,
                json={"model": "m", "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
            ),
        ]
    )
    cfg = _cfg(
        accounts=[
            {"name": "fallback-account", "apiKey": "sk-fallback"},
        ]
    )
    reg = RemoteProviderRegistry()
    reg.register(cfg)
    try:
        assert reg.accounts("deepseek") == ["deepseek#1", "fallback-account"]
        result = await reg.call("deepseek", "deepseek-chat", [{"role": "user", "content": "hi"}])
        assert result.model == "m"
        # The failing account is recorded and put in cooldown; the successful one
        # is cleared. That is the property that matters — not the cursor, which
        # now starts each call from the first *available* account.
        health = reg.pool_health("deepseek")
        assert health is not None
        first, second = health.accounts
        assert first.status == "degraded" and first.calls == 1 and first.failures == 1
        assert second.status == "ok" and second.calls == 1 and second.failures == 0
        # The failing account is skipped on the next call while it cools down.
        assert not first.available()
    finally:
        await reg.aclose()


@respx.mock
async def test_registry_unknown_provider_raises() -> None:
    reg = RemoteProviderRegistry()
    with pytest.raises(KeyError):
        await reg.call("nope", "m", [])
    await reg.aclose()


@respx.mock
async def test_registry_build_anthropic() -> None:
    respx.post(f"{ANTHROPIC_BASE}/messages").mock(
        return_value=httpx.Response(200, json={"content": [], "usage": {"input_tokens": 0, "output_tokens": 0}})
    )
    cfg = ProviderConfig.model_validate(
        {
            "type": "anthropic",
            "name": "claude",
            "apiKey": "k",
            "models": ["claude-3"],
            "enabled": True,
        }
    )
    reg = RemoteProviderRegistry()
    reg.register(cfg)
    try:
        assert reg.list() == ["claude"]
        await reg.call("claude", "claude-3", [{"role": "user", "content": "hi"}])
    finally:
        await reg.aclose()


async def test_openai_compat_read_timeout_is_not_the_httpx_default() -> None:
    """A worker hosted off-box must not be killed by httpx's 5s default.

    This provider backs both remote providers and the remote-worker path
    (`local.provider: "openai"`). A codespace-hosted or slow-CPU worker can
    spend a minute on one turn, and a ReadTimeout there is indistinguishable
    from the worker being down — the 500 it produces says nothing about cause.
    """
    p = OpenAICompatProvider(OpenAICompatConfig(name="slow-worker", api_key="k", base_url="http://127.0.0.1:9/v1"))
    try:
        assert p._client.timeout.read is None
        assert p._client.timeout.connect == CONNECT_TIMEOUT_SEC
    finally:
        await p.aclose()


async def test_openai_compat_read_timeout_is_configurable() -> None:
    p = OpenAICompatProvider(OpenAICompatConfig(name="x", api_key="k", timeout_sec=42.0))
    try:
        assert p._client.timeout.read == 42.0
    finally:
        await p.aclose()


@respx.mock
async def test_a_transient_5xx_is_retried_before_any_token() -> None:
    """A 503 from a shared worker host must not kill the turn."""
    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        side_effect=[
            httpx.Response(503, json={"error": "busy"}),
            httpx.Response(503, json={"error": "busy"}),
            httpx.Response(
                200,
                json={
                    "model": "m",
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                },
            ),
        ]
    )
    p = OpenAICompatProvider(OpenAICompatConfig(name="x", api_key="k", retry_transient=True))
    try:
        result = await p.call("m", [{"role": "user", "content": "hi"}])
    finally:
        await p.aclose()
    assert result.content == "ok"
    assert route.call_count == 3


@respx.mock
async def test_a_streaming_5xx_is_retried_before_the_first_chunk() -> None:
    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        side_effect=[
            httpx.Response(503, json={"error": "busy"}),
            httpx.Response(200, text=OPENAI_STREAM),
        ]
    )
    tokens: list[str] = []
    p = OpenAICompatProvider(OpenAICompatConfig(name="x", api_key="k", retry_transient=True))
    try:
        await p.call(
            "m", [{"role": "user", "content": "hi"}], ProviderCallOptions(stream=True, on_token=tokens.append)
        )
    finally:
        await p.aclose()
    assert tokens == ["hel", "lo"]
    assert route.call_count == 2


@respx.mock
async def test_a_rate_limit_is_left_to_the_registry() -> None:
    """429 is an account signal: failover owns it, not a provider retry."""
    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(429, json={"error": "slow down"})
    )
    p = OpenAICompatProvider(OpenAICompatConfig(name="x", api_key="k", retry_transient=True))
    try:
        with pytest.raises(httpx.HTTPStatusError):
            await p.call("m", [{"role": "user", "content": "hi"}])
    finally:
        await p.aclose()
    assert route.call_count == 1
