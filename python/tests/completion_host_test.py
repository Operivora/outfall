"""The completion host: bytes out are the protocol's bytes, calls come back parsed.

Everything here is respx-mocked — the suite stays hermetic, and the wire format
is asserted where it matters (inside the request body), not through a fake.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from outfall.contracts.tool_grammar import tool_call_grammar
from outfall.contracts.types import LocalModelConfig
from outfall.contracts.worker_protocol import call_syntax_hint, render_worker_prompt
from outfall.providers.local.base import GenerateOptions, LoadOptions
from outfall.providers.local.completion_host import DEFAULT_MAX_TOKENS, CompletionHostProvider

from .gbnf import parse_grammar

BASE = "http://worker.test/v1"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get the current weather in a given city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }
]
MESSAGES = [{"role": "user", "content": "Weather in Paris?"}]
CALL_TEXT = '[{"name": "get_current_weather", "arguments": {"city": "Paris"}}]'


def _completion(text: str, *, finish: str = "stop", tokens_in: int = 90, tokens_out: int = 20) -> dict:
    return {
        "choices": [{"text": text, "finish_reason": finish}],
        "usage": {"prompt_tokens": tokens_in, "completion_tokens": tokens_out},
    }


async def _provider() -> CompletionHostProvider:
    provider = CompletionHostProvider(BASE, "phi4-mini")
    await provider.load("phi4-mini", LoadOptions(n_ctx=8192))
    return provider


@respx.mock
async def test_a_dead_endpoint_is_not_reported_as_ready() -> None:
    """`stats()` used to repeat the load flag, so a dead tunnel looked alive."""
    provider = await _provider()
    respx.get(f"{BASE}/models").mock(return_value=httpx.Response(530, text="<html>530</html>"))
    await provider.probe()
    stats = provider.stats()
    assert stats.status == "error"
    assert "530" in (stats.error or "")

    respx.get(f"{BASE}/models").mock(return_value=httpx.Response(200, json={"data": []}))
    provider._probe_at = 0
    await provider.probe()
    assert provider.stats().status == "ready"
    assert provider.stats().error is None
    await provider.unload()


@respx.mock
async def test_host_call_becomes_a_structured_tool_call() -> None:
    respx.post(f"{BASE}/completions").mock(return_value=httpx.Response(200, json=_completion(CALL_TEXT)))
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert result.tool_calls == [
        {
            "id": "call_0",
            "type": "function",
            "function": {"name": "get_current_weather", "arguments": '{"city":"Paris"}'},
        }
    ]
    # The call text is the call: it must not also surface as content.
    assert result.text == ""
    assert result.finish_reason == "tool_calls"
    assert (result.tokens_in, result.tokens_out) == (90, 20)


@respx.mock
async def test_host_sends_the_protocol_bytes() -> None:
    """The prompt on the wire is the renderer's output — that is the whole design."""
    route = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion("Paris."))
    )
    provider = await _provider()
    try:
        await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    sent = json.loads(route.calls[0].request.content)
    assert sent["prompt"] == render_worker_prompt(MESSAGES, TOOLS)
    assert "<|tool|>[{" in sent["prompt"]
    assert sent["stop"] == ["<|end|>"]


@respx.mock
async def test_the_call_hint_rides_only_on_a_tools_turn() -> None:
    """F11/F13: the completion render path teaches the call shape only when tools
    are offered; `tool_choice: none` removes both the block and the hint."""
    route = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion("Paris."))
    )
    provider = await _provider()
    try:
        await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS, tool_choice="auto"))
        await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS, tool_choice="none"))
        await provider.generate(MESSAGES, GenerateOptions())
    finally:
        await provider.unload()

    with_tools = json.loads(route.calls[0].request.content)
    assert call_syntax_hint([{"name": "get_current_weather"}]) in with_tools["prompt"]
    assert "(one of: get_current_weather)" in with_tools["prompt"]
    assert '"path":"x"' not in with_tools["prompt"]
    assert "grammar" in with_tools

    none_choice = json.loads(route.calls[1].request.content)
    assert "<|tool|>" not in none_choice["prompt"]
    assert "To call a tool" not in none_choice["prompt"]
    assert "grammar" not in none_choice

    no_tools = json.loads(route.calls[2].request.content)
    assert "<|tool|>" not in no_tools["prompt"]
    assert "To call a tool" not in no_tools["prompt"]
    assert "grammar" not in no_tools


@respx.mock
async def test_max_tokens_defaults_to_the_measured_cap_and_caller_wins() -> None:
    """F12: a worker turn is bounded by default; an explicit positive value wins."""
    route = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion("ok"))
    )
    provider = await _provider()
    try:
        await provider.generate(MESSAGES, GenerateOptions())
        await provider.generate(MESSAGES, GenerateOptions(max_tokens=777))
        await provider.generate(MESSAGES, GenerateOptions(max_tokens=0))
    finally:
        await provider.unload()

    bodies = [json.loads(call.request.content) for call in route.calls]
    assert bodies[0]["max_tokens"] == DEFAULT_MAX_TOKENS
    assert DEFAULT_MAX_TOKENS == 1024
    assert bodies[1]["max_tokens"] == 777
    assert bodies[2]["max_tokens"] == DEFAULT_MAX_TOKENS


@respx.mock
async def test_a_tools_turn_carries_a_grammar_the_parser_agrees_with() -> None:
    """Phase 2: a malformed call is unsamplable, not merely rejected after.

    llama.cpp constrains sampling to this grammar, so the measured shape
    failure — a correct call followed by a fabricated tool result — cannot be
    produced at all (docs/history/ROADMAP.md §2).
    """
    route = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(CALL_TEXT))
    )
    provider = await _provider()
    try:
        await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()

    sent = json.loads(route.calls[0].request.content)
    assert sent["grammar"] == tool_call_grammar(TOOLS)
    # The grammar describes the tools this very request offered; a stale or
    # pooled grammar would constrain the model to the wrong tool set.
    grammar = parse_grammar(sent["grammar"])
    # CALL_TEXT is the bare JSON array — the shape the dataset trains and the
    # shape the parser sees even when a model emits the special tokens.
    assert grammar.accepts(CALL_TEXT) is True
    assert grammar.accepts(CALL_TEXT + "\nResult: ok") is False


@respx.mock
async def test_a_text_turn_carries_no_grammar() -> None:
    """No tools, nothing to shape. A grammar here would only be a new way to fail."""
    route = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion("Paris"))
    )
    provider = await _provider()
    try:
        await provider.generate(MESSAGES, GenerateOptions())
    finally:
        await provider.unload()

    assert "grammar" not in json.loads(route.calls[0].request.content)


@respx.mock
async def test_the_grammar_can_be_switched_off_without_a_code_change() -> None:
    """Two real reasons: the release bar is measured both ways, and a host that
    rejects an unknown `grammar` field has to stay usable."""
    route = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(CALL_TEXT))
    )
    provider = CompletionHostProvider(BASE, "phi4-mini", grammar=False)
    await provider.load("phi4-mini", LoadOptions(n_ctx=4096))
    try:
        result = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()

    assert "grammar" not in json.loads(route.calls[0].request.content)
    # The parser is still the authority, so the call is relayed either way.
    assert result.tool_calls


def test_the_config_flag_reaches_the_host() -> None:
    """`local.grammar: false` must actually turn it off at the provider."""
    import asyncio

    from outfall.contracts.types import LocalModelConfig
    from outfall.core.router import Outfall

    async def build(grammar: bool) -> CompletionHostProvider:
        cfg = LocalModelConfig(
            provider="completions",
            modelPath="worker.gguf",
            nCtx=4096,
            baseUrl=BASE,
            grammar=grammar,
        )
        host = await Outfall._build_local(cfg)
        assert isinstance(host, CompletionHostProvider)
        return host

    async def check() -> None:
        on = await build(True)
        off = await build(False)
        try:
            assert on.grammar is True
            assert off.grammar is False
        finally:
            # Each build opens an httpx client; leaving them open warns and
            # leaks sockets into whatever test runs next.
            await on.unload()
            await off.unload()

    asyncio.run(check())
    assert LocalModelConfig(
        provider="completions", modelPath="w.gguf", nCtx=4096, baseUrl=BASE
    ).grammar is True


@respx.mock
async def test_host_prose_passes_through_as_text() -> None:
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion("You would need a weather service."))
    )
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert result.tool_calls == []
    assert result.text == "You would need a weather service."
    assert result.finish_reason == "stop"


@respx.mock
async def test_a_tool_turn_is_not_streamed() -> None:
    """A call is the whole reply, so streaming its prefix would double it.

    The gateway writes `result.text` after the stream, then emits tool calls. If
    the provider had streamed the call text, the harness would see the JSON as
    content *and* as a call.
    """
    respx.post(f"{BASE}/completions").mock(return_value=httpx.Response(200, json=_completion(CALL_TEXT)))
    seen: list[str] = []
    provider = await _provider()
    try:
        result = await provider.generate(
            MESSAGES, GenerateOptions(tools=TOOLS, on_token=seen.append)
        )
    finally:
        await provider.unload()
    assert seen == []
    assert result.tool_calls != []
    assert result.text == ""


@respx.mock
async def test_a_text_turn_streams() -> None:
    body = (
        'data: {"choices": [{"text": "Paris", "finish_reason": null}]}\n\n'
        'data: {"choices": [{"text": ".", "finish_reason": "stop"}], '
        '"usage": {"prompt_tokens": 12, "completion_tokens": 2}}\n\n'
        "data: [DONE]\n\n"
    )
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
    )
    seen: list[str] = []
    provider = await _provider()
    try:
        result = await provider.generate(
            [{"role": "user", "content": "Capital of France?"}],
            GenerateOptions(on_token=seen.append),
        )
    finally:
        await provider.unload()
    assert seen == ["Paris", "."]
    assert result.text == "Paris."
    assert (result.tokens_in, result.tokens_out) == (12, 2)


@respx.mock
async def test_length_is_reported_not_hidden() -> None:
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion("The capital of Fr", finish="length"))
    )
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions(max_tokens=4))
    finally:
        await provider.unload()
    assert result.finish_reason == "length"


async def test_completion_host_read_timeout_is_not_the_httpx_default() -> None:
    provider = CompletionHostProvider(BASE, "phi4-mini")
    try:
        assert provider._client.timeout.read is None
    finally:
        await provider.unload()


@respx.mock
async def test_api_key_is_sent_when_configured() -> None:
    """A completion host behind a proxy authenticates with the worker's key."""
    route = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion("ok"))
    )
    provider = CompletionHostProvider(BASE, "phi4-mini", api_key="worker-token")
    await provider.load("phi4-mini", LoadOptions(n_ctx=8192))
    try:
        await provider.generate([{"role": "user", "content": "hi"}], GenerateOptions())
    finally:
        await provider.unload()
    assert route.calls[0].request.headers["authorization"] == "Bearer worker-token"


async def test_stats_reports_the_configured_context() -> None:
    provider = await _provider()
    try:
        stats = provider.stats()
    finally:
        await provider.unload()
    assert stats.status == "ready"
    assert stats.context_max == 8192
    assert stats.model_id == "phi4-mini"


def test_config_requires_a_base_url_for_a_completion_host() -> None:
    with pytest.raises(ValueError, match="baseUrl"):
        LocalModelConfig.model_validate(
            {"provider": "completions", "modelPath": "phi4-mini", "nCtx": 8192}
        )
    cfg = LocalModelConfig.model_validate(
        {
            "provider": "completions",
            "modelPath": "phi4-mini",
            "nCtx": 8192,
            "baseUrl": "http://127.0.0.1:18080/v1",
        }
    )
    assert cfg.base_url == "http://127.0.0.1:18080/v1"


# ---------------------------------------------------------------------------
# native tool calling when the host advertises a tool-aware chat template
# ---------------------------------------------------------------------------

PROPS_WITH_TOOLS = {
    "chat_template_caps": {
        "supports_tools": True,
        "supports_tool_calls": True,
        "supports_object_arguments": True,
    }
}
NATIVE_TOOL_CALL = {
    "id": "call_native",
    "type": "function",
    "function": {"name": "get_current_weather", "arguments": '{"city": "Paris"}'},
}


def _chat_response(content="", tool_calls=None, finish="stop", tokens_in=80, tokens_out=12) -> dict:
    message: dict = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "choices": [{"message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": tokens_in, "completion_tokens": tokens_out},
    }


@respx.mock
async def test_a_tool_capable_host_uses_its_native_chat_adapter() -> None:
    """llama.cpp already has per-model tool templates and parsers.

    When `/props` says the template supports tools and tool calls, a tools turn
    goes to `/chat/completions` with the harness's own messages and tools
    instead of Outfall's completion protocol. That is the model-agnostic fix:
    each model uses the format it was trained on, not a hand-written copy.
    """
    respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(200, json=PROPS_WITH_TOOLS)
    )
    chat = respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json=_chat_response(tool_calls=[NATIVE_TOOL_CALL], finish="tool_calls", tokens_in=77, tokens_out=9),
        )
    )
    completion = respx.post(f"{BASE}/completions").mock(
        side_effect=AssertionError("completion protocol must not be used")
    )
    provider = await _provider()
    try:
        result = await provider.generate(
            MESSAGES, GenerateOptions(tools=TOOLS, tool_choice="auto", parallel_tool_calls=False)
        )
    finally:
        await provider.unload()

    assert completion.call_count == 0
    assert chat.call_count == 1
    sent = json.loads(chat.calls[0].request.content)
    assert sent["messages"] == MESSAGES
    assert sent["tools"] == TOOLS
    assert sent["tool_choice"] == "auto"
    assert sent["parallel_tool_calls"] is False
    assert "prompt" not in sent
    assert "grammar" not in sent
    assert result.tool_calls == [
        {
            "id": "call_native",
            "type": "function",
            "function": {
                "name": "get_current_weather",
                "arguments": '{"city": "Paris"}',
            },
        }
    ]
    assert result.text == ""
    assert result.finish_reason == "tool_calls"
    assert (result.tokens_in, result.tokens_out) == (77, 9)


@respx.mock
async def test_native_chat_prose_passes_through() -> None:
    respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(200, json=PROPS_WITH_TOOLS)
    )
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_chat_response("You would need a weather service."))
    )
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert result.tool_calls == []
    assert result.text == "You would need a weather service."
    assert result.finish_reason == "stop"


@respx.mock
async def test_without_a_tool_capable_template_the_completion_protocol_stays() -> None:
    respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(
            200, json={"chat_template_caps": {"supports_tools": False, "supports_tool_calls": False}}
        )
    )
    completion = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(CALL_TEXT))
    )
    chat = respx.post(f"{BASE}/chat/completions").mock(
        side_effect=AssertionError("native chat must not be used without a tool template")
    )
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert completion.call_count == 1
    assert chat.call_count == 0
    assert result.tool_calls
    assert result.text == ""


@respx.mock
async def test_a_failed_native_chat_turn_falls_back_to_the_completion_protocol() -> None:
    """A template exception is an HTTP 500; the worker turn still gets a chance."""
    respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(200, json=PROPS_WITH_TOOLS)
    )
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(500, json={"error": {"message": "template failed"}})
    )
    completion = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(CALL_TEXT))
    )
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert completion.call_count == 1
    assert result.tool_calls


@respx.mock
async def test_native_chat_serialized_call_content_is_still_parsed() -> None:
    """Measured: Qwen2.5-Coder's template reported tools but the reply was fenced JSON."""
    respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(200, json=PROPS_WITH_TOOLS)
    )
    fenced = '```json\n{"name": "get_current_weather", "arguments": {"city": "Paris"}}\n```'
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_chat_response(fenced))
    )
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert result.text == ""
    assert result.finish_reason == "tool_calls"
    assert result.tool_calls[0]["function"]["name"] == "get_current_weather"


@respx.mock
async def test_required_call_falls_back_when_native_chat_answers_prose() -> None:
    """`tool_choice: required` is the harness's instruction; prose must not satisfy it."""
    respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(200, json=PROPS_WITH_TOOLS)
    )
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_chat_response("I would rather not call a tool."))
    )
    completion = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(CALL_TEXT))
    )
    provider = await _provider()
    try:
        result = await provider.generate(
            MESSAGES, GenerateOptions(tools=TOOLS, tool_choice="required")
        )
    finally:
        await provider.unload()
    assert completion.call_count == 1
    assert result.tool_calls
    assert result.finish_reason == "tool_calls"


@respx.mock
async def test_native_chat_keeps_the_output_cap_semantics() -> None:
    """ADR-010: the measured 1024 default bounds a turn; an explicit positive cap wins."""
    respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(200, json=PROPS_WITH_TOOLS)
    )
    chat = respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_chat_response("ok"))
    )
    provider = await _provider()
    try:
        await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
        await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS, max_tokens=321))
        await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS, max_tokens=0))
    finally:
        await provider.unload()
    caps = [json.loads(call.request.content)["max_tokens"] for call in chat.calls]
    assert caps == [DEFAULT_MAX_TOKENS, 321, DEFAULT_MAX_TOKENS]
    assert DEFAULT_MAX_TOKENS == 1024


@respx.mock
async def test_native_tool_turn_is_not_streamed() -> None:
    """A call is the whole reply; native tool turns never stream partial content."""
    respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(200, json=PROPS_WITH_TOOLS)
    )
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200, json=_chat_response(tool_calls=[NATIVE_TOOL_CALL], finish="tool_calls")
        )
    )
    seen: list[str] = []
    provider = await _provider()
    try:
        result = await provider.generate(
            MESSAGES, GenerateOptions(tools=TOOLS, on_token=seen.append)
        )
    finally:
        await provider.unload()
    assert seen == []
    assert result.tool_calls


@pytest.mark.parametrize(
    "payload",
    [[1, 2], {"choices": []}, {"choices": [{"message": None}]}, {"choices": [{"message": []}]}],
)
@respx.mock
async def test_a_malformed_native_chat_response_falls_back(payload) -> None:
    """A 200 that is not a chat object must not raise AttributeError out of generate."""
    respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(200, json=PROPS_WITH_TOOLS)
    )
    chat = respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=payload)
    )
    completion = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(CALL_TEXT))
    )
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert chat.call_count == 1
    assert completion.call_count == 1
    assert result.tool_calls


@respx.mock
async def test_a_transient_props_failure_is_retried_next_turn() -> None:
    """A 503 /props probe must not permanently lock the host onto the old protocol."""
    props = respx.get("http://worker.test/props").mock(
        side_effect=[httpx.Response(503), httpx.Response(200, json=PROPS_WITH_TOOLS)]
    )
    completion = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(CALL_TEXT))
    )
    chat = respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200, json=_chat_response(tool_calls=[NATIVE_TOOL_CALL], finish="tool_calls")
        )
    )
    provider = await _provider()
    try:
        first = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
        second = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert props.call_count == 2
    assert completion.call_count == 1
    assert chat.call_count == 1
    assert first.tool_calls and second.tool_calls


@respx.mock
async def test_an_absent_props_endpoint_is_not_probed_again() -> None:
    props = respx.get("http://worker.test/props").mock(return_value=httpx.Response(404))
    completion = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(CALL_TEXT))
    )
    provider = await _provider()
    try:
        await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
        await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert props.call_count == 1
    assert completion.call_count == 2


@respx.mock
async def test_load_reprobes_the_template_for_the_new_model() -> None:
    """`load()` swaps the model, so a cached template capability is stale."""
    props = respx.get("http://worker.test/props").mock(
        side_effect=[
            httpx.Response(
                200,
                json={"chat_template_caps": {"supports_tools": False, "supports_tool_calls": False}},
            ),
            httpx.Response(200, json=PROPS_WITH_TOOLS),
        ]
    )
    completion = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(CALL_TEXT))
    )
    chat = respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200, json=_chat_response(tool_calls=[NATIVE_TOOL_CALL], finish="tool_calls")
        )
    )
    provider = await _provider()
    try:
        await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
        await provider.load("ministral-3-8b", LoadOptions(n_ctx=8192))
        await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert props.call_count == 2
    assert completion.call_count == 1
    assert chat.call_count == 1


@respx.mock
async def test_a_native_call_for_an_unoffered_tool_falls_back() -> None:
    """The parser refuses an unoffered name; the native relay must too."""
    respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(200, json=PROPS_WITH_TOOLS)
    )
    bad = {"id": "call_bad", "type": "function", "function": {"name": "rm", "arguments": "{}"}}
    chat = respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_chat_response(tool_calls=[bad], finish="tool_calls"))
    )
    completion = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(CALL_TEXT))
    )
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert chat.call_count == 1
    assert completion.call_count == 1
    assert result.tool_calls[0]["function"]["name"] == "get_current_weather"


@respx.mock
async def test_a_named_tool_choice_falls_back_when_native_answers_prose() -> None:
    respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(200, json=PROPS_WITH_TOOLS)
    )
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_chat_response("I would rather not call a tool."))
    )
    completion = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(CALL_TEXT))
    )
    provider = await _provider()
    try:
        result = await provider.generate(
            MESSAGES,
            GenerateOptions(
                tools=TOOLS,
                tool_choice={"type": "function", "function": {"name": "get_current_weather"}},
            ),
        )
    finally:
        await provider.unload()
    assert completion.call_count == 1
    assert result.tool_calls
    assert result.finish_reason == "tool_calls"


@respx.mock
async def test_a_named_tool_choice_refuses_a_different_native_call() -> None:
    """A forced tool choice must not relay a call to another offered tool."""
    respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(200, json=PROPS_WITH_TOOLS)
    )
    other = {"id": "call_other", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
    bash_tool = {
        "type": "function",
        "function": {"name": "bash", "parameters": {"type": "object", "properties": {}}},
    }
    chat = respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_chat_response(tool_calls=[other], finish="tool_calls"))
    )
    completion = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(CALL_TEXT))
    )
    provider = await _provider()
    try:
        result = await provider.generate(
            MESSAGES,
            GenerateOptions(
                tools=TOOLS + [bash_tool],
                tool_choice={"type": "function", "function": {"name": "get_current_weather"}},
            ),
        )
    finally:
        await provider.unload()
    assert chat.call_count == 1
    assert completion.call_count == 1
    assert result.tool_calls[0]["function"]["name"] == "get_current_weather"


@respx.mock
async def test_tool_choice_none_never_uses_the_native_adapter() -> None:
    props = respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(200, json=PROPS_WITH_TOOLS)
    )
    completion = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion("Paris."))
    )
    provider = await _provider()
    try:
        result = await provider.generate(
            MESSAGES, GenerateOptions(tools=TOOLS, tool_choice="none")
        )
    finally:
        await provider.unload()
    assert props.call_count == 0
    assert completion.call_count == 1
    assert result.tool_calls == []
    assert result.text == "Paris."


@respx.mock
async def test_grammar_false_survives_a_native_required_prose_fallback() -> None:
    respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(200, json=PROPS_WITH_TOOLS)
    )
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_chat_response("I would rather not call a tool."))
    )
    completion = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(CALL_TEXT))
    )
    provider = CompletionHostProvider(BASE, "phi4-mini", grammar=False)
    await provider.load("phi4-mini", LoadOptions(n_ctx=4096))
    try:
        result = await provider.generate(
            MESSAGES, GenerateOptions(tools=TOOLS, tool_choice="required")
        )
    finally:
        await provider.unload()
    sent = json.loads(completion.calls[0].request.content)
    assert "grammar" not in sent
    assert result.tool_calls


# ---------------------------------------------------------------------------
# output hygiene — template end tokens on the completion host
# ---------------------------------------------------------------------------


@respx.mock
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("pong</|assistant|>", "pong"),
        ("4</response>", "4"),
        ("96</|assistant|>  What is 12 * 8?", "96"),
        ("plain answer", "plain answer"),
    ],
)
async def test_completion_plain_text_end_tokens_are_stripped(raw: str, expected: str) -> None:
    respx.post(f"{BASE}/completions").mock(return_value=httpx.Response(200, json=_completion(raw)))
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions())
    finally:
        await provider.unload()
    assert result.text == expected


@respx.mock
async def test_completion_stream_split_end_token_never_leaks() -> None:
    body = (
        'data: {"choices": [{"text": "po", "finish_reason": null}]}\n\n'
        'data: {"choices": [{"text": "ng</|assi", "finish_reason": null}]}\n\n'
        'data: {"choices": [{"text": "stant|>  Next turn text", "finish_reason": "stop"}], '
        '"usage": {"prompt_tokens": 10, "completion_tokens": 3}}\n\n'
        "data: [DONE]\n\n"
    )
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
    )
    seen: list[str] = []
    provider = await _provider()
    try:
        result = await provider.generate(
            [{"role": "user", "content": "ping"}], GenerateOptions(on_token=seen.append)
        )
    finally:
        await provider.unload()
    assert "".join(seen) == "pong"
    assert result.text == "pong"
    assert all("|>" not in chunk and "Next turn" not in chunk for chunk in seen)


@respx.mock
async def test_completion_stream_without_end_token_matches_non_stream() -> None:
    raw = "Paris is the capital of France."
    chunks = [raw[i : i + 7] for i in range(0, len(raw), 7)]
    sse = "".join(
        f'data: {{"choices": [{{"text": {json.dumps(c)}, "finish_reason": null}}]}}\n\n'
        for c in chunks
    )
    sse += 'data: {"choices": [{"text": "", "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n'

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if payload.get("stream"):
            return httpx.Response(
                200, text=sse, headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(200, json=_completion(raw))

    respx.post(f"{BASE}/completions").mock(side_effect=handler)
    seen: list[str] = []
    provider = await _provider()
    try:
        streamed = await provider.generate(MESSAGES, GenerateOptions(on_token=seen.append))
        non_stream = await provider.generate(MESSAGES, GenerateOptions())
    finally:
        await provider.unload()
    assert "".join(seen) == raw == streamed.text
    assert streamed.text == non_stream.text == raw


@respx.mock
@pytest.mark.parametrize("suffix", ["</|assistant|>", "</assistant>", "</response>"])
async def test_completion_tool_call_with_end_token_still_parses(suffix: str) -> None:
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(CALL_TEXT + suffix))
    )
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert result.tool_calls == [
        {
            "id": "call_0",
            "type": "function",
            "function": {"name": "get_current_weather", "arguments": '{"city":"Paris"}'},
        }
    ]
    assert result.text == ""
    assert result.finish_reason == "tool_calls"


@respx.mock
async def test_native_chat_content_end_token_is_stripped_and_call_kept() -> None:
    respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(200, json=PROPS_WITH_TOOLS)
    )
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json=_chat_response(
                "Let me check.</response>", tool_calls=[NATIVE_TOOL_CALL], finish="tool_calls"
            ),
        )
    )
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert result.text == "Let me check."
    assert result.tool_calls == [
        {
            "id": "call_native",
            "type": "function",
            "function": {"name": "get_current_weather", "arguments": '{"city": "Paris"}'},
        }
    ]
    assert result.finish_reason == "tool_calls"


@respx.mock
async def test_native_serialized_call_with_end_token_is_parsed_cleanly() -> None:
    respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(200, json=PROPS_WITH_TOOLS)
    )
    payload = json.dumps({"name": "get_current_weather", "arguments": {"city": "Paris"}})
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_chat_response(f"```json\n{payload}\n```</|assistant|>"))
    )
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert result.text == ""
    assert result.finish_reason == "tool_calls"
    assert result.tool_calls[0]["function"]["name"] == "get_current_weather"


# ---------------------------------------------------------------------------
# tool_choice policy and parallel cap on the completion host
# ---------------------------------------------------------------------------

HISTORY_BASH = {
    "id": "call_hist",
    "type": "function",
    "function": {"name": "bash", "arguments": '{"command": "ls"}'},
}


@respx.mock
async def test_tool_choice_none_with_tools_streams_as_plain_prose() -> None:
    """`none` forbids calls, but probe names still get bounded lookahead: prose streams live."""
    body = (
        'data: {"choices": [{"text": "Paris", "finish_reason": null}]}\n\n'
        'data: {"choices": [{"text": ".", "finish_reason": "stop"}], '
        '"usage": {"prompt_tokens": 12, "completion_tokens": 2}}\n\n'
        "data: [DONE]\n\n"
    )
    route = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
    )
    seen: list[str] = []
    provider = await _provider()
    try:
        result = await provider.generate(
            MESSAGES,
            GenerateOptions(tools=TOOLS, tool_choice="none", on_token=seen.append),
        )
    finally:
        await provider.unload()
    assert seen == ["Paris", "."]
    assert result.text == "Paris."
    assert result.tool_calls == []
    sent = json.loads(route.calls[0].request.content)
    assert sent["stream"] is True
    assert "grammar" not in sent
    assert "tools" not in sent


@respx.mock
async def test_tool_choice_none_drops_a_call_only_completion_text() -> None:
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(CALL_TEXT))
    )
    provider = await _provider()
    try:
        result = await provider.generate(
            MESSAGES, GenerateOptions(tools=TOOLS, tool_choice="none")
        )
    finally:
        await provider.unload()
    assert result.tool_calls == []
    assert result.text == ""


@respx.mock
async def test_a_history_tool_call_is_still_allowed_under_auto_and_required() -> None:
    """Auto/required keep the offered surface plus names used in history."""
    call = '[{"name": "bash", "arguments": {"command": "ls"}}]'
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(call))
    )
    messages = [
        {"role": "user", "content": "check the directory"},
        {"role": "assistant", "content": "", "tool_calls": [HISTORY_BASH]},
        {"role": "tool", "tool_call_id": "call_hist", "content": "ok"},
    ]
    provider = CompletionHostProvider(BASE, "m", grammar=False)
    await provider.load("m")
    try:
        auto = await provider.generate(messages, GenerateOptions(tools=TOOLS, tool_choice="auto"))
        required = await provider.generate(
            messages, GenerateOptions(tools=TOOLS, tool_choice="required")
        )
    finally:
        await provider.unload()
    assert auto.tool_calls[0]["function"]["name"] == "bash"
    assert required.tool_calls[0]["function"]["name"] == "bash"


@respx.mock
async def test_native_serialized_content_under_named_tool_choice_refuses_history_tool() -> None:
    """A named tool_choice narrows the serialized parser too; history never widens it."""
    respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(200, json=PROPS_WITH_TOOLS)
    )
    fenced = '```json\n{"name": "bash", "arguments": {"command": "ls"}}\n```'
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_chat_response(fenced))
    )
    completion = respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(CALL_TEXT))
    )
    messages = [
        {"role": "user", "content": "weather in Paris"},
        {"role": "assistant", "content": "", "tool_calls": [HISTORY_BASH]},
        {"role": "tool", "tool_call_id": "call_hist", "content": "ok"},
    ]
    provider = await _provider()
    try:
        result = await provider.generate(
            messages,
            GenerateOptions(
                tools=TOOLS,
                tool_choice={"type": "function", "function": {"name": "get_current_weather"}},
            ),
        )
    finally:
        await provider.unload()
    assert completion.call_count == 1
    assert [c["function"]["name"] for c in result.tool_calls] == ["get_current_weather"]


@respx.mock
async def test_native_parallel_tool_calls_false_caps_a_reply_at_one_call() -> None:
    second = {
        "id": "call_native_2",
        "type": "function",
        "function": {"name": "get_current_weather", "arguments": '{"city": "Rome"}'},
    }
    respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(200, json=PROPS_WITH_TOOLS)
    )
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json=_chat_response(tool_calls=[NATIVE_TOOL_CALL, second], finish="tool_calls"),
        )
    )
    provider = await _provider()
    try:
        capped = await provider.generate(
            MESSAGES, GenerateOptions(tools=TOOLS, parallel_tool_calls=False)
        )
        both = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert len(capped.tool_calls) == 1
    assert capped.tool_calls[0]["id"] == "call_native"
    assert len(both.tool_calls) == 2


@respx.mock
async def test_completion_host_parallel_tool_calls_false_caps_a_reply_at_one_call() -> None:
    two = (
        '[{"name": "get_current_weather", "arguments": {"city": "Paris"}}, '
        '{"name": "get_current_weather", "arguments": {"city": "Rome"}}]'
    )
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(two))
    )
    provider = await _provider()
    try:
        capped = await provider.generate(
            MESSAGES, GenerateOptions(tools=TOOLS, parallel_tool_calls=False)
        )
        both = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert len(capped.tool_calls) == 1
    assert capped.tool_calls[0]["function"]["arguments"] == '{"city":"Paris"}'
    assert len(both.tool_calls) == 2


# ---------------------------------------------------------------------------
# malformed completion responses are a controlled failure, not AttributeError
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [[1, 2], {"choices": [None]}, {"choices": "oops"}, {"choices": []}, {}],
)
@respx.mock
async def test_a_malformed_completion_response_raises_a_controlled_value_error(
    payload,
) -> None:
    respx.post(f"{BASE}/completions").mock(return_value=httpx.Response(200, json=payload))
    provider = await _provider()
    try:
        with pytest.raises(ValueError) as excinfo:
            await provider.generate(MESSAGES, GenerateOptions())
    finally:
        await provider.unload()
    assert not isinstance(excinfo.value, (AttributeError, TypeError))
    assert str(excinfo.value)


@pytest.mark.parametrize("chunk", [[1, 2], {"choices": [None]}, {"choices": "oops"}])
@respx.mock
async def test_a_malformed_completion_stream_chunk_raises_a_value_error(chunk) -> None:
    body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
    )
    seen: list[str] = []
    provider = await _provider()
    try:
        with pytest.raises(ValueError):
            await provider.generate(MESSAGES, GenerateOptions(on_token=seen.append))
    finally:
        await provider.unload()


@respx.mock
async def test_malformed_usage_counts_do_not_escape_as_type_error() -> None:
    payload = {
        "choices": [{"text": "ok", "finish_reason": "stop"}],
        "usage": {"prompt_tokens": [1], "completion_tokens": {"x": 1}},
    }
    respx.post(f"{BASE}/completions").mock(return_value=httpx.Response(200, json=payload))
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions())
    finally:
        await provider.unload()
    assert result.text == "ok"
    assert (result.tokens_in, result.tokens_out) == (0, 0)


# ---------------------------------------------------------------------------
# output hygiene — template/control tokens on the completion host
# ---------------------------------------------------------------------------


@respx.mock
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("pong</assistant>", "pong"),
        ("<|deploy|>", ""),
        ("DELEGATE<|task|>Create a plan<|end|>", "DELEGATE Create a plan"),
        ("<|task|>Answer</task>", "Answer</task>"),
        ("Reasoning</think>Final", "Reasoning Final"),
        ("HTML <s>old</s> new", "HTML <s>old</s> new"),
        ("a < b and 2 < 3", "a < b and 2 < 3"),
    ],
)
async def test_completion_plain_text_template_tokens_are_stripped(raw: str, expected: str) -> None:
    respx.post(f"{BASE}/completions").mock(return_value=httpx.Response(200, json=_completion(raw)))
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions())
    finally:
        await provider.unload()
    assert result.text == expected


@respx.mock
async def test_completion_stream_split_template_token_matches_non_stream() -> None:
    raw = "DELEGATE<|task|>Create a plan<|end|>next turn"
    chunks = [raw[i : i + 2] for i in range(0, len(raw), 2)]
    sse = "".join(
        f'data: {{"choices": [{{"text": {json.dumps(c)}, "finish_reason": null}}]}}\n\n'
        for c in chunks
    )
    sse += 'data: {"choices": [{"text": "", "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n'
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
    )
    seen: list[str] = []
    provider = await _provider()
    try:
        result = await provider.generate(
            [{"role": "user", "content": "plan"}], GenerateOptions(on_token=seen.append)
        )
    finally:
        await provider.unload()
    assert result.text == "DELEGATE Create a plan"
    assert "".join(seen) == result.text
    assert all("<|" not in chunk and "|>" not in chunk and "next turn" not in chunk for chunk in seen)


@respx.mock
async def test_completion_tool_call_with_template_tag_still_parses() -> None:
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(f"<|assistant|>{CALL_TEXT}<|end|>"))
    )
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert result.tool_calls == [
        {
            "id": "call_0",
            "type": "function",
            "function": {"name": "get_current_weather", "arguments": '{"city":"Paris"}'},
        }
    ]
    assert result.text == ""
    assert result.finish_reason == "tool_calls"


@respx.mock
async def test_native_chat_content_template_tag_is_stripped_and_call_kept() -> None:
    respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(200, json=PROPS_WITH_TOOLS)
    )
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json=_chat_response(
                "<|assistant|>Let me check.<|deploy|>",
                tool_calls=[NATIVE_TOOL_CALL],
                finish="tool_calls",
            ),
        )
    )
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert result.text == "Let me check."
    assert result.tool_calls == [
        {
            "id": "call_native",
            "type": "function",
            "function": {"name": "get_current_weather", "arguments": '{"city": "Paris"}'},
        }
    ]
    assert result.finish_reason == "tool_calls"


@respx.mock
@pytest.mark.parametrize("suffix", ["", "</|assistant|>", "</assistant>"])
async def test_completion_call_payload_with_embedded_end_token_is_not_cut(suffix: str) -> None:
    """Tool-call arguments are data: a template marker inside a string stays."""
    payload = json.dumps(
        {
            "name": "get_current_weather",
            "arguments": {"city": "Paris</assistant> and <|task|>"},
        }
    )
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(payload + suffix))
    )
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert result.finish_reason == "tool_calls"
    assert result.text == ""
    assert len(result.tool_calls) == 1
    args = json.loads(result.tool_calls[0]["function"]["arguments"])
    assert args == {"city": "Paris</assistant> and <|task|>"}


@respx.mock
async def test_completion_tagged_call_with_end_token_and_embedded_tag_parses() -> None:
    payload = json.dumps(
        {
            "name": "get_current_weather",
            "arguments": {"city": "Paris<|end|>"},
        }
    )
    raw = f"<|tool_call|>{payload}<|/tool_call|></response>"
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(raw))
    )
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert result.finish_reason == "tool_calls"
    assert json.loads(result.tool_calls[0]["function"]["arguments"]) == {
        "city": "Paris<|end|>"
    }


@respx.mock
async def test_native_serialized_call_payload_with_embedded_end_token_is_not_cut() -> None:
    respx.get("http://worker.test/props").mock(
        return_value=httpx.Response(200, json=PROPS_WITH_TOOLS)
    )
    payload = json.dumps(
        {
            "name": "get_current_weather",
            "arguments": {"city": "Paris</assistant>"},
        }
    )
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200, json=_chat_response(f"```json\n{payload}\n```</assistant>")
        )
    )
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert result.finish_reason == "tool_calls"
    assert result.text == ""
    assert json.loads(result.tool_calls[0]["function"]["arguments"]) == {
        "city": "Paris</assistant>"
    }


@respx.mock
async def test_tool_choice_none_drops_a_call_payload_containing_end_token() -> None:
    payload = json.dumps(
        {"name": "get_current_weather", "arguments": {"city": "Paris</assistant>"}}
    )
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(200, json=_completion(payload + "</assistant>"))
    )
    provider = await _provider()
    try:
        result = await provider.generate(
            MESSAGES, GenerateOptions(tools=TOOLS, tool_choice="none")
        )
    finally:
        await provider.unload()
    assert result.tool_calls == []
    assert result.text == ""


def _sse_chunks(chunks: list[str]) -> str:
    body = "".join(
        f'data: {{"choices": [{{"text": {json.dumps(c)}, "finish_reason": null}}]}}\n\n'
        for c in chunks
    )
    body += (
        'data: {"choices": [{"text": "", "finish_reason": "stop"}], '
        '"usage": {"prompt_tokens": 5, "completion_tokens": 5}}\n\n'
    )
    return body + "data: [DONE]\n\n"


@respx.mock
async def test_buffered_history_only_stream_call_never_emits_content() -> None:
    """A history-only continuation call is classified before it streams."""
    history = [
        {"role": "user", "content": "check the directory"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_hist",
                    "type": "function",
                    "function": {"name": "bash", "arguments": '{"command": "ls"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_hist", "content": "ok"},
    ]
    call = '[{"name": "bash", "arguments": {"command": "ls"}}]'
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(
            200,
            text=_sse_chunks([call[:12], call[12:]]),
            headers={"content-type": "text/event-stream"},
        )
    )
    seen: list[str] = []
    provider = await _provider()
    try:
        result = await provider.generate(history, GenerateOptions(on_token=seen.append))
    finally:
        await provider.unload()
    assert seen == []
    assert result.text == ""
    assert result.tool_calls[0]["function"]["name"] == "bash"


@respx.mock
async def test_buffered_tool_choice_none_forbidden_call_never_emits_content() -> None:
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(
            200,
            text=_sse_chunks([CALL_TEXT[:12], CALL_TEXT[12:]]),
            headers={"content-type": "text/event-stream"},
        )
    )
    seen: list[str] = []
    provider = await _provider()
    try:
        result = await provider.generate(
            MESSAGES,
            GenerateOptions(tools=TOOLS, tool_choice="none", on_token=seen.append),
        )
    finally:
        await provider.unload()
    assert seen == []
    assert result.text == ""
    assert result.tool_calls == []


@respx.mock
async def test_wrapped_serialized_call_with_embedded_end_token_parses() -> None:
    """P2-3: a leading wrapper + inner `</assistant>` argument stays intact."""
    payload = json.dumps(
        {
            "name": "get_current_weather",
            "arguments": {"city": "before </assistant> after"},
        }
    )
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(
            200,
            json=_completion(f"<|assistant|>{payload}<|end|>"),
        )
    )
    provider = await _provider()
    try:
        result = await provider.generate(MESSAGES, GenerateOptions(tools=TOOLS))
    finally:
        await provider.unload()
    assert result.finish_reason == "tool_calls"
    assert result.text == ""
    assert json.loads(result.tool_calls[0]["function"]["arguments"]) == {
        "city": "before </assistant> after"
    }


# ---------------------------------------------------------------------------
# P2-1: bounded lookahead — prose streams live, call-shaped output buffers
# ---------------------------------------------------------------------------


class _SlowSSEStream(httpx.AsyncByteStream):
    """Yields the first SSE frame, waits for a first token, then the rest."""

    def __init__(
        self,
        frames: list[str],
        first_seen: asyncio.Event,
        state: dict[str, bool],
        *,
        wait_for_first: bool = True,
    ) -> None:
        self._frames = frames
        self._first_seen = first_seen
        self._state = state
        self._wait_for_first = wait_for_first

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for index, frame in enumerate(self._frames):
            yield frame.encode()
            if index == 0 and self._wait_for_first:
                try:
                    await asyncio.wait_for(self._first_seen.wait(), timeout=0.5)
                    self._state["early"] = True
                except TimeoutError:
                    self._state["early"] = False


def _sse_frames(chunks: list[str]) -> list[str]:
    frames = [
        f'data: {{"choices": [{{"text": {json.dumps(chunk)}, "finish_reason": null}}]}}\n\n'
        for chunk in chunks
    ]
    frames.append(
        'data: {"choices": [{"text": "", "finish_reason": "stop"}], '
        '"usage": {"prompt_tokens": 10, "completion_tokens": 4}}\n\n'
    )
    frames.append("data: [DONE]\n\n")
    return frames


@pytest.mark.parametrize("chunks", [["Paris", "."], ["P", "ar", "is", "."]])
@respx.mock
async def test_probe_name_turn_streams_plain_prose_live(chunks: list[str]) -> None:
    """A history-only/probe-name turn emits plain prose before the stream ends."""
    first_seen = asyncio.Event()
    state: dict[str, bool] = {}
    seen: list[str] = []

    def on_token(piece: str) -> None:
        if piece:
            seen.append(piece)
            first_seen.set()

    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_SlowSSEStream(_sse_frames(chunks), first_seen, state),
        )
    )
    provider = await _provider()
    try:
        result = await provider.generate(
            [{"role": "user", "content": "Weather in Paris?"}],
            GenerateOptions(tools=TOOLS, tool_choice="none", on_token=on_token),
        )
    finally:
        await provider.unload()
    assert state["early"] is True
    assert result.text == "Paris."
    assert result.tool_calls == []
    assert "".join(seen) == result.text


HISTORY_BASH_MESSAGES = [
    {"role": "user", "content": "check the directory"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_hist",
                "type": "function",
                "function": {"name": "bash", "arguments": '{"command": "ls"}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_hist", "content": "ok"},
]
BASH_CALL = '[{"name": "bash", "arguments": {"command": "ls"}}]'
THINK_OPEN = "<" + "think" + ">"
THINK_CLOSE = "</" + "think" + ">"


@pytest.mark.parametrize(
    ("call", "chunks"),
    [
        (
            BASH_CALL,
            [BASH_CALL[:5], BASH_CALL[5:]],
        ),
        (
            json.dumps({"name": "bash", "arguments": {"command": "ls"}}),
            ["{", '"name": "bash", "arguments": {"command": "ls"}}'],
        ),
        (
            f"```json\n{BASH_CALL}\n```",
            ["```json\n", BASH_CALL + "\n```"],
        ),
        (
            'bash {"name": "bash", "arguments": {"command": "ls"}}',
            ["bash", ' {"name": "bash", "arguments": {"command": "ls"}}'],
        ),
        (
            f"<|assistant|>{BASH_CALL}",
            ["<|assistant|>", BASH_CALL],
        ),
        (
            f"{THINK_OPEN}{BASH_CALL}",
            [THINK_OPEN, BASH_CALL],
        ),
        (
            f"</|assistant|>{BASH_CALL}",
            ["</|assistant|>", BASH_CALL],
        ),
        (
            f"Checking.<|tool_call|>{BASH_CALL}<|/tool_call|>",
            ["Checking.", f"<|tool_call|>{BASH_CALL}<|/tool_call|>"],
        ),
    ],
)
@respx.mock
async def test_call_shaped_stream_buffers_and_never_leaks_content(
    call: str, chunks: list[str]
) -> None:
    """Call-shaped starts stay buffered; no call bytes reach the token callback."""
    seen: list[str] = []
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_SlowSSEStream(
                _sse_frames(chunks), asyncio.Event(), {}, wait_for_first=False
            ),
        )
    )
    provider = await _provider()
    try:
        result = await provider.generate(
            HISTORY_BASH_MESSAGES,
            GenerateOptions(on_token=seen.append),
        )
    finally:
        await provider.unload()
    assert result.finish_reason == "tool_calls"
    assert result.tool_calls == [
        {
            "id": "call_0",
            "type": "function",
            "function": {"name": "bash", "arguments": '{"command":"ls"}'},
        }
    ]
    if call.startswith("Checking."):
        assert result.text == "Checking."
        assert "".join(seen) == result.text
    else:
        assert result.text == ""
        assert seen == []
    assert all("tool_call" not in piece and '"arguments"' not in piece for piece in seen)


@respx.mock
async def test_live_streamed_prose_with_a_late_tagged_call_matches_result_text() -> None:
    """Prose that turns into a tagged call suppresses both the call and the tag."""
    raw = f"Checking.<|tool_call|>{BASH_CALL}<|/tool_call|>"
    chunks = [raw[i : i + 4] for i in range(0, len(raw), 4)]
    seen: list[str] = []
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_SlowSSEStream(
                _sse_frames(chunks), asyncio.Event(), {}, wait_for_first=False
            ),
        )
    )
    provider = await _provider()
    try:
        result = await provider.generate(
            HISTORY_BASH_MESSAGES,
            GenerateOptions(on_token=seen.append),
        )
    finally:
        await provider.unload()
    assert result.finish_reason == "tool_calls"
    assert result.tool_calls[0]["function"]["name"] == "bash"
    assert result.text == "Checking."
    assert "".join(seen) == result.text
    assert all("tool_call" not in piece and '"arguments"' not in piece for piece in seen)


@pytest.mark.parametrize(
    "raw",
    [
        "Prefix <|tool_call|>not json<|/tool_call|> tail <|deploy|>ignored",
        f"Before<|tool_call|>{CALL_TEXT}<|/tool_call|>after",
        "Paris<|task_end|>Paris",
        "<|assistant|>Paris<|task_end|>Paris",
        f"{THINK_OPEN}Paris.{THINK_CLOSE}ignored",
        "<|<|task_end|>",
    ],
)
@respx.mock
async def test_streamed_prose_parity_for_tag_and_end_token_shapes(raw: str) -> None:
    """`"".join(seen) == res.text` across arbitrary chunk splits."""
    seen: list[str] = []
    chunks = [raw[i : i + 3] for i in range(0, len(raw), 3)]
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_SlowSSEStream(
                _sse_frames(chunks), asyncio.Event(), {}, wait_for_first=False
            ),
        )
    )
    provider = await _provider()
    try:
        result = await provider.generate(
            MESSAGES,
            GenerateOptions(tools=TOOLS, tool_choice="none", on_token=seen.append),
        )
    finally:
        await provider.unload()
    assert "".join(seen) == result.text
    assert result.tool_calls == []


@respx.mock
async def test_prefixed_call_with_long_whitespace_buffers_without_leaking_call_bytes() -> None:
    """P2-A: a prefixed call after >4096 spaces is still buffered and parsed."""
    payload = json.dumps({"name": "bash", "arguments": {"command": "ls"}})
    raw = "bash" + " " * 5000 + payload
    chunks = [raw[:9], raw[9:2500], raw[2500:]]
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(
            200, text=_sse_chunks(chunks), headers={"content-type": "text/event-stream"}
        )
    )
    seen: list[str] = []
    provider = await _provider()
    try:
        result = await provider.generate(
            HISTORY_BASH_MESSAGES, GenerateOptions(on_token=seen.append)
        )
    finally:
        await provider.unload()
    assert result.finish_reason == "tool_calls"
    assert result.tool_calls == [
        {
            "id": "call_0",
            "type": "function",
            "function": {"name": "bash", "arguments": '{"command":"ls"}'},
        }
    ]
    assert result.text == ""
    assert "".join(seen) == ""
    assert all("bash" not in piece and '"arguments"' not in piece for piece in seen)


@pytest.mark.parametrize("marker", ["<|deploy|>", "<|task_end|>", "</assistant>"])
@respx.mock
async def test_tagged_call_prefix_cuts_at_turn_end_on_plain_and_stream_paths(
    marker: str,
) -> None:
    """Post-marker text never surfaces as content on either completion path."""
    raw = f"Hello{marker}world<|tool_call|>{BASH_CALL}<|/tool_call|>"
    chunks = [raw[i : i + 3] for i in range(0, len(raw), 3)]
    sse = _sse_chunks(chunks)

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if payload.get("stream"):
            return httpx.Response(
                200, text=sse, headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(200, json=_completion(raw))

    respx.post(f"{BASE}/completions").mock(side_effect=handler)
    seen: list[str] = []
    provider = await _provider()
    try:
        streamed = await provider.generate(
            HISTORY_BASH_MESSAGES, GenerateOptions(on_token=seen.append)
        )
        non_stream = await provider.generate(HISTORY_BASH_MESSAGES, GenerateOptions())
    finally:
        await provider.unload()
    assert streamed.text == "Hello"
    assert non_stream.text == "Hello"
    assert "".join(seen) == streamed.text
    assert streamed.tool_calls[0]["function"]["name"] == "bash"
    assert non_stream.tool_calls[0]["function"]["name"] == "bash"


@respx.mock
async def test_configured_completions_api_key_is_scrubbed_from_probe_error() -> None:
    """P3: the completions worker key is registered and scrubbed from stats()."""
    from outfall.providers.health import redact_error_text

    key = "worker-synthetic-secret-key-9f8e7d6c5b4a"
    provider = CompletionHostProvider(BASE, "phi4-mini", api_key=key)
    respx.get(f"{BASE}/models").mock(
        side_effect=httpx.ConnectError(f"proxy rejected key {key}")
    )
    try:
        assert key not in redact_error_text(f"upstream echoed {key}")
        await provider.load("phi4-mini", LoadOptions(n_ctx=8192))
        await provider.probe()
        stats = provider.stats()
    finally:
        await provider.unload()
    assert stats.status == "error"
    assert key not in (stats.error or "")
    assert "[redacted]" in (stats.error or "")


@pytest.mark.parametrize("chars", [10_000, 20_000, 50_000])
async def test_char_fed_prefixed_whitespace_lookahead_is_linear(chars: int) -> None:
    """P3: char-fed `bash` + whitespace must not rescan the prefix every feed."""
    from outfall.contracts.worker_protocol import clean_local_output
    from outfall.providers.local.completion_host import _StreamingReplySink

    seen: list[str] = []
    sink = _StreamingReplySink({"bash"}, seen.append, None)
    raw = "bash" + " " * chars
    started = time.perf_counter()
    for ch in raw:
        await sink.feed(ch)
    await sink.finish(False)
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0, f"prefixed lookahead looks super-linear: {elapsed:.2f}s for {chars}"
    assert "".join(seen) == clean_local_output(raw)


@pytest.mark.parametrize("chars", [10_000, 20_000, 50_000])
async def test_char_fed_tagged_call_lookahead_is_linear(chars: int) -> None:
    """P3: char-fed `<|tool_call|>` + body must not rescan the held buffer."""
    from outfall.contracts.worker_protocol import clean_local_output
    from outfall.providers.local.completion_host import _LiveReplyEmitter

    seen: list[str] = []
    emitter = _LiveReplyEmitter(seen.append, {"bash"}, None)
    raw = "<|tool_call|>" + "a" * chars
    started = time.perf_counter()
    for ch in raw:
        await emitter.feed(ch)
    await emitter.finish(False)
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0, f"tag lookahead looks super-linear: {elapsed:.2f}s for {chars}"
    assert "".join(seen) == clean_local_output(raw)
