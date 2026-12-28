"""ADR-016 — no artificial frontier limits by default, explicit controls opt-in.

Pins the default uncapped path end-to-end: OpenAI-compatible request bodies
omit `max_tokens`, Anthropic gets its required generous default (16384), the
crossing ledger records `maxOutputTokens: null` with null cost estimates, and
teacher maxOutputTokens has no default cap. Explicit caller `max_tokens`,
operator `maxCost` + pricing, and configured teacher caps still enforce and
are recorded as sent.
"""

from __future__ import annotations

import json

import httpx
import pytest
import respx
from pydantic import ValidationError

from outfall.contracts import ProviderConfig, TeacherConfig
from outfall.core.policy import (
    DEFAULT_MODEL_MAX_OUTPUT_TOKENS,
    Budget,
    effective_output_cap,
    model_max_output_tokens,
)
from outfall.core.router import DEFAULT_WORKER_MAX_TOKENS, ChatMessagesOptions, Outfall, RouterDeps
from outfall.gateway.api import sanitized_config, validate_patch
from outfall.gateway.gateway import LlmGateway
from outfall.privacy.crossing import read_crossings
from outfall.providers.remote.anthropic import (
    ANTHROPIC_BASE,
    AnthropicConfig,
    AnthropicProvider,
)
from outfall.providers.remote.anthropic import (
    MAX_TOKENS as ANTHROPIC_DEFAULT_MAX_TOKENS,
)
from outfall.providers.remote.base import ProviderCallOptions
from outfall.providers.remote.openai_compat import OpenAICompatConfig, OpenAICompatProvider

from .helpers import FakeLocal, FakeRemote

AUTH = {"Authorization": "Bearer test-token", "Content-Type": "application/json"}
ANTHROPIC_AUTH = {
    "x-api-key": "test-token",
    "anthropic-version": "2023-06-01",
    "Content-Type": "application/json",
}

OPENAI_BASE = "https://api.openai.com/v1"
OPENAI_SSE = (
    'data: {"id":"1","model":"m","choices":[{"delta":{"content":"hi"}}]}\n\n'
    'data: {"id":"1","model":"m","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\n'
    "data: [DONE]\n\n"
)
ANTHROPIC_SSE = (
    'data: {"type":"message_start","message":{"usage":{"input_tokens":1,"output_tokens":0}}}\n\n'
    'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}\n\n'
    'data: {"type":"message_delta","usage":{"output_tokens":1}}\n\n'
    "data: [DONE]\n\n"
)

SURFACES = {
    "chat": "/v1/chat/completions",
    "responses": "/v1/responses",
    "anthropic": "/v1/messages",
}


def _cfg(tmp_path, *, providers: list[dict] | None = None, extra: dict | None = None) -> str:
    provider = providers or [
        {
            "name": "claude",
            "type": "openai-compat",
            "models": ["m"],
            "apiKey": "sk-x",
            "enabled": True,
            "pricing": {"inputPerMtok": 1.0, "outputPerMtok": 2.0},
        }
    ]
    body = {
        "providers": provider,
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
    path = tmp_path / "config.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return str(path)


async def _gateway(tmp_path, *, local, remotes, providers=None, extra=None):
    router = await Outfall.init(
        _cfg(tmp_path, providers=providers, extra=extra),
        RouterDeps(local=local, remotes=remotes),
    )
    gw = LlmGateway(router, port=0, auth_token="test-token")
    await gw.start()
    return gw, router


def _surface_payload(surface: str, max_tokens: int | None) -> tuple[dict, dict]:
    if surface == "chat":
        payload: dict = {
            "model": "router",
            "messages": [{"role": "user", "content": "do something hard"}],
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        return payload, AUTH
    if surface == "responses":
        payload = {"model": "router", "input": "do something hard"}
        if max_tokens is not None:
            payload["max_output_tokens"] = max_tokens
        return payload, AUTH
    payload = {
        "model": "router",
        "messages": [{"role": "user", "content": "do something hard"}],
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    return payload, ANTHROPIC_AUTH


def _crossings_for(tmp_path, kind: str = "delegation") -> list[dict]:
    rows = read_crossings(str(tmp_path / "crossings.jsonl"), limit=200)
    return [r for r in rows if r.get("kind") == kind]


@pytest.mark.parametrize("stream", [False, True])
async def test_openai_compat_omits_max_tokens_when_uncapped(stream: bool) -> None:
    response = httpx.Response(
        200,
        text=OPENAI_SSE
        if stream
        else json.dumps(
            {
                "model": "m",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            }
        ),
    )
    with respx.mock:
        route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
            side_effect=[response, response]
        )
        p = OpenAICompatProvider(OpenAICompatConfig(name="x", api_key="k"))
        try:
            await p.call(
                "m",
                [{"role": "user", "content": "hi"}],
                ProviderCallOptions(stream=stream) if stream else None,
            )
            assert "max_tokens" not in json.loads(route.calls.last.request.content)
            await p.call(
                "m",
                [{"role": "user", "content": "hi"}],
                ProviderCallOptions(max_tokens=321, stream=stream),
            )
            assert json.loads(route.calls.last.request.content)["max_tokens"] == 321
        finally:
            await p.aclose()


@pytest.mark.parametrize("stream", [False, True])
async def test_anthropic_uses_its_generous_required_default_when_uncapped(stream: bool) -> None:
    assert ANTHROPIC_DEFAULT_MAX_TOKENS == 16384
    response = httpx.Response(
        200,
        text=ANTHROPIC_SSE
        if stream
        else json.dumps(
            {
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
        ),
    )
    with respx.mock:
        route = respx.post(f"{ANTHROPIC_BASE}/messages").mock(side_effect=[response, response])
        p = AnthropicProvider(AnthropicConfig(name="a", api_key="k"))
        try:
            await p.call(
                "claude",
                [{"role": "user", "content": "hi"}],
                ProviderCallOptions(stream=stream) if stream else None,
            )
            assert (
                json.loads(route.calls.last.request.content)["max_tokens"]
                == ANTHROPIC_DEFAULT_MAX_TOKENS
            )
            await p.call(
                "claude",
                [{"role": "user", "content": "hi"}],
                ProviderCallOptions(max_tokens=321, stream=stream),
            )
            assert json.loads(route.calls.last.request.content)["max_tokens"] == 321
        finally:
            await p.aclose()


@pytest.mark.parametrize("surface", sorted(SURFACES))
@pytest.mark.parametrize("stream", [False, True])
async def test_gateway_omitted_max_tokens_is_uncapped_and_ledger_records_null(
    tmp_path, surface: str, stream: bool
) -> None:
    local = FakeLocal(["DELEGATE deep work"] * 4)
    remote = FakeRemote("claude")
    gw, router = await _gateway(tmp_path, local=local, remotes=[remote])
    path = SURFACES[surface]
    try:
        payload, headers = _surface_payload(surface, None)
        payload["stream"] = stream
        async with httpx.AsyncClient(timeout=30) as client:
            res = await client.post(f"{gw.url}{path}", headers=headers, content=json.dumps(payload))
        assert res.status_code == 200, res.text
        assert remote.options[-1] is not None and remote.options[-1].max_tokens is None
        prepared = [r for r in _crossings_for(tmp_path) if r["event"] == "prepared"]
        assert prepared and prepared[-1]["maxOutputTokens"] is None
        assert prepared[-1]["costCrossed"] is None and prepared[-1]["costFull"] is None
        assert not any(r.get("event") == "budget_skip" for r in prepared)

        # Explicit caller max_tokens is passed through and recorded exactly.
        payload, headers = _surface_payload(surface, 321)
        async with httpx.AsyncClient(timeout=30) as client:
            res = await client.post(f"{gw.url}{path}", headers=headers, content=json.dumps(payload))
        assert res.status_code == 200, res.text
        assert remote.options[-1] is not None and remote.options[-1].max_tokens == 321
        prepared = [r for r in _crossings_for(tmp_path) if r["event"] == "prepared"]
        assert prepared[-1]["maxOutputTokens"] == 321
        assert prepared[-1]["costCrossed"] is not None and prepared[-1]["costFull"] is not None
    finally:
        await gw.close()
        await router.stop()


async def test_direct_remote_omitted_is_uncapped_and_explicit_is_recorded(tmp_path) -> None:
    local = FakeLocal(["local must not answer"])
    remote = FakeRemote("subq", result="remote answer")
    providers = [
        {
            "name": "subq",
            "type": "openai-compat",
            "models": ["m"],
            "apiKey": "sk-x",
            "enabled": True,
            "pricing": {"inputPerMtok": 1.0, "outputPerMtok": 2.0},
        }
    ]
    gw, router = await _gateway(tmp_path, local=local, remotes=[remote], providers=providers)
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            res = await client.post(
                f"{gw.url}/v1/chat/completions",
                headers=AUTH,
                content=json.dumps(
                    {"model": "subq/m", "messages": [{"role": "user", "content": "hi"}]}
                ),
            )
            assert res.status_code == 200, res.text
            assert remote.options[-1] is not None and remote.options[-1].max_tokens is None
            assert local.prompt_history == []
            prepared = [r for r in _crossings_for(tmp_path) if r["event"] == "prepared"]
            assert prepared[-1]["maxOutputTokens"] is None
            assert prepared[-1]["costCrossed"] is None

            res = await client.post(
                f"{gw.url}/v1/chat/completions",
                headers=AUTH,
                content=json.dumps(
                    {
                        "model": "subq/m",
                        "max_tokens": 64,
                        "messages": [{"role": "user", "content": "hi"}],
                    }
                ),
            )
            assert res.status_code == 200, res.text
            assert remote.options[-1] is not None and remote.options[-1].max_tokens == 64
            prepared = [r for r in _crossings_for(tmp_path) if r["event"] == "prepared"]
            assert prepared[-1]["maxOutputTokens"] == 64
    finally:
        await gw.close()
        await router.stop()


async def test_teacher_has_no_default_cap_and_configured_cap_is_explicit(tmp_path) -> None:
    teacher = FakeRemote("deepseek", result="use the search tool")
    providers = [
        {
            "name": "deepseek",
            "type": "openai-compat",
            "models": ["deepseek-chat"],
            "apiKey": "sk-x",
            "enabled": True,
        }
    ]
    gw, router = await _gateway(
        tmp_path,
        local=FakeLocal(["never"]),
        remotes=[teacher],
        providers=providers,
        extra={
            "teacher": {
                "targets": [{"provider": "deepseek", "model": "deepseek-chat"}],
                "maxAsksPerTask": 2,
            }
        },
    )
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            res = await client.post(
                f"{gw.url}/v1/chat/completions",
                headers=AUTH,
                content=json.dumps({"model": "guide", "messages": [{"role": "user", "content": "help"}]}),
            )
            assert res.status_code == 200, res.text
            assert teacher.options[-1] is not None and teacher.options[-1].max_tokens is None
            ask_rows = [r for r in _crossings_for(tmp_path, "ask") if r["event"] == "prepared"]
            assert ask_rows[-1]["maxOutputTokens"] is None
    finally:
        await gw.close()
        await router.stop()

    # Configured teacher.maxOutputTokens is explicit and passed as the cap.
    second = tmp_path / "second"
    second.mkdir()
    teacher2 = FakeRemote("deepseek", result="use the search tool")
    gw2, router2 = await _gateway(
        second,
        local=FakeLocal(["never"]),
        remotes=[teacher2],
        providers=providers,
        extra={
            "teacher": {
                "targets": [{"provider": "deepseek", "model": "deepseek-chat"}],
                "maxAsksPerTask": 2,
                "maxOutputTokens": 500,
            }
        },
    )
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            res = await client.post(
                f"{gw2.url}/v1/chat/completions",
                headers=AUTH,
                content=json.dumps({"model": "guide", "messages": [{"role": "user", "content": "help"}]}),
            )
            assert res.status_code == 200, res.text
            assert teacher2.options[-1] is not None and teacher2.options[-1].max_tokens == 500
            ask_rows = [r for r in _crossings_for(second, "ask") if r["event"] == "prepared"]
            assert ask_rows[-1]["maxOutputTokens"] == 500
    finally:
        await gw2.close()
        await router2.stop()


async def test_configured_max_cost_and_pricing_caps_and_records_the_cap(tmp_path) -> None:
    local = FakeLocal(["DELEGATE deep work"])
    remote = FakeRemote("claude")
    providers = [
        {
            "name": "claude",
            "type": "openai-compat",
            "models": ["m"],
            "apiKey": "sk-x",
            "enabled": True,
            "pricing": {"inputPerMtok": 0.0, "outputPerMtok": 1.0},
        }
    ]
    router = await Outfall.init(
        _cfg(
            tmp_path,
            providers=providers,
            extra={"delegation": {"defaults": {"maxCost": 0.001, "maxIterations": 3, "timeoutSec": 120}}},
        ),
        RouterDeps(local=local, remotes=[remote]),
    )
    try:
        res = await router.chat_messages(
            [{"role": "user", "content": "do something hard"}],
            ChatMessagesOptions(),
        )
        assert res.text == "fake remote answer"
        assert remote.options[0] is not None and remote.options[0].max_tokens == 1000
        prepared = [r for r in _crossings_for(tmp_path) if r["event"] == "prepared"]
        assert prepared and prepared[0]["maxOutputTokens"] == 1000
        assert prepared[0]["costCrossed"] is not None and prepared[0]["costFull"] is not None
    finally:
        await router.stop()


async def test_configured_impossible_max_cost_still_skips_with_budget_skip(tmp_path) -> None:
    local = FakeLocal(["DELEGATE deep work"])
    remote = FakeRemote("claude")
    providers = [
        {
            "name": "claude",
            "type": "openai-compat",
            "models": ["m"],
            "apiKey": "sk-x",
            "enabled": True,
            "pricing": {"inputPerMtok": 0.0, "outputPerMtok": 1.0},
        }
    ]
    router = await Outfall.init(
        _cfg(
            tmp_path,
            providers=providers,
            extra={"delegation": {"defaults": {"maxCost": 0.00001, "maxIterations": 3, "timeoutSec": 120}}},
        ),
        RouterDeps(local=local, remotes=[remote]),
    )
    try:
        res = await router.chat_messages([{"role": "user", "content": "do something hard"}])
        assert remote.calls == []
        assert any(e.type == "budget_skip" for e in res.events)
        assert "budget-exhausted" in res.text
    finally:
        await router.stop()


async def test_unconfigured_budget_with_pricing_never_budget_skips(tmp_path) -> None:
    local = FakeLocal(["DELEGATE deep work"])
    remote = FakeRemote("claude")
    providers = [
        {
            "name": "claude",
            "type": "openai-compat",
            "models": ["m"],
            "apiKey": "sk-x",
            "enabled": True,
            "pricing": {"inputPerMtok": 1000.0, "outputPerMtok": 1000.0},
        }
    ]
    router = await Outfall.init(
        _cfg(tmp_path, providers=providers),
        RouterDeps(local=local, remotes=[remote]),
    )
    try:
        res = await router.chat_messages([{"role": "user", "content": "do something hard"}])
        assert res.text == "fake remote answer"
        assert not any(e.type == "budget_skip" for e in res.events)
        assert remote.options[0] is not None and remote.options[0].max_tokens is None
        prepared = [r for r in _crossings_for(tmp_path) if r["event"] == "prepared"]
        assert prepared and prepared[0]["maxOutputTokens"] is None
    finally:
        await router.stop()


async def test_local_worker_default_cap_is_unchanged(tmp_path) -> None:
    local = FakeLocal(["local answer"])
    gw, router = await _gateway(tmp_path, local=local, remotes=[])
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            res = await client.post(
                f"{gw.url}/v1/chat/completions",
                headers=AUTH,
                content=json.dumps({"model": "router", "messages": [{"role": "user", "content": "hi"}]}),
            )
        assert res.status_code == 200, res.text
        assert local.last_options is not None
        assert local.last_options.max_tokens == DEFAULT_WORKER_MAX_TOKENS == 1024
    finally:
        await gw.close()
        await router.stop()


def test_config_patch_allows_null_or_absent_optional_caps() -> None:
    ok, patch = validate_patch({"delegation": {"defaults": {"maxIterations": 3, "timeoutSec": 120}}})
    assert ok is True and patch["delegation"]["defaults"]["maxCost"] is None
    ok, patch = validate_patch(
        {"delegation": {"defaults": {"maxCost": None, "maxIterations": 3, "timeoutSec": 120}}}
    )
    assert ok is True and patch["delegation"]["defaults"]["maxCost"] is None
    ok, patch = validate_patch(
        {"delegation": {"defaults": {"maxCost": 0.5, "maxIterations": 3, "timeoutSec": 120}}}
    )
    assert ok is True and patch["delegation"]["defaults"]["maxCost"] == 0.5
    ok, patch = validate_patch({"teacher": {"targets": [], "maxOutputTokens": None}})
    assert ok is True and patch["teacher"]["maxOutputTokens"] is None
    ok, patch = validate_patch({"teacher": {"targets": []}})
    assert ok is True and "maxOutputTokens" not in patch["teacher"]
    ok, patch = validate_patch({"teacher": {"targets": [], "maxOutputTokens": 500}})
    assert ok is True and patch["teacher"]["maxOutputTokens"] == 500
    for bad in (-0.1, "0.1", True):
        ok, _ = validate_patch(
            {"delegation": {"defaults": {"maxCost": bad, "maxIterations": 3, "timeoutSec": 120}}}
        )
        assert ok is False
    for bad_tokens in (0, -5, True, 1.5, "500"):
        ok, _ = validate_patch({"teacher": {"targets": [], "maxOutputTokens": bad_tokens}})
        assert ok is False


def test_operator_numeric_budget_keeps_bounded_retry() -> None:
    operator = Budget(token_cap=2000, dollars=None, price_enforced=False)
    assert operator.cap_with(None) == 2000
    assert operator.cap_with(500) == 500
    assert operator.retry_cap(None, 2000) == 4096
    assert operator.retry_cap(500, 500) is None
    uncapped = Budget(token_cap=None, dollars=None, price_enforced=False)
    assert uncapped.retry_cap(None, None) == 8192
    assert uncapped.retry_cap(500, 500) is None


def test_model_max_output_tokens_map_is_conservative() -> None:
    assert DEFAULT_MODEL_MAX_OUTPUT_TOKENS == 16384
    assert model_max_output_tokens("claude-3-5-haiku-latest") == 8192
    assert model_max_output_tokens("anthropic/claude-3-5-haiku-latest") == 8192
    assert model_max_output_tokens("claude-sonnet-4-20250514") == 16384
    assert model_max_output_tokens("claude-opus-4-20250514") == 16384
    assert model_max_output_tokens("claude-3-7-sonnet-latest") == 16384
    assert model_max_output_tokens("gpt-4o", provider_type="openai-compat") == 16384
    assert model_max_output_tokens("gpt-4o-mini", provider_type="openai-compat") == 16384
    assert model_max_output_tokens("deepseek-chat") == 8192
    assert model_max_output_tokens("some-unknown-model") == 16384
    # Configured provider max wins, including upward override.
    assert model_max_output_tokens("claude-3-5-haiku-latest", configured=4096) == 4096
    assert model_max_output_tokens("unknown", configured=32768) == 32768
    assert effective_output_cap(None, provider_type="anthropic", model_max=8192) == 8192
    assert effective_output_cap(None, provider_type="openai-compat", model_max=8192) is None
    assert effective_output_cap(50_000, provider_type="openai-compat", model_max=8192) == 8192
    assert effective_output_cap(500, provider_type="anthropic", model_max=8192) == 500


def test_provider_max_output_tokens_validates_and_roundtrips() -> None:
    assert TeacherConfig.model_validate({"targets": []}).max_output_tokens is None
    assert TeacherConfig.model_validate({"targets": [], "maxOutputTokens": None}).max_output_tokens is None
    assert TeacherConfig.model_validate({"targets": [], "maxOutputTokens": 500}).max_output_tokens == 500
    for bad_tokens in (0, -1, True, 1.5, "500", float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            TeacherConfig.model_validate({"targets": [], "maxOutputTokens": bad_tokens})
    cfg = ProviderConfig.model_validate(
        {
            "type": "openai-compat",
            "name": "p",
            "apiKey": "sk-x",
            "models": ["m"],
            "maxOutputTokens": 8192,
        }
    )
    assert cfg.max_output_tokens == 8192
    raw = json.loads(cfg.model_dump_json(by_alias=True))
    assert raw["maxOutputTokens"] == 8192
    for bad in (0, -1, True, 1.5, "8192"):
        with pytest.raises(ValidationError):
            ProviderConfig.model_validate(
                {
                    "type": "openai-compat",
                    "name": "p",
                    "apiKey": "sk-x",
                    "models": ["m"],
                    "maxOutputTokens": bad,
                }
            )
    ok, patch = validate_patch(
        {
            "providers": [
                {
                    "name": "p",
                    "type": "openai-compat",
                    "models": ["m"],
                    "maxOutputTokens": 8192,
                }
            ]
        }
    )
    assert ok is True and patch["providers"][0]["maxOutputTokens"] == 8192
    ok, patch = validate_patch(
        {"providers": [{"name": "p", "type": "openai-compat", "models": ["m"], "maxOutputTokens": None}]}
    )
    assert ok is True and patch["providers"][0]["maxOutputTokens"] is None
    for bad in (0, -1, True, 1.5, "8192"):
        ok, _ = validate_patch(
            {
                "providers": [
                    {
                        "name": "p",
                        "type": "openai-compat",
                        "models": ["m"],
                        "maxOutputTokens": bad,
                    }
                ]
            }
        )
        assert ok is False, bad


async def test_sanitized_config_exposes_provider_max_output_tokens(tmp_path) -> None:
    providers = [
        {
            "name": "claude",
            "type": "anthropic",
            "models": ["claude-sonnet-4-20250514"],
            "apiKey": "sk-x",
            "enabled": True,
            "maxOutputTokens": 4096,
        }
    ]
    gw, router = await _gateway(tmp_path, local=FakeLocal(["x"]), remotes=[], providers=providers)
    try:
        assert sanitized_config(router)["providers"][0]["maxOutputTokens"] == 4096
    finally:
        await gw.close()
        await router.stop()


async def test_configured_max_cost_is_clamped_to_model_max_and_recorded(tmp_path) -> None:
    local = FakeLocal(["DELEGATE deep work"])
    remote = FakeRemote("claude")
    providers = [
        {
            "name": "claude",
            "type": "openai-compat",
            "models": ["unknown-model"],
            "apiKey": "sk-x",
            "enabled": True,
            "pricing": {"inputPerMtok": 0.0, "outputPerMtok": 10.0},
        }
    ]
    router = await Outfall.init(
        _cfg(
            tmp_path,
            providers=providers,
            extra={"delegation": {"defaults": {"maxCost": 0.5, "maxIterations": 3, "timeoutSec": 120}}},
        ),
        RouterDeps(local=local, remotes=[remote]),
    )
    try:
        res = await router.chat_messages([{"role": "user", "content": "hard work"}])
        assert res.text == "fake remote answer"
        # $0.50 at $10/Mtok affords ~50k, clamped to the 16384 model maximum.
        assert remote.options[0] is not None and remote.options[0].max_tokens == 16384
        prepared = [r for r in _crossings_for(tmp_path) if r["event"] == "prepared"]
        assert prepared and prepared[0]["maxOutputTokens"] == 16384
        assert prepared[0]["costCrossed"] is not None
    finally:
        await router.stop()


async def test_provider_max_output_tokens_override_wins_for_configured_budget(tmp_path) -> None:
    local = FakeLocal(["DELEGATE deep work"])
    remote = FakeRemote("claude")
    providers = [
        {
            "name": "claude",
            "type": "openai-compat",
            "models": ["unknown-model"],
            "apiKey": "sk-x",
            "enabled": True,
            "maxOutputTokens": 32768,
            "pricing": {"inputPerMtok": 0.0, "outputPerMtok": 10.0},
        }
    ]
    router = await Outfall.init(
        _cfg(
            tmp_path,
            providers=providers,
            extra={"delegation": {"defaults": {"maxCost": 0.5, "maxIterations": 3, "timeoutSec": 120}}},
        ),
        RouterDeps(local=local, remotes=[remote]),
    )
    try:
        await router.chat_messages([{"role": "user", "content": "hard work"}])
        assert remote.options[0] is not None and remote.options[0].max_tokens == 32768
        prepared = [r for r in _crossings_for(tmp_path) if r["event"] == "prepared"]
        assert prepared and prepared[0]["maxOutputTokens"] == 32768
    finally:
        await router.stop()


@pytest.mark.parametrize(
    ("configured_max", "expected"),
    [(None, 8192), (4096, 4096)],
)
async def test_anthropic_uncapped_records_required_default_and_respects_haiku_max(
    tmp_path, configured_max: int | None, expected: int
) -> None:
    provider_cfg: dict = {
        "name": "claude",
        "type": "anthropic",
        "models": ["claude-3-5-haiku-latest"],
        "apiKey": "sk-x",
        "enabled": True,
        "pricing": {"inputPerMtok": 1.0, "outputPerMtok": 2.0},
    }
    if configured_max is not None:
        provider_cfg["maxOutputTokens"] = configured_max
    provider = AnthropicProvider(AnthropicConfig(name="claude", api_key="k"))
    router = await Outfall.init(
        _cfg(tmp_path, providers=[provider_cfg]),
        RouterDeps(local=FakeLocal(["DELEGATE deep work"]), remotes=[provider]),
    )
    try:
        with respx.mock(assert_all_mocked=False) as mock:
            route = mock.post(f"{ANTHROPIC_BASE}/messages").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "content": [{"type": "text", "text": "haiku answer"}],
                        "usage": {"input_tokens": 10, "output_tokens": 20},
                    },
                )
            )
            res = await router.chat_messages([{"role": "user", "content": "hard work"}])
        assert res.text == "haiku answer"
        body = json.loads(route.calls.last.request.content)
        assert body["max_tokens"] == expected
        prepared = [r for r in _crossings_for(tmp_path) if r["event"] == "prepared"]
        assert prepared and prepared[0]["maxOutputTokens"] == expected
        assert prepared[0]["costCrossed"] is not None
    finally:
        await router.stop()
        await provider.aclose()
