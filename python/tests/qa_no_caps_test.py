"""QA attack — ADR-016 no artificial frontier limits + dashboard cap round.

Fresh-context checks against the live tree: default uncapped provider bodies,
explicit caller caps, opt-in budget/teacher caps, API/dashboard clear semantics,
validation edges, local worker caps, and the open findings from this round.

Convention (matching prior QA rounds): tests marked ``xfail`` document open
P2 findings; unmarked failing tests are open P1 blockers.
"""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from outfall.contracts import DelegationDefaults
from outfall.core.config import ConfigManager
from outfall.core.policy import budget_for
from outfall.core.router import ChatMessagesOptions, Outfall, RouterDeps
from outfall.gateway.api import sanitized_config, validate_patch
from outfall.gateway.gateway import LlmGateway
from outfall.privacy.crossing import read_crossings
from outfall.providers.local.base import GenerateResult
from outfall.providers.remote.anthropic import (
    ANTHROPIC_BASE,
    AnthropicConfig,
    AnthropicProvider,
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
SURFACES = {
    "chat": "/v1/chat/completions",
    "responses": "/v1/responses",
    "anthropic": "/v1/messages",
}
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


def _cfg(tmp_path, *, providers: list[dict] | None = None, extra: dict | None = None) -> str:
    body = {
        "providers": providers
        if providers is not None
        else [
            {
                "name": "claude",
                "type": "openai-compat",
                "models": ["m"],
                "apiKey": "sk-x",
                "enabled": True,
                "pricing": {"inputPerMtok": 1.0, "outputPerMtok": 2.0},
            }
        ],
        "knowledge": {"dir": str(tmp_path / "knowledge"), "enabled": False},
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


def _payload(surface: str, max_tokens: int | None, *, max_field: bool = True) -> tuple[dict, dict]:
    if surface == "chat":
        body: dict = {"model": "router", "messages": [{"role": "user", "content": "do hard work"}]}
        if max_field and max_tokens is not None:
            body["max_tokens"] = max_tokens
        return body, AUTH
    if surface == "responses":
        body = {"model": "router", "input": "do hard work"}
        if max_field and max_tokens is not None:
            body["max_output_tokens"] = max_tokens
        return body, AUTH
    body = {"model": "router", "messages": [{"role": "user", "content": "do hard work"}]}
    if max_field and max_tokens is not None:
        body["max_tokens"] = max_tokens
    return body, ANTHROPIC_AUTH


def _prepared(tmp_path) -> list[dict]:
    return [
        r
        for r in read_crossings(str(tmp_path / "crossings.jsonl"), limit=200)
        if r.get("event") == "prepared"
    ]


# ---------------------------------------------------------------------------
# Passing checks — ADR-016 contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("surface", sorted(SURFACES))
async def test_invalid_max_tokens_is_400_on_every_surface(tmp_path, surface: str) -> None:
    gw, router = await _gateway(tmp_path, local=FakeLocal(["x"]), remotes=[])
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            for bad in (0, -1, True, 1.5, "5"):
                body, headers = _payload(surface, bad)
                res = await client.post(
                    f"{gw.url}{SURFACES[surface]}",
                    headers=headers,
                    content=json.dumps(body),
                )
                assert res.status_code == 400, (surface, bad, res.text)
    finally:
        await gw.close()
        await router.stop()


@pytest.mark.parametrize("surface", sorted(SURFACES))
async def test_explicit_cap_is_bounded_by_operator_max_cost_and_recorded(
    tmp_path, surface: str
) -> None:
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
    gw, router = await _gateway(
        tmp_path,
        local=local,
        remotes=[remote],
        providers=providers,
        extra={
            "delegation": {
                "defaults": {"maxCost": 0.001, "maxIterations": 3, "timeoutSec": 120}
            }
        },
    )
    try:
        body, headers = _payload(surface, 50_000)
        async with httpx.AsyncClient(timeout=30) as client:
            res = await client.post(
                f"{gw.url}{SURFACES[surface]}", headers=headers, content=json.dumps(body)
            )
        assert res.status_code == 200, res.text
        assert remote.options[-1] is not None and remote.options[-1].max_tokens == 1000
        prepared = _prepared(tmp_path)
        assert prepared and prepared[-1]["maxOutputTokens"] == 1000
        assert prepared[-1]["costCrossed"] is not None
    finally:
        await gw.close()
        await router.stop()


async def test_config_api_clears_caps_and_style_only_save_adds_none(tmp_path) -> None:
    gw, router = await _gateway(tmp_path, local=FakeLocal(["x"]), remotes=[])
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            res = await client.post(
                f"{gw.url}/api/config",
                headers=AUTH,
                content=json.dumps({"teacher": {"maxOutputTokens": 420}}),
            )
            assert res.status_code == 200, res.text
            assert router._ask_cap_config() == (420, True)

            res = await client.post(
                f"{gw.url}/api/config",
                headers=AUTH,
                content=json.dumps({"teacher": {"maxOutputTokens": None}}),
            )
            assert res.status_code == 200, res.text
            assert res.json()["teacher"]["maxOutputTokens"] is None
            assert router._ask_cap_config() == (None, False)

            res = await client.post(
                f"{gw.url}/api/config",
                headers=AUTH,
                content=json.dumps(
                    {"delegation": {"defaults": {"maxCost": 0.5, "maxIterations": 3, "timeoutSec": 120}}}
                ),
            )
            assert res.status_code == 200, res.text
            assert router.config.delegation.defaults.max_cost == 0.5

            res = await client.post(
                f"{gw.url}/api/config",
                headers=AUTH,
                content=json.dumps(
                    {"delegation": {"defaults": {"maxCost": None, "maxIterations": 3, "timeoutSec": 120}}}
                ),
            )
            assert res.status_code == 200, res.text
            assert router.config.delegation.defaults.max_cost is None

            # A save that only touches style must not write numeric caps back.
            res = await client.post(
                f"{gw.url}/api/config",
                headers=AUTH,
                content=json.dumps({"style": {"worker": "none", "remote": "none"}}),
            )
            assert res.status_code == 200, res.text
        on_disk = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
        assert on_disk["delegation"]["defaults"]["maxCost"] is None
        assert on_disk["teacher"]["maxOutputTokens"] is None
    finally:
        await gw.close()
        await router.stop()


def test_validate_patch_cap_edges() -> None:
    ok, patch = validate_patch({"delegation": {"defaults": {"maxIterations": 3, "timeoutSec": 120}}})
    assert ok is True and patch["delegation"]["defaults"]["maxCost"] is None
    ok, patch = validate_patch({"teacher": {"targets": []}})
    assert ok is True and "maxOutputTokens" not in patch["teacher"]
    ok, _ = validate_patch({"teacher": {"targets": [], "maxOutputTokens": None}})
    assert ok is True
    for bad_cost in (float("nan"), float("inf"), -0.1, True, "0.1", [1], {"x": 1}):
        ok, _ = validate_patch(
            {"delegation": {"defaults": {"maxCost": bad_cost, "maxIterations": 3, "timeoutSec": 120}}}
        )
        assert ok is False, bad_cost
        ok, _ = validate_patch(
            {"delegation": {"targets": [{"provider": "p", "model": "m", "maxCost": bad_cost}]}}
        )
        assert ok is False, bad_cost
        ok, _ = validate_patch(
            {"teacher": {"targets": [{"provider": "p", "model": "m", "maxCost": bad_cost}]}}
        )
        assert ok is False, bad_cost
    for bad_tokens in (0, -1, True, 1.5, "500", float("nan"), float("inf")):
        ok, _ = validate_patch({"teacher": {"targets": [], "maxOutputTokens": bad_tokens}})
        assert ok is False, bad_tokens


async def test_legacy_config_with_max_cost_loads_and_enforces(tmp_path) -> None:
    legacy = tmp_path / "legacy.json"
    legacy.write_text(
        json.dumps(
            {
                "providers": [
                    {
                        "name": "claude",
                        "type": "openai-compat",
                        "models": ["m"],
                        "apiKey": "sk-x",
                        "enabled": True,
                        "pricing": {"inputPerMtok": 0.0, "outputPerMtok": 100.0},
                    }
                ],
                "delegation": {
                    "targets": [],
                    "fallback": [],
                    "defaults": {"maxCost": 0.5, "maxIterations": 3, "timeoutSec": 120},
                },
                "teacher": {"targets": [], "maxOutputTokens": 500},
                "knowledge": {"dir": str(tmp_path / "knowledge"), "enabled": False},
                "privacy": {
                    "enabled": True,
                    "mode": "redact",
                    "auditLogPath": str(tmp_path / "audit.jsonl"),
                    "crossingLogPath": str(tmp_path / "crossings.jsonl"),
                },
                "requestLog": {"enabled": True, "path": str(tmp_path / "requests.jsonl")},
            }
        )
    )
    manager = await ConfigManager.load(str(legacy))
    assert manager.delegation.defaults.max_cost == 0.5
    assert manager.teacher is not None and manager.teacher.max_output_tokens == 500

    remote = FakeRemote("claude")
    router = await Outfall.init(str(legacy), RouterDeps(local=FakeLocal(["DELEGATE deep work"]), remotes=[remote]))
    try:
        res = await router.chat_messages([{"role": "user", "content": "hard work"}])
        assert res.text == "fake remote answer"
        assert remote.options[-1] is not None and remote.options[-1].max_tokens == 5000
        prepared = _prepared(tmp_path)
        assert prepared and prepared[-1]["maxOutputTokens"] == 5000
        assert prepared[-1]["costCrossed"] is not None
    finally:
        await router.stop()


async def test_defaults_without_max_cost_load_and_save(tmp_path) -> None:
    cfg = await ConfigManager.load(str(tmp_path / "missing.json"))
    assert cfg.delegation.defaults.max_cost is None
    await cfg.save()
    saved = json.loads((tmp_path / "missing.json").read_text(encoding="utf-8"))
    assert saved["delegation"]["defaults"]["maxCost"] is None
    reloaded = await ConfigManager.load(str(tmp_path / "missing.json"))
    assert reloaded.delegation.defaults.max_cost is None


def test_policy_uncapped_has_no_default_cap() -> None:
    assert budget_for(max_cost=None, pricing=(1.0, 2.0), est_input_tokens=100).token_cap is None
    assert budget_for(max_cost=0.5, pricing=None, est_input_tokens=100).token_cap is None


# ---------------------------------------------------------------------------
# Open P1 findings — unmarked failing tests are the blockers
# ---------------------------------------------------------------------------


async def test_configured_max_cost_cap_must_stay_within_provider_model_limit(tmp_path) -> None:
    """P1: configured maxCost+pricing can send max_tokens the provider rejects.

    With pricing output $10/Mtok and maxCost $0.50, the affordable cap is ~50k
    tokens; an OpenAI-compatible model capped at 16384 answers 400 to that. A
    configured budget control must not turn every delegation into a provider
    400 (0.4.0 sent min(4096, affordable)).
    """
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        cap = body.get("max_tokens")
        if cap is not None and cap > 16384:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": (
                            f"max_tokens is too large: {cap}. "
                            "This model supports at most 16384 completion tokens"
                        ),
                        "type": "invalid_request_error",
                        "param": "max_tokens",
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "m",
                "choices": [{"message": {"role": "assistant", "content": "remote answer"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    provider = OpenAICompatProvider(
        OpenAICompatConfig(name="openai", api_key="k", base_url="https://fake.test/v1")
    )
    providers = [
        {
            "name": "openai",
            "type": "openai-compat",
            "models": ["m"],
            "apiKey": "sk-x",
            "enabled": True,
            "pricing": {"inputPerMtok": 0.0, "outputPerMtok": 10.0},
        }
    ]
    router = await Outfall.init(
        _cfg(
            tmp_path,
            providers=providers,
            extra={
                "delegation": {
                    "defaults": {"maxCost": 0.5, "maxIterations": 3, "timeoutSec": 120}
                }
            },
        ),
        RouterDeps(local=FakeLocal(["DELEGATE deep work"]), remotes=[provider]),
    )
    try:
        with respx.mock(assert_all_mocked=False) as mock:
            mock.post("https://fake.test/v1/chat/completions").mock(side_effect=handler)
            res = await router.chat_messages([{"role": "user", "content": "hard work"}])
        assert res.text == "remote answer", res.text
    finally:
        await router.stop()
        await provider.aclose()


async def test_teacher_target_max_cost_is_enforced(tmp_path) -> None:
    """P1: teacher.targets[].maxCost is accepted by API/UI but dropped."""
    providers = [
        {
            "name": "deepseek",
            "type": "openai-compat",
            "models": ["deepseek-chat"],
            "apiKey": "sk-x",
            "enabled": True,
            "pricing": {"inputPerMtok": 0.0, "outputPerMtok": 1.0},
        }
    ]
    remote = FakeRemote("deepseek", result="use the tool")
    router = await Outfall.init(
        _cfg(
            tmp_path,
            providers=providers,
            extra={
                "teacher": {
                    "targets": [
                        {"provider": "deepseek", "model": "deepseek-chat", "maxCost": 0.001}
                    ],
                    "maxAsksPerTask": 2,
                }
            },
        ),
        RouterDeps(local=FakeLocal(["never"]), remotes=[remote]),
    )
    try:
        res = await router.chat_messages(
            [{"role": "user", "content": "unique ask question"}],
            ChatMessagesOptions(target={"mode": "ask"}),
        )
        assert "use the tool" in res.text
        assert remote.options[-1] is not None and remote.options[-1].max_tokens == 1000
        ask_rows = [r for r in _prepared(tmp_path) if r["kind"] == "ask"]
        assert ask_rows and ask_rows[-1]["maxOutputTokens"] == 1000
    finally:
        await router.stop()


async def test_caller_max_tokens_is_honored_on_the_guide_route(tmp_path) -> None:
    """P1: explicit caller max_tokens is dropped on model guide/ask (ADR-016 §5)."""
    providers = [
        {
            "name": "deepseek",
            "type": "openai-compat",
            "models": ["deepseek-chat"],
            "apiKey": "sk-x",
            "enabled": True,
        }
    ]
    remote = FakeRemote("deepseek", result="do it")
    gw, router = await _gateway(
        tmp_path,
        local=FakeLocal(["never"]),
        remotes=[remote],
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
                content=json.dumps(
                    {
                        "model": "guide",
                        "max_tokens": 50,
                        "messages": [{"role": "user", "content": "unique guide question"}],
                    }
                ),
            )
        assert res.status_code == 200, res.text
        assert remote.options[-1] is not None and remote.options[-1].max_tokens == 50
        ask_rows = [r for r in _prepared(tmp_path) if r["kind"] == "ask"]
        assert ask_rows and ask_rows[-1]["maxOutputTokens"] == 50
    finally:
        await gw.close()
        await router.stop()


# ---------------------------------------------------------------------------
# Resolved P2 checks — kept as regression tests
# ---------------------------------------------------------------------------


async def test_tool_turn_plan_borrow_is_uncapped_by_default(tmp_path) -> None:
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "bash", "arguments": '{"command": "ls"}'},
    }
    local = FakeLocal(["DELEGATE decide next shell command", GenerateResult(text="", tool_calls=[call])])
    remote = FakeRemote("openai", result="Use bash with ls.")
    router = await Outfall.init(
        _cfg(
            tmp_path,
            providers=[
                {
                    "name": "openai",
                    "type": "openai-compat",
                    "models": ["m"],
                    "apiKey": "sk-x",
                    "enabled": True,
                }
            ],
            extra={"delegation": {"targets": [], "fallback": [], "defaults": {"maxIterations": 2, "timeoutSec": 30}}},
        ),
        RouterDeps(local=local, remotes=[remote]),
    )
    try:
        res = await router.chat_messages(
            [{"role": "user", "content": "list files"}], ChatMessagesOptions(tools=TOOLS)
        )
        assert res.tool_calls
        assert remote.options[-1] is not None and remote.options[-1].max_tokens is None
        prepared = _prepared(tmp_path)
        assert prepared and prepared[-1]["maxOutputTokens"] is None
    finally:
        await router.stop()


async def test_anthropic_uncapped_reasoning_retry_does_not_shrink_the_cap(tmp_path) -> None:
    empty = json.dumps(
        {
            "content": [{"type": "text", "text": ""}],
            "usage": {"input_tokens": 100, "output_tokens": 16384},
        }
    )
    ok = json.dumps(
        {
            "content": [{"type": "text", "text": "recovered answer"}],
            "usage": {"input_tokens": 100, "output_tokens": 50},
        }
    )
    providers = [
        {
            "name": "claude",
            "type": "anthropic",
            "models": ["claude-sonnet-4-20250514"],
            "apiKey": "sk-x",
            "enabled": True,
        }
    ]
    provider = AnthropicProvider(AnthropicConfig(name="claude", api_key="k"))
    router = await Outfall.init(
        _cfg(tmp_path, providers=providers),
        RouterDeps(local=FakeLocal(["DELEGATE deep work"]), remotes=[provider]),
    )
    try:
        with respx.mock(assert_all_mocked=False) as mock:
            route = mock.post(f"{ANTHROPIC_BASE}/messages").mock(
                side_effect=[httpx.Response(200, text=empty), httpx.Response(200, text=ok)]
            )
            await router.chat_messages([{"role": "user", "content": "hard work"}])
        bodies = [json.loads(c.request.content) for c in route.calls]
        # Uncapped Anthropic already sends its required default (16384 = model max);
        # retrying at 8192 would shrink the budget, so no retry is attempted.
        assert len(bodies) == 1
        assert bodies[0]["max_tokens"] == 16384
    finally:
        await router.stop()
        await provider.aclose()


async def test_sanitized_config_exposes_null_optional_caps(tmp_path) -> None:
    """Adjacent helper check: GET /api/config shape has nulls, not numeric defaults."""
    router = await Outfall.init(_cfg(tmp_path), RouterDeps(local=FakeLocal(["x"])))
    try:
        config = sanitized_config(router)
        assert config["delegation"]["defaults"]["maxCost"] is None
        assert config["teacher"] is None
        assert DelegationDefaults.model_fields["max_cost"].default is None
        assert ProviderCallOptions().max_tokens is None
    finally:
        await router.stop()
