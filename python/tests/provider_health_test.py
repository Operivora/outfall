"""Per-account provider health and backoff.

Round-robin alone keeps drawing a revoked key until it happens to be the one
picked, so every request pays a wasted attempt and some fail outright even
though another account would have worked. These tests pin the behaviour that
fixes that: failures are classified, recorded, and the account is skipped until
its cooldown expires.
"""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from outfall.contracts import ProviderConfig
from outfall.providers.health import (
    AUTH_BACKOFF_SECONDS,
    BACKOFF_BASE_SECONDS,
    AccountHealth,
    PoolHealth,
    classify_error,
    parse_error_body,
    redact_error_text,
    register_secret,
)
from outfall.providers.registry import RemoteProviderRegistry
from outfall.providers.remote.openai_compat import DEFAULT_OPENAI_BASE as OPENAI_BASE


def _status_error(code: int, retry_after: str | None = None) -> httpx.HTTPStatusError:
    headers = {"retry-after": retry_after} if retry_after else {}
    req = httpx.Request("POST", f"{OPENAI_BASE}/chat/completions")
    resp = httpx.Response(code, request=req, headers=headers)
    return httpx.HTTPStatusError(f"{code} error", request=req, response=resp)


# ---------------------------------------------------------------------------
# Classification — the failure classes are not equally likely to clear
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (401, "auth"),
        (403, "auth"),
        (429, "rate_limit"),
        (500, "server"),
        (503, "server"),
        (400, "other"),
        (404, "other"),
    ],
)
def test_status_codes_are_classified(code: int, expected: str) -> None:
    assert classify_error(_status_error(code)) == expected


def test_timeouts_are_transport_not_server() -> None:
    assert classify_error(httpx.ConnectTimeout("slow")) == "transport"
    assert classify_error(httpx.ConnectError("refused")) == "transport"
    assert classify_error(httpx.ReadTimeout("read")) == "transport"


def test_unknown_exception_is_other() -> None:
    assert classify_error(ValueError("boom")) == "other"


# ---------------------------------------------------------------------------
# Backoff
# ---------------------------------------------------------------------------


def test_backoff_ramps_exponentially_and_caps() -> None:
    h = AccountHealth(label="a")
    delays = []
    for _ in range(9):
        h.record_failure(_status_error(500), now=0.0)
        delays.append(h.cooldown_remaining(now=0.0))
    assert delays[0] == pytest.approx(BACKOFF_BASE_SECONDS)
    assert delays[1] == pytest.approx(BACKOFF_BASE_SECONDS * 2)
    assert delays[2] == pytest.approx(BACKOFF_BASE_SECONDS * 4)
    # Capped, and level stops growing.
    assert max(delays) <= 3600.0
    assert h.backoff_level <= 7


def test_auth_failure_cools_for_nine_minutes() -> None:
    """A revoked key does not fix itself; it needs a human."""
    h = AccountHealth(label="a")
    h.record_failure(_status_error(401), now=0.0)
    assert h.status == "dead"
    assert h.cooldown_remaining(now=0.0) == pytest.approx(AUTH_BACKOFF_SECONDS)


def test_rate_limit_honours_retry_after() -> None:
    h = AccountHealth(label="a")
    h.record_failure(_status_error(429, retry_after="7"), now=0.0)
    assert h.status == "rate_limited"
    assert h.cooldown_remaining(now=0.0) == pytest.approx(7.0)


def test_rate_limit_without_header_uses_the_ramp() -> None:
    h = AccountHealth(label="a")
    h.record_failure(_status_error(429), now=0.0)
    assert h.status == "rate_limited"
    assert h.cooldown_remaining(now=0.0) == pytest.approx(BACKOFF_BASE_SECONDS)


def test_success_resets_everything() -> None:
    h = AccountHealth(label="a")
    h.record_failure(_status_error(500), now=0.0)
    h.record_failure(_status_error(500), now=0.0)
    assert h.backoff_level == 2
    h.record_success()
    assert h.backoff_level == 0
    assert h.status == "ok"
    assert h.last_error is None
    assert h.available(now=0.0)


def test_untried_account_is_available() -> None:
    """A first failure must not be able to take a pool out of rotation."""
    assert AccountHealth(label="a").available(now=0.0)
    assert AccountHealth(label="a").status == "unknown"


def test_a_400_records_the_failure_without_degrading_or_cooling_down() -> None:
    """A bad request is not a sick account: no cooldown, no backoff level."""
    h = AccountHealth(label="a")
    h.record_success()
    h.record_failure(_status_error(400), now=100.0)
    assert h.status == "ok"
    assert h.available(now=100.0)
    assert h.cooldown_remaining(now=100.0) == 0.0
    assert h.backoff_level == 0
    assert h.calls == 2
    assert h.failures == 1
    assert h.last_failure_class == "other"
    assert h.last_error is not None and "400" in h.last_error

    untried = AccountHealth(label="u")
    untried.record_failure(_status_error(400), now=0.0)
    assert untried.status == "unknown"
    assert untried.available(now=0.0)
    assert untried.backoff_level == 0


def test_error_message_does_not_leak_the_url() -> None:
    h = AccountHealth(label="a")
    h.record_failure(_status_error(401), now=0.0)
    assert h.last_error is not None
    assert len(h.last_error) <= 300
    assert "\n" not in h.last_error


def test_health_record_scrubs_a_registered_configured_key_echo() -> None:
    """An exception echoing an unprefixed configured key is scrubbed in last_error."""
    key = "unprefixedproviderKEY1234567890abcdef"
    register_secret(key)
    req = httpx.Request("POST", f"{OPENAI_BASE}/chat/completions")
    resp = httpx.Response(401, request=req)
    err = httpx.HTTPStatusError(
        f"401 Unauthorized: invalid api key {key}", request=req, response=resp
    )
    h = AccountHealth(label="a")
    h.record_failure(err, now=0.0)
    assert h.last_error is not None
    assert key not in h.last_error
    assert "[redacted]" in h.last_error


def test_short_configured_key_is_scrubbed_on_token_boundaries_only() -> None:
    """A 7-char configured key is scrubbed, but only as a whole token."""
    key = "short7x"
    register_secret(key)
    out = parse_error_body(json.dumps({"error": {"message": f"bad key '{key}' given"}}))
    assert key not in out
    assert "[redacted]" in out
    # A longer token that merely contains the key is left alone.
    kept = "prefix-short7x-suffix"
    assert redact_error_text(kept) == kept


def test_truncated_echo_of_a_long_configured_key_is_scrubbed() -> None:
    """A provider echoing the first 500 of 600 chars cannot leak the prefix."""
    key = "togetherKEY" + "Ab12" * 150
    assert len(key) > 600
    register_secret(key)
    echo = key[:500]
    out = parse_error_body(json.dumps({"error": {"message": f"invalid key {echo}"}}))
    assert echo not in out
    assert "[redacted]" in out


def test_truncated_configured_key_prefix_followed_by_key_chars_is_scrubbed() -> None:
    """P2: a garbled echo after a 16+ char prefix must not leave the prefix.

    A provider can truncate or mangle a configured key by one key-like
    character; the prefix is still specific enough to scrub at a token
    boundary. Ordinary prose and shorter/embedded matches stay untouched.
    """
    key = "ZZZ" + "q" * 40 + "TAILS"
    register_secret(key)

    out16 = redact_error_text("invalid key " + key[:16] + "X")
    assert key[:16] not in out16
    assert out16 == "invalid key [redacted]X"

    out20 = redact_error_text("invalid key " + key[:20] + "7")
    assert key[:20] not in out20
    assert out20 == "invalid key [redacted]7"

    # Below the 16-char floor, inside a larger key-like token, or ordinary
    # prose: never rewritten.
    short = "invalid key " + key[:15]
    assert redact_error_text(short) == short
    embedded = "prefix" + key[:20] + "suffix"
    assert redact_error_text(embedded) == embedded
    prose = "invalid key supplied by the provider"
    assert redact_error_text(prose) == prose


def test_uppercase_echo_of_mixed_case_configured_key_is_scrubbed() -> None:
    """P2: configured keys match case-insensitively and keep their label."""
    key = "gsk_AbC123_xYz789_qWe456"
    register_secret(key)

    out = redact_error_text("invalid key " + key.upper())
    assert key.upper() not in out
    assert out == "invalid key [REDACTED:api-key]"

    truncated = redact_error_text("invalid key " + key[:18].upper() + "7")
    assert key[:18].upper() not in truncated
    assert truncated == "invalid key [REDACTED:api-key]7"


def test_short_mixed_case_configured_key_matches_case_insensitively_on_boundaries() -> None:
    """A short key stays boundary-only, but an uppercased echo is scrubbed."""
    key = "Zq7Xw2K"
    register_secret(key)
    out = redact_error_text(f"bad key '{key.upper()}' given")
    assert key.upper() not in out
    assert "[redacted]" in out

    embedded = "prefix-" + key.upper() + "-suffix"
    assert redact_error_text(embedded) == embedded


def test_separator_swapped_configured_key_scrubs_its_suffix_too() -> None:
    """P3: a configured key split by punctuation/whitespace must not leak its tail.

    A key registered with an internal space echoed with a dot (or vice versa)
    matched only its 16+ char prefix before; the rest of the configured key is
    now scrubbed with it, while ordinary prose after an unrelated prefix stays.
    """
    key = "SPLITKEY12345678 90ABCDEFGHIJ"
    register_secret(key)
    out = redact_error_text("key SPLITKEY12345678.90ABCDEFGHIJ")
    assert out == "key [redacted]"
    assert "90ABCDEFGHIJ" not in out

    key2 = "SPLITKEY87654321.90ZYXWVUTSR"
    register_secret(key2)
    out2 = redact_error_text("key SPLITKEY87654321 90ZYXWVUTSR")
    assert out2 == "key [redacted]"
    assert "90ZYXWVUTSR" not in out2

    # A matched prefix followed by ordinary words is not swallowed.
    plain = "key SPLITKEY12345678 is invalid"
    assert "is invalid" in redact_error_text(plain)


@respx.mock
async def test_tricky_configured_key_suffix_never_reaches_any_surface(
    tmp_path,  # noqa: ANN001
    capsys: pytest.CaptureFixture[str],
) -> None:
    """P1-C: detector prefix + `.TAILSECRET` is scrubbed on every surface."""
    from outfall.core.router import Outfall, RouterDeps

    from .helpers import FakeLocal

    key = "sk-" + "A" * 16 + ".TAILSECRET"
    base_url = "https://api.tricky.example/v1"
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "providers": [
                    {
                        "name": "tricky",
                        "type": "openai-compat",
                        "baseUrl": base_url,
                        "models": ["m"],
                        "apiKey": key,
                        "enabled": True,
                    }
                ],
                "delegation": {
                    "targets": [
                        {"taskPattern": "migration", "provider": "tricky", "model": "m"}
                    ]
                },
                "privacy": {
                    "enabled": True,
                    "mode": "redact",
                    "auditLogPath": str(tmp_path / "audit.jsonl"),
                    "crossingLogPath": str(tmp_path / "crossings.jsonl"),
                },
                "requestLog": {"enabled": True, "path": str(tmp_path / "requests.jsonl")},
                "knowledge": {"dir": str(tmp_path / "knowledge")},
            }
        ),
        encoding="utf-8",
    )
    respx.post(f"{base_url}/chat/completions").mock(
        return_value=httpx.Response(
            401, json={"error": {"message": f"Invalid API key provided: {key}"}}
        )
    )
    router = await Outfall.init(
        str(config),
        RouterDeps(local=FakeLocal(["DELEGATE write a complete migration plan for the service"])),
    )
    try:
        res = await router.chat("design a distributed migration")
        await router.request_log.flush()
        health_text = json.dumps(router.remotes.health_summary())
    finally:
        await router.stop()
    captured = capsys.readouterr()

    def _read(name: str) -> str:
        path = tmp_path / name
        return path.read_text(encoding="utf-8") if path.exists() else ""

    surfaces = {
        "result.text": res.text,
        "events": json.dumps([event.model_dump() for event in res.events]),
        "health": health_text,
        "stdout": captured.out,
        "stderr": captured.err,
        "crossings": _read("crossings.jsonl"),
        "requests": _read("requests.jsonl"),
        "audit": _read("audit.jsonl"),
    }
    leaked = [name for name, text in surfaces.items() if "TAILSECRET" in text]
    assert not leaked, f"key suffix leaked into: {leaked}"


# ---------------------------------------------------------------------------
# Pool ordering
# ---------------------------------------------------------------------------


def test_pool_prefers_available_accounts() -> None:
    pool = PoolHealth(provider="p", accounts=[AccountHealth(label=f"a{i}") for i in range(3)])
    pool.accounts[1].record_failure(_status_error(500), now=0.0)
    order = pool.order(now=0.0)
    assert 1 not in order[:2]
    assert set(order[:2]) == {0, 2}


def test_pool_orders_cooling_accounts_by_soonest_recovery() -> None:
    pool = PoolHealth(provider="p", accounts=[AccountHealth(label=f"a{i}") for i in range(2)])
    pool.accounts[0].record_failure(_status_error(500), now=0.0)
    pool.accounts[0].record_failure(_status_error(500), now=0.0)  # longer cooldown
    pool.accounts[1].record_failure(_status_error(500), now=0.0)  # shorter
    assert pool.order(now=0.0) == [1, 0]


def test_summary_shape_is_json_friendly() -> None:
    pool = PoolHealth(provider="p", accounts=[AccountHealth(label="a0")])
    pool.accounts[0].record_failure(_status_error(401), now=0.0)
    row = pool.summary(now=0.0)[0]
    assert row["status"] == "dead"
    assert row["lastFailureClass"] == "auth"
    assert row["backoffLevel"] == 1
    assert row["rateLimitedUntil"] is not None
    assert isinstance(row["cooldownRemainingSec"], float)


# ---------------------------------------------------------------------------
# Registry integration
# ---------------------------------------------------------------------------


def _cfg(**extra) -> ProviderConfig:
    body = {
        "name": "deepseek",
        "type": "openai-compat",
        "models": ["deepseek-chat"],
        "apiKey": "sk-main",
        "enabled": True,
        **extra,
    }
    return ProviderConfig.model_validate(body)


@respx.mock
async def test_a_dead_account_is_skipped_on_the_next_call() -> None:
    """The behaviour this whole module exists for."""
    ok = {
        "model": "m",
        "choices": [{"message": {"content": "hi"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }
    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        side_effect=[
            httpx.Response(401),  # attempt 1: the main key is revoked
            httpx.Response(200, json=ok),  # attempt 2: the second account works
            httpx.Response(200, json=ok),  # next call must not retry account 1
        ]
    )
    cfg = _cfg(accounts=[{"name": "second", "apiKey": "sk-2"}])
    reg = RemoteProviderRegistry()
    reg.register(cfg)
    try:
        await reg.call("deepseek", "deepseek-chat", [{"role": "user", "content": "a"}])
        health = reg.pool_health("deepseek")
        assert health is not None
        assert health.accounts[0].status == "dead"
        assert not health.accounts[0].available()
        assert route.call_count == 2, "first call should cost exactly two attempts"

        # Second call: account 1 is cooling down, so only one HTTP attempt.
        await reg.call("deepseek", "deepseek-chat", [{"role": "user", "content": "b"}])
        assert route.call_count == 3, "a dead account must not be retried"
    finally:
        await reg.aclose()


@respx.mock
async def test_success_clears_a_previous_backoff() -> None:
    reg = RemoteProviderRegistry()
    reg.register(_cfg())
    try:
        h = reg.pool_health("deepseek")
        assert h is not None
        acct = h.accounts[0]

        # A single account that is cooling down is refused rather than hammered —
        # there is no alternative to fail over to, and retrying immediately is
        # exactly what the backoff exists to prevent.
        acct.record_failure(_status_error(500))
        assert not acct.available()
        with pytest.raises(RuntimeError, match="backoff"):
            await reg.call("deepseek", "deepseek-chat", [{"role": "user", "content": "a"}])

        # Once the cooldown expires it is tried again, and success resets it.
        acct.cooldown_until = 0.0
        respx.post(f"{OPENAI_BASE}/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "m",
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                },
            )
        )
        await reg.call("deepseek", "deepseek-chat", [{"role": "user", "content": "b"}])
        assert acct.status == "ok"
        assert acct.backoff_level == 0
        assert acct.available()
    finally:
        await reg.aclose()


@respx.mock
async def test_health_summary_exposes_every_provider() -> None:
    reg = RemoteProviderRegistry()
    reg.register(_cfg())
    try:
        summary = reg.health_summary()
        assert "deepseek" in summary
        assert summary["deepseek"][0]["label"] == "deepseek"
    finally:
        await reg.aclose()


@respx.mock
async def test_a_400_does_not_block_the_next_model_on_the_same_provider() -> None:
    """The Dory cascade: one 400 poisoned every fallback model on the provider."""
    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        side_effect=[
            httpx.Response(
                400, json={"error": {"message": "Unsupported value: 'temperature' must be 1."}}
            ),
            httpx.Response(
                200,
                json={
                    "model": "model-b",
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                },
            ),
        ]
    )
    reg = RemoteProviderRegistry()
    reg.register(_cfg())
    try:
        with pytest.raises(httpx.HTTPStatusError) as exc:
            await reg.call("deepseek", "model-a", [{"role": "user", "content": "a"}])
        assert "HTTP 400: Unsupported value: 'temperature' must be 1." in str(exc.value)
        health = reg.pool_health("deepseek")
        assert health is not None
        acct = health.accounts[0]
        assert acct.calls == 1 and acct.failures == 1
        assert acct.status == "unknown"
        assert acct.backoff_level == 0
        assert acct.available()

        result = await reg.call("deepseek", "model-b", [{"role": "user", "content": "b"}])
        assert result.content == "ok"
        assert route.call_count == 2
        body = json.loads(route.calls.last.request.content)
        assert body["model"] == "model-b"
        assert acct.status == "ok" and acct.backoff_level == 0
    finally:
        await reg.aclose()


@respx.mock
async def test_a_400_on_one_account_still_tries_the_next_account() -> None:
    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        side_effect=[
            httpx.Response(400, json={"error": {"message": "bad request"}}),
            httpx.Response(
                200,
                json={
                    "model": "m",
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                },
            ),
        ]
    )
    reg = RemoteProviderRegistry()
    reg.register(_cfg(accounts=[{"name": "second", "apiKey": "sk-2"}]))
    try:
        result = await reg.call("deepseek", "model-a", [{"role": "user", "content": "a"}])
        assert result.content == "ok"
        health = reg.pool_health("deepseek")
        assert health is not None
        first, second = health.accounts
        assert first.status == "unknown" and first.available()
        assert first.calls == 1 and first.failures == 1 and first.backoff_level == 0
        assert second.status == "ok" and second.calls == 1
        assert route.call_count == 2
    finally:
        await reg.aclose()


@respx.mock
async def test_a_400_on_one_model_falls_back_to_the_next_model_on_the_same_provider(
    tmp_path,
) -> None:
    """The Dory cascade end to end: router fallback after a 400 still calls model-b."""
    from outfall.core.router import Outfall, RouterDeps

    from .helpers import FakeLocal

    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        side_effect=[
            httpx.Response(
                400, json={"error": {"message": "Unsupported value: 'temperature' must be 1."}}
            ),
            httpx.Response(
                200,
                json={
                    "model": "model-b",
                    "choices": [{"message": {"content": "ok from b"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                },
            ),
        ]
    )
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "providers": [
                    {
                        "name": "subq",
                        "type": "openai-compat",
                        "models": ["model-a", "model-b"],
                        "apiKey": "sk-x",
                        "temperature": 1.0,
                        "enabled": True,
                    }
                ],
                "delegation": {
                    "targets": [
                        {
                            "taskPattern": "migration",
                            "provider": "subq",
                            "model": "model-a",
                            "fallback": [{"provider": "subq", "model": "model-b"}],
                        }
                    ]
                },
                "knowledge": {"dir": str(tmp_path / "knowledge")},
                "requestLog": {"enabled": True, "path": str(tmp_path / "requests.jsonl")},
            }
        ),
        encoding="utf-8",
    )
    router = await Outfall.init(
        str(path),
        RouterDeps(local=FakeLocal(["DELEGATE write a complete migration plan for the service"])),
    )
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "design a distributed migration"}]
        )
        await router.request_log.flush()
        assert "ok from b" in result.text
        assert route.call_count == 2
        bodies = [json.loads(call.request.content) for call in route.calls]
        assert bodies[0]["model"] == "model-a" and bodies[0]["temperature"] == 1.0
        assert bodies[1]["model"] == "model-b"
        health = router.remotes.pool_health("subq")
        assert health is not None
        acct = health.accounts[0]
        assert acct.status == "ok" and acct.backoff_level == 0
        assert acct.calls == 2 and acct.failures == 1
        rows = [
            json.loads(line)
            for line in (tmp_path / "requests.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        failed = [row for row in rows if row["kind"] == "remote" and row["ok"] is False]
        assert failed and "HTTP 400" in (failed[0]["error"] or "")
        assert "Unsupported value: 'temperature' must be 1." in failed[0]["error"]
    finally:
        await router.stop()


@respx.mock
async def test_a_raw_provider_still_works() -> None:
    """Pools built from a bare provider get a synthetic health record."""
    from outfall.providers.remote.base import ProviderCallResult

    class P:
        type = "openai-compat"
        name = "raw"

        async def call(self, model, messages, options=None) -> ProviderCallResult:
            return ProviderCallResult(content="ok", model=model)

    respx.post(f"{OPENAI_BASE}/chat/completions").mock(return_value=httpx.Response(200, json={}))
    reg = RemoteProviderRegistry()
    reg.register(P())  # type: ignore[arg-type]
    try:
        result = await reg.call("raw", "m", [{"role": "user", "content": "x"}])
        assert result.content == "ok"
        health = reg.pool_health("raw")
        assert health is not None and health.accounts[0].status == "ok"
    finally:
        await reg.aclose()
