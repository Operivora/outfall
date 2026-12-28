"""QA handoff round 2b (2026-12-26) — follow-up attack on the round-2 fixes.

Round 2 fixed three P1s: the placeholder/example guard, configured-key echo
redaction, and call JSON streamed as local content. This file adds:

* regression tests for two of those fixed P1s (passing now):
  configured keys with regex metacharacters + exception-class preservation,
  and history-only call JSON suppressed for every chunk split;
* open P1 tests for the remaining bypasses:
  - the guard recognises only an ASCII `Bad:`/`Good:` label and a colon one
    byte after the word, so a prompt example wrapped with fullwidth
    punctuation, zero-width marks, a dash/pipe separator or a bracketed label
    still passes `check_handover`, reaches the crossing ledger and spends a
    frontier call on the example instead of the user's task;
  - a real local provider strips `<|task_end|>` (and other non-end protocol
    tokens) before the router runs: the repeated-echo splitter loses its
    separator and a repeated placeholder/example echo bypasses the guard;
  - `_clean_error_text` runs the pattern detector before exact configured-key
    scrubbing, so a configured key that starts with a detector prefix and
    then contains a `.`/`+`/`/`-like character is only partially replaced and
    its suffix leaks.

Per the QA convention, the unmarked failing tests are open P1 blockers: they
fail on this tree and pass once the guard, provider token policy and scrub
order are fixed.
"""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from outfall.core.handover import GOOD_PROMPT_EXAMPLE, check_handover
from outfall.core.router import Outfall, RouterDeps
from outfall.providers.health import (
    classify_error,
    parse_error_body,
    redact_error_text,
    register_secret,
)
from outfall.providers.local.base import GenerateOptions
from outfall.providers.local.completion_host import CompletionHostProvider
from outfall.providers.local.remote_worker import RemoteWorkerProvider
from outfall.providers.registry import _scrub_exception

from .helpers import FakeLocal, FakeRemote

TASK = "build a landing page for our product"
BASE = "http://worker.test/v1"
HISTORY_BASH = [
    {"role": "user", "content": "list files"},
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
    {"role": "tool", "tool_call_id": "call_hist", "content": "a.txt"},
]
GOOD_FULL = GOOD_PROMPT_EXAMPLE.replace("\n", " ")
BAD_FULL = "here is the user's message copied word for word with names, paths and IDs."


def _cfg(tmp_path) -> str:  # noqa: ANN001
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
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
        ),
        encoding="utf-8",
    )
    return str(path)


def _example_label_variants() -> dict[str, str]:
    return {
        "fullwidth colon label": f"Good：{GOOD_FULL}",
        "zero-width after label": f"Good\u200b: {GOOD_FULL}",
        "zero-width inside label": f"G\u200bod: {GOOD_FULL}",
        "soft hyphen in label": f"Good\u00ad: {GOOD_FULL}",
        "em dash label": f"Good — {GOOD_FULL}",
        "hyphen label": f"Good - {GOOD_FULL}",
        "pipe label": f"Good | {GOOD_FULL}",
        "bracketed label": f"[Good]: {GOOD_FULL}",
        "fullwidth colon body": GOOD_FULL.replace("Goal:", "Goal："),
        "zero-width body": GOOD_FULL[:24] + "\u200b" + GOOD_FULL[24:],
        "fullwidth colon bad": f"Bad：{BAD_FULL}",
    }


# ---------------------------------------------------------------------------
# Open P1: unicode / punctuation labels still bypass the placeholder guard
# ---------------------------------------------------------------------------


def test_placeholder_guard_rejects_unicode_and_punctuation_labels() -> None:
    """Every wrapper must still be recognised as the prompt's own example."""
    leaked: dict[str, str] = {}
    for name, brief in _example_label_variants().items():
        verdict = check_handover(TASK, brief)
        if not verdict.refused:
            leaked[name] = verdict.reason
    assert not leaked, f"prompt example accepted as a handover: {leaked}"


async def test_labelled_example_echo_never_crosses_end_to_end(tmp_path) -> None:  # noqa: ANN001
    """A weak worker echo with an unicode/punctuation label must not send the example."""
    leaked: list[str] = []
    for name, brief in (
        ("fullwidth colon", f"Good：{GOOD_FULL}"),
        ("bracketed label", f"[Good]: {GOOD_FULL}"),
        ("em dash label", f"Good — {GOOD_FULL}"),
        ("zero-width label", f"Good\u200b: {GOOD_FULL}"),
    ):
        case_dir = tmp_path / name.replace(" ", "-").replace("\u200b", "zw")
        case_dir.mkdir()
        local = FakeLocal([f"DELEGATE {brief}", "I can't do that."])
        remote = FakeRemote("claude", result="A cafe lesson for a new worker.")
        router = await Outfall.init(str(_cfg(case_dir)), RouterDeps(local=local, remotes=[remote]))
        try:
            result = await router.chat(TASK)
        finally:
            await router.stop()
        if remote.calls or result.crossed:
            leaked.append(name)
    assert not leaked, f"labelled prompt example crossed to the frontier: {leaked}"


async def test_repeated_echo_through_a_real_provider_stays_refused(tmp_path) -> None:  # noqa: ANN001
    """A real local provider strips `<|task_end|>` before the router splits echoes.

    The router's repeated-echo splitter (`_splice_delegate_echoes`) needs the
    tag separator in the text, but a real provider removes the tag first, so
    `DELEGATE <placeholder><|task_end|>DELEGATE <placeholder>` arrives as one
    overlong reason and escapes the placeholder guard.
    """
    raw = (
        "DELEGATE <the task, written for someone who cannot see this machine>"
        "<|task_end|>DELEGATE <the task, written for someone who cannot see this machine>"
    )
    local = RemoteWorkerProvider(FakeRemote("worker-host", result=raw), "worker-model")
    await local.load("worker-model")
    remote = FakeRemote("claude", result="A lesson for a new worker.")
    router = await Outfall.init(str(_cfg(tmp_path)), RouterDeps(local=local, remotes=[remote]))
    try:
        result = await router.chat(TASK)
    finally:
        await router.stop()
    assert remote.calls == [], "a repeated placeholder echo crossed through a real provider"
    assert result.crossed is False


# ---------------------------------------------------------------------------
# Fixed P1 regressions: configured-key redaction stays robust
# ---------------------------------------------------------------------------


def test_configured_key_with_regex_metacharacters_is_scrubbed_and_class_preserved() -> None:
    """Exact-value scrubbing is literal (not regex), and HTTP status survives."""
    key = "qaKEY(meta)[1].+*?^$|\\"
    register_secret(key)
    body = json.dumps({"error": {"message": f"invalid key {key} supplied"}})
    cleaned = parse_error_body(body)
    assert key not in cleaned
    assert "[redacted]" in cleaned

    request = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
    response = httpx.Response(401, request=request, json={"error": "bad key"})
    err = httpx.HTTPStatusError(
        f"HTTP 401: invalid key {key}", request=request, response=response
    )
    scrubbed = _scrub_exception(err)
    assert isinstance(scrubbed, httpx.HTTPStatusError)
    assert scrubbed.response is response
    assert scrubbed.response.status_code == 401
    assert classify_error(scrubbed) == "auth"
    assert key not in str(scrubbed)


def test_configured_key_with_detector_prefix_and_extra_chars_is_fully_scrubbed() -> None:
    """Detector partial-match must not prevent exact configured-key scrubbing.

    `_clean_error_text` runs the pattern detector first. A configured key that
    begins with a detector prefix and then contains a character outside the
    pattern is partially replaced, so the later exact-value pass no longer sees
    the key and the remaining suffix leaks.
    """
    key = "sk-" + "A" * 16 + ".TAILSECRET"
    register_secret(key)
    provider_message = f"Invalid API key provided: {key}"
    body = json.dumps({"error": {"message": provider_message}})
    cleaned = parse_error_body(body)
    assert "TAILSECRET" not in cleaned
    assert "TAILSECRET" not in redact_error_text(provider_message)


# ---------------------------------------------------------------------------
# Fixed P1 regressions: buffered streaming never emits call JSON as content
# ---------------------------------------------------------------------------


def _sse(chunks: list[str]) -> str:
    frames = [
        "data: "
        + json.dumps({"choices": [{"text": c, "finish_reason": None}]})
        + "\n\n"
        for c in chunks
    ]
    frames.append(
        "data: "
        + json.dumps(
            {
                "choices": [{"text": "", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5},
            }
        )
        + "\n\n"
    )
    frames.append("data: [DONE]\n\n")
    return "".join(frames)


@pytest.mark.parametrize("split", [1, 8, 20, 33])
@respx.mock
async def test_history_only_streamed_call_json_never_reaches_on_token(split: int) -> None:
    """A history-only continuation call must not leak its JSON at any chunk split."""
    call = '[{"name": "bash", "arguments": {"command": "ls"}}]'
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(
            200,
            text=_sse([call[:split], call[split:]]),
            headers={"content-type": "text/event-stream"},
        )
    )
    provider = CompletionHostProvider(f"{BASE}", model_id="worker")
    await provider.load("worker")
    seen: list[str] = []
    try:
        res = await provider.generate(HISTORY_BASH, GenerateOptions(on_token=seen.append))
    finally:
        await provider.unload()
    assert res.tool_calls[0]["function"]["name"] == "bash"
    assert res.text == ""
    assert "".join(seen) == res.text == ""
