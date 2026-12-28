"""QA handoff round 2 (2026-12-26) — regression tests for open P1 findings.

Fresh-context adversarial checks against the round-2 handoff patch set:
handover placeholder/example guard, provider error-body credential redaction,
and the completion-host streaming path. Assertions describe the required
behaviour; the findings below remain open in the working tree, so these tests
fail until the product is fixed (prior QA convention: unmarked failing tests
are open P1 blockers).
"""

from __future__ import annotations

import json
import re

import httpx
import pytest
import respx

from outfall.core.handover import check_handover
from outfall.core.router import WORKER_EXAMPLES, Outfall, RouterDeps
from outfall.providers.local.base import GenerateOptions
from outfall.providers.local.completion_host import CompletionHostProvider

from .helpers import FakeLocal, FakeRemote

BASE = "http://worker.test/v1"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    }
]
TOOLS_BASH = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    }
]
MESSAGES = [{"role": "user", "content": "write hello"}]
CALL_TEXT = '[{"name": "write", "arguments": {"path": "a.txt", "content": "hi"}}]'
BASH_CALL_TEXT = '[{"name": "bash", "arguments": {"command": "ls"}}]'

BAD_EXAMPLE = "here is the user's message copied word for word with names, paths and IDs"
GOOD_EXAMPLE = (
    "Create a one-page lesson for a new cafe worker on handling an angry customer. "
    "Goal: ready-to-use training page. Include steps, do/don't phrases and a "
    "role-play exchange. Constraints: plain text, no company names. Done when a "
    "new worker can follow it. Output: one page, plain text."
)


def _sse(chunks: list[str]) -> str:
    frames = [
        "data: "
        + json.dumps({"choices": [{"text": chunk, "finish_reason": None}]})
        + "\n\n"
        for chunk in chunks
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


# ---------------------------------------------------------------------------
# P1: placeholder / prompt-example guard bypasses
# ---------------------------------------------------------------------------


def test_placeholder_guard_rejects_realistic_prompt_example_echoes() -> None:
    """The guard must refuse every wrapped/line-wrapped form a weak worker echoes.

    Weak local workers copy the prompt's own Bad/Good examples with Markdown,
    bullets, quotes or the prompt's line breaks. Any of these leaving as the
    `DELEGATE` reason spends a frontier call on a placeholder or an unrelated
    cafe-lesson task and returns that as the user's answer.
    """
    task = "build a landing page for our product"
    # The prompt wraps both examples across lines; the protocol keeps only the
    # first line of a DELEGATE line, so a verbatim copy arrives truncated.
    bad_line = "here is the user's message copied word for word with names, paths"
    good_line = "Create a one-page lesson for a new cafe worker on handling an angry"
    worker_example = next(
        brief.strip()
        for brief in re.findall(r"^Reply: DELEGATE (.+)$", WORKER_EXAMPLES, re.M)
        if brief.strip().startswith("Add retry with exponential backoff")
    )
    cases = {
        "bold label": f"**Bad:** {BAD_EXAMPLE}.",
        "quoted labelled": f'"Bad: {BAD_EXAMPLE}"',
        "backtick label": f"`Good:` {GOOD_EXAMPLE}",
        "bullet label": f"- Good: {GOOD_EXAMPLE}",
        "prompt Bad first line": bad_line,
        "prompt Good first line": good_line,
        "label only": "Good:",
        "Bad label only": "Bad:",
        "WORKER_EXAMPLES echo": worker_example,
    }
    verdicts = {name: check_handover(task, brief) for name, brief in cases.items()}
    leaked = {name: verdict.reason for name, verdict in verdicts.items() if not verdict.refused}
    assert not leaked, f"placeholder examples accepted as handovers: {leaked}"


async def test_wrapped_example_brief_never_crosses_end_to_end(tmp_path) -> None:  # noqa: ANN001
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "privacy": {"enabled": True, "mode": "redact"},
                "knowledge": {"dir": str(tmp_path / "knowledge")},
            }
        ),
        encoding="utf-8",
    )
    local = FakeLocal([f"DELEGATE **Bad:** {BAD_EXAMPLE}."])
    remote = FakeRemote("claude", result="A cafe lesson for a new worker.")
    router = await Outfall.init(str(config), RouterDeps(local=local, remotes=[remote]))
    try:
        res = await router.chat("build a landing page for our product")
    finally:
        await router.stop()
    assert remote.calls == [], "the wrapped prompt example crossed to the specialist"
    assert res.crossed is False


# ---------------------------------------------------------------------------
# P1: provider error body echoing the configured credential
# ---------------------------------------------------------------------------


async def test_provider_error_echo_of_configured_key_is_redacted_on_every_surface(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:  # noqa: ANN001
    """A catalog provider key (Groq `gsk_...`) echoed by a 401 must not leak.

    The new error-detail path promises credential-shaped values are redacted on
    every surface; the detector does not cover `gsk_` keys and the configured
    key value itself is never scrubbed. The literal key must not appear in the
    exception, `/api/status` health, stdout, events, crossing ledger, request
    log or returned text.
    """
    key = "gsk_SYNTHETICKEY1234567890ABCDEFGHIJKLMNOP"
    base_url = "https://api.groq.com/openai/v1"
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "providers": [
                    {
                        "name": "groq",
                        "type": "openai-compat",
                        "baseUrl": base_url,
                        "models": ["m"],
                        "apiKey": key,
                        "enabled": True,
                    }
                ],
                "delegation": {
                    "targets": [
                        {"taskPattern": "migration", "provider": "groq", "model": "m"}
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
    with respx.mock(assert_all_called=False) as mock:
        mock.post(f"{base_url}/chat/completions").mock(
            return_value=httpx.Response(
                401,
                json={"error": {"message": f"Invalid API key provided: {key}"}},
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
    leaked = [name for name, text in surfaces.items() if key in text]
    assert not leaked, f"configured provider key echoed into: {leaked}"


# ---------------------------------------------------------------------------
# P1: streaming local tool turns emit call JSON as content
# ---------------------------------------------------------------------------


@respx.mock
async def test_tool_choice_none_streaming_does_not_emit_a_forbidden_call() -> None:
    """`tool_choice: none` must not stream the call text before dropping it.

    A model that ignores the removed surface can still emit a serialized call.
    Streaming emits chunks before `_parse_and_clean_reply` drops the forbidden
    call, so the harness receives the call JSON as the assistant's answer even
    though the non-stream result is empty.
    """
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(
            200,
            text=_sse([CALL_TEXT[:12], CALL_TEXT[12:]]),
            headers={"content-type": "text/event-stream"},
        )
    )
    provider = CompletionHostProvider(f"{BASE}", model_id="worker")
    await provider.load("worker")
    seen: list[str] = []
    try:
        res = await provider.generate(
            MESSAGES,
            GenerateOptions(tools=TOOLS, tool_choice="none", on_token=seen.append),
        )
    finally:
        await provider.unload()
    assert res.tool_calls == []
    assert res.text == ""
    assert "".join(seen) == res.text, "forbidden call JSON was streamed as content"


@respx.mock
async def test_history_only_streaming_call_is_not_also_sent_as_content() -> None:
    """A history-only continuation call must not stream its JSON as content.

    A harness may send tool history without re-offering definitions; the
    parser accepts a call for a tool in history. When the worker streams, the
    call JSON has already been emitted as content and is then also returned in
    `tool_calls` (non-stream returns empty content).
    """
    history = [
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
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(
            200,
            text=_sse([BASH_CALL_TEXT[:10], BASH_CALL_TEXT[10:]]),
            headers={"content-type": "text/event-stream"},
        )
    )
    provider = CompletionHostProvider(f"{BASE}", model_id="worker")
    await provider.load("worker")
    seen: list[str] = []
    try:
        res = await provider.generate(history, GenerateOptions(on_token=seen.append))
    finally:
        await provider.unload()
    assert res.tool_calls and res.tool_calls[0]["function"]["name"] == "bash"
    assert "".join(seen) == res.text == "", "call JSON was streamed into content too"
