"""QA round 4 — regression tests for the open P1 placeholder-wrapper bypass.

Round 3 added `_PLACEHOLDER_BRIEFS` so a weak worker echoing any prompt/nudge
`DELEGATE <...>` slot is refused as `placeholder_brief` without a provider call
or crossing ledger row. The guard normalises angle brackets, case, spacing and
a small set of trailing ASCII punctuation, but not common Markdown/punctuation
wrappers: inline code backticks, parentheses, bold markers, or a trailing em
dash. A worker output such as

    DELEGATE `<a complete brief for a model that cannot see this machine>`

still passes `check_handover`, passes `inspect_brief`, is written to the
crossing ledger and audit log, and spends a frontier call on the placeholder.

These tests fail on the current tree and state the expected fix: every wrapper
variant around any of the three offered placeholder strings is refused as
`placeholder_brief`, in prose and in a tool-relay borrow, with no provider call,
no crossing ledger row and no privacy audit row.
"""

from __future__ import annotations

import json
from pathlib import Path

from outfall.core.handover import check_handover
from outfall.core.router import ChatMessagesOptions, Outfall, RouterDeps

from .helpers import FakeLocal, FakeRemote

TASK = "Design a multi-tenant migration plan for the billing service"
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

PLACEHOLDERS = (
    "the task, written for someone who cannot see this machine",
    "a complete brief for a model that cannot see this machine",
    "the next step, written for a model that cannot see this machine",
)


def _wrappers(placeholder: str) -> tuple[str, ...]:
    return (
        placeholder,
        f"<{placeholder}>",
        f"`<{placeholder}>`",
        f"`{placeholder}`",
        f"({placeholder})",
        f"[{placeholder}]",
        f"**{placeholder}**",
        f"<{placeholder}> —",
        f"{placeholder} —",
    )


def _cfg(tmp_path: Path) -> str:  # noqa: ANN001
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "knowledge": {"dir": str(tmp_path / "knowledge")},
                "privacy": {
                    "enabled": True,
                    "mode": "redact",
                    "blockOnCritical": True,
                    "auditLogPath": str(tmp_path / "audit.jsonl"),
                    "crossingLogPath": str(tmp_path / "crossings.jsonl"),
                },
                "requestLog": {"enabled": True, "path": str(tmp_path / "requests.jsonl")},
            }
        ),
        encoding="utf-8",
    )
    return str(path)


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_wrapped_placeholder_variants_are_refused() -> None:
    """Every offered placeholder and a Markdown/punctuation wrapper is refused."""
    for placeholder in PLACEHOLDERS:
        for brief in _wrappers(placeholder):
            verdict = check_handover(TASK, brief)
            assert verdict.refused, f"placeholder wrapper accepted as a brief: {brief!r}"
            assert verdict.reason == "placeholder_brief", (brief, verdict.reason)


async def test_a_wrapped_placeholder_prose_echo_never_crosses(tmp_path: Path) -> None:  # noqa: ANN001
    """A backticked placeholder echoed in a nudge must not reach a provider."""
    wrapped = "`<a complete brief for a model that cannot see this machine>`"
    local = FakeLocal(
        [
            "I can't do that.",
            f"DELEGATE {wrapped}",
            "I can't do that.",
        ]
    )
    remote = FakeRemote("claude", result="remote answer")
    router = await Outfall.init(_cfg(tmp_path), RouterDeps(local=local, remotes=[remote]))
    try:
        result = await router.chat(TASK)
    finally:
        await router.stop()

    assert remote.calls == [], "a markdown-wrapped placeholder was sent to the frontier"
    assert result.crossed is False
    assert any(
        e.type == "crossing_skipped" and e.data.get("reason") == "placeholder_brief"
        for e in result.events
    ), [(e.type, e.data) for e in result.events if e.type == "crossing_skipped"]
    assert not any(e.type == "delegation_sent" for e in result.events)
    assert _rows(tmp_path / "crossings.jsonl") == [], "refused placeholder wrote a ledger row"
    assert _rows(tmp_path / "audit.jsonl") == [], "refused placeholder wrote an audit row"


async def test_a_wrapped_relay_placeholder_echo_never_crosses(tmp_path: Path) -> None:  # noqa: ANN001
    """The relay prompt's placeholder gets the same guard when borrowed as a plan."""
    wrapped = "`<the next step, written for a model that cannot see this machine>`"
    local = FakeLocal([f"DELEGATE {wrapped}", "done"])
    remote = FakeRemote("claude", result="plan")
    router = await Outfall.init(_cfg(tmp_path), RouterDeps(local=local, remotes=[remote]))
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "list files"}],
            ChatMessagesOptions(tools=TOOLS),
        )
    finally:
        await router.stop()

    assert remote.calls == [], "a markdown-wrapped relay placeholder was sent to the frontier"
    assert result.crossed is False
    assert any(
        e.type == "crossing_skipped" and e.data.get("reason") == "placeholder_brief"
        for e in result.events
    ), [(e.type, e.data) for e in result.events if e.type == "crossing_skipped"]
    assert not any(e.type == "delegation_sent" for e in result.events)
    assert _rows(tmp_path / "crossings.jsonl") == []
    assert _rows(tmp_path / "audit.jsonl") == []
