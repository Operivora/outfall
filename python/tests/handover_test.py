"""The permission boundary: what may leave, and what happens when it may not.

These are the invariants the product is built on. Each test fails if a future
change turns "cannot decide" into "send the conversation anyway".
"""

from __future__ import annotations

import json

import pytest

from outfall.core.brief import brief_nudge
from outfall.core.handover import check_handover, handover_nudge
from outfall.core.router import (
    ESCALATION_NUDGE,
    REFUSAL_NUDGE,
    TOOL_FAILURE_NUDGE,
    ChatMessagesOptions,
    ChatOptions,
    Outfall,
    RouterDeps,
)
from outfall.providers.remote.base import IRemoteProvider

from .helpers import FakeLocal, FakeRemote


def _cfg(tmp_path, extra: dict | None = None) -> str:
    path = str(tmp_path / "config.json")
    with open(path, "w") as f:
        json.dump({"privacy": {"enabled": True, "mode": "redact"}, **(extra or {})}, f)
    return path


async def test_a_private_task_never_reaches_the_gate_or_a_provider(tmp_path) -> None:
    local = FakeLocal(["DELEGATE design a billing platform", "DELEGATE design a billing platform"])
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg(tmp_path), RouterDeps(local=local, remotes=[remote]))
    try:
        res = await router.chat(
            "design a billing platform for our customer", ChatOptions(private=True)
        )
    finally:
        await router.stop()

    assert remote.calls == []
    assert res.private is True
    assert res.crossed is False
    assert not any(e.type == "privacy_sanitized" for e in res.events)
    assert any(e.type == "crossing_skipped" and e.data.get("reason") == "private" for e in res.events)
    assert "nothing left this machine" in res.text.lower()


async def test_default_private_marks_every_request_private(tmp_path) -> None:
    local = FakeLocal(["DELEGATE design a billing platform", "DELEGATE design a billing platform"])
    remote = FakeRemote("claude")
    config = _cfg(tmp_path, {"privacy": {"enabled": True, "defaultPrivate": True}})
    router = await Outfall.init(config, RouterDeps(local=local, remotes=[remote]))
    try:
        res = await router.chat("design a billing platform for our customer")
    finally:
        await router.stop()

    assert remote.calls == []
    assert res.private is True
    assert res.crossed is False


async def test_an_unwritable_ledger_blocks_the_crossing(tmp_path) -> None:
    """The record is the permission decision: no record, no send."""
    blocked_path = tmp_path / "crossings-is-a-directory"
    blocked_path.mkdir()
    local = FakeLocal(["DELEGATE describe a rate-limiting strategy"])
    remote = FakeRemote("claude")
    config = _cfg(
        tmp_path,
        {"privacy": {"enabled": True, "crossingLogPath": str(blocked_path)}},
    )
    router = await Outfall.init(config, RouterDeps(local=local, remotes=[remote]))
    try:
        res = await router.chat("our service needs a rate limiter")
    finally:
        await router.stop()

    assert remote.calls == []
    assert res.crossed is False
    assert "crossing ledger could not be written" in res.text
    assert not any(e.type == "delegation_sent" for e in res.events)


async def test_a_whole_task_brief_is_refused_and_the_task_stays(tmp_path) -> None:
    task = (
        "Please design a complete multi-tenant billing platform with audit trails, "
        "role-based access and a migration path from our current invoices"
    )
    local = FakeLocal([f"DELEGATE {task}", "I cannot do that alone"])
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg(tmp_path), RouterDeps(local=local, remotes=[remote]))
    try:
        res = await router.chat(task)
    finally:
        await router.stop()

    assert remote.calls == []
    assert any(
        e.type == "crossing_skipped" and e.data.get("reason") == "whole_task"
        for e in res.events
    )
    assert not any(e.type == "delegation_sent" for e in res.events)


def test_the_prompt_placeholder_is_not_a_handover() -> None:
    """A weak worker can echo the `DELEGATE <...>` placeholder verbatim.

    Sending it would spend a frontier call on an empty request, so it is refused
    like an empty brief. Angle brackets, case and spacing do not matter.
    """
    for brief in (
        "<the task, written for someone who cannot see this machine>",
        "the task, written for someone who cannot see this machine",
        "  <The task, written for someone who cannot see this machine>  ",
    ):
        v = check_handover("build a landing page for our product", brief)
        assert v.refused
        assert v.reason == "placeholder_brief"
    assert "copied the placeholder" in handover_nudge("placeholder_brief")


def test_every_prompt_and_nudge_placeholder_is_not_a_handover() -> None:
    """All offered placeholder slots are refused, with wrappers tolerated."""
    task = "build a landing page for our product"
    for placeholder in (
        "the task, written for someone who cannot see this machine",
        "a complete brief for a model that cannot see this machine",
        "the next step, written for a model that cannot see this machine",
    ):
        for brief in (
            "<the task, written for someone who cannot see this machine>",
            "the task, written for someone who cannot see this machine",
            "  <The task, written for someone who cannot see this machine>  ",
            f"<{placeholder}>",
            placeholder,
            f"{placeholder}.",
            f"<{placeholder}>!",
            f"`<{placeholder}>`",
            f"`{placeholder}`",
            f"({placeholder})",
            f"[{placeholder}]",
            f"**{placeholder}**",
            f"<{placeholder}> —",
            f"{placeholder} —",
            placeholder.replace("cannot", "Cannot"),
        ):
            v = check_handover(task, brief)
            assert v.refused, brief
            assert v.reason == "placeholder_brief", (brief, v.reason)
    # Real briefs — including one that mentions a placeholder mid-sentence —
    # must still pass, so the guard refuses only a brief that is the
    # placeholder alone.
    for brief in (
        "Design a multi-tenant migration plan for the billing service",
        "the task, written for someone who cannot see this machine, needs a billing plan",
        "write a brief for the next step, written for a model that cannot see this machine",
        "(a complete brief) for a model that cannot see this machine should not match here",
        "`Design the billing service schema`",
        "**Return a migration plan**",
        "the next step — add a rate limiter",
        "write a complete brief for the human operator who reviews the next step",
    ):
        v = check_handover(task, brief)
        assert v.ok, (brief, v.reason)


async def test_every_placeholder_offered_in_router_prompts_is_refused(tmp_path) -> None:  # noqa: ANN001
    """Keep the guard in step with every `<...>` slot a prompt or nudge offers."""
    import re

    local = FakeLocal(["ok"])
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg(tmp_path), RouterDeps(local=local, remotes=[remote]))
    try:
        sources = (
            router.default_worker_prompt("anything"),
            router._relay_prompt(can_delegate=True),
            REFUSAL_NUDGE,
            ESCALATION_NUDGE,
            TOOL_FAILURE_NUDGE,
            brief_nudge("the document I gave you"),
            *(
                handover_nudge(reason)
                for reason in (
                    "empty_brief",
                    "placeholder_brief",
                    "handover_too_large",
                    "whole_task",
                )
            ),
        )
    finally:
        await router.stop()
    placeholders = {
        re.sub(r"\s+", " ", match).strip()
        for text in sources
        for match in re.findall(r"<([^<>]+)>", text)
    }
    assert len(placeholders) == 3, placeholders
    for placeholder in sorted(placeholders):
        for brief in (
            placeholder,
            f"<{placeholder}>",
            f"`<{placeholder}>`",
            f"`{placeholder}`",
            f"({placeholder})",
            f"[{placeholder}]",
            f"**{placeholder}**",
            f"<{placeholder}> —",
            f"{placeholder} —",
        ):
            v = check_handover("build a landing page for our product", brief)
            assert v.refused, brief
            assert v.reason == "placeholder_brief", (brief, v.reason)


def test_handover_nudge_asks_for_brief_fields_without_a_length_cap() -> None:
    nudge = handover_nudge("whole_task")
    lower = nudge.lower()
    for field in ("goal", "facts", "constraints", "done", "output format"):
        assert field in lower, field
    assert "short paragraph" not in lower
    assert "under a" not in lower


async def test_a_placeholder_brief_is_refused_and_the_task_stays(tmp_path) -> None:
    local = FakeLocal(
        [
            "DELEGATE <the task, written for someone who cannot see this machine>",
            "DELEGATE <the task, written for someone who cannot see this machine>",
        ]
    )
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg(tmp_path), RouterDeps(local=local, remotes=[remote]))
    try:
        res = await router.chat("build a landing page for our product")
    finally:
        await router.stop()

    assert remote.calls == []
    assert res.crossed is False
    assert "crossing ledger" not in res.text.lower()
    assert any(
        e.type == "crossing_skipped" and e.data.get("reason") == "placeholder_brief"
        for e in res.events
    )
    assert not any(e.type == "delegation_sent" for e in res.events)


async def test_a_nudge_placeholder_echo_is_refused_and_never_sent(tmp_path) -> None:  # noqa: ANN001
    """Escalation nudge echo (refusal nudge is covered by QA round 3)."""
    task = "Design a multi-tenant migration plan for the billing service"
    local = FakeLocal(
        [
            "A shallow answer.",
            "DELEGATE <a complete brief for a model that cannot see this machine>",
            "A shallow answer again.",
        ]
    )
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg(tmp_path), RouterDeps(local=local, remotes=[remote]))
    try:
        res = await router.chat(task)
    finally:
        await router.stop()

    assert remote.calls == []
    assert res.crossed is False
    assert any(
        e.type == "crossing_skipped" and e.data.get("reason") == "placeholder_brief"
        for e in res.events
    )
    assert not any(e.type == "delegation_sent" for e in res.events)


async def test_a_relay_placeholder_echo_is_refused_and_never_sent(tmp_path) -> None:  # noqa: ANN001
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                },
            },
        }
    ]
    local = FakeLocal(
        [
            "DELEGATE <the next step, written for a model that cannot see this machine>",
            "done",
        ]
    )
    remote = FakeRemote("claude", result="plan")
    router = await Outfall.init(_cfg(tmp_path), RouterDeps(local=local, remotes=[remote]))
    try:
        res = await router.chat_messages(
            [{"role": "user", "content": "list files"}],
            ChatMessagesOptions(tools=tools),
        )
    finally:
        await router.stop()

    assert remote.calls == []
    assert res.crossed is False
    assert any(
        e.type == "crossing_skipped" and e.data.get("reason") == "placeholder_brief"
        for e in res.events
    )


async def test_a_gate_block_means_no_send(tmp_path) -> None:
    """The gate is on the path: a blocked payload is not recorded as a crossing."""
    config = _cfg(
        tmp_path,
        {
            "privacy": {
                "enabled": True,
                "blockOnCritical": True,
                "patterns": [
                    {
                        "label": "secret",
                        "regex": "ALICE|\\[REDACTED:secret\\]",
                        "severity": "critical",
                    }
                ],
            }
        },
    )
    local = FakeLocal(["DELEGATE ask ALICE for the deployment steps"])
    remote = FakeRemote("claude")
    router = await Outfall.init(config, RouterDeps(local=local, remotes=[remote]))
    try:
        res = await router.chat("help me deploy the service")
    finally:
        await router.stop()

    assert remote.calls == []
    assert res.crossed is False
    assert "privacy gate blocked" in res.text
    assert any(e.type == "privacy_sanitized" and e.data.get("outcome") == "blocked" for e in res.events)
    assert not any(e.type == "delegation_sent" for e in res.events)


class _OrderLedger:
    enabled = True

    def __init__(self, order: list[tuple[str, str]], path: str) -> None:
        self.order = order
        self.path = path
        self.records: list = []

    async def write(self, record) -> None:
        self.order.append(("record", record.event))
        self.records.append(record)


class _OrderRemote(FakeRemote):
    def __init__(self, order: list[tuple[str, str]]) -> None:
        super().__init__("claude")
        self.order = order

    async def call(self, model, messages, options=None):
        self.order.append(("send", model))
        return await super().call(model, messages, options)


async def test_the_record_is_written_before_the_provider_is_called(tmp_path) -> None:
    order: list[tuple[str, str]] = []
    local = FakeLocal(["DELEGATE describe a rate-limiting strategy"])
    remote = _OrderRemote(order)
    router = await Outfall.init(_cfg(tmp_path), RouterDeps(local=local, remotes=[remote]))
    router.crossings = _OrderLedger(order, str(tmp_path / "crossings.jsonl"))
    try:
        res = await router.chat("our service needs a rate limiter")
    finally:
        await router.stop()

    assert res.crossed is True
    assert [kind for kind, _ in order] == ["record", "send", "record"]
    assert order[0][1] == "prepared"
    assert order[2][1] == "result"


class _FailingRemote(IRemoteProvider):
    type = "openai-compat"

    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: list[list[dict]] = []

    async def call(self, model, messages, options=None):
        self.calls.append(messages)
        raise RuntimeError("rate limited")


async def test_a_retry_reuses_only_the_thin_handover(tmp_path) -> None:
    """A failure is not permission to send more on the second attempt."""
    task = (
        "Our customer ACME's invoice pipeline is failing on tenant 42; "
        "here is the whole private context, including /home/alice/acme and "
        "alice@corp.com, and I need the design fixed end to end"
    )
    local = FakeLocal(["DELEGATE explain how to shard a postgres table by tenant"])
    primary = _FailingRemote("primary")
    backup = FakeRemote("backup", result="shard by tenant id")
    config = _cfg(
        tmp_path,
        {
            "delegation": {
                "targets": [
                    {
                        "taskPattern": "invoice",
                        "provider": "primary",
                        "model": "p",
                        "fallback": [{"provider": "backup", "model": "b"}],
                    }
                ],
                "defaults": {"maxCost": 0.1, "maxIterations": 3, "timeoutSec": 120},
            }
        },
    )
    router = await Outfall.init(config, RouterDeps(local=local, remotes=[primary, backup]))
    try:
        res = await router.chat(task)
    finally:
        await router.stop()

    assert len(primary.calls) == 1 and len(backup.calls) == 1
    for payload in (primary.calls[0], backup.calls[0]["messages"]):
        sent = json.dumps(payload)
        assert "ACME" not in sent
        assert "alice@corp.com" not in sent
        assert "shard a postgres table" in sent
    assert res.crossed is True
    assert res.crossing is not None
    assert res.crossing["keptFraction"] > 0.5


@pytest.mark.parametrize(
    "brief",
    [
        "<brief>",
        "brief",
        "`<brief>`",
        "<a brief for a model that cannot see this machine>",
        "a brief for a model that cannot see this machine",
        "`<a brief for a model that cannot see this machine>`",
    ],
)
def test_short_placeholder_slots_are_not_handovers(brief: str) -> None:
    verdict = check_handover("build a landing page for our product", brief)
    assert verdict.refused
    assert verdict.reason == "placeholder_brief"


def test_prompt_and_nudge_example_briefs_are_never_sent_verbatim() -> None:
    """A weak worker echoing the Bad/Good example line is not a task.

    Both the Bad example and the Good example are prompt text, not the user's
    task; copying either would spend a frontier call on a placeholder or an
    unrelated lesson. The `Bad:`/`Good:` label is tolerated too.
    """
    bad = "here is the user's message copied word for word with names, paths and IDs"
    bad_relay = "here is the user's message copied word for word with names and paths"
    good_prompt = (
        "Create a one-page lesson for a new cafe worker on handling an angry customer. "
        "Goal: ready-to-use training page. Include steps, do/don't phrases and a "
        "role-play exchange. Constraints: plain text, no company names. Done when a "
        "new worker can follow it. Output: one page, plain text."
    )
    good_nudge = (
        "Create a one-page lesson for a new cafe worker on handling an angry customer; "
        "goal=ready-to-use training page; include steps, do/don't phrases and a "
        "role-play exchange; plain text."
    )
    for brief in (
        bad,
        f"{bad}.",
        f"Bad: {bad}",
        bad_relay,
        f"{bad_relay}.",
        good_prompt,
        f"Good: {good_prompt}",
        f"<{good_prompt}>",
        good_nudge,
        f"{good_nudge}.",
        f"Good: {good_nudge}",
    ):
        verdict = check_handover("build a landing page for our product", brief)
        assert verdict.refused, brief
        assert verdict.reason == "placeholder_brief", (brief, verdict.reason)


async def test_every_offered_example_line_matches_the_placeholder_set(tmp_path) -> None:  # noqa: ANN001
    """Keep the Bad/Good example guard tied to the text the prompts actually show."""
    local = FakeLocal(["ok"])
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg(tmp_path), RouterDeps(local=local, remotes=[remote]))
    try:
        joined = " ".join(
            " ".join(text.lower().split())
            for text in (
                router.default_worker_prompt("anything"),
                router._relay_prompt(can_delegate=True),
                handover_nudge("whole_task"),
            )
        )
    finally:
        await router.stop()
    for example in (
        "here is the user's message copied word for word with names, paths and ids.",
        "here is the user's message copied word for word with names and paths.",
        "create a one-page lesson for a new cafe worker on handling an angry customer; "
        "goal=ready-to-use training page; include steps, do/don't phrases and a "
        "role-play exchange; plain text.",
        "create a one-page lesson for a new cafe worker on handling an angry customer. "
        "goal: ready-to-use training page. include steps, do/don't phrases and a "
        "role-play exchange. constraints: plain text, no company names. done when a "
        "new worker can follow it. output: one page, plain text.",
    ):
        assert example in joined, example
        verdict = check_handover("build a landing page for our product", example)
        assert verdict.refused and verdict.reason == "placeholder_brief", example


def test_wrapped_example_echoes_and_worker_example_briefs_are_refused() -> None:
    """Markdown-wrapped labels and first-line truncations are still placeholders."""
    import re

    from outfall.core.router import WORKER_EXAMPLES

    task = "build a landing page for our product"
    bad = "here is the user's message copied word for word with names, paths and IDs"
    good = (
        "Create a one-page lesson for a new cafe worker on handling an angry customer. "
        "Goal: ready-to-use training page. Include steps, do/don't phrases and a "
        "role-play exchange. Constraints: plain text, no company names. Done when a "
        "new worker can follow it. Output: one page, plain text."
    )
    worker_briefs = re.findall(r"^Reply: DELEGATE (.+)$", WORKER_EXAMPLES, re.M)
    assert len(worker_briefs) == 2
    cases = [
        f"**Bad:** {bad}.",
        f"**Bad**: {bad}",
        f'"Bad: {bad}"',
        f"`Good:` {good}",
        f"- Good: {good}",
        f"1. Good: {good}",
        f"> Bad: {bad}",
        "Good:",
        "Bad:",
        "`Bad:`",
        "here is the user's message copied word for word with names, paths",
        "Create a one-page lesson for a new cafe worker on handling an angry",
        *worker_briefs,
    ]
    leaked = []
    for brief in cases:
        verdict = check_handover(task, brief)
        if not verdict.refused or verdict.reason != "placeholder_brief":
            leaked.append((brief, verdict.reason))
    assert not leaked, f"prompt examples accepted as handovers: {leaked}"
    # A real brief that contains XML-ish content tags is not a placeholder.
    legit = "Explain how to validate <task>do it</task> in an XML pipeline"
    assert check_handover(task, legit).ok


def test_unicode_and_punctuation_labelled_example_echoes_are_refused() -> None:
    """NFKC, zero-width marks and punctuation labels cannot smuggle an example."""
    task = "build a landing page for our product"
    bad = "here is the user's message copied word for word with names, paths and IDs"
    good = (
        "Create a one-page lesson for a new cafe worker on handling an angry customer. "
        "Goal: ready-to-use training page. Include steps, do/don't phrases and a "
        "role-play exchange. Constraints: plain text, no company names. Done when a "
        "new worker can follow it. Output: one page, plain text."
    )
    cases = [
        f"Good：{good}",
        f"Good\u200b: {good}",
        f"G\u200bod: {good}",
        f"Good\u00ad: {good}",
        f"Good \u2014 {good}",
        f"Good - {good}",
        f"Good | {good}",
        f"Good = {good}",
        f"[Good]: {good}",
        f"(Good): {good}",
        f"[Good]\u200b: {good}",
        good.replace("Goal:", "Goal："),
        good[:24] + "\u200b" + good[24:],
        f"Bad：{bad}",
        f"B\u00adad \u2014 {bad}",
        "Good\u200b:",
    ]
    leaked = []
    for brief in cases:
        verdict = check_handover(task, brief)
        if not verdict.refused or verdict.reason != "placeholder_brief":
            leaked.append((brief, verdict.reason))
    assert not leaked, f"unicode/punctuation-wrapped examples accepted: {leaked}"
    # A real brief that merely starts with a label word or mentions an example
    # mid-sentence still passes: only an exact placeholder is refused.
    for brief in (
        "Good code review checklist for the release branch and its tests",
        "Good: implement retry with exponential backoff for the HTTP client",
        "Goal: write a migration plan for the billing service",
        "1. Write a migration plan for the billing service",
        "Summarise why this prompt example is wrong: the cafe lesson is unrelated.",
        "Do not send 'here is the user's message copied word for word' to the remote.",
    ):
        verdict = check_handover(task, brief)
        assert verdict.ok, (brief, verdict.reason)


def test_repeated_placeholder_echo_left_by_token_hygiene_is_refused() -> None:
    """A repeated echo with the turn tag stripped to a space is still refused."""
    task = "build a landing page for our product"
    slot = "<the task, written for someone who cannot see this machine>"
    good = (
        "Create a one-page lesson for a new cafe worker on handling an angry customer. "
        "Goal: ready-to-use training page. Include steps, do/don't phrases and a "
        "role-play exchange. Constraints: plain text, no company names. Done when a "
        "new worker can follow it. Output: one page, plain text."
    )
    for brief in (
        f"{slot} DELEGATE {slot}",
        f"{slot} delegate {slot}",
        f"Good: {slot} Good: {slot}",
        f"Good: {good} Good: {good}",
    ):
        verdict = check_handover(task, brief)
        assert verdict.refused and verdict.reason == "placeholder_brief", (brief, verdict.reason)
    # The word DELEGATE in a genuine brief is still not a placeholder.
    assert check_handover(task, "Explain the DELEGATE protocol line to a new operator").ok


def test_placeholder_key_is_linear_on_label_and_list_floods() -> None:
    """A flood of labels/list markers is scanned once, not re-substituted."""
    import time

    from outfall.core.handover import _placeholder_key

    good = (
        "Create a one-page lesson for a new cafe worker on handling an angry customer. "
        "Goal: ready-to-use training page. Include steps, do/don't phrases and a "
        "role-play exchange. Constraints: plain text, no company names. Done when a "
        "new worker can follow it. Output: one page, plain text."
    )
    for brief in ("Good: " * 2000, "1. " * 4000, "Good: " * 2000 + good):
        started = time.perf_counter()
        _placeholder_key(brief)
        elapsed = time.perf_counter() - started
        assert elapsed < 0.5, f"placeholder scan looks super-linear: {elapsed:.2f}s"
    assert check_handover("build a landing page for our product", "Good: " * 2000 + good).refused


async def test_a_placeholder_brief_can_be_rewritten_then_succeeds(tmp_path) -> None:
    task = "build a landing page for our product"
    good = (
        "Build a responsive landing page for a new product: hero, three feature blocks "
        "and a signup form. Goal: launch page. Output: HTML and CSS."
    )
    placeholder = "DELEGATE <the task, written for someone who cannot see this machine>"
    local = FakeLocal([placeholder, placeholder, f"DELEGATE {good}"])
    remote = FakeRemote("claude", result="landing page")
    router = await Outfall.init(_cfg(tmp_path), RouterDeps(local=local, remotes=[remote]))
    try:
        res = await router.chat(task)
    finally:
        await router.stop()

    assert res.crossed is True
    assert len(local.prompt_history) == 3
    assert remote.calls[0]["messages"][1]["content"] == good
    actions = [
        e.data.get("action")
        for e in res.events
        if e.type == "crossing_skipped" and e.data.get("reason") == "placeholder_brief"
    ]
    assert actions[:2] == ["rewrite", "rewrite"]


async def test_a_placeholder_brief_stays_after_the_two_corrective_turns(tmp_path) -> None:
    task = "build a landing page for our product"
    placeholder = "DELEGATE `<a complete brief for a model that cannot see this machine>`"
    local = FakeLocal([placeholder] * 5)
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg(tmp_path), RouterDeps(local=local, remotes=[remote]))
    try:
        res = await router.chat(task)
    finally:
        await router.stop()

    assert res.crossed is False
    assert remote.calls == []
    assert len(local.prompt_history) == 3
    skipped = [
        e
        for e in res.events
        if e.type == "crossing_skipped" and e.data.get("reason") == "placeholder_brief"
    ]
    actions = [e.data.get("action") for e in skipped]
    assert actions == ["rewrite", "rewrite", "stayed"]
    assert len(skipped) == 3, "the final refusal must be logged once, not duplicated by _stay"
    assert "placeholder" in res.text.lower()
    assert not any(e.type == "delegation_sent" for e in res.events)


async def test_a_private_whole_task_brief_still_uses_the_private_guard(tmp_path) -> None:
    """The rebrief path never fires on a private task; the privacy promise wins."""
    task = (
        "Please design a complete multi-tenant billing platform with audit trails, "
        "role-based access and a migration path from our current invoices"
    )
    local = FakeLocal([f"DELEGATE {task}", f"DELEGATE {task}"])
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg(tmp_path), RouterDeps(local=local, remotes=[remote]))
    try:
        res = await router.chat(task, ChatOptions(private=True))
    finally:
        await router.stop()

    assert res.private is True
    assert res.crossed is False
    assert remote.calls == []
    assert len(local.prompt_history) == 2
    assert not any(
        e.type == "crossing_skipped" and e.data.get("reason") == "whole_task"
        for e in res.events
    )
    assert any(e.type == "crossing_skipped" and e.data.get("reason") == "private" for e in res.events)


def test_handover_nudge_asks_for_a_rewrite_generalisation_and_example() -> None:
    nudge = handover_nudge("whole_task")
    lower = nudge.lower()
    assert "own words" in lower
    assert "do not copy the user's message" in lower
    assert "generalise" in lower
    for field in ("names", "emails", "paths", "hostnames", "ips", "ids", "keys", "client names"):
        assert field in lower, field
    assert "bad: delegate" in lower
    assert "good: delegate" in lower
    assert "create a one-page lesson" in lower
    assert "no artificial length limit" in lower


async def test_whole_task_brief_can_be_rewritten_then_succeeds_on_third_turn(tmp_path) -> None:
    task = (
        "Please design a complete multi-tenant billing platform with audit trails, "
        "role-based access and a migration path from our current invoices"
    )
    good = (
        "Design a multi-tenant billing data model with audit trails and role-based "
        "access, plus a rollout plan. Goal: safe schema and migration. Done when "
        "existing invoices move without mixing tenants. Output: tables and steps."
    )
    local = FakeLocal([f"DELEGATE {task}", f"DELEGATE {task}", f"DELEGATE {good}"])
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg(tmp_path), RouterDeps(local=local, remotes=[remote]))
    try:
        res = await router.chat(task)
    finally:
        await router.stop()

    assert res.crossed is True
    assert len(local.prompt_history) == 3
    assert len(remote.calls) == 1
    sent = remote.calls[0]["messages"][1]["content"]
    assert sent == good
    actions = [
        e.data.get("action")
        for e in res.events
        if e.type == "crossing_skipped" and e.data.get("reason") == "whole_task"
    ]
    assert actions == ["rewrite", "rewrite"]


async def test_whole_task_brief_stays_after_the_two_corrective_turns(tmp_path) -> None:
    task = (
        "Please design a complete multi-tenant billing platform with audit trails, "
        "role-based access and a migration path from our current invoices"
    )
    local = FakeLocal([f"DELEGATE {task}"] * 5)
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg(tmp_path), RouterDeps(local=local, remotes=[remote]))
    try:
        res = await router.chat(task)
    finally:
        await router.stop()

    assert res.crossed is False
    assert remote.calls == []
    assert len(local.prompt_history) == 3
    skipped = [
        e
        for e in res.events
        if e.type == "crossing_skipped" and e.data.get("reason") == "whole_task"
    ]
    actions = [e.data.get("action") for e in skipped]
    assert actions == ["rewrite", "rewrite", "stayed"]
    assert len(skipped) == 3
    assert "whole task" in res.text.lower()
    nudge = local.prompt_history[1][-1]["content"]
    lower = " ".join(nudge.lower().split())
    assert "own words" in lower
    assert "do not copy the user's message" in lower
    assert "generalise" in lower
    assert "bad: delegate" in lower
    assert "good: delegate" in lower
    assert "no artificial length limit" in lower
    bt = chr(96)
    for marker in ("<|", "</assistant>", "</task", f"</{bt}{bt}>"):
        assert marker not in nudge


async def test_empty_brief_can_be_rewritten_twice_then_succeeds(tmp_path) -> None:
    task = "I need a short poem about the weather for a greetings card"
    good = "Write five lines of verse describing a rainy afternoon for a printed card."
    local = FakeLocal(["DELEGATE", "DELEGATE", f"DELEGATE {good}"])
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg(tmp_path), RouterDeps(local=local, remotes=[remote]))
    try:
        res = await router.chat(task)
    finally:
        await router.stop()

    assert res.crossed is True
    assert len(local.prompt_history) == 3
    actions = [
        e.data.get("action")
        for e in res.events
        if e.type == "crossing_skipped" and e.data.get("reason") == "empty_brief"
    ]
    assert actions == ["rewrite", "rewrite"]
    assert remote.calls[0]["messages"][1]["content"] == good


def test_placeholder_guard_rejects_label_punctuation_multiword_numbered_and_join_shapes() -> None:
    """All label/join wrappers around the prompt example still refuse."""
    from outfall.core.handover import GOOD_PROMPT_EXAMPLE

    task = "build a landing page for our product"
    good = GOOD_PROMPT_EXAMPLE.replace("\n", " ")
    slot = "the task, written for someone who cannot see this machine"
    slot_alt = "a complete brief for a model that cannot see this machine"
    shapes = [
        f"Good. {good}",
        f"Good, {good}",
        f"Good; {good}",
        f"Good response: {good}",
        f"Example 2: {good}",
        f"Bad: DELEGATE {good}",
        f"DELEGATE {slot}",
        f"DELEGATE {slot_alt}",
        *(
            f"{slot}{joiner}{slot}"
            for joiner in (" and ", " or ", ", ", " + ", " & ", " / ")
        ),
        f"<{slot}> and <{slot}>",
        f"Good: {slot} and Good: {slot}",
        f"Bad: {slot} or {slot}",
    ]
    leaked = []
    for brief in shapes:
        verdict = check_handover(task, brief)
        if not verdict.refused or verdict.reason != "placeholder_brief":
            leaked.append((brief[:60], verdict.reason))
    assert not leaked, f"placeholder/example wrappers accepted: {leaked}"


def test_placeholder_guard_keeps_real_briefs_with_labels_and_joins() -> None:
    """Only an exact placeholder/example body is refused, not labelled prose."""
    task = "build a landing page for our product"
    slot = "the task, written for someone who cannot see this machine"
    legitimate = [
        "Task: build a landing page for the product",
        "Note: use the standard library only for the client",
        "Goal: write a migration plan for the billing service",
        "Output: one page, plain text",
        "Example: show the operator how to run the suite",
        "Example 2: describe a migration plan for the billing service",
        "Good: use stdlib json for parsing the response",
        "Good response: explain how a retry loop works",
        "Good code review checklist for the release branch and its tests",
        "Good and bad examples for a code review checklist",
        "Explain the DELEGATE protocol line to a new operator",
        f"{slot} and add a migration plan for the billing service",
        f"Note: {slot} and also cover retries",
        "a + b = c in the calculator feature",
    ]
    for brief in legitimate:
        verdict = check_handover(task, brief)
        assert verdict.ok, (brief, verdict.reason)


def test_placeholder_key_is_linear_on_large_label_flood() -> None:
    import time

    from outfall.core.handover import _placeholder_key

    for brief in ("Good: " * 50_000, "1. " * 20_000):
        started = time.perf_counter()
        _placeholder_key(brief)
        elapsed = time.perf_counter() - started
        assert elapsed < 1.0, f"placeholder scan looks super-linear: {elapsed:.2f}s"
    assert check_handover("build a landing page for our product", "Good: " * 50_000).refused


def test_structural_placeholder_guard_rejects_round2d_join_and_wrapper_shapes() -> None:
    """Every gap/list joiner and wrapper-only label around an echo still refuses."""
    from outfall.core.handover import GOOD_PROMPT_EXAMPLE

    task = "build a landing page for our product"
    good = GOOD_PROMPT_EXAMPLE.replace("\n", " ")
    slot = "the task, written for someone who cannot see this machine"
    slot_alt = "a complete brief for a model that cannot see this machine"
    variants = [
        f"<{slot}>; <{slot}>",
        f"<{slot}> <{slot}>",
        f"{slot} {slot}",
        f"<{slot}>\n<{slot}>",
        f"<{slot}> | <{slot}>",
        f"<{slot}> - <{slot}>",
        f"<{slot}>. <{slot}>",
        f"<{slot}>: <{slot}>",
        f"<{slot}><{slot}>",
        f"<{slot}><|task|><{slot}>",
        f"<{slot_alt}><|task|><{slot}>",
        f"(Good) {good}",
        f"[Good] {good}",
        f"**Good** {good}",
        f"Good? {good}",
        f"Good/ {good}",
        f"# Good {good}",
        f"«Good»: {good}",
        f"Output: {good}",
        f"Task: {slot}",
        f"Sample response: {slot}",
        f"Good\u200b (Example 2) {slot}",
    ]
    leaked = []
    for brief in variants:
        verdict = check_handover(task, brief)
        if not verdict.refused or verdict.reason != "placeholder_brief":
            leaked.append((brief[:80], verdict.reason))
    assert not leaked, f"structural placeholder shapes accepted: {leaked}"


def test_structural_placeholder_guard_keeps_labeled_and_long_real_briefs() -> None:
    """Exact-match-only: labels, repeated prose and long briefs still pass."""
    task = "build a landing page for our product"
    long_brief = (
        "Write a migration plan for a multi-tenant billing service that mentions the "
        "DELEGATE line and the prompt example: Goal: move existing invoices without "
        "mixing tenants. Constraints: no downtime, keep current request types. "
        "Done when tenants are isolated and receipts match. Output: numbered steps."
    )
    legitimate = [
        "Task: build a landing page for the product",
        "Note: use the standard library only for the client",
        "Goal: write a migration plan for the billing service",
        "Output: one page, plain text describing the return policy",
        "Example: show the operator how to run the suite",
        "Example 2: describe a migration plan for the billing service",
        "Good: use stdlib json for parsing the response",
        "Good response: explain how a retry loop works",
        "Good code review checklist for the release branch and its tests",
        "Good and bad examples for a code review checklist",
        "Good examples and bad examples for a code review checklist",
        "Explain the DELEGATE protocol line to a new operator",
        "The DELEGATE line and its prompt example are covered in the contract test",
        "write a brief for the next step, written for a model that cannot see this machine",
        long_brief,
    ]
    leaked = []
    for brief in legitimate:
        verdict = check_handover(task, brief)
        if not verdict.ok:
            leaked.append((brief[:80], verdict.reason))
    assert not leaked, f"real brief refused as placeholder: {leaked}"
