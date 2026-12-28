"""One bounded nudge to delegate: refusals, build tasks, failed tools.

The nudge only asks. A remote call still requires the worker's own DELEGATE
line, so these tests also pin that authorship and the "no remote" case.
"""

from __future__ import annotations

import json

import pytest

from outfall.core.router import ChatMessagesOptions, Outfall, RouterDeps
from outfall.core.task_shape import looks_complex

from .helpers import FakeLocal, FakeRemote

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


def _config(tmp_path, *, remotes: bool) -> str:  # noqa: ANN001
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"delegation": {"defaults": {"maxCost": 0.2, "maxIterations": 2, "timeoutSec": 30}}}))
    return str(path)


async def test_a_refusal_gets_one_nudge_and_can_delegate(tmp_path) -> None:  # noqa: ANN001
    local = FakeLocal(["I can't do that.", "DELEGATE write a haiku about distributed databases"])
    remote = FakeRemote("claude", result="A haiku about databases")
    router = await Outfall.init(_config(tmp_path, remotes=True), RouterDeps(local=local, remotes=[remote]))

    result = await router.chat("can you help me with this?")

    assert result.crossed is True
    assert "A haiku about databases" in result.text
    assert len(local.prompt_history) == 2
    assert "DELEGATE" in local.prompt_history[1][-1]["content"]


async def test_without_a_remote_the_refusal_stays_local(tmp_path) -> None:  # noqa: ANN001
    local = FakeLocal(["I can't do that."])
    router = await Outfall.init(_config(tmp_path, remotes=False), RouterDeps(local=local))

    result = await router.chat("write a poem")

    assert result.text == "I can't do that."
    assert len(local.prompt_history) == 1


async def test_a_build_task_answered_too_briefly_gets_the_same_nudge(tmp_path) -> None:  # noqa: ANN001
    local = FakeLocal(
        ["Here is a one-line answer.", "DELEGATE build a Next.js page with 3D numbers"]
    )
    remote = FakeRemote("claude", result="A complete page")
    router = await Outfall.init(_config(tmp_path, remotes=True), RouterDeps(local=local, remotes=[remote]))

    result = await router.chat("Build a Next.js app with 3D animated numbers")

    assert result.crossed is True
    assert "A complete page" in result.text
    assert len(local.prompt_history) == 2


async def test_a_failed_tool_result_adds_the_nudge_to_the_worker_prompt(tmp_path) -> None:  # noqa: ANN001
    local = FakeLocal(["DELEGATE replace the failing command", "Answer: done"])
    remote = FakeRemote("claude", result="Use ls instead")
    router = await Outfall.init(_config(tmp_path, remotes=True), RouterDeps(local=local, remotes=[remote]))
    messages = [
        {"role": "user", "content": "list files"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": '{"command": "bad"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "Error: command not found"},
    ]

    await router.chat_messages(messages, ChatMessagesOptions(tools=TOOLS))

    sent = "\n".join(str(m.get("content", "")) for m in local.prompt_history[0])
    assert "last tool result failed" in sent


def test_shape_heuristic_is_crude_on_purpose() -> None:
    assert looks_complex("Build a Next.js app with 3D animated numbers")
    assert not looks_complex("What is the capital of France?")
    assert not looks_complex("write a function that adds two numbers")


@pytest.mark.parametrize(
    "task",
    [
        "Design a multi-tenant migration plan for the billing service",
        "Debug why this Python traceback fails when the input list is empty",
        "Research and compare the best message queues for a Python service",
        "Design a caching strategy for a high-traffic API",
        "Prove that the algorithm runs in O(n log n) time and derive its complexity",
        "Write a complete user manual for the command line tool",
    ],
)
async def test_hard_shapes_answered_shallowly_get_one_nudge_and_can_delegate(
    tmp_path, task: str  # noqa: ANN001
) -> None:
    local = FakeLocal(
        ["A shallow answer.", "DELEGATE produce the complete result with goal and constraints"]
    )
    remote = FakeRemote("claude", result="A complete answer")
    router = await Outfall.init(
        _config(tmp_path, remotes=True), RouterDeps(local=local, remotes=[remote])
    )

    result = await router.chat(task)

    assert result.crossed is True
    assert "A complete answer" in result.text
    assert len(local.prompt_history) == 2
    nudge = local.prompt_history[1][-1]["content"]
    assert "DELEGATE" in nudge
    assert "goal" in nudge.lower()
    assert "constraints" in nudge.lower()


async def test_a_full_answer_on_a_hard_task_gets_no_nudge(tmp_path) -> None:  # noqa: ANN001
    task = "Design a multi-tenant migration plan for the billing service"
    full = ("Plan details: " + ("table index rollout and rollback step. " * 30)).strip()
    assert len(full) >= 800
    local = FakeLocal([full])
    remote = FakeRemote("claude", result="unused")
    router = await Outfall.init(
        _config(tmp_path, remotes=True), RouterDeps(local=local, remotes=[remote])
    )

    result = await router.chat(task)

    assert result.text == full
    assert len(local.prompt_history) == 1
    assert remote.calls == []


@pytest.mark.parametrize(
    ("task", "answer"),
    [
        ("What is the capital of France?", "Paris."),
        ("write a function that adds two numbers", "def add(a, b): return a + b"),
    ],
)
async def test_a_simple_task_gets_no_nudge(
    tmp_path, task: str, answer: str  # noqa: ANN001
) -> None:
    local = FakeLocal([answer])
    remote = FakeRemote("claude", result="unused")
    router = await Outfall.init(
        _config(tmp_path, remotes=True), RouterDeps(local=local, remotes=[remote])
    )

    result = await router.chat(task)

    assert result.text == answer
    assert len(local.prompt_history) == 1
    assert remote.calls == []


async def test_a_hard_task_gets_only_one_nudge(tmp_path) -> None:  # noqa: ANN001
    task = "Design a multi-tenant migration plan for the billing service"
    local = FakeLocal(["Shallow one.", "Shallow two.", "Never reached."])
    remote = FakeRemote("claude", result="unused")
    router = await Outfall.init(
        _config(tmp_path, remotes=True), RouterDeps(local=local, remotes=[remote])
    )

    result = await router.chat(task)

    assert result.text == "Shallow two."
    assert len(local.prompt_history) == 2
    assert remote.calls == []


async def test_private_and_local_only_tasks_get_no_escalation_nudge(tmp_path) -> None:  # noqa: ANN001
    task = "Design a multi-tenant migration plan for the billing service"
    local = FakeLocal(["A shallow private answer.", "A shallow local-only answer."])
    remote = FakeRemote("claude", result="unused")
    router = await Outfall.init(
        _config(tmp_path, remotes=True), RouterDeps(local=local, remotes=[remote])
    )

    private = await router.chat_messages(
        [{"role": "user", "content": task}], ChatMessagesOptions(private=True)
    )
    local_only = await router.chat_messages(
        [{"role": "user", "content": task}],
        ChatMessagesOptions(target={"mode": "worker-only"}),
    )

    assert private.text == "A shallow private answer."
    assert local_only.text == "A shallow local-only answer."
    assert len(local.prompt_history) == 2
    assert remote.calls == []


async def test_no_remote_gets_no_escalation_nudge(tmp_path) -> None:  # noqa: ANN001
    task = "Design a multi-tenant migration plan for the billing service"
    local = FakeLocal(["A shallow answer."])
    router = await Outfall.init(_config(tmp_path, remotes=False), RouterDeps(local=local))

    result = await router.chat(task)

    assert result.text == "A shallow answer."
    assert len(local.prompt_history) == 1


@pytest.mark.parametrize(
    ("task", "first"),
    [
        ("can you help me with this?", "I can't do that."),
        ("Build a Next.js app with 3D animated numbers", "A shallow answer."),
    ],
)
async def test_the_injected_nudge_teaches_rewrite_generalisation_and_no_limit(
    tmp_path, task: str, first: str  # noqa: ANN001
) -> None:
    local = FakeLocal([first, "I will answer it myself."])
    remote = FakeRemote("claude", result="unused")
    router = await Outfall.init(
        _config(tmp_path, remotes=True), RouterDeps(local=local, remotes=[remote])
    )

    result = await router.chat(task)

    assert result.text == "I will answer it myself."
    assert remote.calls == []
    assert len(local.prompt_history) == 2
    nudge = local.prompt_history[1][-1]["content"]
    lower = " ".join(nudge.lower().split())
    assert "own words" in lower
    assert "do not copy" in lower
    assert "generalise" in lower
    for term in ("names", "emails", "paths", "ips", "ids", "keys", "client names"):
        assert term in lower, term
    assert "length limit" in lower
    assert "short paragraph" not in lower
    for marker in ("<|", "</assistant>", "</task", "</think>"):
        assert marker not in nudge
