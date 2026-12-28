"""ADR-013 hybrid prompt contracts.

Frontier-facing prompts carry no output-length limits, and the local worker
prompt, relay prompt, nudges and examples teach an expert delegation brief.
"""

from __future__ import annotations

import json
import re

from outfall.core.brief import brief_nudge
from outfall.core.handover import handover_nudge
from outfall.core.router import (
    BUILD_NUDGE,
    ESCALATION_NUDGE,
    REFUSAL_NUDGE,
    TOOL_FAILURE_NUDGE,
    WORKER_EXAMPLES,
    ChatMessagesOptions,
    Outfall,
    RouterDeps,
)

from .helpers import FakeLocal, FakeRemote

_LENGTH_CAP_PATTERNS = (
    re.compile(r"at most \d+", re.IGNORECASE),
    re.compile(r"no more than \d+", re.IGNORECASE),
    re.compile(r"within \d+ (tokens|words|characters|sentences|lines)", re.IGNORECASE),
    re.compile(r"under \d+", re.IGNORECASE),
    re.compile(r"\bconcise\b", re.IGNORECASE),
    re.compile(r"\bshort\b", re.IGNORECASE),
    re.compile(r"\bbriefly\b", re.IGNORECASE),
    re.compile(r"max(?:imum)? \d+ (tokens|words)", re.IGNORECASE),
)


def _length_cap_hits(text: str) -> list[str]:
    return [p.pattern for p in _LENGTH_CAP_PATTERNS if p.search(text)]


async def _router(tmp_path, *, teacher: bool = False):  # noqa: ANN001
    cfg: dict = {"knowledge": {"dir": str(tmp_path / "knowledge")}}
    if teacher:
        cfg.update(
            {
                "providers": [
                    {
                        "name": "deepseek",
                        "type": "openai-compat",
                        "models": ["deepseek-chat"],
                        "apiKey": "sk-x",
                        "enabled": True,
                    }
                ],
                "teacher": {
                    "targets": [{"provider": "deepseek", "model": "deepseek-chat"}],
                    "maxAsksPerTask": 2,
                },
            }
        )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    remote = FakeRemote("deepseek", result="instruction")
    return (
        await Outfall.init(str(path), RouterDeps(local=FakeLocal(["ok"]), remotes=[remote])),
        remote,
    )


async def test_frontier_prompts_have_no_output_length_limits(tmp_path) -> None:  # noqa: ANN001
    router, _remote = await _router(tmp_path)
    for prompt in (router._remote_prompt(), router._teacher_prompt()):
        assert _length_cap_hits(prompt) == [], prompt


async def test_remote_prompt_asks_for_the_complete_result_with_no_limit(tmp_path) -> None:  # noqa: ANN001
    router, _remote = await _router(tmp_path)
    prompt = router._remote_prompt()
    assert "no response-length limit" in prompt
    assert "do not shorten or omit details" in prompt
    assert "complete, precise result" in prompt
    assert "exact, complete content" in prompt
    assert "no placeholders" in prompt
    assert "assumptions and decisions" in prompt
    assert "verification" in prompt
    assert "Never claim to have executed anything you did not execute." in prompt


async def test_remote_style_directive_is_still_appended(tmp_path) -> None:  # noqa: ANN001
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "knowledge": {"dir": str(tmp_path / "knowledge")},
                "style": {"remote": "terse"},
            }
        ),
        encoding="utf-8",
    )
    router = await Outfall.init(
        str(path),
        RouterDeps(local=FakeLocal(["ok"]), remotes=[FakeRemote("deepseek")]),
    )
    assert "\nStyle: be terse" in router._remote_prompt()


async def test_teacher_prompt_asks_for_the_complete_exact_instruction(tmp_path) -> None:  # noqa: ANN001
    router, _remote = await _router(tmp_path)
    prompt = router._teacher_prompt()
    assert "complete, exact, actionable instruction" in prompt
    assert "what success looks like" in prompt
    assert "Suggest ONLY tools listed in the envelope" in prompt
    assert "Never request data, conversation content, or credentials" in prompt


async def test_ask_user_message_has_no_length_limit(tmp_path) -> None:  # noqa: ANN001
    router, remote = await _router(tmp_path, teacher=True)
    try:
        await router.chat_messages(
            [{"role": "user", "content": "how do i find weather?"}],
            ChatMessagesOptions(target={"mode": "ask"}),
        )
    finally:
        await router.stop()
    sent = remote.calls[0]["messages"]
    assert sent[0]["role"] == "system"
    user = sent[1]["content"]
    assert "ASK envelope:" in user
    assert "Return the complete, exact instruction." in user
    assert "Suggest ONLY tools listed in the envelope." in user
    assert _length_cap_hits(user) == []
    assert _length_cap_hits(sent[0]["content"]) == []


async def test_worker_prompt_teaches_the_expert_brief(tmp_path) -> None:  # noqa: ANN001
    router, _remote = await _router(tmp_path)
    prompt = router.default_worker_prompt("anything")
    assert "- the goal: what to produce or solve;" in prompt
    assert "concrete facts and context" in prompt
    assert "exact error text" in prompt
    assert "- hard constraints the result must obey;" in prompt
    assert '- what "done" looks like: how the result will be judged or accepted;' in prompt
    assert "- the output format the receiver needs." in prompt
    assert "State requirements, not procedure" in prompt
    assert "There is no artificial length limit" in prompt
    assert "multi-file work, architecture, design, migration or refactor" in prompt
    assert "unfamiliar debugging, research, analysis, long-form writing" in prompt
    assert "Easy answers you are confident in stay here." in prompt
    assert "Short answers you are confident in stay here." not in prompt


async def test_relay_prompt_teaches_the_expert_brief_for_the_next_step(tmp_path) -> None:  # noqa: ANN001
    router, _remote = await _router(tmp_path)
    prompt = router._relay_prompt(can_delegate=True)
    assert "the goal of the next step" in prompt
    assert "exact error text" in prompt
    assert "hard constraints" in prompt
    assert "what success looks like" in prompt
    assert "the output\nformat the receiver needs" in prompt
    assert "State\nrequirements, not procedure" in prompt
    assert "artificial length limit" in prompt


def test_nudges_ask_for_a_complete_brief_without_a_length_limit() -> None:
    assert BUILD_NUDGE is ESCALATION_NUDGE
    for nudge in (REFUSAL_NUDGE, ESCALATION_NUDGE, TOOL_FAILURE_NUDGE):
        lower = nudge.lower()
        assert "delegate" in lower
        assert "exactly one" in lower
        assert "goal" in lower
        assert "facts" in lower or "error text" in lower
        assert "constraints" in lower
        assert "done" in lower or "success" in lower
        assert "output format" in lower
        assert "length limit" in lower
        assert "short" not in lower
        assert "briefly" not in lower


def test_example_brief_demonstrates_goal_constraints_done_and_format() -> None:
    briefs = re.findall(r"^Reply: DELEGATE (.+)$", WORKER_EXAMPLES, re.M)
    assert len(briefs) == 2
    good = briefs[0]
    assert "Goal:" in good
    assert "Constraints:" in good
    assert "Done when" in good
    assert "Return the complete updated client code in one code block." in good
    assert "Write the failing" not in WORKER_EXAMPLES


async def test_worker_and_relay_prompts_teach_rewrite_generalisation_and_example(tmp_path) -> None:  # noqa: ANN001
    router, _remote = await _router(tmp_path)
    prompt = router.default_worker_prompt("anything")
    relay = router._relay_prompt(can_delegate=True)
    for text in (prompt, relay):
        lower = text.lower()
        assert "own words" in lower
        assert "do not copy the user's message" in lower
        assert "generalise" in lower
        for term in ("names", "emails", "paths", "ips", "ids", "keys", "client names"):
            assert term in lower, term
        assert "bad: delegate" in lower
        assert "good: delegate" in lower
        assert "create a one-page lesson" in lower
        assert "artificial length limit" in lower
    assert "hostnames" in prompt.lower()
    assert "hosts" in relay.lower()
    for text in (prompt, relay):
        for marker in _TEMPLATE_LEAKS:
            assert marker not in text, marker
    # The delegation instruction itself has no output-length cap wording.
    prompt_delegation = prompt[prompt.index("Delegate when") :]
    relay_delegation = relay[relay.index("If you cannot make the next call") :]
    assert _length_cap_hits(prompt_delegation) == []
    assert _length_cap_hits(relay_delegation) == []


_BT = chr(96)
_TEMPLATE_LEAKS = (
    "<|",
    "</assistant>",
    "</task",
    f"</{_BT}think{_BT}>",
    f"</{_BT}{_BT}>",
    "</response>",
)


def test_nudges_examples_and_rebrief_have_no_template_tokens_or_new_controls() -> None:
    texts = [
        REFUSAL_NUDGE,
        ESCALATION_NUDGE,
        TOOL_FAILURE_NUDGE,
        WORKER_EXAMPLES,
        brief_nudge("the document I gave you"),
        *(handover_nudge(reason) for reason in (
            "empty_brief",
            "placeholder_brief",
            "handover_too_large",
            "whole_task",
        )),
    ]
    for text in texts:
        for marker in _TEMPLATE_LEAKS:
            assert marker not in text, marker
        tokens = set(re.findall(r"\b[A-Z][A-Z_]{2,}\b", text))
        assert tokens <= {"DELEGATE", "HTTP"}, tokens
    for nudge in (REFUSAL_NUDGE, ESCALATION_NUDGE, TOOL_FAILURE_NUDGE):
        lower = " ".join(nudge.lower().split())
        assert "own words" in lower
        assert "do not copy" in lower
        assert "generalise" in lower
        assert "names" in lower and "paths" in lower
        assert _length_cap_hits(nudge) == []
    for reason in ("empty_brief", "placeholder_brief", "handover_too_large", "whole_task"):
        nudge = handover_nudge(reason)
        lower = " ".join(nudge.lower().split())
        assert "own words" in lower
        assert "do not copy the user's message" in lower
        assert "generalise" in lower
        assert "bad: delegate" in lower
        assert "good: delegate" in lower
        assert "no artificial length limit" in lower
        assert _length_cap_hits(nudge) == []
