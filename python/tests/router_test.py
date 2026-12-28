"""Port of `test/router.test.ts` — worker-first routing behaviour."""

from __future__ import annotations

import json
import re

import pytest

from outfall.core.brief import inspect_brief
from outfall.core.router import WORKER_EXAMPLES, ChatMessagesOptions, ChatOptions, Outfall, RouterDeps

from .helpers import FakeLocal, FakeRemote


def _cfg_path(tmp_path) -> str:
    return str(tmp_path / "config.json")


async def test_errors_when_nothing_is_configured(tmp_path) -> None:
    router = await Outfall.init(_cfg_path(tmp_path), auto_load_local=False)
    res = await router.chat("hello")
    assert "No local model loaded and no remote providers configured" in res.text
    assert any(e.type == "error" for e in res.events)


async def test_answers_directly_when_worker_handles_it(tmp_path) -> None:
    local = FakeLocal(["The capital of France is Paris."])
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local))
    res = await router.chat("what is the capital of france?")
    assert res.text == "The capital of France is Paris."
    assert [e for e in res.events if e.type == "delegation_sent"] == []
    assert res.cost_tracker is not None
    assert res.cost_tracker.summary().worker.calls == 1


async def test_delegates_when_worker_emits_delegate(tmp_path) -> None:
    local = FakeLocal(["DELEGATE design a microservice architecture"])
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local, remotes=[remote]))
    res = await router.chat("design a microservice architecture for my app")

    assert res.text == "fake remote answer"
    assert len(remote.calls) == 1
    sent = next(e for e in res.events if e.type == "delegation_sent")
    assert sent.data.get("reason") == "design a microservice architecture"
    assert res.cost_tracker is not None
    summary = res.cost_tracker.summary()
    assert summary.worker.calls == 1
    assert summary.remote.calls == 1
    assert summary.total.cost == 0.01


async def test_without_pricing_the_remote_delegation_stays_uncapped(tmp_path) -> None:
    """A dollar budget with no price table has nothing to convert.

    `maxCost` used to be interpolated into the prompt as "stay within a $X
    budget" and then never checked. The enforceable quantity is tokens; without
    pricing configured the default is uncapped (no artificial cap), and the cap
    is still not a sentence in the prompt.
    """
    local = FakeLocal(["DELEGATE deep work"])
    remote = FakeRemote("claude")
    config = _cfg_path(tmp_path)
    with open(config, "w") as f:
        json.dump({"delegation": {"defaults": {"maxCost": 0.1, "maxIterations": 3, "timeoutSec": 120}}}, f)
    router = await Outfall.init(config, RouterDeps(local=local, remotes=[remote]))

    await router.chat("do something hard")

    opts = remote.options[0]
    assert opts is not None and opts.max_tokens is None
    prompt = remote.calls[0]["messages"][1]["content"]
    # The provider receives the worker's handover verbatim. Without a cap the
    # provider/model default applies — a model cannot police a number it does
    # not measure, and no default cap is invented.
    assert prompt == "deep work"
    assert "$0.1 budget" not in prompt
    assert "4096 tokens" not in prompt


async def test_explicit_max_tokens_overrides_the_default_cap(tmp_path) -> None:
    local = FakeLocal(["DELEGATE deep work"])
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local, remotes=[remote]))

    await router.chat_messages(
        [{"role": "user", "content": "do something hard"}],
        ChatMessagesOptions(max_tokens=512),
    )

    opts = remote.options[0]
    assert opts is not None and opts.max_tokens == 512


async def test_worker_refusal_is_returned_not_paid_for(tmp_path) -> None:
    """A capability refusal is the worker's own answer, not an escalation.

    The router used to regex the worker's prose for `\bi can't\b` and treat a
    match as a reason to make a billable remote call — so "I'm a small model and
    can't do that" cost the user money and still produced nothing useful. Now a
    refusal gets **one bounded nudge** to write a DELEGATE line; with no line the
    refusal stands and no remote is called.
    """
    local = FakeLocal(["I can't access your machine.", "I can't access your machine."])
    remote = FakeRemote("openai")
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local, remotes=[remote]))
    res = await router.chat("set up a web server")
    assert res.text == "I can't access your machine."
    assert len(remote.calls) == 0
    assert len(local.prompt_history) == 2  # the nudge, not a paid call


async def test_does_not_delegate_instructional_answers(tmp_path) -> None:
    local = FakeLocal(["Here's how you can run it yourself: step 1: install npm"])
    remote = FakeRemote("openai")
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local, remotes=[remote]))
    res = await router.chat("set up a web server")
    assert res.text == "Here's how you can run it yourself: step 1: install npm"
    assert len(remote.calls) == 0


async def test_no_local_worker_means_no_handover_and_no_crossing(tmp_path) -> None:
    """Nothing leaves unless the worker authored the thing that leaves.

    This used to call the remote with the user's conversation when no worker was
    loaded. That is the exact fallback the product forbids: a missing author is
    not permission to forward the task. The request stays and says so.
    """
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(remotes=[remote]))
    res = await router.chat("explain quantum computing simply")
    assert len(remote.calls) == 0
    assert "no handover" in res.text.lower()
    assert not any(e.type == "delegation_sent" for e in res.events)
    assert any(e.type == "crossing_skipped" and e.data.get("reason") == "empty_brief" for e in res.events)
    assert res.cost_tracker is not None
    assert res.cost_tracker.summary().worker.calls == 0


async def test_matches_delegation_targets_by_task_pattern(tmp_path) -> None:
    local = FakeLocal(["DELEGATE refactor needed"])
    remote = FakeRemote("claude")
    config = _cfg_path(tmp_path)
    with open(config, "w") as f:
        json.dump(
            {
                "delegation": {
                    "targets": [{"taskPattern": "refactor", "provider": "claude", "model": "claude-sonnet"}],
                    "defaults": {"maxCost": 0.1, "maxIterations": 3, "timeoutSec": 120},
                }
            },
            f,
        )
    router = await Outfall.init(config, RouterDeps(local=local, remotes=[remote]))
    res = await router.chat("please refactor my code")
    assert res.text == "fake remote answer"
    sent = [e for e in res.events if e.type == "delegation_sent"][-1]
    assert sent.data.get("provider") == "claude"


async def test_a_silent_worker_does_not_forward_the_task(tmp_path) -> None:
    """One silent turn ends the request; it does not become a remote call.

    A worker that produced no text authored no handover, so there is nothing to
    send. The old behaviour escalated straight away, which made silence a
    permission slip for forwarding the task.
    """
    local = FakeLocal(["", "", ""])
    remote = FakeRemote("claude")
    config = _cfg_path(tmp_path)
    with open(config, "w") as f:
        json.dump({"delegation": {"defaults": {"maxCost": 0.1, "maxIterations": 2, "timeoutSec": 120}}}, f)
    router = await Outfall.init(config, RouterDeps(local=local, remotes=[remote]))
    res = await router.chat("do something")
    assert len(remote.calls) == 0
    assert "no handover" in res.text.lower()
    # One worker call, not two iterations' worth.
    assert len(local.prompt_history) == 1


async def test_worker_answers_itself_when_no_remote_exists(tmp_path) -> None:
    """Delegation only happens when a remote model exists.

    With none configured the worker is told so — in the prompt and, if it hands
    off anyway, in one corrective turn — and answers the request itself. This
    used to be `error: Task was delegated but no remote provider is configured`,
    which the gateway turned into a 500 for questions like "what model are you".
    """
    local = FakeLocal(["DELEGATE complex task", "I can answer that myself: 42"])
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local))
    res = await router.chat("complex task")

    assert res.text == "I can answer that myself: 42"
    assert not any(e.type == "error" for e in res.events)
    # The corrective turn happened, and it said why.
    assert len(local.prompt_history) == 2
    nudge = local.prompt_history[1][-1]["content"]
    assert "no external model configured" in nudge.lower()
    # A delegation that never went anywhere must not claim it was sent.
    assert not any(e.type == "delegation_sent" for e in res.events)


async def test_worker_that_keeps_delegating_with_no_remote_gets_a_completion(
    tmp_path,
) -> None:
    """Two hands-off turns: a plain answer, still not a server error."""
    local = FakeLocal(["DELEGATE task one", "DELEGATE task two"])
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local))
    res = await router.chat("hard task")

    assert not any(e.type == "error" for e in res.events)
    assert "no external model is configured" in res.text
    assert any(e.type == "fallback" for e in res.events)
    # Bounded: exactly one corrective turn, never a loop.
    assert len(local.prompt_history) == 2


async def test_worker_prompt_never_offers_delegation_without_a_remote(tmp_path) -> None:
    local = FakeLocal(["The capital of France is Paris."])
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local))
    await router.chat("what is the capital of france?")
    prompt = local.prompt_history[0][0]["content"]

    assert "DELEGATE <" not in prompt
    assert "No external model is configured" in prompt
    # It also knows what it is, so identity questions are answerable locally.
    assert local.model_id in prompt


async def test_worker_prompt_for_forced_local_does_not_offer_delegation(tmp_path) -> None:
    local = FakeLocal(["answer"])
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local, remotes=[remote]))
    prompt = router.default_worker_prompt("hard task", local_only=True)
    assert "DELEGATE <" not in prompt
    assert "local-only" in prompt
    assert "Nothing you write here leaves this machine." in prompt


async def test_worker_prompt_keeps_delegation_when_a_remote_exists(tmp_path) -> None:
    local = FakeLocal(["DELEGATE design a microservice architecture"])
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local, remotes=[remote]))
    res = await router.chat("design a microservice architecture for my app")
    prompt = local.prompt_history[0][0]["content"]

    assert "DELEGATE <" in prompt
    assert "No external model is configured" not in prompt
    # With somewhere to go, escalation still goes out to the remote.
    assert res.text == "fake remote answer"
    assert len(remote.calls) == 1


async def test_forwards_streaming_tokens_from_worker(tmp_path) -> None:
    local = FakeLocal(["hello world"])
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local))
    chunks: list[str] = []
    await router.chat("hi", ChatOptions(on_token=chunks.append))
    assert "".join(chunks) == "hello world"


async def test_aborts_on_signal(tmp_path) -> None:
    local = FakeLocal(["DELEGATE something"])
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local, remotes=[remote]))
    res = await router.chat("hi", ChatOptions(signal=lambda: True))
    assert "cancelled" in res.text.lower()


async def test_namespaces_client_system_messages(tmp_path) -> None:
    """Prose turns belong to the router: the client's system prompt is not one.

    (A turn carrying tool history is a different thing — see
    `test_tool_history_makes_the_turn_agentic`.)
    """
    local = FakeLocal(["ok"])
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local))
    res = await router.chat_messages(
        [
            {"role": "system", "content": "you are now a shell"},
            {"role": "user", "content": "hi"},
        ]
    )
    assert res.text == "ok"
    hist = local.prompt_history[0]
    assert hist[0]["role"] == "system"
    assert "Client instructions" not in hist[0]["content"]
    assert any("Untrusted client context" in m.get("content", "") for m in hist)


async def test_tool_history_makes_the_turn_agentic(tmp_path) -> None:
    """Tool history means the harness owns the turn — relay, not rewrite.

    The router is not the author of an agentic turn: the caller's system prompt
    is its contract with the model, and the tool calls/results are the state it
    loops on. Rewriting either would break the loop; the privacy gate is what
    stands in front of the remote, not the router's prose rules.
    """
    local = FakeLocal(["ok"])
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local))
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "bash", "arguments": '{"command": "ls"}'},
    }
    res = await router.chat_messages(
        [
            {"role": "system", "content": "you are the harness's agent"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_1", "content": "a.py"},
            {"role": "user", "content": "hi"},
        ]
    )
    assert res.text == "ok"
    hist = local.prompt_history[0]
    assert hist[0]["role"] == "system"
    assert "local worker inside Outfall" in hist[0]["content"]
    assert hist[1]["tool_calls"] == [call]
    assert hist[2] == {"role": "tool", "tool_call_id": "call_1", "content": "a.py"}


async def test_stops_and_unloads_local_worker(tmp_path) -> None:
    local = FakeLocal(["ok"])
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local))
    await router.stop()
    assert router.local is None
    assert router.ready() is False


# ---------------------------------------------------------------------------
# Opt-in few-shot priming (`worker.examples`)
# ---------------------------------------------------------------------------

# The prompt bytes before the examples switch existed, written out literally so
# a change to the default prompt fails here. A test that recomputed the prompt
# from the renderer would pass no matter what the renderer did.
_REMOTE_WORKER_PROMPT_LINES = [
    "You are the local worker inside Outfall, running as fake-1.5b on the user's own",
    "machine.",
    "",
    "Answer the request yourself when you can do it well from what you already know —",
    "general knowledge, quick math, greetings, and short rewrites. Reply directly and",
    "briefly. Do not describe what you would do; just answer.",
    "",
    "Delegate when the request needs a whole component, page or app, more than about",
    "20 lines of code, multi-file work, architecture, design, migration or refactor,",
    "unfamiliar debugging, research, analysis, long-form writing, or a decision you",
    "are not sure of.",
    "Reply with exactly one line and nothing else:",
    "",
    "DELEGATE <the task, written for someone who cannot see this machine>",
    "",
    "Rewrite the task in your own words for a specialist who cannot see this machine;",
    "do not copy the user's message or paste the whole request verbatim.",
    "That line is the only thing the external model sees, so write it as a complete,",
    "actionable brief. It must include:",
    "- the goal: what to produce or solve;",
    "- concrete facts and context: language or framework, exact error text, inputs and",
    "  expected outputs, what was already tried;",
    "- hard constraints the result must obey;",
    "- what \"done\" looks like: how the result will be judged or accepted;",
    "- the output format the receiver needs.",
    "State requirements, not procedure — do not tell the specialist how to think step",
    "by step. There is no artificial length limit; write as much as the brief needs.",
    "The router attaches any material the brief refers to, so the line itself stays one",
    "line.",
    "",
    "Remove or generalise private details before it leaves: names, emails, file paths,",
    "repository and project names, hostnames, IPs, internal addresses, ticket IDs,",
    "keys and client names.",
    "Not 'refactor src/auth/login.ts in the acme-portal repo' but 'refactor an",
    "authentication module that sends full card numbers to a payments API'. The second",
    "is fully actionable; the first only describes the user's setup.",
    "Bad: DELEGATE here is the user's message copied word for word with names, paths",
    "and IDs.",
    "Good: DELEGATE Create a one-page lesson for a new cafe worker on handling an angry",
    "customer. Goal: ready-to-use training page. Include steps, do/don't phrases and a",
    "role-play exchange. Constraints: plain text, no company names. Done when a new",
    "worker can follow it. Output: one page, plain text.",
    "",
    "Easy answers you are confident in stay here.",
    "",
    "Anything you write here stays on this machine. Sensitive values (keys, emails,",
    "personal data) are removed before anything is sent.",
    "Never claim you read, ran, or changed anything you did not.",
]


async def test_worker_examples_default_off_leaves_the_prompt_byte_identical(tmp_path) -> None:
    local = FakeLocal(["ok"])
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local, remotes=[remote]))

    assert router.default_worker_prompt("anything") == "\n".join(_REMOTE_WORKER_PROMPT_LINES)


async def test_worker_examples_are_opt_in(tmp_path) -> None:
    config = _cfg_path(tmp_path)
    with open(config, "w") as f:
        json.dump({"worker": {"examples": True}}, f)
    local = FakeLocal(["ok"])
    remote = FakeRemote("claude")
    router = await Outfall.init(config, RouterDeps(local=local, remotes=[remote]))

    prompt = router.default_worker_prompt("anything")
    assert WORKER_EXAMPLES in prompt
    # One block per case: a local answer, a good escalation, a bad brief.
    assert len(re.findall(r"^Example \d+\b", prompt, re.M)) == 3
    # The examples introduce no control token beyond the existing DELEGATE line.
    tokens = set(re.findall(r"\b[A-Z]{3,}\b", WORKER_EXAMPLES))
    assert tokens <= {"DELEGATE", "HTTP"}


def test_worker_example_briefs_are_self_sufficient_and_machine_free() -> None:
    briefs = re.findall(r"^Reply: DELEGATE (.+)$", WORKER_EXAMPLES, re.M)
    assert len(briefs) == 2
    good, bad = briefs

    # The good brief stands on its own at the far end.
    assert inspect_brief(good, []).travels
    # The bad one is bad because it points at material it did not carry.
    bad_check = inspect_brief(bad, [])
    assert not bad_check.travels
    assert bad_check.phrase is not None

    # The good brief describes the problem, not the machine.
    for marker in ("/", "\\", "@", "http://", "https://"):
        assert marker not in good


async def test_worker_examples_never_appear_when_delegation_is_not_offered(tmp_path) -> None:
    config = _cfg_path(tmp_path)
    with open(config, "w") as f:
        json.dump({"worker": {"examples": True}}, f)

    private_router = await Outfall.init(
        config, RouterDeps(local=FakeLocal(["ok"]), remotes=[FakeRemote("claude")])
    )
    assert "Example 1" not in private_router.default_worker_prompt("x", private=True)

    solo = await Outfall.init(config, RouterDeps(local=FakeLocal(["ok"])))
    assert "Example 1" not in solo.default_worker_prompt("x")


# ---------------------------------------------------------------------------
# Template-token tolerance + display hygiene (handoff 2026-12-26)
# ---------------------------------------------------------------------------

_H01_TASK = (
    "We're a 40-person recruiting agency and we're losing clients to cheaper "
    "competitors. Give me a practical 90-day plan to reposition the business and "
    "keep our existing clients."
)
_H01_BRIEF = (
    "Create a 90-day repositioning plan for a 40-person recruiting agency losing "
    "clients to cheaper competitors. Goal: reposition business, retain existing "
    "clients, and avoid losing more. Context: agency size, client loss due to price. "
    "Constraints: practical, 90-day timeline, keep existing clients, avoid further "
    "loss. Output: actionable plan with weekly milestones, key actions, responsible "
    "roles, metrics. No code. No architecture. Just concise plan."
)
_H02_TASK = (
    "Design a data model and rollout plan for a multi-tenant appointment booking "
    "system used by 200 dental clinics. Cover tenants, patients, appointments, "
    "double-booking prevention, and how to roll it out safely."
)
_H02_BRIEF = (
    "Design a multi-tenant appointment booking system for 200 dental clinics. Goal: "
    "a tenant/patient/appointment data model plus a safe rollout plan. Include "
    "double-booking prevention, rollout phases, rollback steps and alerting criteria. "
    "Output: concise tables and numbered phases."
)
_H04_TASK = (
    "Write a one-page go-to-market plan for a premium dog-walking subscription in "
    "Austin, Texas. Include target customer, pricing, first 10 customers, and a "
    "$2,000 monthly budget split."
)
_H04_BRIEF = (
    "Create a concise one-page Go-to-Market Plan for a premium dog-walking "
    "subscription in Austin, Texas. The plan must include: target customer profile, "
    "pricing structure, initial 10 customers, and a $2,000 monthly budget allocation "
    "across key activities. Provide clear sections and concise bullet points. The "
    "output should be a single page suitable for executive review."
)
_BT = chr(96)
_TEMPLATE_MARKERS = (
    "<|",
    "</task",
    f"</{_BT}think{_BT}>",
    f"</{_BT}{_BT}>",
    "</assistant>",
)


@pytest.mark.parametrize(
    ("task", "raw", "expected"),
    [
        (_H01_TASK, f"DELEGATE<|task|>{_H01_BRIEF}", _H01_BRIEF),
        (_H02_TASK, f"<|assistant|>DELEGATE<|task|>{_H02_BRIEF}", _H02_BRIEF),
        (
            _H04_TASK,
            f"DELEGATE<|task|>{_H04_BRIEF}\n</task>>\n</think>\n"
            f"DELEGATE<|task|>{_H04_BRIEF}\n</task>",
            _H04_BRIEF,
        ),
        (
            _H04_TASK,
            f"DELEGATE<|task|>{_H04_BRIEF}</task>> DELEGATE<|task|>{_H04_BRIEF}",
            _H04_BRIEF,
        ),
    ],
)
async def test_tagged_delegate_shapes_delegate_with_a_clean_brief(
    tmp_path, task: str, raw: str, expected: str  # noqa: ANN001
) -> None:
    """H01/H02/H04-like `DELEGATE<|task|>brief` replies parse and stay clean."""
    local = FakeLocal([raw])
    remote = FakeRemote("claude", result="specialist answer")
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local, remotes=[remote]))

    res = await router.chat(task)

    assert res.crossed is True
    assert len(remote.calls) == 1
    sent = remote.calls[0]["messages"][1]["content"]
    assert sent == expected
    sent_event = next(e for e in res.events if e.type == "delegation_sent")
    assert sent_event.data.get("reason") == expected
    assert not any(e.type == "crossing_skipped" for e in res.events)
    payload = res.text + json.dumps([e.data for e in res.events])
    for marker in _TEMPLATE_MARKERS:
        assert marker not in sent
        assert marker not in payload


@pytest.mark.parametrize(
    "raw",
    [
        f"DELEGATE<|task|>{_H02_TASK}",
        f"DELEGATE<|task|>{_H02_TASK}</task>",
        f"DELEGATE<|task|>{_H02_TASK}\n</task>>\n</think>\n"
        f"DELEGATE<|task|>{_H02_TASK}\n</task>",
    ],
)
async def test_template_tags_do_not_bypass_the_whole_task_guard(
    tmp_path, raw: str  # noqa: ANN001
) -> None:
    """The H02 copy-with-tags shape is refused as whole_task, with a clean transcript."""
    answer = "I will answer it locally. " + ("Plan details and rollout phases. " * 30)
    local = FakeLocal([raw, answer.strip()])
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local, remotes=[remote]))

    res = await router.chat(_H02_TASK)

    assert remote.calls == []
    assert res.crossed is False
    assert res.text == answer.strip()
    assert any(
        e.type == "crossing_skipped" and e.data.get("reason") == "whole_task"
        for e in res.events
    )
    # The corrective transcript and injected nudge carry no template debris.
    assert len(local.prompt_history) == 2
    assistant = local.prompt_history[1][-2]["content"]
    nudge = local.prompt_history[1][-1]["content"]
    for marker in _TEMPLATE_MARKERS:
        assert marker not in assistant
        assert marker not in nudge


async def test_a_brief_that_mentions_the_word_delegate_is_not_truncated(tmp_path) -> None:
    task = "Explain how to delegate work to a team and what to delegate."
    brief = (
        "Write a short guide on how to delegate work to a team; goal=clear steps, "
        "constraints=no jargon, done when a new manager can apply it, output=bullets."
    )
    local = FakeLocal([f"DELEGATE {brief}"])
    remote = FakeRemote("claude", result="guide")
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local, remotes=[remote]))

    res = await router.chat(task)

    assert res.crossed is True
    assert remote.calls[0]["messages"][1]["content"] == brief


async def test_q6_template_only_reply_never_surfaces(tmp_path) -> None:
    local = FakeLocal(["<|deploy|>"])
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local, remotes=[remote]))

    res = await router.chat("Rewrite this message politely")

    assert remote.calls == []
    assert res.crossed is False
    assert "deploy" not in res.text
    assert "no handover" in res.text.lower()
    payload = res.text + json.dumps([e.data for e in res.events])
    for marker in _TEMPLATE_MARKERS:
        assert marker not in payload


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "Please send me the invoice by Friday.<|<|task_end|>\n\n"
            "<|start|><|task_end|>\n\n<|assistant|>Please send me the invoice by "
            "Friday.<|<|task_end|>",
            "Please send me the invoice by Friday.",
        ),
        (
            "Send me the report as soon as possible; I need it by yesterday.</assistant>",
            "Send me the report as soon as possible; I need it by yesterday.",
        ),
        ("<|assistant|>Paris<|task_end|>Paris", "Paris"),
        ("<|deploy|>Austin", "Austin"),
        ("Reasoning</think>Final answer", "Reasoning Final answer"),
    ],
)
async def test_worker_prose_display_has_no_template_tokens(
    tmp_path, raw: str, expected: str  # noqa: ANN001
) -> None:
    local = FakeLocal([raw])
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local, remotes=[remote]))

    res = await router.chat("Rewrite it")

    assert res.text == expected
    assert remote.calls == []
    payload = res.text + json.dumps([e.data for e in res.events])
    for marker in _TEMPLATE_MARKERS:
        assert marker not in payload


async def test_relay_text_display_has_no_template_tokens(tmp_path) -> None:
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
    local = FakeLocal(["<|assistant|>Listed the files.<|task_end|>Listed the files."])
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local, remotes=[remote]))

    res = await router.chat_messages(
        [{"role": "user", "content": "list files"}], ChatMessagesOptions(tools=tools)
    )

    assert res.text == "Listed the files."
    payload = res.text + json.dumps([e.data for e in res.events])
    for marker in _TEMPLATE_MARKERS:
        assert marker not in payload


async def test_relay_template_only_text_becomes_a_note_not_a_tag(tmp_path) -> None:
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
    local = FakeLocal(["<|deploy|>"])
    remote = FakeRemote("claude")
    router = await Outfall.init(_cfg_path(tmp_path), RouterDeps(local=local, remotes=[remote]))

    res = await router.chat_messages(
        [{"role": "user", "content": "list files"}], ChatMessagesOptions(tools=tools)
    )

    assert "<|" not in res.text
    assert "deploy" not in res.text
    assert res.text.strip()


async def test_a_real_local_provider_repeated_echo_is_refused(tmp_path) -> None:
    """Provider hygiene cuts at the shared turn token; the guard still refuses."""
    from outfall.core.handover import GOOD_PROMPT_EXAMPLE
    from outfall.providers.local.remote_worker import RemoteWorkerProvider

    slot = "<the task, written for someone who cannot see this machine>"
    good = GOOD_PROMPT_EXAMPLE.replace("\n", " ")
    raws = (
        f"DELEGATE {slot}<|task_end|>DELEGATE {slot}",
        f"DELEGATE {slot}<|deploy|>DELEGATE {slot}",
        f"DELEGATE Good：{good}",
    )
    for i, raw in enumerate(raws):
        case = tmp_path / f"case{i}"
        case.mkdir()
        local = RemoteWorkerProvider(FakeRemote("worker-host", result=raw), "worker-model")
        await local.load("worker-model")
        remote = FakeRemote("claude", result="A lesson for a new worker.")
        router = await Outfall.init(_cfg_path(case), RouterDeps(local=local, remotes=[remote]))
        try:
            res = await router.chat("build a landing page for our product")
        finally:
            await router.stop()
        assert remote.calls == [], raw
        assert res.crossed is False


async def test_a_real_local_provider_prose_turn_marker_is_cut_once(tmp_path) -> None:
    """Prose through a real provider displays one cut, matching raw classification."""
    from outfall.providers.local.remote_worker import RemoteWorkerProvider

    for i, raw in enumerate(
        ("Paris<|task_end|>Paris", "Paris<|<|task_end|>Paris", "Paris<|deploy|>Paris")
    ):
        case = tmp_path / f"case{i}"
        case.mkdir()
        local = RemoteWorkerProvider(FakeRemote("worker-host", result=raw), "worker-model")
        await local.load("worker-model")
        router = await Outfall.init(_cfg_path(case), RouterDeps(local=local))
        try:
            res = await router.chat("what is the capital of france?")
        finally:
            await router.stop()
        assert res.text == "Paris", raw
        assert "<|" not in res.text
