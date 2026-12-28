"""QA handoff round 2c (2026-12-27) — open P1 regressions from the round-3 fixes.

Fresh-context attack on the round-3 fix set (placeholder guard, shared
turn-cut hygiene, streaming lookahead, key scrub + detector). Two P1 findings
remain open on this tree; the unmarked failing tests below are the blockers
and pass once each fix lands:

1. **Placeholder/example guard still bypassed by label punctuation, multi-word
   labels and repeated-slot joiners.** `core/handover.py` strips a leading
   label only when its separator is in `:=|-–—` with a single letter-word of
   at most 16 letters. A worker echoing the prompt's own Good example as
   `Good. Create a one-page lesson…` (period/comma/semicolon), `Good response:
   Create…`, `Example 2: Create…`, or repeating a bare slot as `<slot> and
   <slot>` / `DELEGATE <slot>` passes `check_handover`, passes `inspect_brief`,
   is written to the crossing ledger and spends a frontier call on the example
   instead of the user's task.

2. **Streaming/non-stream divergence and post-turn-end text for a tagged call
   whose action report contains a turn-end marker.** A reply shaped
   `Hello</assistant>world<|tool_call|>[call]<|/tool_call|>` is accepted as a
   tool call with `reply_text="Hello world"` (`strip_template_tokens` removes
   the marker instead of cutting at it), while the live stream cuts at the
   marker (`Hello`). `"".join(seen) != result.text`, and text after the shared
   `TURN_END_TOKENS` marker is returned as the assistant's content.

The other round-3 fixes (key scrub order/placeholder, shared token cut,
streaming lookahead for plain/history-only calls, detector patterns, prior
QA files) were re-attacked; non-blocking findings are in the QA report.
"""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from outfall.core.handover import GOOD_PROMPT_EXAMPLE, check_handover
from outfall.core.router import Outfall, RouterDeps
from outfall.providers.local.base import GenerateOptions
from outfall.providers.local.completion_host import CompletionHostProvider
from outfall.providers.local.remote_worker import RemoteWorkerProvider

from .helpers import FakeRemote

TASK = "build a landing page for our product"
GOOD_FULL = GOOD_PROMPT_EXAMPLE.replace("\n", " ")
SLOT = "the task, written for someone who cannot see this machine"
BASE = "http://worker.test/v1"
CALL = '[{"name": "bash", "arguments": {"command": "ls"}}]'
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


# ---------------------------------------------------------------------------
# Open P1: prompt-example echoes with other label separators / joins still pass
# ---------------------------------------------------------------------------


def test_placeholder_guard_rejects_more_label_and_repeat_shapes() -> None:
    """Every form a weak worker can prepend/join to the prompt's own example."""
    variants = {
        "period after label": f"Good. {GOOD_FULL}",
        "comma after label": f"Good, {GOOD_FULL}",
        "semicolon after label": f"Good; {GOOD_FULL}",
        "multi-word label": f"Good response: {GOOD_FULL}",
        "numbered label": f"Example 2: {GOOD_FULL}",
        "bad label then delegate": f"Bad: DELEGATE {GOOD_FULL}",
        "bare slot after DELEGATE": f"DELEGATE {SLOT}",
        "slots joined by and": f"{SLOT} and {SLOT}",
        "slots joined by or": f"{SLOT} or {SLOT}",
    }
    leaked = {
        name: check_handover(TASK, brief).reason
        for name, brief in variants.items()
        if not check_handover(TASK, brief).refused
    }
    assert not leaked, f"prompt example / placeholder accepted as a handover: {leaked}"


async def test_period_labelled_example_never_crosses_through_a_real_provider(
    tmp_path,  # noqa: ANN001
) -> None:
    """A weak worker echoing `Good. <example>` must not spend a frontier call."""
    raw = f"DELEGATE Good. {GOOD_FULL}"
    local = RemoteWorkerProvider(FakeRemote("worker-host", result=raw), "worker-model")
    await local.load("worker-model")
    remote = FakeRemote("claude", result="A cafe lesson for a new worker.")
    router = await Outfall.init(str(_cfg(tmp_path)), RouterDeps(local=local, remotes=[remote]))
    try:
        result = await router.chat(TASK)
    finally:
        await router.stop()
    assert remote.calls == [], "a labelled prompt example crossed through a real provider"
    assert result.crossed is False


# ---------------------------------------------------------------------------
# Open P1: tagged call after a turn-end marker in its action-report prefix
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


@pytest.mark.parametrize("marker", ["<|deploy|>", "<|task_end|>", "</assistant>"])
@respx.mock
async def test_tagged_call_prefix_cuts_at_turn_end_and_stream_matches_result(
    marker: str,
) -> None:
    """Post-turn-end text never becomes `result.text`; stream == result."""
    raw = f"Hello{marker}world<|tool_call|>{CALL}<|/tool_call|>"
    chunks = [raw[i : i + 3] for i in range(0, len(raw), 3)]
    seen: list[str] = []
    respx.post(f"{BASE}/completions").mock(
        return_value=httpx.Response(
            200, text=_sse(chunks), headers={"content-type": "text/event-stream"}
        )
    )
    provider = CompletionHostProvider(f"{BASE}", model_id="worker")
    await provider.load("worker")
    try:
        result = await provider.generate(HISTORY_BASH, GenerateOptions(on_token=seen.append))
    finally:
        await provider.unload()
    assert result.text == "Hello", f"text after {marker} surfaced as content: {result.text!r}"
    assert "".join(seen) == result.text, (
        f"streamed {''.join(seen)!r} != result.text {result.text!r}"
    )

