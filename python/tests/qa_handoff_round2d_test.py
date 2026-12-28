"""QA handoff round 2d (2026-12-27) — open P1 regressions in the placeholder guard.

Fresh-context attack on the round-4 placeholder-guard fixes (bounded labels,
leading DELEGATE stripping, join decomposition). Two P1 classes remain open on
this tree; per the QA convention the unmarked failing tests below are the
blockers and pass once the fix lands:

1. **Repeated placeholder echoes joined by a list separator or a gap the
   provider introduces still pass the guard.** `_is_join_of_placeholders`
   accepts `and`/`or`/`,`/`+`/`&`/`/` between placeholder pieces, but not `;`,
   whitespace/plain separation, `|`, or a gap left by a stripped template token
   (`<|task|>` or `</task>`). A worker echoing the prompt's own
   `the task, written for someone who cannot see this machine` placeholder
   twice — `DELEGATE <slot>; <slot>`, or `<slot><|task|><slot>` through a real
   `RemoteWorkerProvider` — passes `check_handover`, is written to the crossing
   ledger and spends a frontier call on the placeholder.

2. **A prompt example behind a label wrapper with no colon separator still
   passes.** Round 4 added `. , ; : = | -` (and `!`) separators, but a label
   whose wrapper is the delimiter — `(Good) <example>`, `[Good] <example>`,
   `**Good** <example>` — or a question mark (`Good? <example>`) is not
   stripped. The prompt's own Good example then crosses as the brief, reaches
   the provider and writes the crossing ledger.

Both are the same failure the guard exists for: a weak worker's echo of the
prompt's own text spends a paid frontier call and returns an answer to the
wrong task (silent wrong result).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from outfall.core.handover import GOOD_PROMPT_EXAMPLE, check_handover
from outfall.core.router import Outfall, RouterDeps
from outfall.providers.local.remote_worker import RemoteWorkerProvider

from .helpers import FakeRemote

TASK = "build a landing page for our product"
GOOD_FULL = GOOD_PROMPT_EXAMPLE.replace("\n", " ")
SLOT = "the task, written for someone who cannot see this machine"


def _cfg(tmp_path: Path) -> str:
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


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ---------------------------------------------------------------------------
# Open P1: repeated placeholder echoes with list/gap joiners still pass
# ---------------------------------------------------------------------------


def test_repeated_placeholder_echo_with_list_or_gap_joiner_is_refused() -> None:
    """A brief made only of repeated placeholder pieces is refused for every joiner.

    The guard already refuses `,` / `and` / `or` / `+` / `&` / `/`; a `;` list
    separator, a plain whitespace gap, a pipe/dash/dot, and angle-bracketed
    pieces separated by either must be refused the same way.
    """
    variants = {
        "semicolon": f"<{SLOT}>; <{SLOT}>",
        "plain space": f"<{SLOT}> <{SLOT}>",
        "space no angle": f"{SLOT} {SLOT}",
        "newline": f"<{SLOT}>\n<{SLOT}>",
        "pipe": f"<{SLOT}> | <{SLOT}>",
        "dash": f"<{SLOT}> - <{SLOT}>",
        "dot": f"<{SLOT}>. <{SLOT}>",
        "colon": f"<{SLOT}>: <{SLOT}>",
    }
    leaked = {
        name: check_handover(TASK, brief).reason
        for name, brief in variants.items()
        if not check_handover(TASK, brief).refused
    }
    assert not leaked, f"repeated placeholder echo accepted as a handover: {leaked}"


# ---------------------------------------------------------------------------
# Open P1: prompt example behind a label wrapper with no separator still passes
# ---------------------------------------------------------------------------


def test_labelled_prompt_example_without_colon_separator_is_refused() -> None:
    """A prompt example behind a non-colon label wrapper is still the example."""
    variants = {
        "parenthesised label": f"(Good) {GOOD_FULL}",
        "bracketed label": f"[Good] {GOOD_FULL}",
        "bold label": f"**Good** {GOOD_FULL}",
        "question mark label": f"Good? {GOOD_FULL}",
        "slash label": f"Good/ {GOOD_FULL}",
        "heading label": f"# Good {GOOD_FULL}",
        "guillemet label": f"«Good»: {GOOD_FULL}",
    }
    leaked = {
        name: check_handover(TASK, brief).reason
        for name, brief in variants.items()
        if not check_handover(TASK, brief).refused
    }
    assert not leaked, f"labelled prompt example accepted as a handover: {leaked}"


# ---------------------------------------------------------------------------
# Open P1: both classes reach a real provider, crossing ledger and audit log
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case", "raw"),
    [
        ("semicolon join", f"DELEGATE <{SLOT}>; <{SLOT}>"),
        ("template-tag gap", f"DELEGATE <{SLOT}><|task|><{SLOT}>"),
        ("paren label", f"DELEGATE (Good) {GOOD_FULL}"),
        ("question label", f"DELEGATE Good? {GOOD_FULL}"),
    ],
    ids=["semicolon-join", "template-tag-gap", "paren-label", "question-label"],
)
async def test_echoed_placeholder_or_example_never_crosses_via_real_provider(
    tmp_path: Path, case: str, raw: str
) -> None:
    """A real RemoteWorkerProvider must not let these echoes spend a frontier call."""
    case_dir = tmp_path / case.replace(" ", "-")
    case_dir.mkdir()
    local = RemoteWorkerProvider(FakeRemote("worker-host", result=raw), "worker-model")
    await local.load("worker-model")
    remote = FakeRemote("claude", result="A cafe lesson for a new worker.")
    router = await Outfall.init(str(_cfg(case_dir)), RouterDeps(local=local, remotes=[remote]))
    try:
        result = await router.chat(TASK)
    finally:
        await router.stop()

    assert remote.calls == [], f"{case}: the echoed prompt text was sent to the frontier"
    assert result.crossed is False
    assert any(
        e.type == "crossing_skipped" and e.data.get("reason") == "placeholder_brief"
        for e in result.events
    ), [(e.type, e.data) for e in result.events if e.type == "crossing_skipped"]
    assert not any(e.type == "delegation_sent" for e in result.events)
    assert _rows(case_dir / "crossings.jsonl") == [], f"{case}: refused brief wrote a ledger row"
    assert _rows(case_dir / "audit.jsonl") == [], f"{case}: refused brief wrote an audit row"
    assert _rows(case_dir / "requests.jsonl") == [], f"{case}: refused brief logged a remote call"
