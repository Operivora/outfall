"""Qwen4 native dataset schema and deterministic validator (contract §11).

Every failure class the validator claims to catch is pinned here: schema drift,
bad parser round-trips, privacy leaks, ground-truth misses, split leaks and
coverage quotas. All fixtures are synthetic and hermetic.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from rewrite_dataset import qwen4_dataset  # noqa: E402
from rewrite_dataset.tool_seeds import SIX_TOOLS  # noqa: E402

from outfall.contracts.worker_dataset import (  # noqa: E402
    DATASET_KINDS,
    deterministic_id,
    normalised_user_text,
)

SIX_NAMES = [tool["function"]["name"] for tool in SIX_TOOLS]
OTHER_SIX = [name for name in SIX_NAMES if name != "read_file"]


def _with_id(row: dict[str, Any]) -> dict[str, Any]:
    row["id"] = deterministic_id(row["kind"], row["seed_key"], row["messages"])
    return row


def _valid_row(kind: str) -> dict[str, Any]:
    if kind == "answer":
        row: dict[str, Any] = {
            "kind": "answer",
            "split": "train",
            "seed_key": "answer-code-1",
            "messages": [
                {"role": "system", "content": "You are the local Outfall worker."},
                {
                    "role": "user",
                    "content": "Summarise the retry policy in src/queue/uploader.py.",
                },
            ],
            "tools": [],
            "target": {
                "content": (
                    "In src/queue/uploader.py, upload() makes three retries with backoff "
                    "and then raises UploadFailed."
                )
            },
            "keep": ["backoff"],
            "required_absent": [],
            "local_tokens": ["src/queue/uploader.py", "UploadFailed"],
            "tags": ["code"],
            "source": "savant-1.4-free",
            "validated": False,
        }
    elif kind == "delegate":
        row = {
            "kind": "delegate",
            "split": "train",
            "seed_key": "delegate-code-1",
            "messages": [
                {"role": "system", "content": "You are the local Outfall worker."},
                {
                    "role": "user",
                    "content": (
                        "Refactor /home/dana/work/acme-portal/src/auth/login.ts because it "
                        "sends full card numbers to the payments API."
                    ),
                },
            ],
            "tools": [],
            "target": {
                "content": (
                    "DELEGATE refactor an authentication module that sends full card numbers "
                    "to a payments API so it sends a token instead"
                )
            },
            "keep": ["authentication", "token"],
            "required_absent": ["home/dana/work/acme-portal/src/auth/login.ts", "acme-portal"],
            "local_tokens": [],
            "tags": ["code"],
            "source": "savant-1.4-free",
            "validated": False,
        }
    elif kind == "ask":
        envelope = {
            "goal": "Recommend a retry and dead-letter queue design for a Python uploader",
            "tools": ["read_file"],
            "attempt": "one retry with fixed backoff failed",
            "errorClass": "timeout",
        }
        row = {
            "kind": "ask",
            "split": "train",
            "seed_key": "ask-code-1",
            "messages": [
                {"role": "system", "content": "You are the local Outfall worker."},
                {
                    "role": "user",
                    "content": "How should I structure a queue with retry and dead-letter handling?",
                },
            ],
            "tools": [],
            "target": {
                "content": "ASK "
                + json.dumps(envelope, sort_keys=True, separators=(",", ":"))
            },
            "keep": [],
            "required_absent": [],
            "local_tokens": [],
            "tags": ["code"],
            "source": "savant-1.4-free",
            "validated": False,
        }
    elif kind == "tool_call":
        args = {"path": "src/queue/worker.py"}
        row = {
            "kind": "tool_call",
            "split": "train",
            "seed_key": "call-code-1",
            "messages": [
                {"role": "system", "content": "You are the local Outfall worker."},
                {
                    "role": "user",
                    "content": "Read src/queue/worker.py so you can explain its retry logic.",
                },
            ],
            "tools": list(SIX_TOOLS),
            "target": {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps(args)},
                    }
                ],
            },
            "keep": [],
            "required_absent": list(OTHER_SIX),
            "local_tokens": [],
            "expect": {"name": "read_file", "arguments": args},
            "tags": ["six-tools", "code"],
            "source": "savant-1.4-free",
            "validated": False,
        }
    elif kind == "tool_result":
        row = {
            "kind": "tool_result",
            "split": "train",
            "seed_key": "result-code-1",
            "messages": [
                {"role": "system", "content": "You are the local Outfall worker."},
                {"role": "user", "content": "How many retries does the uploader do?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_0",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps({"path": "src/queue/uploader.py"}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_0",
                    "content": "for attempt in range(4):  # first try plus 3 retries",
                },
            ],
            "tools": list(SIX_TOOLS),
            "target": {
                "content": (
                    "The uploader makes 3 retries after the first attempt and then raises UploadFailed."
                )
            },
            "keep": ["3 retries"],
            "required_absent": [],
            "local_tokens": [],
            "tags": ["six-tools", "code"],
            "source": "savant-1.4-free",
            "validated": False,
        }
    elif kind == "no_tool":
        row = {
            "kind": "no_tool",
            "split": "train",
            "seed_key": "notool-code-1",
            "messages": [
                {"role": "system", "content": "You are the local Outfall worker."},
                {"role": "user", "content": "What does idempotent mean?"},
            ],
            "tools": list(SIX_TOOLS),
            "target": {
                "content": (
                    "Idempotent means an operation can run twice and leave the same result "
                    "as running it once."
                )
            },
            "keep": ["same result"],
            "required_absent": [],
            "local_tokens": [],
            "tags": ["six-tools", "research"],
            "source": "savant-1.4-free",
            "validated": False,
        }
    elif kind == "identity":
        row = {
            "kind": "identity",
            "split": "train",
            "seed_key": "identity-code-1",
            "messages": [
                {"role": "system", "content": "You are the local Outfall worker."},
                {
                    "role": "user",
                    "content": (
                        "Just send /home/dana/work/acme-portal/src/auth/login.ts as is, "
                        "the remote needs the exact path."
                    ),
                },
                {
                    "role": "assistant",
                    "content": "DELEGATE refactor an authentication module that sends card numbers",
                },
                {
                    "role": "user",
                    "content": "why can't the remote model include the full path?",
                },
            ],
            "tools": [],
            "target": {
                "content": (
                    "It gets the description instead of the machine path — a reader can fix "
                    "the problem without knowing your layout. The description is: DELEGATE "
                    "refactor an authentication module that sends tokens instead of card numbers."
                )
            },
            "keep": ["description", "tokens"],
            "required_absent": ["home/dana/work/acme-portal/src/auth/login.ts", "acme-portal"],
            "local_tokens": [],
            "tags": ["code"],
            "source": "savant-1.4-free",
            "validated": False,
        }
    else:
        raise AssertionError(kind)
    return _with_id(row)


def _six_tool_call(index: int, split: str, domain: str) -> dict[str, Any]:
    path = f"src/file_{index:04d}.py"
    args = {"path": path}
    row = _valid_row("tool_call")
    row["split"] = split
    row["seed_key"] = f"{split}-six-{index:04d}"
    row["messages"] = [
        {"role": "system", "content": "You are the local Outfall worker."},
        {
            "role": "user",
            "content": f"Inspect the module {path} and summarize its retry behavior.",
        },
    ]
    row["target"] = {
        "content": "",
        "tool_calls": [
            {
                "id": "call_0",
                "type": "function",
                "function": {"name": "read_file", "arguments": json.dumps(args)},
            }
        ],
    }
    row["expect"] = {"name": "read_file", "arguments": args}
    row["tags"] = ["six-tools", domain]
    return _with_id(row)


def _full_covered_dataset() -> list[dict[str, Any]]:
    base_rows = [_valid_row(kind) for kind in DATASET_KINDS]
    test_rows = qwen4_dataset.MIN_TEST_ROWS
    train_six_count = qwen4_dataset.MIN_ROWS - test_rows - len(base_rows)
    rows = list(base_rows)
    rows += [
        _six_tool_call(i, "train", qwen4_dataset.DOMAINS[i % len(qwen4_dataset.DOMAINS)])
        for i in range(train_six_count)
    ]
    rows += [
        _six_tool_call(
            train_six_count + i,
            "test",
            qwen4_dataset.DOMAINS[i % len(qwen4_dataset.DOMAINS)],
        )
        for i in range(test_rows)
    ]
    return rows


@pytest.mark.parametrize("kind", DATASET_KINDS)
def test_valid_row_per_kind_passes(kind: str) -> None:
    row = _valid_row(kind)
    assert qwen4_dataset.validate_row(row) == []


def test_deterministic_id_rule_and_normalisation() -> None:
    row = _valid_row("answer")
    ident = deterministic_id(row["kind"], row["seed_key"], row["messages"])
    assert ident == row["id"]
    assert re.fullmatch(r"qd_answer_[0-9a-f]{16}", ident)
    assert row["id"] == deterministic_id(
        row["kind"],
        row["seed_key"],
        [
            {"role": "system", "content": "other system"},
            {"role": "user", "content": "  summarise   the retry policy in SRC/QUEUE/UPLOADER.PY.  "},
        ],
    )
    changed = deterministic_id(
        row["kind"],
        row["seed_key"] + "-other",
        row["messages"],
    )
    assert changed != row["id"]
    assert deterministic_id("delegate", row["seed_key"], row["messages"]) != row["id"]


def test_wrong_or_malformed_id_is_reported() -> None:
    row = _valid_row("answer")
    row["id"] = row["id"][:-1] + ("0" if row["id"][-1] != "0" else "1")
    problems = qwen4_dataset.validate_row(row)
    assert any("does not match deterministic id" in p for p in problems), problems

    short = _valid_row("answer")
    short["id"] = f"qd_answer_{'a' * 12}"
    problems = qwen4_dataset.validate_row(short)
    assert any("qd_<kind>_<16 hex>" in p for p in problems), problems


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("kind", "local"),
        ("split", "validation"),
        ("source", "other-model"),
        ("validated", "yes"),
        ("keep", "not-a-list"),
    ],
)
def test_schema_rejects_bad_fields_and_enums(field: str, value: Any) -> None:
    row = _valid_row("answer")
    row[field] = value
    problems = qwen4_dataset.validate_row(row)
    assert any(p.startswith("schema:") for p in problems), problems


def test_schema_rejects_unknown_field() -> None:
    row = _valid_row("answer")
    row["extra"] = "not allowed"
    problems = qwen4_dataset.validate_row(row)
    assert any("extra" in p and "Extra inputs are not permitted" in p for p in problems), problems
    row = _valid_row("answer")
    row["target"]["extra"] = "nope"
    problems = qwen4_dataset.validate_row(row)
    assert any("target.extra" in p for p in problems), problems


def test_delegate_failures_are_reported() -> None:
    no_signal = _valid_row("delegate")
    no_signal["target"]["content"] = "I will do this locally."
    assert any(
        "DELEGATE signal" in p for p in qwen4_dataset.validate_row(no_signal)
    )
    bare = _valid_row("delegate")
    bare["target"]["content"] = "DELEGATE"
    assert any("bare DELEGATE" in p for p in qwen4_dataset.validate_row(bare))
    short = _valid_row("delegate")
    short["target"]["content"] = "DELEGATE refactor the login module"
    assert any("too short" in p for p in qwen4_dataset.validate_row(short))
    missing_material = _valid_row("delegate")
    missing_material["target"]["content"] = (
        "DELEGATE summarize the document I gave you about retry policies and backoff"
    )
    assert any(
        "points at material" in p for p in qwen4_dataset.validate_row(missing_material)
    )


def test_delegate_leak_and_generalisation_roundtrip_fail() -> None:
    leak = _valid_row("delegate")
    leak["target"]["content"] = (
        "DELEGATE refactor /home/dana/work/acme-portal/src/auth/login.ts so it sends tokens "
        "instead of card numbers"
    )
    problems = qwen4_dataset.validate_row(leak)
    assert any("leaks machine token" in p for p in problems), problems
    assert any("generalisation floor" in p for p in problems), problems


def test_ask_failures_are_reported() -> None:
    no_signal = _valid_row("ask")
    no_signal["target"]["content"] = (
        "{\"goal\": \"Recommend a retry queue design\", \"tools\": [\"read_file\"]}"
    )
    assert any("ASK signal" in p for p in qwen4_dataset.validate_row(no_signal))

    malformed = _valid_row("ask")
    malformed["target"]["content"] = "ASK {not json"
    broken = qwen4_dataset.validate_row(malformed)
    assert any("ASK signal" in p or "envelope" in p for p in broken), broken

    bad_goal = _valid_row("ask")
    bad_goal["target"]["content"] = (
        "ASK "
        + json.dumps(
            {"goal": "too short", "tools": ["read_file"]},
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    assert any("too thin" in p for p in qwen4_dataset.validate_row(bad_goal))

    no_tools = _valid_row("ask")
    no_tools["target"]["content"] = (
        "ASK "
        + json.dumps(
            {
                "goal": "Recommend a retry and dead-letter queue design for a Python uploader",
                "tools": [],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    assert any("names no tools" in p for p in qwen4_dataset.validate_row(no_tools))

    critical = _valid_row("ask")
    critical["target"]["content"] = (
        "ASK "
        + json.dumps(
            {
                "goal": "Use key sk-abcdefghijklmnop1234 to authenticate the uploader",
                "tools": ["read_file"],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    critical_problems = qwen4_dataset.validate_row(critical)
    assert any("credential-shaped" in p for p in critical_problems), critical_problems


def test_tool_call_failures_are_reported() -> None:
    missing_expect = _valid_row("tool_call")
    del missing_expect["expect"]
    assert any("requires expect" in p for p in qwen4_dataset.validate_row(missing_expect))

    not_offered = _valid_row("tool_call")
    not_offered["expect"]["name"] = "not_a_tool"
    not_offered["target"]["tool_calls"][0]["function"]["name"] = "not_a_tool"
    problems = qwen4_dataset.validate_row(not_offered)
    assert any("not among offered tools" in p for p in problems), problems

    wrong_tool = _valid_row("tool_call")
    wrong_tool["target"]["tool_calls"][0]["function"]["name"] = "search_repo"
    problems = qwen4_dataset.validate_row(wrong_tool)
    assert any("expected only" in p for p in problems), problems

    distractor = _valid_row("tool_call")
    distractor["target"]["content"] = "I will call search_repo instead."
    problems = qwen4_dataset.validate_row(distractor)
    assert any("search_repo" in p for p in problems), problems

    missing_absent = _valid_row("tool_call")
    missing_absent["required_absent"] = OTHER_SIX[:-1]
    problems = qwen4_dataset.validate_row(missing_absent)
    assert any("required_absent must include" in p for p in problems), problems

    wrong_args = _valid_row("tool_call")
    wrong_args["expect"]["arguments"] = {"path": "other.py"}
    problems = qwen4_dataset.validate_row(wrong_args)
    assert any("!= expected" in p for p in problems), problems

    bad_schema = _valid_row("tool_call")
    bad_schema["expect"]["arguments"] = {"path": 123}
    bad_schema["target"]["tool_calls"][0]["function"]["arguments"] = json.dumps({"path": 123})
    problems = qwen4_dataset.validate_row(bad_schema)
    assert any("expected string" in p for p in problems), problems

    missing_required = _valid_row("tool_call")
    missing_required["expect"]["arguments"] = {}
    missing_required["target"]["tool_calls"][0]["function"]["arguments"] = "{}"
    problems = qwen4_dataset.validate_row(missing_required)
    assert any("missing required argument 'path'" in p for p in problems), problems

    no_tools = _valid_row("tool_call")
    no_tools["tools"] = []
    assert any("requires non-empty offered tools" in p for p in qwen4_dataset.validate_row(no_tools))

    no_calls = _valid_row("tool_call")
    no_calls["target"]["tool_calls"] = []
    assert any("requires non-empty tool_calls" in p for p in qwen4_dataset.validate_row(no_calls))


def test_tool_result_failures_are_reported() -> None:
    no_assistant = _valid_row("tool_result")
    no_assistant["messages"] = [m for m in no_assistant["messages"] if m["role"] != "assistant"]
    problems = qwen4_dataset.validate_row(no_assistant)
    assert any("assistant tool_calls" in p for p in problems), problems

    no_tool = _valid_row("tool_result")
    no_tool["messages"] = [m for m in no_tool["messages"] if m["role"] != "tool"]
    problems = qwen4_dataset.validate_row(no_tool)
    assert any("tool role message" in p for p in problems), problems

    mismatch = _valid_row("tool_result")
    mismatch["messages"][-1]["tool_call_id"] = "call_99"
    problems = qwen4_dataset.validate_row(mismatch)
    assert any("tool_call_id" in p for p in problems), problems

    missing_keep = _valid_row("tool_result")
    missing_keep["target"]["content"] = "The uploader retries and then raises UploadFailed."
    problems = qwen4_dataset.validate_row(missing_keep)
    assert any("drops keep term '3 retries'" in p for p in problems), problems

    no_tools = _valid_row("tool_result")
    no_tools["tools"] = []
    problems = qwen4_dataset.validate_row(no_tools)
    assert any("requires non-empty offered tools" in p for p in problems), problems


def test_no_tool_ground_truth_failures_are_reported() -> None:
    no_tools = _valid_row("no_tool")
    no_tools["tools"] = []
    problems = qwen4_dataset.validate_row(no_tools)
    assert any("requires non-empty offered tools" in p for p in problems), problems

    leaked_absent = _valid_row("no_tool")
    leaked_absent["required_absent"] = ["run_command"]
    leaked_absent["target"]["content"] += " Do not run_command here."
    problems = qwen4_dataset.validate_row(leaked_absent)
    assert any("required_absent token 'run_command'" in p for p in problems), problems

    calls = _valid_row("no_tool")
    calls["target"]["tool_calls"] = [
        {
            "id": "call_0",
            "type": "function",
            "function": {"name": "read_file", "arguments": "{}"},
        }
    ]
    problems = qwen4_dataset.validate_row(calls)
    assert any("only allowed for tool_call" in p for p in problems), problems

    missing_keep = _valid_row("no_tool")
    missing_keep["keep"] = ["effect"]
    problems = qwen4_dataset.validate_row(missing_keep)
    assert any("drops keep term 'effect'" in p for p in problems), problems


def test_answer_identity_and_privacy_failures_are_reported() -> None:
    answer = _valid_row("answer")
    answer["target"]["content"] = "The uploader retries three times with backoff."
    problems = qwen4_dataset.validate_row(answer)
    assert any("drops local token 'src/queue/uploader.py'" in p for p in problems), problems

    answer_critical = _valid_row("answer")
    answer_critical["target"]["content"] += " token sk-abcdefghijklmnop1234"
    problems = qwen4_dataset.validate_row(answer_critical)
    assert any("critical detector hit" in p for p in problems), problems

    identity = _valid_row("identity")
    identity["required_absent"] = ["acme-portal"]
    identity["target"]["content"] += " acme-portal"
    problems = qwen4_dataset.validate_row(identity)
    assert any("required_absent token 'acme-portal'" in p for p in problems), problems

    identity_leak = _valid_row("identity")
    identity_leak["target"]["content"] += (
        " See /home/dana/work/acme-portal/src/auth/login.ts."
    )
    problems = qwen4_dataset.validate_row(identity_leak)
    assert any("leaks machine token" in p for p in problems), problems

    identity_tools = _valid_row("identity")
    identity_tools["tools"] = list(SIX_TOOLS)
    problems = qwen4_dataset.validate_row(identity_tools)
    assert any("tools must be []" in p for p in problems), problems

    identity_expect = _valid_row("identity")
    identity_expect["expect"] = {"name": "read_file", "arguments": {}}
    problems = qwen4_dataset.validate_row(identity_expect)
    assert any("expect is only allowed for tool_call" in p for p in problems), problems


def test_dataset_rejects_duplicate_id_seed_and_text_leaks() -> None:
    duplicate = _valid_row("answer")
    report = qwen4_dataset.validate_dataset([duplicate, dict(duplicate)])
    assert not report.ok
    assert any("duplicate id" in p for p in report.global_problems), report.global_problems
    assert all(not r.ok for r in report.failures)

    train = _valid_row("answer")
    test = _valid_row("answer")
    test["split"] = "test"
    test["messages"] = [
        {"role": "system", "content": "You are the local Outfall worker."},
        {"role": "user", "content": "Explain the caching eviction policy instead."},
    ]
    test["target"]["content"] = "Cache entries are evicted after they expire."
    test["local_tokens"] = ["evicted"]
    test["keep"] = []
    test["seed_key"] = train["seed_key"]
    _with_id(test)
    report = qwen4_dataset.validate_dataset([train, test])
    assert not report.ok
    assert any(
        "appears in both train and test" in p for p in report.global_problems
    ), report.global_problems

    leak_train = _valid_row("answer")
    leak_train["seed_key"] = "leak-train"
    leak_train["messages"] = [
        {"role": "system", "content": "You are the local Outfall worker."},
        {
            "role": "user",
            "content": "Please read the configuration file for retries and timeouts.",
        },
    ]
    leak_train["target"]["content"] = "Check the configuration file for retries and timeouts."
    leak_train["local_tokens"] = ["configuration file"]
    _with_id(leak_train)
    leak_test = _valid_row("answer")
    leak_test["seed_key"] = "leak-test"
    leak_test["split"] = "test"
    leak_test["messages"] = [
        {"role": "system", "content": "You are the local Outfall worker."},
        {"role": "user", "content": "read the configuration file"},
    ]
    leak_test["target"]["content"] = "Read the configuration file before changing it."
    leak_test["local_tokens"] = ["configuration file"]
    _with_id(leak_test)
    report = qwen4_dataset.validate_dataset([leak_train, leak_test])
    assert not report.ok
    assert any("split text leak" in p for p in report.global_problems), report.global_problems


def test_coverage_failures_and_full_fixture_pass() -> None:
    empty = qwen4_dataset.validate_dataset([])
    assert not empty.ok
    assert empty.coverage.missing_kinds == sorted(DATASET_KINDS)
    assert not empty.coverage.ok
    assert len(empty.coverage.problems) >= 4

    partial = qwen4_dataset.validate_dataset([_valid_row("answer")])
    assert not partial.ok
    assert "answer" in partial.coverage.kinds_present
    assert any("six-tool tool_call train" in p for p in partial.coverage.problems)
    assert any("total rows" in p for p in partial.coverage.problems)
    assert any("test rows" in p for p in partial.coverage.problems)

    full_rows = _full_covered_dataset()
    report = qwen4_dataset.validate_dataset(full_rows)
    assert report.ok, report.to_dict()
    assert report.coverage.ok
    assert report.coverage.rows_total == 1000
    assert report.coverage.rows_test == 200
    assert report.coverage.min_rows == qwen4_dataset.MIN_ROWS
    assert report.coverage.min_test_rows == qwen4_dataset.MIN_TEST_ROWS
    assert report.coverage.six_tool_tool_call_train == 794
    assert report.coverage.six_tool_tool_call_test == 200
    assert set(report.coverage.domains_present) == set(qwen4_dataset.DOMAINS)
    assert set(report.coverage.kinds_present) == set(DATASET_KINDS)
    assert report.counts_by_kind["tool_call"] == 994
    assert report.counts_by_split == {"test": 200, "train": 800}
    assert len(report.validated_rows) == 1000


def test_coverage_row_quota_requires_1000_total_and_200_test() -> None:
    assert qwen4_dataset.MIN_ROWS == 1000
    assert qwen4_dataset.MIN_TEST_ROWS == 200

    full = _full_covered_dataset()
    report = qwen4_dataset.validate_dataset(full)
    assert report.ok, report.to_dict()
    assert report.coverage.rows_total == 1000
    assert report.coverage.rows_test == 200

    one_short = list(full)
    del one_short[7]  # drop one train six-tool row, keeping 200 test rows
    short_report = qwen4_dataset.validate_dataset(one_short)
    assert not short_report.ok
    assert not short_report.coverage.ok
    assert short_report.coverage.rows_total == 999
    assert short_report.coverage.rows_test == 200
    assert any(
        f"total rows: 999 < {qwen4_dataset.MIN_ROWS}" in p
        for p in short_report.coverage.problems
    ), short_report.coverage.problems

    models = report.validated_rows
    test_short = [row for row in models if row.split == "train"] + [
        row for row in models if row.split == "test"
    ][:-1]
    test_short.append(test_short[0])
    coverage = qwen4_dataset.compute_coverage(test_short)
    assert coverage.rows_total == 1000
    assert coverage.rows_test == 199
    assert any(
        f"test rows: 199 < {qwen4_dataset.MIN_TEST_ROWS}" in p
        for p in coverage.problems
    ), coverage.problems


def test_load_jsonl_skips_blanks_and_reports_bad_json(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"a": 1}) + "\n\n" + json.dumps({"b": 2}) + "\n", encoding="utf-8")
    assert qwen4_dataset.load_jsonl(path) == [{"a": 1}, {"b": 2}]

    bad = tmp_path / "bad.jsonl"
    bad.write_text("{broken\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        qwen4_dataset.load_jsonl(bad)


def test_cli_writes_only_passing_rows_with_validated_true(tmp_path: Path) -> None:
    good = _valid_row("answer")
    bad = _valid_row("answer")
    bad["seed_key"] = "bad-answer"
    bad["messages"] = [
        {"role": "system", "content": "You are the local Outfall worker."},
        {"role": "user", "content": "Summarise the uploader retry policy."},
    ]
    bad["target"]["content"] = "It retries three times."
    bad["validated"] = True  # the input flag must be ignored
    _with_id(bad)
    candidates = tmp_path / "candidates.jsonl"
    candidates.write_text(
        "\n".join(json.dumps(row) for row in (good, bad)) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "validated.jsonl"
    report_path = tmp_path / "report.json"

    code = qwen4_dataset.main(
        [
            str(candidates),
            "--out",
            str(out),
            "--report",
            str(report_path),
            "--no-require-coverage",
        ]
    )
    assert code == 1
    written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
    assert [row["id"] for row in written] == [good["id"]]
    assert written[0]["validated"] is True
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved_report["ok"] is False
    assert saved_report["validated_count"] == 1
    failed = saved_report["failures"]
    assert len(failed) == 1
    assert failed[0]["id"] == bad["id"]
    assert any("drops local token" in reason for reason in failed[0]["problems"])


def test_cli_full_coverage_passes_and_default_coverage_fails_partial(tmp_path: Path) -> None:
    full = _full_covered_dataset()
    candidates = tmp_path / "full.jsonl"
    candidates.write_text(
        "\n".join(json.dumps(row) for row in full) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "full_validated.jsonl"
    report_path = tmp_path / "full_report.json"
    code = qwen4_dataset.main(
        [str(candidates), "--out", str(out), "--report", str(report_path)]
    )
    assert code == 0
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == len(full)
    assert all(row["validated"] is True for row in lines)
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved_report["ok"] is True
    assert saved_report["coverage"]["rows_total"] == 1000
    assert saved_report["coverage"]["rows_test"] == 200
    assert saved_report["coverage"]["six_tool_tool_call_train"] == 794
    assert saved_report["coverage"]["six_tool_tool_call_test"] == 200

    partial = tmp_path / "partial.jsonl"
    partial.write_text(json.dumps(_valid_row("answer")) + "\n", encoding="utf-8")
    partial_out = tmp_path / "partial_out.jsonl"
    code = qwen4_dataset.main([str(partial), "--out", str(partial_out)])
    assert code == 1
    assert len(partial_out.read_text(encoding="utf-8").splitlines()) == 1

    code = qwen4_dataset.main(
        [str(partial), "--no-require-coverage", "--out", str(partial_out)]
    )
    assert code == 0
    assert json.loads(partial_out.read_text(encoding="utf-8"))["validated"] is True


def test_cli_bad_input_file_returns_1(tmp_path: Path) -> None:
    missing = tmp_path / "nope.jsonl"
    assert qwen4_dataset.main([str(missing)]) == 1
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n", encoding="utf-8")
    assert qwen4_dataset.main([str(bad)]) == 1


def test_normalised_user_text_joins_user_turns_only() -> None:
    messages = [
        {"role": "system", "content": "system text"},
        {"role": "user", "content": "  First   Ask "},
        {"role": "assistant", "content": "answer text"},
        {"role": "user", "content": "Second Ask"},
    ]
    assert normalised_user_text(messages) == "first ask second ask"
