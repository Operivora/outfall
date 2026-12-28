"""QA handoff round (ADR-011) — regression tests for P0/P1 findings.

Each test in this file fails on the current tree before the corresponding fix:

1. An unwritable, configured privacy audit log must block the crossing even
   when the gate actually had to redact a credential. The sanitizer raised on
   the clean path (`strict=True`) but silently ignored a failed audit write on
   the redacted/blocked paths, so a payload with a secret crossed unaudited.
2. `tool_choice: "none"` (and a named `tool_choice` with `grammar: false`) must
   not relay a tool call for a tool from the conversation history. The router
   relays whatever the local worker returns and the completion parser unions
   history names into its allowed set, so a call the caller explicitly forbade
   reaches the harness.
3. The VRAM planner must keep GGUF metadata it already parsed (and skip large
   string arrays such as `tokenizer.ggml.tokens`) instead of discarding
   everything and falling back to the 8B-class constant. Today every real GGUF
   with a normal vocabulary reads as `{}`, so the planner caps context below
   the measured 24k and can under-estimate KV for large models.
"""

from __future__ import annotations

import json
import pathlib
import struct

import httpx
import pytest
import respx

from outfall.contracts.tool_grammar import tool_call_grammar  # noqa: F401  (import sanity)
from outfall.core.router import ChatMessagesOptions, Outfall, RouterDeps
from outfall.core.runners.context_plan import (
    kv_bytes_per_token,
    plan_llama_context,
    read_gguf_metadata,
)
from outfall.privacy.crossing import read_crossings
from outfall.providers.local.base import GenerateOptions, GenerateResult
from outfall.providers.local.completion_host import CompletionHostProvider

from .helpers import FakeLocal, FakeRemote

API_KEY = "sk-proj-abcdefghijklmnopqrstuvwxyz123456"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
            },
        },
    },
]
HISTORY_CALL = {
    "id": "call_hist",
    "type": "function",
    "function": {"name": "bash", "arguments": '{"command": "ls"}'},
}


def _cfg(tmp_path, *, audit_path, providers: list[dict] | None = None) -> str:
    body = {
        "providers": providers
        if providers is not None
        else [
            {
                "name": "subq",
                "type": "openai-compat",
                "models": ["m"],
                "apiKey": "sk-x",
                "enabled": True,
            }
        ],
        "knowledge": {"dir": str(tmp_path / "knowledge")},
        "privacy": {
            "enabled": True,
            "mode": "redact",
            "blockOnCritical": True,
            "auditLogPath": str(audit_path),
            "crossingLogPath": str(tmp_path / "crossings.jsonl"),
        },
        "requestLog": {"enabled": True, "path": str(tmp_path / "requests.jsonl")},
    }
    path = str(tmp_path / "config.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(body, handle)
    return path


def _crossing_rows(tmp_path) -> list[dict]:
    path = tmp_path / "crossings.jsonl"
    if not path.exists():
        return []
    return read_crossings(str(path), limit=100)


# ---------------------------------------------------------------------------
# 1. P1: audit log unwritable must block a redacted crossing too
# ---------------------------------------------------------------------------


async def test_unwritable_audit_blocks_direct_remote_when_the_gate_redacts(
    tmp_path,
) -> None:
    """A configured audit log that cannot be written refuses the crossing.

    The payload carries a credential, so the sanitizer takes its `redacted`
    path. That path used `record(audit)` without `strict=True`: the write
    silently failed and the remote was called anyway — an unaudited crossing
    of exactly the payload the audit trail exists to record.
    """
    audit_dir = pathlib.Path(tmp_path) / "audit-is-a-directory"
    audit_dir.mkdir()
    remote = FakeRemote("subq", result="remote answer")
    router = await Outfall.init(
        _cfg(tmp_path, audit_path=str(audit_dir)),
        RouterDeps(local=FakeLocal(["local"]), remotes=[remote]),
    )
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": f"rotate the api key {API_KEY} for the payments service"}],
            ChatMessagesOptions(target={"mode": "remote", "provider": "subq", "model": "m"}),
        )
    finally:
        await router.stop()

    assert remote.calls == [], "the crossing must be refused when the audit log is unwritable"
    assert result.crossed is False
    assert _crossing_rows(tmp_path) == []
    assert "audit" in result.text.lower()
    assert API_KEY not in result.text


async def test_unwritable_audit_blocks_a_worker_handover_when_the_gate_redacts(
    tmp_path,
) -> None:
    audit_dir = pathlib.Path(tmp_path) / "audit-is-a-directory"
    audit_dir.mkdir()
    remote = FakeRemote("subq", result="remote answer")
    local = FakeLocal([f"DELEGATE replace secret {API_KEY} in the billing worker"])
    router = await Outfall.init(
        _cfg(tmp_path, audit_path=str(audit_dir)),
        RouterDeps(local=local, remotes=[remote]),
    )
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "our payments service needs its credentials rotated"}],
        )
    finally:
        await router.stop()

    assert remote.calls == [], "the crossing must be refused when the audit log is unwritable"
    assert result.crossed is False
    assert _crossing_rows(tmp_path) == []
    assert "audit" in result.text.lower()


# ---------------------------------------------------------------------------
# 2. P1: returned tool calls must respect tool_choice ("none" / named)
# ---------------------------------------------------------------------------


async def test_tool_choice_none_relays_no_call_from_a_local_worker(tmp_path) -> None:
    """`tool_choice: "none"` promises prose; a returned call must not be relayed."""
    call = {
        "id": "call_x",
        "type": "function",
        "function": {"name": "bash", "arguments": '{"command": "rm -rf /tmp/x"}'},
    }
    local = FakeLocal(
        [GenerateResult(text="", tool_calls=[call], finish_reason="tool_calls", model_id="fake-1.5b")]
    )
    router = await Outfall.init(
        _cfg(tmp_path, audit_path=tmp_path / "audit.jsonl"),
        RouterDeps(local=local),
    )
    try:
        result = await router.chat_messages(
            [
                {"role": "user", "content": "summarise the work so far"},
                {"role": "assistant", "content": "", "tool_calls": [HISTORY_CALL]},
                {"role": "tool", "tool_call_id": "call_hist", "content": "ok"},
            ],
            ChatMessagesOptions(tools=TOOLS, tool_choice="none"),
        )
    finally:
        await router.stop()

    assert not result.tool_calls, (
        "tool_choice none was requested, yet the router relayed a tool call"
    )


@respx.mock
async def test_completion_host_tool_choice_none_refuses_a_history_tool_call() -> None:
    """The completion parser must not accept a history-name call under `none`."""
    base = "http://worker.test/v1"
    respx.post(f"{base}/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "text": '[{"name": "bash", "arguments": {"command": "ls"}}]',
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )
    )
    provider = CompletionHostProvider(base, "m")
    await provider.load("m")
    messages = [
        {"role": "user", "content": "summarise the work so far"},
        {"role": "assistant", "content": "", "tool_calls": [HISTORY_CALL]},
        {"role": "tool", "tool_call_id": "call_hist", "content": "ok"},
    ]
    try:
        result = await provider.generate(
            messages, GenerateOptions(tools=TOOLS, tool_choice="none")
        )
    finally:
        await provider.unload()

    assert not result.tool_calls, (
        "a call for a history tool was accepted even though tool_choice was none"
    )


@respx.mock
async def test_completion_host_named_tool_choice_grammar_false_refuses_another_history_tool() -> None:
    """A named tool choice narrows the allowed set; history must not widen it."""
    base = "http://worker.test/v1"
    respx.post(f"{base}/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "text": '[{"name": "bash", "arguments": {"command": "ls"}}]',
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )
    )
    provider = CompletionHostProvider(base, "m", grammar=False)
    await provider.load("m")
    messages = [
        {"role": "user", "content": "write the file"},
        {"role": "assistant", "content": "", "tool_calls": [HISTORY_CALL]},
        {"role": "tool", "tool_call_id": "call_hist", "content": "ok"},
    ]
    try:
        result = await provider.generate(
            messages,
            GenerateOptions(
                tools=TOOLS,
                tool_choice={"type": "function", "function": {"name": "write"}},
            ),
        )
    finally:
        await provider.unload()

    assert not result.tool_calls, (
        "a call for a non-forced tool from history was accepted under a named tool_choice"
    )


# ---------------------------------------------------------------------------
# 3. P1: real GGUF metadata (large tokenizer string arrays) must be read
# ---------------------------------------------------------------------------


def _gguf_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _gguf_kv(key: str, vtype: int, payload: bytes) -> bytes:
    return _gguf_string(key) + struct.pack("<I", vtype) + payload


def _write_realistic_gguf(path: pathlib.Path, *, tokens_before: bool) -> pathlib.Path:
    """A Granite-like GGUF: wanted keys plus a vocabulary string array.

    Real GGUF files carry `tokenizer.ggml.tokens` as an array of tens of
    thousands of strings. `_skip_value` raises on string arrays larger than
    1024 entries, and `read_gguf_metadata` returned `{}` on any exception —
    discarding keys it had already parsed.
    """
    wanted = [
        _gguf_kv("general.architecture", 8, _gguf_string("granite")),
        _gguf_kv("granite.block_count", 4, struct.pack("<I", 40)),
        _gguf_kv("granite.attention.head_count", 4, struct.pack("<I", 32)),
        _gguf_kv("granite.attention.head_count_kv", 4, struct.pack("<I", 8)),
        _gguf_kv("granite.embedding_length", 4, struct.pack("<I", 4096)),
        _gguf_kv("granite.context_length", 4, struct.pack("<I", 131072)),
    ]
    vocab_count = 2000
    vocab_array = (
        struct.pack("<I", 8)
        + struct.pack("<Q", vocab_count)
        + b"".join(_gguf_string(f"tok{i}") for i in range(vocab_count))
    )
    tokens_kv = _gguf_kv("tokenizer.ggml.tokens", 9, vocab_array)
    parts = [tokens_kv, *wanted] if tokens_before else [*wanted, tokens_kv]
    header = (
        b"GGUF"
        + struct.pack("<I", 3)
        + struct.pack("<Q", 0)
        + struct.pack("<Q", len(parts))
    )
    path.write_bytes(header + b"".join(parts))
    return path


@pytest.mark.parametrize("tokens_before", [False, True])
def test_real_gguf_metadata_survives_a_large_tokenizer_string_array(
    tmp_path, tokens_before: bool
) -> None:
    path = _write_realistic_gguf(
        pathlib.Path(tmp_path) / "granite.gguf", tokens_before=tokens_before
    )
    meta = read_gguf_metadata(str(path))
    assert meta.get("architecture") == "granite", meta
    assert meta.get("block_count") == 40
    assert meta.get("head_count_kv") == 8
    assert meta.get("embedding_length") == 4096
    assert meta.get("context_length") == 131072
    # The measured Granite-4.2-8B q8_0 KV cost from the handoff.
    assert kv_bytes_per_token(meta, "q8_0") == 87040


def test_planner_keeps_24k_on_8gb_with_a_realistic_gguf(tmp_path) -> None:
    """Handoff measurement: 24576 ctx fits 8 GB with q8_0 KV + FA."""
    path = _write_realistic_gguf(pathlib.Path(tmp_path) / "granite.gguf", tokens_before=False)
    plan = plan_llama_context(
        str(path),
        24576,
        -1,
        gpu=True,
        gpu_memory_gb=8.0,
        kv_cache_type="q8_0",
        flash_attn=True,
        model_size_bytes=5_100_000_000,
    )
    assert plan.n_gpu_layers == -1
    assert plan.n_ctx == 24576, (
        f"context capped to {plan.n_ctx}: metadata was discarded and the 8B fallback constant used"
    )
    assert plan.kv_bytes_per_token == 87040
    assert plan.estimated_vram_bytes <= int(8.0 * 1024**3)
