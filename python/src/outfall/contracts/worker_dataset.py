"""Qwen4 adapter dataset schema — contract §11.1.

One row of the native chat/tool dataset authored for the Qwen4 worker. The
models are strict at the boundary: unknown fields, wrong enum values and
coerced scalars are rejected rather than silently accepted. `validated` defaults
to `False`; only the deterministic validator (`tools/rewrite_dataset/
qwen4_dataset.py`) may set it to `True`, and the validator always overwrites
whatever value a candidate file carried.

Ids are deterministic over kind + seed_key + normalised user text:

    qd_<kind>_<sha256 hex[:16]>

The contract's row table (contracts.md §11.1) specifies 16 hex characters. The
validator checks an authored id against this rule rather than silently
rewriting it: a mismatch is a row failure, and `validate_dataset` also rejects
duplicate ids.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

Qwen4DatasetKind = Literal[
    "answer",
    "delegate",
    "ask",
    "tool_call",
    "tool_result",
    "no_tool",
    "identity",
]
Qwen4Split = Literal["train", "test"]
Qwen4Source = Literal["savant-1.4-free"]

DATASET_KINDS: tuple[str, ...] = (
    "answer",
    "delegate",
    "ask",
    "tool_call",
    "tool_result",
    "no_tool",
    "identity",
)
DATASET_SPLITS: tuple[str, ...] = ("train", "test")
DATASET_SOURCE = "savant-1.4-free"

ID_RE = re.compile(r"^qd_(answer|delegate|ask|tool_call|tool_result|no_tool|identity)_[0-9a-f]{16}$")


class Qwen4Target(BaseModel):
    """Assistant reply: text and/or native tool calls (`tool_calls` only for tool_call)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    content: str
    tool_calls: list[dict[str, Any]] | None = None


class Qwen4Expect(BaseModel):
    """The one tool call a `tool_call` target must make."""

    model_config = ConfigDict(extra="forbid", strict=True)

    name: str
    arguments: dict[str, Any]


class Qwen4DatasetRow(BaseModel):
    """One row of `worker_outfall_qwen4.jsonl` (contract §11.1)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    id: str
    kind: Qwen4DatasetKind
    split: Qwen4Split
    seed_key: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    target: Qwen4Target
    keep: list[str]
    required_absent: list[str]
    local_tokens: list[str]
    expect: Qwen4Expect | None = None
    tags: list[str]
    source: Qwen4Source
    validated: bool = False


def _content_text(content: Any) -> str:
    """Text of a chat message content value (string or content-part list)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def normalise_text(text: str) -> str:
    """Normal form for deterministic ids and split-leak comparisons."""
    collapsed = " ".join(unicodedata.normalize("NFKC", text).split())
    return collapsed.casefold()


def normalised_user_text(messages: list[dict[str, Any]]) -> str:
    """All user-message text, normalised, joined in conversation order."""
    parts: list[str] = []
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "user":
            text = _content_text(message.get("content"))
            if text:
                parts.append(text)
    return normalise_text("\n".join(parts))


def deterministic_id(kind: str, seed_key: str, messages: list[dict[str, Any]]) -> str:
    """`qd_<kind>_<16 hex>` over kind + seed_key + normalised user text."""
    payload = json.dumps(
        [kind, seed_key, normalised_user_text(messages)],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"qd_{kind}_{digest}"


__all__ = [
    "DATASET_KINDS",
    "DATASET_SOURCE",
    "DATASET_SPLITS",
    "ID_RE",
    "Qwen4DatasetKind",
    "Qwen4DatasetRow",
    "Qwen4Expect",
    "Qwen4Source",
    "Qwen4Split",
    "Qwen4Target",
    "deterministic_id",
    "normalise_text",
    "normalised_user_text",
]
