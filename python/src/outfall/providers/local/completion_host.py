"""A worker host that is only a completion engine.

Nothing is rendered or parsed on the far side: outfall sends the prompt bytes
from `contracts/worker_protocol.py` and reads the reply with the same module's
parser. That is the arrangement in which "what we trained is what we run" is a
property of the code rather than a hope, and it is the only arrangement that
survives what the runtimes actually do — see the protocol module's docstring for
the measurements.

Speaks to any OpenAI-compatible `/completions` endpoint: a managed or remote
llama.cpp server, vLLM, TGI, a codespace. Chat-shaped hosts that do their own
templating are `local.provider: "openai"`.
"""

from __future__ import annotations

import re
import time
from bisect import bisect_right
from collections import deque
from collections.abc import Iterator
from typing import Any, Literal, Protocol

import httpx

from outfall.contracts.tool_calls import normalize_tool_calls
from outfall.contracts.tool_grammar import tool_call_grammar
from outfall.contracts.tool_surface import forced_tool_name, tools_for_choice
from outfall.contracts.worker_protocol import (
    clean_local_output,
    history_tool_names,
    offered_tool_names,
    parse_worker_reply,
    render_worker_prompt,
    strip_template_tokens,
)
from outfall.providers.health import redact_error_text, register_secret
from outfall.providers.remote.base import TokenCallback, _elapsed, _run_token_cb
from outfall.providers.remote.sse import iter_sse_json

from .base import (
    FilteredTokenCallback,
    GenerateOptions,
    GenerateResult,
    ILocalProvider,
    LoadOptions,
    ModelStats,
)

DEFAULT_N_CTX = 8192
#: Output cap when a caller passes none. Measured on the CPU box (tester report
#: 2026-12-21, round 3): without a cap Llama-3.2-3B ran 2,050 tokens / 281 s of
#: repeated JSON on one turn, while a 900-token cap finished a page in 8 s and a
#: small file/app needs ~700-1200 tokens. 1024 bounds a runaway and still fits a
#: real tool call; an explicit caller value wins.
DEFAULT_MAX_TOKENS = 1024
STOP_SEQUENCES = ["<|end|>"]
CONNECT_TIMEOUT_SEC = 15.0
WRITE_TIMEOUT_SEC = 60.0
#: How long `/props` may take before the host is treated as a bare completion engine.
PROPS_TIMEOUT_SEC = 3.0


def _allowed_call_names(tools: Any, messages: list[dict], tool_choice: Any) -> set[str]:
    """Tool names a reply may call under the caller's `tool_choice` policy.

    * `none` forbids every call, including one from conversation history;
    * a named tool admits only that tool — history never widens it;
    * `auto` / `required` / absent keep the offered surface plus names already
      called in this conversation.
    """
    if tool_choice == "none":
        return set()
    offered = offered_tool_names(tools)
    forced = forced_tool_name(tool_choice)
    if forced is not None:
        return offered & {forced}
    return offered | history_tool_names(messages)


def _parse_allowed_calls(
    text: str, allowed: set[str], *, max_calls: int | None
) -> tuple[str, list[dict[str, Any]]]:
    """Parse a serialized call under the turn's policy, capped when asked."""
    if not text or not allowed:
        return text, []
    reply = parse_worker_reply(text, None, extra_names=allowed)
    calls = list(reply.tool_calls)
    if not calls:
        return text, []
    if max_calls == 1 and len(calls) > 1:
        calls = calls[:1]
    return reply.text, calls


def _parse_and_clean_reply(
    text: str, allowed: set[str], *, max_calls: int | None
) -> tuple[str, list[dict[str, Any]], bool]:
    """Classify a local reply as a call or prose, then clean its prose.

    Returns `(text, calls, classified)`; `classified` is true when the whole
    reply was recognised as a call (relayed or, under a probe set such as
    `tool_choice: none`, forbidden), so a streaming caller knows not to play
    the raw bytes as content.

    Parsing runs before the aggressive hygiene cut: a serialized or tagged call
    whose string arguments contain a template end token or control tag must not
    be truncated mid-payload (`parse_worker_reply` trims only *edge* template
    markers). Only when the reply is not a call is it cleaned (`clean_local_output`:
    leading wrapper trim, cut at the first `TURN_END_TOKENS` marker, strip
    template tags), then parsed again — which recovers a call wrapped in template
    tags (``<|assistant|>[{...}]<|end|>``). Hygiene is applied once;
    `strip_template_tokens` is not idempotent for input where removing a token
    would form another one.
    """
    if not text:
        return "", [], False
    reply_text, calls = _parse_allowed_calls(text, allowed, max_calls=max_calls)
    if calls:
        return strip_template_tokens(reply_text), calls, True
    clean = clean_local_output(text)
    if clean != text:
        reply_text, calls = _parse_allowed_calls(clean, allowed, max_calls=max_calls)
        if calls:
            return reply_text, calls, True
    return clean, [], False


class _TokenSink(Protocol):
    async def feed(self, chunk: str) -> None: ...


#: Parser accepted call starts for a whole-reply call (besides a leading
#: wrapper): JSON object/array, a ``` fence, or the canonical ``name {…}``
#: prefixed form for an offered/extra tool name. The lookahead streams plain
#: prose live and keeps buffering only while the prefix could still become one.
_TAG_OPENERS = ("<|tool_call|>", "<|tool|>")
_TAG_CLOSERS = ("<|/tool_call|>", "<|/tool|>")
_MAX_CALL_PREFIX_CHARS = 400
_MAX_CLOSER_LEN = max(len(tok) for tok in _TAG_CLOSERS)
#: Wrapper matching and the "could this still become a wrapper" check depend
#: only on a short prefix (the longest wrapper is 45 chars), so lookahead never
#: needs to materialize a huge pending buffer just to inspect its head.
_LOOKAHEAD_HEAD_CHARS = 64
_ASCII_NAME_START = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_"
)
_NAME_REST_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.:-"
)
_PIPE_BODY_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_ /-"
)
_WRAPPER_PIPE_RE = re.compile(
    r"<\|[A-Za-z0-9_ /\-]{1,40}\|>|</\|[A-Za-z0-9_ /\-]{1,40}\|>"
)
_WRAPPER_ANGLE_TAGS = (
    "</response>",
    "<assistant>",
    "</assistant>",
    "<" + "think" + ">",
    "</" + "think" + ">",
)
_LOOKAHEAD_WRAPPER_RE = re.compile(
    r"^(?:"
    + _WRAPPER_PIPE_RE.pattern
    + "|"
    + "|".join(
        re.escape(tag) for tag in sorted(_WRAPPER_ANGLE_TAGS, key=len, reverse=True)
    )
    + ")"
)


def _could_be_lookahead_wrapper(rem: str) -> bool:
    """Whether `rem` could still become a leading parser/hygiene wrapper."""
    if rem.startswith("<|"):
        body = rem[2:]
        if "|>" in body:
            return False
        check = body[:-1] if body.endswith("|") else body
        if len(check) > 40:
            return False
        return all(ch in _PIPE_BODY_CHARS for ch in check)
    if rem.startswith("</|"):
        body = rem[3:]
        if "|>" in body:
            return False
        check = body[:-1] if body.endswith("|") else body
        if len(check) > 40:
            return False
        return all(ch in _PIPE_BODY_CHARS for ch in check)
    return any(tag.startswith(rem) for tag in _WRAPPER_ANGLE_TAGS)


class _PrefixedCallTracker:
    """Incremental `_prefixed_call_status` over an append-only prefix.

    Tracks the name against the allowed candidates one character at a time and
    then only the whitespace run after an allowed name, so a char-fed
    `bash ...` lookahead is linear instead of rescanning the prefix per feed.
    """

    __slots__ = ("_candidates", "_pos", "_stage", "_status")

    def __init__(self, allowed_lower: set[str]) -> None:
        self._candidates = frozenset(allowed_lower)
        self._pos = 0
        self._stage = "name"  # "name" -> "ws" -> "terminal"
        self._status = "wait"

    @property
    def status(self) -> str:
        return self._status

    def _finish(self, status: str) -> str:
        self._stage = "terminal"
        self._status = status
        return status

    def feed(self, text: str) -> str:
        if not text or self._stage == "terminal":
            return self._status
        if self._stage == "name" and self._pos == 0 and text[0] not in _ASCII_NAME_START:
            return self._finish("prose")
        for ch in text:
            if self._stage == "name":
                if self._pos == 0:
                    if ch not in _ASCII_NAME_START:
                        return self._finish("prose")
                    lower = ch.lower()
                    self._candidates = frozenset(
                        c for c in self._candidates if c and c[0] == lower
                    )
                    if not self._candidates:
                        return self._finish("prose")
                    self._pos = 1
                    continue
                if ch in _NAME_REST_CHARS:
                    lower = ch.lower()
                    pos = self._pos
                    self._candidates = frozenset(
                        c
                        for c in self._candidates
                        if len(c) > pos and c[pos] == lower
                    )
                    if not self._candidates:
                        return self._finish("prose")
                    self._pos = pos + 1
                    continue
                # A name boundary: the name must be an allowed tool verbatim.
                if not any(len(c) == self._pos for c in self._candidates):
                    return self._finish("prose")
                self._stage = "ws"
                if ch in "{(":
                    return self._finish("call")
                if not ch.isspace():
                    return self._finish("prose")
                continue
            if ch.isspace():
                continue
            if ch in "{(":
                return self._finish("call")
            return self._finish("prose")
        return self._status


def _prefixed_call_status(text: str, allowed_lower: set[str]) -> str:
    """Classify a prefix that starts with a name char for `_PREFIXED_CALL_RE`.

    Returns "call" when the prefix is the canonical ``name {…}`` / ``name (…)``
    start for an allowed name, "wait" when more bytes could still make it so,
    and "prose" once it cannot.
    """
    if not text or text[0] not in _ASCII_NAME_START:
        return "prose"
    return _PrefixedCallTracker(allowed_lower).feed(text)


def _find_opener(text: str) -> int:
    best = -1
    for opener in _TAG_OPENERS:
        idx = text.find(opener)
        if idx != -1 and (best == -1 or idx < best):
            best = idx
    return best


def _partial_suffix_len(text: str, tokens: tuple[str, ...]) -> int:
    limit = min(len(text), max(len(token) for token in tokens) - 1)
    for length in range(limit, 0, -1):
        suffix = text[-length:]
        if any(token.startswith(suffix) for token in tokens):
            return length
    return 0


class _PendingBuffer:
    """Amortized text buffer for `_StreamingReplySink` lookahead pending bytes.

    Chunks are appended in O(1); leading whitespace and matched wrappers are
    dropped from the front, and only the bounded head is materialized for
    lookahead classification.
    """

    __slots__ = ("_parts", "_len")

    def __init__(self) -> None:
        self._parts: deque[str] = deque()
        self._len = 0

    def __bool__(self) -> bool:
        return self._len > 0

    @property
    def length(self) -> int:
        return self._len

    def first(self) -> str:
        return self._parts[0][0] if self._parts else ""

    def __iter__(self) -> Iterator[str]:
        return iter(self._parts)

    def append(self, text: str) -> None:
        if not text:
            return
        self._parts.append(text)
        self._len += len(text)

    def clear(self) -> None:
        self._parts.clear()
        self._len = 0

    def lstrip(self) -> None:
        if self._parts and not self._parts[0][0].isspace():
            return
        while self._parts:
            first = self._parts[0]
            stripped = first.lstrip()
            if stripped:
                dropped = len(first) - len(stripped)
                if dropped:
                    self._parts[0] = stripped
                    self._len -= dropped
                return
            self._len -= len(first)
            self._parts.popleft()

    def drop(self, count: int) -> None:
        while count > 0 and self._parts:
            first = self._parts[0]
            if len(first) <= count:
                count -= len(first)
                self._len -= len(first)
                self._parts.popleft()
            else:
                self._parts[0] = first[count:]
                self._len -= count
                count = 0

    def head(self, limit: int) -> str:
        if limit <= 0 or not self._parts:
            return ""
        out: list[str] = []
        remaining = limit
        for part in self._parts:
            if len(part) <= remaining:
                out.append(part)
                remaining -= len(part)
                if remaining <= 0:
                    break
            else:
                out.append(part[:remaining])
                break
        return "".join(out)

    def text(self) -> str:
        return "".join(self._parts)


class _HeldBuffer:
    """Amortized append + absolute-offset slice for `_LiveReplyEmitter._held`.

    A char-fed held span grows one character per feed, so `str +=` would copy
    the whole prefix every time; parts are kept and sliced only when a closer
    or state transition needs the bytes.
    """

    __slots__ = ("_parts", "_ends", "_len")

    def __init__(self, text: str = "") -> None:
        self._parts: list[str] = []
        self._ends: list[int] = []
        self._len = 0
        if text:
            self.append(text)

    @property
    def length(self) -> int:
        return self._len

    def append(self, text: str) -> None:
        if not text:
            return
        self._parts.append(text)
        self._len += len(text)
        self._ends.append(self._len)

    def clear(self) -> None:
        self._parts.clear()
        self._ends.clear()
        self._len = 0

    def text(self) -> str:
        return "".join(self._parts)

    def slice(self, start: int, end: int) -> str:
        if start < 0:
            start = 0
        if end > self._len:
            end = self._len
        if start >= end:
            return ""
        if start == 0 and end == self._len:
            return self.text()
        i = bisect_right(self._ends, start)
        chunk_start = self._ends[i - 1] if i > 0 else 0
        first = self._parts[i]
        offset = start - chunk_start
        remaining = end - start
        if len(first) - offset >= remaining:
            return first[offset : offset + remaining]
        out = [first[offset:]]
        remaining -= len(first) - offset
        i += 1
        while remaining > 0 and i < len(self._parts):
            part = self._parts[i]
            if len(part) <= remaining:
                out.append(part)
                remaining -= len(part)
            else:
                out.append(part[:remaining])
                remaining = 0
            i += 1
        return "".join(out)


class _LiveReplyEmitter:
    """Streaming local reply emitter with tag-call protection.

    Plain prose reaches `FilteredTokenCallback` as soon as the lookahead proves
    the reply cannot be a whole-reply JSON/fence/prefixed call. A tagged
    `<|tool_call|>` span may still follow a short action report, so bytes from a
    possible opener are held until validity is known: a closed valid span with
    only whitespace after it is suppressed (the action-report prefix was already
    emitted); anything invalid is flushed through the same hygiene filter as
    prose, preserving `"".join(seen) == res.text`.
    """

    def __init__(
        self, on_token: TokenCallback, allowed: set[str], max_calls: int | None
    ) -> None:
        self._filter = FilteredTokenCallback(on_token)
        self._allowed = set(allowed)
        self._max_calls = max_calls
        self._guard_active = True
        self._state = "scan"
        self._pending = ""
        self._held = _HeldBuffer()
        self._opener = ""
        self._span_start = 0
        self._closer_search_from = 0
        self._after_pos = 0
        self._index = 0
        self._last_non_ws = -1

    async def _release(self, text: str) -> None:
        if not text:
            return
        for ch in text:
            if not ch.isspace():
                self._last_non_ws = self._index
            self._index += 1
        await self._filter.feed(text)

    def _span_is_valid_call(self, body: str) -> bool:
        if not body.strip():
            return False
        span = f"<|tool_call|>{body}<|/tool_call|>"
        reply = parse_worker_reply(span, None, extra_names=self._allowed)
        return bool(reply.tool_calls)

    async def feed(self, chunk: str) -> None:
        if not chunk:
            return
        if not self._guard_active:
            await self._filter.feed(chunk)
            return
        if self._state == "scan":
            await self._feed_scan(chunk)
        else:
            self._held.append(chunk)
            await self._advance_hold()

    async def _feed_scan(self, chunk: str) -> None:
        buf = self._pending + chunk
        self._pending = ""
        while buf:
            idx = _find_opener(buf)
            if idx == -1:
                hold = _partial_suffix_len(buf, _TAG_OPENERS)
                safe = len(buf) - hold
                await self._release(buf[:safe])
                self._pending = buf[safe:]
                return
            if idx > 0:
                await self._release(buf[:idx])
                buf = buf[idx:]
            if self._last_non_ws + 1 > _MAX_CALL_PREFIX_CHARS:
                self._guard_active = False
                await self._release(buf)
                return
            opener = next(o for o in _TAG_OPENERS if buf.startswith(o))
            self._state = "in_tag"
            self._opener = opener
            self._held.clear()
            self._held.append(buf)
            self._span_start = 0
            self._closer_search_from = len(opener)
            await self._advance_hold()
            return

    async def _advance_hold(self) -> None:
        while True:
            if self._state == "in_tag":
                start = self._span_start + len(self._opener)
                held_len = self._held.length
                scan_from = max(start, self._closer_search_from)
                search = self._held.slice(scan_from, held_len)
                rel_idx = -1
                close_tok = ""
                for closer in _TAG_CLOSERS:
                    idx = search.find(closer)
                    if idx != -1 and (rel_idx == -1 or idx < rel_idx):
                        rel_idx = idx
                        close_tok = closer
                if rel_idx == -1:
                    # Resume near the tail: a closer that only became complete
                    # after this append can start at most len(closer)-1 bytes
                    # before the current end, so earlier bytes need no rescan.
                    self._closer_search_from = max(
                        start, held_len - (_MAX_CLOSER_LEN - 1)
                    )
                    return
                close_idx = scan_from + rel_idx
                span_end = close_idx + len(close_tok)
                body = self._held.slice(start, close_idx)
                if not self._span_is_valid_call(body):
                    await self._drop_guard(self._held.text())
                    return
                self._state = "after_tag"
                self._after_pos = span_end
                continue
            # after_tag: only whitespace or another opener may follow a valid span
            pos = self._after_pos
            n = self._held.length
            if pos >= n:
                return
            chunk = self._held.slice(pos, n)
            offset = 0
            while offset < len(chunk) and chunk[offset].isspace():
                offset += 1
            pos += offset
            self._after_pos = pos
            if pos >= n:
                return
            rest = chunk[offset:]
            opener = next((o for o in _TAG_OPENERS if rest.startswith(o)), None)
            if opener is not None:
                self._state = "in_tag"
                self._opener = opener
                self._span_start = pos
                self._closer_search_from = pos + len(opener)
                continue
            if any(o.startswith(rest) for o in _TAG_OPENERS):
                return
            await self._drop_guard(self._held.text())
            return

    async def _drop_guard(self, held: str) -> None:
        self._guard_active = False
        self._state = "scan"
        self._held.clear()
        self._pending = ""
        await self._release(held)

    async def finish(self, classified: bool) -> None:
        if self._guard_active:
            pending = self._held.text() if self._state != "scan" else self._pending
            self._held.clear()
            self._pending = ""
            if not classified:
                await self._release(pending)
            self._guard_active = False
            self._state = "scan"
        await self._filter.flush()


class _StreamingReplySink:
    """Bounded lookahead before live streaming a local completion reply.

    A serialized completion call is the whole reply: it begins with `[`, `{`, a
    fence, a prefixed tool name, or a tagged span after wrappers. Only that
    prefix keeps the stream buffered; plain prose releases its prefix and
    streams live (with `_LiveReplyEmitter` guarding a later tagged call).
    """

    def __init__(
        self, allowed: set[str], on_token: TokenCallback, max_calls: int | None
    ) -> None:
        self._allowed = set(allowed)
        self._allowed_lower = {
            name.lower()
            for name in self._allowed
            if name and name[0] in _ASCII_NAME_START and all(
                ch in _NAME_REST_CHARS for ch in name[1:]
            )
        }
        self._on_token = on_token
        self._max_calls = max_calls
        self._mode = "lookahead"
        self._pending = _PendingBuffer()
        self._emitter: _LiveReplyEmitter | None = None
        self._prefixed_tracker: _PrefixedCallTracker | None = None

    def _reset_prefixed(self) -> None:
        self._prefixed_tracker = None

    def _classify_prefixed(self) -> str:
        """Run the incremental prefixed-call classifier over pending bytes."""
        tracker = self._prefixed_tracker
        if tracker is None:
            tracker = _PrefixedCallTracker(self._allowed_lower)
            self._prefixed_tracker = tracker
            for part in self._pending:
                tracker.feed(part)
        return tracker.status

    async def _to_live(self) -> None:
        text = self._pending.text()
        self._pending.clear()
        self._mode = "live"
        self._reset_prefixed()
        self._emitter = _LiveReplyEmitter(
            self._on_token, self._allowed, self._max_calls
        )
        if text:
            await self._emitter.feed(text)

    async def _advance(self) -> None:
        while True:
            self._pending.lstrip()
            if not self._pending:
                return
            first = self._pending.first()
            if first == "<":
                head = self._pending.head(_LOOKAHEAD_HEAD_CHARS)
                match = _LOOKAHEAD_WRAPPER_RE.match(head)
                if match is not None:
                    self._pending.drop(match.end())
                    self._reset_prefixed()
                    continue
                if _could_be_lookahead_wrapper(head):
                    return
                await self._to_live()
                return
            if first in "[{":
                self._mode = "buffered"
                self._pending.clear()
                self._reset_prefixed()
                return
            if first == "`":
                head = self._pending.head(3)
                if head.startswith("```"):
                    self._mode = "buffered"
                    self._pending.clear()
                    self._reset_prefixed()
                    return
                if self._pending.length in (1, 2) and head == "`" * self._pending.length:
                    return
                await self._to_live()
                return
            if first in _ASCII_NAME_START:
                status = self._classify_prefixed()
                if status == "wait":
                    return
                if status == "call":
                    self._mode = "buffered"
                    self._pending.clear()
                    self._reset_prefixed()
                    return
            await self._to_live()
            return

    async def feed(self, chunk: str) -> None:
        if not chunk:
            return
        if self._mode == "buffered":
            return
        if self._mode == "live":
            assert self._emitter is not None
            await self._emitter.feed(chunk)
            return
        if self._prefixed_tracker is not None:
            self._prefixed_tracker.feed(chunk)
        self._pending.append(chunk)
        await self._advance()

    async def finish(self, classified: bool) -> bool:
        """Finish streaming; returns True when the live path already emitted."""
        if self._mode == "buffered":
            return False
        if self._mode == "lookahead":
            await self._to_live()
        assert self._emitter is not None
        await self._emitter.finish(classified)
        return True


def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _usage_counts(usage: Any) -> tuple[int, int]:
    if not isinstance(usage, dict):
        return 0, 0
    return _as_int(usage.get("prompt_tokens")), _as_int(usage.get("completion_tokens"))


class CompletionHostProvider(ILocalProvider):
    type = "completions"

    #: How long a probe result is trusted; `/api/status` polls every 10 s.
    PROBE_TTL_SEC = 10.0

    def __init__(
        self,
        base_url: str,
        model_id: str = "worker",
        timeout_sec: float | None = None,
        api_key: str | None = None,
        grammar: bool = True,
    ) -> None:
        self.model_id = model_id
        #: Send a GBNF grammar with a tools turn, so a malformed call cannot be
        #: sampled at all (docs/history/ROADMAP.md §2). Off is the baseline arm: the
        #: release bar is measured both ways, and a host that rejects an unknown
        #: `grammar` field needs a way out that is not a code change.
        self.grammar = grammar
        self._base_url = base_url.rstrip("/")
        root = self._base_url[:-3] if self._base_url.endswith("/v1") else self._base_url
        self._props_url = root.rstrip("/") + "/props"
        if api_key:
            # The worker's own key can be echoed by a proxy/host in an error
            # string; register it with the key scrubber like any remote key.
            register_secret(api_key)
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        # Same trap as the remote providers: httpx's 5s default would kill a
        # worker on a slow CPU or a slow link. The read phase is unlimited
        # unless a caller asks otherwise; the caller's cancel scope is the bound.
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers=headers,
            timeout=httpx.Timeout(
                connect=CONNECT_TIMEOUT_SEC,
                read=timeout_sec,
                write=WRITE_TIMEOUT_SEC,
                pool=CONNECT_TIMEOUT_SEC,
            ),
        )
        self._loaded = False
        self._n_ctx = DEFAULT_N_CTX
        self._total_tokens = 0
        self._total_latency_ms = 0
        self._calls = 0
        self._probe_at = 0.0
        self._probe_error: str | None = None
        #: None until `/props` is read; True when the host has a tool-aware template.
        self._native_tools: bool | None = None

    async def probe(self) -> None:
        """Confirm the host still answers; `stats()` reports what it found.

        A server behind a tunnel that died is not "ready", however it was
        launched. `GET /models` is served by llama.cpp and every
        OpenAI-compatible host, so this is the cheapest real check.
        """
        now = time.monotonic()
        if now - self._probe_at < self.PROBE_TTL_SEC:
            return
        self._probe_at = now
        try:
            res = await self._client.get("/models", timeout=3.0)
            res.raise_for_status()
            self._probe_error = None
        except Exception as err:  # noqa: BLE001 - any failure is "unreachable"
            self._probe_error = redact_error_text(str(err) or type(err).__name__)

    async def load(self, model_path: str, options: LoadOptions | None = None) -> None:
        if model_path:
            self.model_id = model_path
        if options and options.n_ctx:
            self._n_ctx = options.n_ctx
        # The template caps belong to the loaded model; re-probe after a load.
        self._native_tools = None
        self._loaded = True

    async def unload(self) -> None:
        self._loaded = False
        await self._client.aclose()

    async def _native_tool_support(self) -> bool:
        """Whether this host can run tool turns natively through its chat API.

        llama.cpp serves model-aware Jinja chat templates and OpenAI-shaped tool
        calls on `/v1/chat/completions`; `/props` declares when the model's
        template both describes tools and parses calls. When it does, using the
        host's own adapter is far more reliable than asking every model to mimic
        Outfall's completion protocol. A host without `/props` keeps the
        completion protocol unchanged.
        """
        if self._native_tools is not None:
            return self._native_tools
        try:
            res = await self._client.get(self._props_url, timeout=PROPS_TIMEOUT_SEC)
        except Exception:  # noqa: BLE001 - transient failure: try again next turn
            return False
        if res.status_code != 200:
            # Absent endpoint is a durable "no"; a 5xx/401 may be the host
            # starting up or a transient proxy error, so retry next turn.
            if res.status_code in (404, 405):
                self._native_tools = False
            return False
        try:
            data: Any = res.json()
        except ValueError:
            data = None
        caps = data.get("chat_template_caps") if isinstance(data, dict) else None
        supported = bool(
            isinstance(caps, dict)
            and caps.get("supports_tools")
            and caps.get("supports_tool_calls")
        )
        self._native_tools = supported
        return supported

    @staticmethod
    def _native_calls_allowed(
        calls: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        messages: list[dict],
        forced: str | None,
    ) -> bool:
        """Every relayed call names a tool this turn may call.

        The completion parser refuses a call for a tool nobody offered (or the
        conversation never used); the native path relays the host's parsed
        `tool_calls`, so it makes the same refusal. A named `tool_choice`
        narrows the surface to that tool, as the grammar does, and history does
        not widen a named choice.
        """
        if not calls:
            return True
        choice: Any = (
            {"type": "function", "function": {"name": forced}}
            if forced is not None
            else "auto"
        )
        allowed = _allowed_call_names(tools, messages, choice)
        return all(call["function"]["name"] in allowed for call in calls)

    async def _chat_once(
        self,
        messages: list[dict],
        tools: list[dict[str, Any]],
        opts: GenerateOptions,
        max_tokens: int,
    ) -> tuple[str, list[dict[str, Any]], int, int, str | None]:
        """One non-streamed OpenAI chat turn through the host's own template."""
        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "tools": tools,
            "max_tokens": max_tokens,
            "temperature": opts.temperature if opts.temperature is not None else 0.1,
            "stream": False,
            "cache_prompt": True,
        }
        for key, value in (
            ("tool_choice", opts.tool_choice),
            ("parallel_tool_calls", opts.parallel_tool_calls),
            ("top_p", opts.top_p),
            ("top_k", opts.top_k),
            ("stop", opts.stop),
            ("seed", opts.seed),
        ):
            if value is not None:
                body[key] = value
        response = await self._client.post("/chat/completions", json=body)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("chat response is not an object")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("chat response has no choices")
        choice = choices[0]
        if not isinstance(choice, dict):
            raise ValueError("chat choice is not an object")
        message = choice.get("message")
        if not isinstance(message, dict):
            raise ValueError("chat choice has no message")
        content = message.get("content")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") in (None, "text"):
                    part_text = part.get("text")
                    if isinstance(part_text, str):
                        parts.append(part_text)
            text = "".join(parts)
        else:
            text = ""
        # Content is returned as the host sent it: `generate()` classifies a
        # serialized call before hygiene cuts the text, so a template end token
        # inside a string argument cannot truncate the payload. Tool calls are
        # already structured and untouched.
        calls = normalize_tool_calls(message.get("tool_calls"))
        tokens_in, tokens_out = _usage_counts(data.get("usage"))
        finish = choice.get("finish_reason")
        return text, calls, tokens_in, tokens_out, finish if isinstance(finish, str) else None

    async def generate(
        self,
        messages: list[dict],
        options: GenerateOptions | None = None,
    ) -> GenerateResult:
        opts = options or GenerateOptions()
        start = time.perf_counter()
        # The surface the turn actually offers. `tool_choice: "none"` removes
        # it, a named tool narrows it, and the compact form keeps a small
        # worker's context for the conversation instead of the schemas.
        tools = tools_for_choice(opts.tools, opts.tool_choice) or None
        forced = forced_tool_name(opts.tool_choice)
        allowed = _allowed_call_names(tools, messages, opts.tool_choice)
        # Under `tool_choice: none` the model may still emit a call for a tool
        # it saw offered or used in history; those names let the parser
        # recognise and drop the forbidden call instead of surfacing JSON prose.
        probe_names = (
            offered_tool_names(opts.tools) | history_tool_names(messages)
            if opts.tool_choice == "none"
            else set()
        )
        max_calls = 1 if opts.parallel_tool_calls is False else None
        prompt = render_worker_prompt(messages, tools)
        # A caller's positive cap always wins; a missing or nonsensical value
        # falls back to the measured default rather than asking for 0 tokens.
        max_tokens = (
            opts.max_tokens
            if opts.max_tokens is not None and opts.max_tokens > 0
            else DEFAULT_MAX_TOKENS
        )
        # The model's own tool adapter beats any prompt we can write for it.
        # Only tool turns use this; plain turns keep the completion path.
        if tools and await self._native_tool_support():
            try:
                chat: tuple[str, list[dict[str, Any]], int, int, str | None] | None = (
                    await self._chat_once(messages, tools, opts, max_tokens)
                )
            except (httpx.HTTPError, ValueError, TypeError):
                chat = None
            if chat is not None and not self._native_calls_allowed(
                chat[1], tools, messages, forced
            ):
                chat = None
            if chat is not None:
                text, calls, tokens_in, tokens_out, finish = chat
                if calls:
                    # Structured native calls are relayed verbatim; only the
                    # accompanying prose is cleaned of template markers.
                    text = clean_local_output(text)
                else:
                    # Some templates/weights still answer with a serialized call
                    # in content (for example a fenced JSON object). The parser
                    # only accepts a canonical whole-reply call for a tool this
                    # turn may call, so malformed/ambiguous text remains prose.
                    text, calls, _classified = _parse_and_clean_reply(
                        text, allowed, max_calls=max_calls
                    )
                if max_calls == 1 and len(calls) > 1:
                    calls = calls[:1]
                must_call = opts.tool_choice == "required" or forced is not None
                if calls or not must_call:
                    latency_ms = _elapsed(start)
                    self._calls += 1
                    self._total_tokens += tokens_out
                    self._total_latency_ms += latency_ms
                    return GenerateResult(
                        text=text,
                        tool_calls=calls,
                        tokens_in=tokens_in,
                        tokens_out=tokens_out,
                        latency_ms=latency_ms,
                        model_id=self.model_id,
                        finish_reason="tool_calls" if calls else finish,
                    )
                # The harness said this turn must call; the host's native path
                # produced prose, so the grammar-constrained protocol gets the
                # turn (it cannot end without a call).
        body: dict[str, Any] = {
            "model": self.model_id,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": opts.temperature if opts.temperature is not None else 0.1,
            # The protocol terminator is never optional; the caller's stops ride
            # alongside it rather than replacing it.
            "stop": [*STOP_SEQUENCES, *(opts.stop or [])],
            "cache_prompt": True,
        }
        if opts.top_p is not None:
            body["top_p"] = opts.top_p
        if opts.top_k is not None:
            body["top_k"] = opts.top_k
        if opts.seed is not None:
            body["seed"] = opts.seed
        # llama.cpp constrains sampling to this grammar, which makes the
        # measured shape failures unsamplable rather than merely rejected
        # afterwards: a call cannot carry a fabricated result, name a tool
        # nobody offered, or invent an argument key. Prose stays reachable, so
        # whether to call at all remains the model's decision — unless the
        # caller used `tool_choice: "required"`, which is their decision, not
        # the router's.
        grammar = (
            tool_call_grammar(
                tools,
                require_call=bool(opts.tool_choice == "required" or forced is not None),
                max_calls=max_calls,
            )
            if self.grammar
            else None
        )
        if grammar is not None:
            body["grammar"] = grammar
        # A call is the *whole* reply, so a streamed prefix could be call text:
        # the caller would receive the JSON as content and then again as a call
        # (or, under `tool_choice: "none"`, as content even though the call is
        # dropped). A bounded lookahead buffers only a call-shaped prefix
        # (`[`, `{`, fence, prefixed tool name, or leading wrapper/tag); plain
        # prose releases its prefix and streams live, while a possible tagged
        # span later in prose is still held and classified before emission. A
        # turn where no call can form streams live through the hygiene filter.
        chunks: list[str] | None = None
        sink: _StreamingReplySink | None = None
        if opts.on_token and not tools:
            if allowed or probe_names:
                call_names = probe_names if opts.tool_choice == "none" else allowed
                sink = _StreamingReplySink(call_names, opts.on_token, max_calls)
                chunks, tokens_in, tokens_out, finish = await self._stream(body, sink)
                text = "".join(chunks)
            else:
                plain_live = FilteredTokenCallback(opts.on_token)
                raw_chunks, tokens_in, tokens_out, finish = await self._stream(
                    body, plain_live
                )
                text = "".join(raw_chunks)
                await plain_live.flush()
        else:
            text, tokens_in, tokens_out, finish = await self._once(body)

        # Local plain text can carry template end tokens and control tags
        # (measured on llama.cpp: `</|assistant|>`, `</response>`,
        # `</assistant>`, `<|task_end|>`, `<|deploy|>`, `</think>`). A call is
        # classified before the cut so a payload containing a tag is intact;
        # prose is then cut at the first end marker (dropping next-turn text)
        # and stripped of control tags.
        if opts.tool_choice == "none":
            # The caller forbade every call: never relay one, even for a tool
            # named in history. A completion that was only a call becomes empty
            # rather than surfacing as JSON prose; an action-report prefix stays.
            if probe_names:
                reply_text, _forbidden, classified = _parse_and_clean_reply(
                    text, probe_names, max_calls=max_calls
                )
            else:
                reply_text = clean_local_output(text)
                classified = False
            reply_calls: list[dict[str, Any]] = []
        else:
            reply_text, reply_calls, classified = _parse_and_clean_reply(
                text, allowed, max_calls=max_calls
            )
        if sink is not None and opts.on_token is not None:
            handled = await sink.finish(classified)
            if not handled:
                if classified:
                    # A call (relayed or forbidden) is not content: only a
                    # surviving action-report prefix reaches the caller, never
                    # the call bytes.
                    if reply_text:
                        await _run_token_cb(opts.on_token, reply_text)
                else:
                    # Prose: replay the streamed chunks through the same
                    # hygiene filter the live path uses, so streamed text ==
                    # result text.
                    stream_filter = FilteredTokenCallback(opts.on_token)
                    for piece in chunks or []:
                        await stream_filter.feed(piece)
                    await stream_filter.flush()
        latency_ms = _elapsed(start)
        self._calls += 1
        self._total_tokens += tokens_out
        self._total_latency_ms += latency_ms
        return GenerateResult(
            text=reply_text,
            tool_calls=reply_calls,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            model_id=self.model_id,
            finish_reason="tool_calls" if reply_calls else finish,
        )

    async def _once(self, body: dict[str, Any]) -> tuple[str, int, int, str | None]:
        response = await self._client.post("/completions", json=body)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("completion response is not an object")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("completion response has no choices")
        choice = choices[0]
        if not isinstance(choice, dict):
            raise ValueError("completion choice is not an object")
        raw_text = choice.get("text")
        tokens_in, tokens_out = _usage_counts(data.get("usage"))
        finish = choice.get("finish_reason")
        return (
            raw_text if isinstance(raw_text, str) else "",
            tokens_in,
            tokens_out,
            finish if isinstance(finish, str) else None,
        )

    async def _stream(
        self, body: dict[str, Any], sink: _TokenSink | None
    ) -> tuple[list[str], int, int, str | None]:
        payload = {**body, "stream": True, "stream_options": {"include_usage": True}}
        chunks: list[str] = []
        tokens_in = 0
        tokens_out = 0
        finish: str | None = None
        async with self._client.stream("POST", "/completions", json=payload) as response:
            response.raise_for_status()
            async for data in iter_sse_json(response.aiter_text()):
                if not isinstance(data, dict):
                    raise ValueError("completion stream chunk is not an object")
                usage = data.get("usage")
                if isinstance(usage, dict):
                    raw_in = usage.get("prompt_tokens")
                    if raw_in is not None:
                        tokens_in = _as_int(raw_in, tokens_in)
                    raw_out = usage.get("completion_tokens")
                    if raw_out is not None:
                        tokens_out = _as_int(raw_out, tokens_out)
                choices = data.get("choices")
                if choices is None:
                    continue
                if not isinstance(choices, list):
                    raise ValueError("completion stream chunk has invalid choices")
                if not choices:
                    continue
                choice = choices[0]
                if not isinstance(choice, dict):
                    raise ValueError("completion stream choice is not an object")
                piece = choice.get("text")
                if isinstance(piece, str) and piece:
                    chunks.append(piece)
                    if sink is not None:
                        await sink.feed(piece)
                reason = choice.get("finish_reason")
                if isinstance(reason, str) and reason:
                    finish = reason
        return chunks, tokens_in, tokens_out, finish

    def stats(self) -> ModelStats:
        status: Literal["ready", "loading", "error"]
        if self._probe_error is not None:
            status = "error"
        elif self._loaded:
            status = "ready"
        else:
            status = "loading"
        return ModelStats(
            model_id=self.model_id,
            status=status,
            context_max=self._n_ctx,
            total_tokens_generated=self._total_tokens,
            avg_latency_ms=self._total_latency_ms // self._calls if self._calls else 0,
            error=self._probe_error,
        )


__all__ = ["CompletionHostProvider"]
