"""The worker's own wire format — rendered and parsed here, not by the runtime.

A worker turn has exactly two moves: answer, or emit a tool call the harness will
run. A small model only makes those moves reliably if the bytes it sees at
inference are the bytes it was trained on, so the format belongs to outfall:

    <|system|>{system}<|tool|>[{"name":…,"description":…,"parameters":…}]<|/tool|><|end|>
    <|user|>{user}<|end|>
    <|tool|>{result}<|end|>
    <|assistant|>{text}<|tool_call|>[{"name":…,"arguments":…}]<|/tool_call|><|end|>
    <|assistant|>

Why the runtime is not allowed to do this — measured on phi4-mini with both
Ollama and llama.cpp:

* Both render tool definitions in OpenAI's wrapper shape
  (``{"type":"function","function":{…}}``) inside ``<|tool|>``. The model then
  mimics the wrapper — ``[{"type":"get_current_weather","function":{…}}]`` — or
  ignores the tools and answers prose. Rendered *bare*, it emits the call
  correctly (3/3 at temperature 0.7).
* Both hide *generated* special tokens from returned text, so a runtime-side
  parser has nothing to read while a runtime-side renderer has already corrupted
  the input.
* Neither runtime's chat endpoint returns tool calls for this model, so there is
  nothing to lean on.

So the host is treated as a completion engine: ``providers/local/completion_host``
sends these bytes and reads this parser's answer. The dataset builder
(``tools/rewrite_dataset/``, which grows the tools-shaped kinds next) imports the
same functions, so "what we trained is what we run" is a property of the code
rather than a hope — ``tests/worker_protocol_test.py`` pins the exact bytes.

Everything here is pure: no I/O, and safe to run on untrusted model output.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from outfall.contracts.tool_calls import ToolCall, arguments_text

#: Rendered when a caller offers tools but sends no system message. Microsoft's
#: Phi-4 template hangs the tools block off the system message; something has to
#: carry it, and this is the line the model's own runtime uses.
TOOLS_SYSTEM_LINE = "You are a helpful assistant with some tools."

#: Appended inside the system message whenever tools are offered, after the bare
#: definitions. Small models do not infer the call wire shape from the
#: definitions alone: field-tested on Phi-4-mini, Qwen2.5-Coder-1.5B and
#: Llama-3.2-3B with `tool_choice: auto`, all three answered in prose (often a
#: pseudo-call like ``write({...})``) while `required` worked; a bare definition
#: block is not a syntax lesson. This names the exact whole-reply shape and the
#: offered tools, and deliberately carries **no literal sample value** — a
#: placeholder like ``"path":"x"`` is copied verbatim as a real path (F13,
#: tester report 2026-12-21). Prose stays the default for no-tool turns, the
#: grammar keeps both branches reachable, and `tool_choice` still decides:
#: `none` removes the tools block (and this hint with it), `required` / a named
#: tool forces the call through the grammar.
CALL_SYNTAX_HINT = (
    "To call a tool, the whole reply must be only a JSON array of objects, each "
    'with "name" (one of: {names}) and "arguments" (an object of that tool\'s '
    "parameters); no other text. Call a tool only when one is needed; otherwise "
    "answer directly in plain text."
)


def call_syntax_hint(definitions: list[dict[str, Any]]) -> str:
    """The hint for a given tool surface, listing the offered names in order."""
    names: list[str] = []
    for definition in definitions:
        name = definition["name"]
        if name not in names:
            names.append(name)
    return CALL_SYNTAX_HINT.format(names=", ".join(names))

_OPEN_TAG = "<|tool_call|>"
_CLOSE_TAG = "<|/tool_call|>"
#: A tagged call span. The opener may also be the definitions opener `<|tool|>`:
#: a model that has just read the tools block mimics that tag for its own call
#: (measured on granite-4.0-1b: ``…index.html<|tool|>[{…}]<|/tool_call|>``).
_TAG_RE = re.compile(
    r"<\|(?:tool_call|tool)\|>(.*?)<\|/(?:tool_call|tool)\|>", re.DOTALL
)
#: How much narration may precede a tagged call and still be that call's turn.
#: "Successfully wrote to index.html" is an action report; a long answer with a
#: call appended is an answer containing an example. The tag itself is the
#: unambiguous part; this bound keeps the "whole reply is the action" spirit.
_MAX_CALL_PREFIX_CHARS = 400
_FENCE_RE = re.compile(r"^```[A-Za-z0-9_-]*\s*(.*?)\s*```$", re.DOTALL)
#: A whole reply that names the tool *and* repeats the canonical call object:
#: ``write {"name": "write", "arguments": {…}}`` (measured on granite-4.0-1b at
#: `tool_choice: auto`). The name prefix is redundant, which is what makes this
#: unambiguous: the inner object is the same whole-reply call the parser already
#: reads, and the prefix is a tool the caller offered. A pseudo-call without that
#: wrapper (``write({"path": "x"})``) stays prose — the F11/F13 refusal.
_PREFIXED_CALL_RE = re.compile(
    r"^(?P<name>[A-Za-z_][A-Za-z0-9_.:-]*)\s*(?:\(\s*(?P<wrapped>\{.*\})\s*\)|(?P<body>\{.*\}))\s*$",
    re.DOTALL,
)


@dataclass(frozen=True)
class WorkerReply:
    """What the worker said: either text, or calls for the harness to run."""

    kind: Literal["text", "tool_calls"]
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _text_of(content: Any) -> str:
    """Message content as text. Strings pass through; part-lists are joined."""
    if content is None:
        return ""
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
    return str(content)


def bare_definitions(tools: Any) -> list[dict[str, Any]]:
    """Tool definitions as the model reads them: name, description, parameters.

    Accepts OpenAI's wire shape (``{"type":"function","function":{…}}``) because
    that is what callers send, and bare entries because that is what this module
    also produces for dataset rows.
    """
    out: list[dict[str, Any]] = []
    if not isinstance(tools, list):
        return out
    for item in tools:
        if not isinstance(item, dict):
            continue
        fn_raw = item.get("function")
        fn: dict[str, Any] = fn_raw if isinstance(fn_raw, dict) else item
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        definition: dict[str, Any] = {"name": name}
        description = fn.get("description")
        if isinstance(description, str) and description:
            definition["description"] = description
        parameters = fn.get("parameters")
        definition["parameters"] = (
            parameters if isinstance(parameters, dict) else {"type": "object", "properties": {}}
        )
        out.append(definition)
    return out


def offered_tool_names(tools: Any) -> set[str]:
    """Names a caller actually offered. A call to anything else is not a call."""
    return {definition["name"] for definition in bare_definitions(tools)}


def _history_calls(raw: Any) -> list[dict[str, Any]]:
    """Assistant tool calls from history → the bare shape the prompt renders."""
    out: list[dict[str, Any]] = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        if not isinstance(item, dict):
            continue
        fn_raw = item.get("function")
        fn: dict[str, Any] = fn_raw if isinstance(fn_raw, dict) else item
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        args = fn.get("arguments")
        if isinstance(args, str):
            # A harness sends arguments as JSON text; render them as objects the
            # way the model emits them. A malformed string is left as-is — the
            # prompt should show what actually happened, not a repaired version.
            with contextlib.suppress(json.JSONDecodeError):
                args = json.loads(args)
        out.append({"name": name, "arguments": args if args is not None else {}})
    return out


def history_tool_names(messages: Iterable[dict]) -> set[str]:
    """Tool names already called in this conversation.

    A harness may send tool history without re-sending definitions; a call to a
    tool the conversation has already used is still a call.
    """
    names: set[str] = set()
    for message in messages:
        if isinstance(message, dict):
            names.update(call["name"] for call in _history_calls(message.get("tool_calls")))
    return names


def render_worker_prompt(messages: list[dict], tools: Any = None) -> str:
    """The exact bytes for one worker turn, ending in the assistant header."""
    definitions = bare_definitions(tools)
    parts: list[str] = []
    tools_placed = False

    def block() -> str:
        return f"<|tool|>{json.dumps(definitions, ensure_ascii=False)}<|/tool|>"

    def tools_section() -> str:
        # The definitions alone are a description of the tools, not a lesson in
        # the wire shape. The hint rides with the block, so it exists only when
        # tools are offered and lists only the names this turn actually offers.
        return f"{block()}\n{call_syntax_hint(definitions)}"

    has_system = any(
        isinstance(message, dict) and message.get("role") == "system" for message in messages
    )
    if definitions and not has_system:
        parts.append(f"<|system|>{TOOLS_SYSTEM_LINE}{tools_section()}<|end|>")
        tools_placed = True

    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = _text_of(message.get("content"))
        if role == "system":
            if definitions and not tools_placed:
                parts.append(f"<|system|>{content or TOOLS_SYSTEM_LINE}{tools_section()}<|end|>")
                tools_placed = True
            else:
                parts.append(f"<|system|>{content}<|end|>")
        elif role == "tool":
            parts.append(f"<|tool|>{content}<|end|>")
        elif role == "assistant":
            calls = _history_calls(message.get("tool_calls"))
            rendered = f"<|assistant|>{content}"
            if calls:
                rendered += f"{_OPEN_TAG}{json.dumps(calls, ensure_ascii=False)}{_CLOSE_TAG}"
            parts.append(rendered + "<|end|>")
        else:
            parts.append(f"<|{role or 'user'}|>{content}<|end|>")

    parts.append("<|assistant|>")
    return "".join(parts)


#: Template end-of-turn markers that a chat runtime can leave in returned
#: text. In a chat reply these are never legitimate content: once the model
#: emits one its turn has ended and anything after it is template echo or the
#: next turn's prompt. Measured on llama.cpp b11724 (Quadro M4000, 2026-12-22):
#: Granite-4.2-8B plain-text replies came back as ``pong</|assistant|>``,
#: ``4</response>`` and ``96</|assistant|>  What is 12 * 8?``. Granite-4.2-3B
#: (2026-12-25) ends plain replies with the pipe-less ``</assistant>``.
#:
#: ``</s>`` is the one *conditional* marker: it is also a common HTML/SGML
#: close tag, so it only ends the turn when it trails the reply (only
#: whitespace after it). An inline ``HTML <s>old</s> new`` is content and is
#: never cut.
TEMPLATE_END_TOKENS: tuple[str, ...] = (
    "</|assistant|>",
    "</assistant>",
    "</response>",
    "<|im_end|>",
    "<|eot_id|>",
    "<|end|>",
    "<|endoftext|>",
    "</s>",
)
#: The shared terminal turn markers: the template end tokens plus the measured
#: local turn-end tokens (`<|task_end|>`, `<|deploy|>`). A provider cuts a local
#: reply at the first one, matching the router's `clean_worker_output` cut, so
#: output that reaches the router still carries the marker the router splits
#: repeated turns on (`DELEGATE …<|task_end|>DELEGATE …`). `</s>` stays
#: conditional (trailing only) — see `strip_template_end_tokens`.
TURN_END_TOKENS: tuple[str, ...] = TEMPLATE_END_TOKENS + (
    "<|task_end|>",
    "<|deploy|>",
)
#: Tokens that end the turn wherever they appear, and the subset that is only
#: an end marker when it trails the reply.
_UNCONDITIONAL_END_TOKENS: tuple[str, ...] = tuple(
    token for token in TURN_END_TOKENS if token != "</s>"
)
_CONDITIONAL_END_TOKEN = "</s>"
_MAX_TEMPLATE_END_TOKEN_LEN = max(len(token) for token in TURN_END_TOKENS)


def _trim_dangling_token_fragment(text: str) -> str:
    """Drop an incomplete ``<|`` / ``</`` opener left before a cut marker.

    ``<|<|task_end|>`` cuts before ``<|task_end|>`` and leaves the dangling
    ``<|``; that prefix is template debris (not content) and must not surface
    as prose.
    """
    while text.endswith("<|") or text.endswith("</"):
        text = text[:-2]
    return text


def _last_non_ws_index(text: str) -> int:
    for idx in range(len(text) - 1, -1, -1):
        if not text[idx].isspace():
            return idx
    return -1


def _first_end_token(text: str) -> int:
    """Index of the earliest effective template end token in `text`, or -1."""
    cut = -1
    for token in _UNCONDITIONAL_END_TOKENS:
        idx = text.find(token)
        if idx != -1 and (cut == -1 or idx < cut):
            cut = idx
    last_non_ws = _last_non_ws_index(text)
    token = _CONDITIONAL_END_TOKEN
    pos = 0
    while True:
        idx = text.find(token, pos)
        if idx == -1:
            break
        if last_non_ws < idx + len(token):
            # Trailing `</s>`: the turn really ended here.
            if cut == -1 or idx < cut:
                cut = idx
            break
        pos = idx + len(token)
    return cut


def strip_template_end_tokens(text: str | None) -> str:
    """Cut a local model reply at its first template end-of-turn token.

    Exact, case-sensitive scan over the fixed `TEMPLATE_END_TOKENS` list, so
    the cost is O(n) and ordinary text containing ``<`` or a partial tag (no
    complete end token) is returned unchanged. Splitting on the *first* token
    also drops any next-turn template text a server generated past its own
    end-of-turn marker. ``</s>`` is conditional: it cuts only when it trails
    the reply, so HTML/SGML ``<s>old</s> new`` is preserved.
    """
    if not text:
        return ""
    cut = _first_end_token(text)
    return text if cut == -1 else _trim_dangling_token_fragment(text[:cut])


def strip_trailing_end_tokens(text: str | None) -> str:
    """Trim template end-of-turn markers that *trail* the reply only.

    Unlike `strip_template_end_tokens`, this never cuts at a marker inside the
    body, so a tool-call payload whose string arguments contain an end token
    (``"content": "x</assistant>"``) is left intact. Call parsing runs on this
    trimmed view first: a marker after a serialized call is tolerated without
    the payload being truncated. Trailing whitespace is trimmed with each
    marker; the body between markers is untouched.
    """
    if not text:
        return ""
    trimmed = text.rstrip()
    changed = False
    while True:
        for token in TURN_END_TOKENS:
            if trimmed.endswith(token):
                trimmed = trimmed[: -len(token)].rstrip()
                changed = True
                break
        else:
            break
    return _trim_dangling_token_fragment(trimmed) if changed else trimmed


def _partial_token_suffix_len(text: str) -> int:
    """Length of the longest suffix of `text` that is a proper token prefix."""
    limit = min(len(text), _MAX_TEMPLATE_END_TOKEN_LEN - 1)
    for length in range(limit, 0, -1):
        suffix = text[-length:]
        if any(token.startswith(suffix) for token in TURN_END_TOKENS):
            return length
    return 0


def _split_held(text: str) -> tuple[str, str]:
    """Split the trailing hold of `text` into ``(pairs_run, partial)``.

    The hold is the longest partial end-token suffix plus any ``<|``/``</``
    fragments immediately before it: those fragments are trimmed when the
    suffix resolves to a cut marker, so they must stay buffered with it.
    `pairs_run` is the fragment run (a whole number of 2-char pairs) and
    `partial` the partial token suffix.
    """
    hold = _partial_token_suffix_len(text)
    end = len(text) - hold
    start = end
    while start >= 2 and text[start - 2 : start] in ("<|", "</"):
        start -= 2
    return text[start:end], text[end:]


def _hold_len(text: str) -> int:
    """Length of the trailing suffix `_split_held` keeps back."""
    pairs_run, partial = _split_held(text)
    return len(pairs_run) + len(partial)


class TemplateEndTokenFilter:
    """Bounded hold-back filter for a streamed local model reply.

    Emits every safe prefix immediately and holds back only a trailing suffix
    that could still become an end token, so an end token split across chunks
    is never emitted half-way; once one is seen nothing further is emitted.
    `</s>` is conditional (only ends the turn when it trails): a pending
    ``</s>`` holds until a non-whitespace byte proves it is content or the
    stream ends. `feed()` returns the safe prefix for a chunk and `flush()`
    returns the held suffix at end of stream. Ordinary text with no token
    prefix is passed through chunk-for-chunk unchanged; concatenating every
    emitted string equals `strip_template_end_tokens` of the full text for any
    chunk split.

    State is amortized/linear: the unbounded part of a hold is only a run of
    ``<|``/``</`` fragments, kept as a list of chunks and never rescanned;
    the partial token suffix is bounded by the longest token, and each feed
    scans only that suffix plus the new chunk.
    """

    def __init__(self) -> None:
        #: Runs of complete ``<|``/``</`` fragments held before `_partial`.
        self._pairs: list[str] = []
        #: A proper end-token prefix (bounded by `_MAX_TEMPLATE_END_TOKEN_LEN`).
        self._partial = ""
        self._ended = False
        #: Whether a trailing conditional `</s>` is held, awaiting proof.
        self._pending = False
        self._pending_ws = ""

    def _take_pairs(self) -> str:
        out = "".join(self._pairs)
        self._pairs = []
        return out

    @staticmethod
    def _normalize_pairs(chunks: list[str]) -> tuple[list[str], str]:
        """Rewrite a fragments-only hold as (pairs chunks, partial pair)."""
        if not chunks:
            return [], ""
        last = chunks[-1]
        if len(last) < 2:
            return list(chunks), ""
        partial = last[-2:]
        rest = last[:-2]
        out = list(chunks[:-1])
        if rest:
            out.append(rest)
        return out, partial

    def feed(self, chunk: str) -> str:
        if self._ended or not chunk:
            return ""
        if self._pending:
            if not chunk.strip():
                # Still only whitespace after `</s>`: it might be the end.
                self._pending_ws += chunk
                return ""
            # A non-whitespace byte proves the pending `</s>` was content:
            # everything held before it is now safe content, and the old
            # marker + whitespace + chunk are scanned fresh.
            prefix = self._take_pairs() + self._partial
            self._partial = ""
            window = _CONDITIONAL_END_TOKEN + self._pending_ws + chunk
            self._pending = False
            self._pending_ws = ""
            return prefix + self._process(window)
        window = self._partial + chunk
        self._partial = ""
        return self._process(window)

    def _consume_cut(self, pre: str) -> str:
        """Emit the trimmed prefix before a cut and end the stream."""
        trimmed = _trim_dangling_token_fragment(pre)
        if trimmed:
            out = self._take_pairs() + trimmed
        else:
            # The whole held pair run trails the cut and is trimmed with it.
            self._pairs = []
            out = ""
        self._partial = ""
        self._ended = True
        return out

    def _begin_pending(self, pre: str, trailing_ws: str) -> str:
        """Hold a trailing conditional `</s>` and emit the safe prefix."""
        w_pairs, w_partial = _split_held(pre)
        safe_len = len(pre) - len(w_pairs) - len(w_partial)
        if safe_len:
            out = self._take_pairs() + pre[:safe_len]
            self._pairs = [w_pairs] if w_pairs else []
            self._partial = w_partial
        elif w_partial:
            if w_pairs:
                self._pairs.append(w_pairs)
            self._partial = w_partial
            out = ""
        else:
            self._pairs, self._partial = self._normalize_pairs(self._pairs)
            out = ""
        self._pending = True
        self._pending_ws = trailing_ws
        return out

    def _hold_tail(self, window: str) -> str:
        """Emit the safe prefix of `window`, holding its trailing suffix."""
        w_pairs, w_partial = _split_held(window)
        safe_len = len(window) - len(w_pairs) - len(w_partial)
        if safe_len:
            out = self._take_pairs() + window[:safe_len]
            self._pairs = [w_pairs] if w_pairs else []
            self._partial = w_partial
            return out
        if w_partial:
            if w_pairs:
                self._pairs.append(w_pairs)
            self._partial = w_partial
        else:
            self._pairs, self._partial = self._normalize_pairs(self._pairs)
        return ""

    def _process(self, window: str) -> str:
        if not window:
            return self._hold_tail(window)
        u_idx = -1
        for token in _UNCONDITIONAL_END_TOKENS:
            idx = window.find(token)
            if idx != -1 and (u_idx == -1 or idx < u_idx):
                u_idx = idx
        c_idx = -1
        last_non_ws = _last_non_ws_index(window)
        pos = 0
        while u_idx == -1 or pos < u_idx:
            idx = window.find(_CONDITIONAL_END_TOKEN, pos)
            if idx == -1 or (u_idx != -1 and idx >= u_idx):
                break
            if last_non_ws < idx + len(_CONDITIONAL_END_TOKEN):
                c_idx = idx
                break
            pos = idx + len(_CONDITIONAL_END_TOKEN)
        if u_idx != -1 and (c_idx == -1 or u_idx < c_idx):
            return self._consume_cut(window[:u_idx])
        if c_idx != -1:
            return self._begin_pending(
                window[:c_idx], window[c_idx + len(_CONDITIONAL_END_TOKEN) :]
            )
        return self._hold_tail(window)

    def flush(self) -> str:
        if self._ended:
            self._pairs = []
            self._partial = ""
            self._pending = False
            self._pending_ws = ""
            return ""
        if self._pending:
            held = "".join(self._pairs) + self._partial
            out = _trim_dangling_token_fragment(held)
            self._pairs = []
            self._partial = ""
            self._pending = False
            self._pending_ws = ""
            self._ended = True
            return out
        out = "".join(self._pairs) + self._partial
        self._pairs = []
        self._partial = ""
        self._pending = False
        self._pending_ws = ""
        return out


#: Template / control tags a local runtime can leave in returned text. None is
#: legitimate answer content: the tags belong to the prompt template, not the
#: reply (measured on Granite/Qwen: raw ``<|task_end|>``, ``<|assistant|>``,
#: ``<|deploy|>``, ``</task>``, ``</think>``, and pipe tags the runtime does not hide).
#: Only unambiguous chat-template forms are listed here — generic pipe
#: tokens ``<|...|>`` and the assistant/response turn markers. Content-word
#: tags (``<task>``, ``</task>``, ``<user>``, ``<system>``, ``<deploy>``,
#: ``<start>``, ``<end>``, ``<response>``, plain HTML ``<s>``/``</s>``) are
#: legitimate XML/HTML/code and must survive untouched.
_TEMPLATE_ANGLE_TAGS: tuple[str, ...] = (
    "<assistant>",
    "</assistant>",
    "<think>",
    "</think>",
    "</response>",
)
#: Characters allowed inside a generic ``<|...|>`` control token (``/`` so a
#: closing ``<|/assistant|>`` is recognized too).
_PIPE_BODY_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_ /-"
)
_TEMPLATE_PIPE_BODY_MAX = 40
_PIPE_TOKEN_PATTERN = r"<\|[A-Za-z0-9_ /\-]{1,40}\|>"
_TEMPLATE_TOKEN_RE = re.compile(
    _PIPE_TOKEN_PATTERN
    + "|"
    + "|".join(re.escape(tag) for tag in sorted(_TEMPLATE_ANGLE_TAGS, key=len, reverse=True))
)
_MAX_TEMPLATE_TOKEN_LEN = max(
    _TEMPLATE_PIPE_BODY_MAX + 4, *(len(tag) for tag in _TEMPLATE_ANGLE_TAGS)
)


class TemplateTokenFilter:
    """Streaming remover for model template/control tags (bounded hold-back).

    Removes the fixed angle tags and generic ``<|...|>`` control tokens while
    preserving text; a tag between alphanumerics becomes a single space
    (``DELEGATE<|task|>Create`` → ``DELEGATE Create``), whitespace around a
    removed tag collapses, and the result is trimmed. Ordinary ``<``/``>`` text
    and code operators pass through unchanged. Concatenating every emitted
    string plus ``flush()`` equals `strip_template_tokens` of the full text for
    any chunk split.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._pending_ws = ""
        self._started = False
        self._pending_join = False
        self._pending_collapse = False
        self._last_kept = ""

    def _keep(self, ch: str, out: list[str]) -> None:
        if self._pending_collapse:
            if ch in (" ", "\t"):
                return
            self._pending_collapse = False
        if self._pending_join:
            if ch.isalnum() and self._last_kept.isalnum():
                if self._pending_ws:
                    out.append(self._pending_ws)
                    self._pending_ws = ""
                out.append(" ")
                self._last_kept = " "
            self._pending_join = False
        if ch.isspace():
            if not self._started:
                return
            self._pending_ws += ch
            self._last_kept = ch
            return
        if self._pending_ws:
            out.append(self._pending_ws)
            self._pending_ws = ""
        out.append(ch)
        self._started = True
        self._last_kept = ch

    def _remove_token(self) -> None:
        if self._last_kept.isalnum():
            self._pending_join = True
            self._pending_collapse = False
        elif self._last_kept in (" ", "\t"):
            if self._pending_ws:
                self._pending_ws = self._pending_ws.rstrip(" \t") + " "
            self._pending_join = False
            self._pending_collapse = True
        else:
            self._pending_join = False
            if self._last_kept not in (" ", "\t"):
                self._pending_collapse = False

    @staticmethod
    def _could_be_token_prefix(rem: str) -> bool:
        if rem.startswith("<|"):
            body = rem[2:]
            if "|>" in body:
                return False
            maybe_close = body.endswith("|")
            check = body[:-1] if maybe_close else body
            if len(check) > _TEMPLATE_PIPE_BODY_MAX:
                return False
            return all(ch in _PIPE_BODY_CHARS for ch in check)
        return any(tag.startswith(rem) for tag in _TEMPLATE_ANGLE_TAGS)

    def _drain(self, *, final: bool) -> str:
        out: list[str] = []
        buf = self._buffer
        pos = 0
        n = len(buf)
        while pos < n:
            idx = buf.find("<", pos)
            if idx == -1:
                for ch in buf[pos:]:
                    self._keep(ch, out)
                pos = n
                break
            if idx > pos:
                for ch in buf[pos:idx]:
                    self._keep(ch, out)
                pos = idx
            match = _TEMPLATE_TOKEN_RE.match(buf, pos)
            if match is not None:
                self._remove_token()
                pos = match.end()
                continue
            # A token prefix is bounded by the longest token we can match; do
            # not slice the whole remaining buffer at every ``<`` (that made a
            # ``<``-heavy reply quadratic).
            rem = buf[pos : pos + _MAX_TEMPLATE_TOKEN_LEN]
            if not final and self._could_be_token_prefix(rem):
                break
            self._keep("<", out)
            pos += 1
        self._buffer = buf[pos:]
        if final:
            # Trailing whitespace is trimmed (same as `strip_template_tokens`).
            self._pending_ws = ""
            self._buffer = ""
        return "".join(out)

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buffer += chunk
        return self._drain(final=False)

    def flush(self) -> str:
        return self._drain(final=True)


def strip_template_tokens(text: str | None) -> str:
    """Remove model template/control tags from local model text.

    Pure, O(n), bounded per token. Preserves content and ordinary ``<``/``>``
    operators/code; a tag between alphanumerics becomes one space, whitespace
    around a removed tag collapses, and the result is trimmed. Use after
    `strip_template_end_tokens` so next-turn text after an end marker is cut
    before tags are removed.
    """
    if not text:
        return ""
    token_filter = TemplateTokenFilter()
    return token_filter.feed(text) + token_filter.flush()


#: A leading template wrapper: generic pipe tokens (including ``</|...|>``) and
#: the assistant/response/thinking angle tags. Stripped before the turn-end cut
#: so ``<|deploy|>Austin`` keeps ``Austin``, matching the router's
#: `clean_worker_output` leading-wrapper trim.
_PIPE_CLOSE_PATTERN = r"</\|[A-Za-z0-9_ /\-]{1,40}\|>"
_LEADING_WRAPPER_RE = re.compile(
    r"^(?:"
    + _PIPE_TOKEN_PATTERN
    + "|"
    + _PIPE_CLOSE_PATTERN
    + "|"
    + "|".join(re.escape(tag) for tag in sorted(_TEMPLATE_ANGLE_TAGS, key=len, reverse=True))
    + r")"
)


def _could_be_wrapper_prefix(rem: str) -> bool:
    if rem.startswith("<|"):
        body = rem[2:]
        if "|>" in body:
            return False
        check = body[:-1] if body.endswith("|") else body
        if len(check) > _TEMPLATE_PIPE_BODY_MAX:
            return False
        return all(ch in _PIPE_BODY_CHARS for ch in check)
    if rem.startswith("</|"):
        body = rem[3:]
        if "|>" in body:
            return False
        check = body[:-1] if body.endswith("|") else body
        if len(check) > _TEMPLATE_PIPE_BODY_MAX:
            return False
        return all(ch in _PIPE_BODY_CHARS for ch in check)
    return any(tag.startswith(rem) for tag in _TEMPLATE_ANGLE_TAGS)


class LeadingTemplateWrapperFilter:
    """Streaming trim of leading whitespace and template wrapper tokens.

    Bounded hold-back (at most one wrapper token long) and linear. Concatenating
    `feed()` output plus `flush()` equals `strip_leading_template_wrappers` for
    any chunk split.
    """

    def __init__(self) -> None:
        self._leading = True
        self._buf = ""

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        if not self._leading:
            return chunk
        self._buf += chunk
        while True:
            stripped = self._buf.lstrip()
            if not stripped:
                self._buf = ""
                return ""
            self._buf = stripped
            match = _LEADING_WRAPPER_RE.match(self._buf)
            if match is not None:
                self._buf = self._buf[match.end() :]
                continue
            if _could_be_wrapper_prefix(self._buf):
                return ""
            self._leading = False
            out = self._buf
            self._buf = ""
            return out

    def flush(self) -> str:
        if not self._leading:
            return ""
        out = self._buf
        self._buf = ""
        self._leading = False
        return out


def strip_leading_template_wrappers(text: str | None) -> str:
    """Drop leading whitespace and template wrapper tokens from local text."""
    if not text:
        return ""
    filter_ = LeadingTemplateWrapperFilter()
    return filter_.feed(text) + filter_.flush()


def clean_local_output(text: str | None) -> str:
    """Provider-side hygiene for a local reply: cut at the turn end, strip tags.

    Leading wrapper tokens are trimmed first, then the reply is cut at the first
    terminal turn marker (`TURN_END_TOKENS`, matching the router's cut) and only
    the surviving prose is stripped of remaining control tags. Applied after
    call parsing, so a tool-call argument containing a marker is not cut.
    """
    if not text:
        return ""
    body = strip_leading_template_wrappers(text)
    return strip_template_tokens(strip_template_end_tokens(body))


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _coerce_call(item: Any, allowed: set[str], index: int) -> ToolCall | None:
    """One parsed entry → a canonical call, or None if it is not a call.

    `arguments` must be present: a model echoing tool *definitions* back (name,
    description, parameters) is answering a question, not calling anything.
    """
    if not isinstance(item, dict):
        return None
    fn_raw = item.get("function")
    fn: dict[str, Any] = fn_raw if isinstance(fn_raw, dict) else item
    name = fn.get("name")
    if not isinstance(name, str) or name not in allowed or "arguments" not in fn:
        return None
    return {
        "id": f"call_{index}",
        "type": "function",
        "function": {"name": name, "arguments": arguments_text(fn.get("arguments"))},
    }


def _repair_json_tail(text: str) -> str:
    """Close a truncated/missing-brace JSON object/array when obvious."""
    out: list[str] = []
    stack: list[str] = []
    counts = {"}": 0, "]": 0}
    in_str = False
    esc = False
    for ch in text:
        out.append(ch)
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            closer = "}" if ch == "{" else "]"
            stack.append(closer)
            counts[closer] += 1
        elif ch in counts:
            if stack and ch == stack[-1]:
                stack.pop()
                counts[ch] -= 1
            elif counts[ch]:
                # missing closer(s) before this one; insert them
                while stack and stack[-1] != ch:
                    missing = stack.pop()
                    counts[missing] -= 1
                    out.insert(-1, missing)
                if stack:
                    stack.pop()
                    counts[ch] -= 1
            # else stray closer: leave as-is
    if stack and len(stack) <= 3:
        out.extend(reversed(stack))
    return "".join(out)


def _loads_json(text: str) -> Any:
    """Parse JSON, tolerating a couple of measured small-model slips.

    Small local models sometimes emit invalid JSON that is still unambiguous:
    a raw control character inside a string, a JS-style \' escape, or a
    missing closing brace/bracket at the very end. We only use this for
    tool-call envelope parsing where the result is then validated against
    offered tool names and canonical call shape. Pathological nesting raises
    RecursionError inside `json`; that is caught and treated as invalid input.
    """
    candidates = [text]
    repaired = text.replace("\\'", "'")
    if repaired != text:
        candidates.append(repaired)
    for cand in list(candidates):
        tail = _repair_json_tail(cand)
        if tail != cand:
            candidates.append(tail)
    for cand in candidates:
        for strict in (True, False):
            try:
                return json.loads(cand, strict=strict)
            except (ValueError, RecursionError):
                continue
    raise ValueError("invalid tool-call JSON")


_TRAILING_PROTOCOL_RE = re.compile(
    r"(?:<\|/?(?:tool_call|tool|end|assistant|system|user)\|>|\s)+$"
)
#: Template wrapper markers that may *lead* a reply (`<|assistant|>[{...}]`).
#: Only edge markers are trimmed; an end token inside a string argument stays.
_LEADING_TEMPLATE_RE = re.compile(
    rf"^(?:\s*(?:{_PIPE_TOKEN_PATTERN}|<assistant>|</assistant>|</response>))*"
)


def _clean_body(text: str) -> str:
    """Strip trailing protocol tokens / whitespace that models sometimes leak."""
    return _TRAILING_PROTOCOL_RE.sub("", text).strip()


def _fenced_body(trimmed: str) -> str | None:
    """Body of a whole-reply fenced block, including missing closing fence.

    Some models open a ```json fence and emit the call but drop the closing
    fence (stop/end-of-turn). Accept only when the reply starts with a fence
    opener and the whole remainder is the candidate body.
    """
    cleaned = _clean_body(trimmed)
    fenced = _FENCE_RE.match(cleaned)
    if fenced:
        return _clean_body(fenced.group(1))
    m = re.match(r"^```[A-Za-z0-9_-]*\s*", cleaned)
    if m:
        body = _clean_body(cleaned[m.end():])
        # No closing fence seen; treat the rest as the body only if it looks
        # like a JSON payload (object/array), not prose.
        if body.startswith("[") or body.startswith("{"):
            return body
    return None


def _prefixed_calls(body: str, allowed: set[str]) -> list[ToolCall]:
    """A whole reply ``name {"name": "name", "arguments": {…}}`` → calls.

    Only the redundant wrapper qualifies: the prefix must be an offered tool and
    the JSON object must itself be a canonical call for the same name. A bare
    arguments object after the name (``write({"path": "x"})``) is still prose.
    """
    match = _PREFIXED_CALL_RE.match(body)
    if match is None:
        return []
    prefix = match.group("name")
    # The measured repeat is capitalised ("Write{…}"): match it case-insensitively
    # but require the canonical offered name inside the object. Several offered
    # names may differ only in case; the inner name must still be one of them
    # exactly, so the match is deterministic.
    canonical = {name for name in allowed if name.lower() == prefix.lower()}
    if not canonical:
        return []
    payload = match.group("wrapped") or match.group("body") or ""
    try:
        data = _loads_json(payload)
    except (json.JSONDecodeError, ValueError):
        return []
    if not isinstance(data, dict) or "arguments" not in data:
        return []
    name = data.get("name")
    if not isinstance(name, str) or name not in canonical:
        return []
    return _calls_from_json(payload, allowed)


def _calls_from_json(body: str, allowed: set[str]) -> list[ToolCall]:
    """A JSON payload → calls. All-or-nothing: one bad entry voids the payload."""
    try:
        data = _loads_json(body)
    except (json.JSONDecodeError, ValueError):
        return []
    items = data if isinstance(data, list) else [data]
    if not items:
        return []
    out: list[ToolCall] = []
    for item in items:
        call = _coerce_call(item, allowed, len(out))
        if call is None:
            return []
        out.append(call)
    return out


def parse_worker_reply(
    text: str,
    tools: Any = None,
    *,
    extra_names: Iterable[str] | None = None,
) -> WorkerReply:
    """Read a worker turn: text, or the calls it asked for.

    A call is recognised only when it is the *whole* reply — a tagged
    ``<|tool_call|>…<|/tool_call|>`` span (a short action report may precede it;
    nothing may follow it), a JSON array/object on its own (optionally in a
    fenced block), or the same call with the tool name redundantly prefixed
    (``write {"name": "write", "arguments": {…}}``) — and only for a tool the
    caller offered (``tools``, plus anything already called in this conversation
    via ``extra_names``). Prose that merely mentions JSON stays prose: an answer
    is not a call, and the router relays model text without acting on it.
    """
    raw = text or ""
    allowed = offered_tool_names(tools)
    if extra_names:
        allowed |= {name for name in extra_names if isinstance(name, str) and name}
    # Tolerate end-of-turn markers that trail the reply without cutting a
    # serialized payload that happens to contain one (see the helper), and a
    # leading template wrapper (`<|assistant|>`) without touching the body.
    trimmed = strip_trailing_end_tokens(raw).strip()
    if not allowed or not trimmed:
        return WorkerReply(kind="text", text=raw)
    trimmed = _LEADING_TEMPLATE_RE.sub("", trimmed).strip()
    if not trimmed:
        return WorkerReply(kind="text", text=raw)

    spans = list(_TAG_RE.finditer(trimmed))
    if spans:
        # A call may follow a short action report ("Successfully wrote …"), but
        # nothing may follow the call: a tagged call plus a fabricated result is
        # still the failure this rule exists to refuse.
        # A short action report may precede the call, but a terminal turn
        # marker ends the turn: text after it is template echo / next-turn
        # material, never content. Cut the prefix with the same helper the
        # stream filter uses, while still parsing the call itself (a reply
        # whose action report was followed by a marker and then the call).
        prefix = strip_template_end_tokens(trimmed[: spans[0].start()].strip()).strip()
        suffix = trimmed[spans[-1].end() :].strip()
        gaps_clear = all(
            not trimmed[a.end() : b.start()].strip()
            for a, b in zip(spans, spans[1:], strict=False)
        )
        if not suffix and gaps_clear and len(prefix) <= _MAX_CALL_PREFIX_CHARS:
            calls: list[ToolCall] = []
            for match in spans:
                found = _calls_from_json(match.group(1).strip(), allowed)
                if not found:
                    calls = []
                    break
                calls.extend(found)
            if calls:
                return WorkerReply(kind="tool_calls", text=prefix, tool_calls=calls)

    fenced_body = _fenced_body(trimmed)
    body = fenced_body if fenced_body is not None else _clean_body(trimmed)
    if body[:1] in ("[", "{"):
        calls = _calls_from_json(body, allowed)
        if calls:
            return WorkerReply(kind="tool_calls", text="", tool_calls=calls)
    prefixed = _prefixed_calls(body, allowed)
    if prefixed:
        return WorkerReply(kind="tool_calls", text="", tool_calls=prefixed)

    return WorkerReply(kind="text", text=raw)


__all__ = [
    "CALL_SYNTAX_HINT",
    "TEMPLATE_END_TOKENS",
    "TOOLS_SYSTEM_LINE",
    "TURN_END_TOKENS",
    "LeadingTemplateWrapperFilter",
    "TemplateEndTokenFilter",
    "TemplateTokenFilter",
    "WorkerReply",
    "bare_definitions",
    "call_syntax_hint",
    "clean_local_output",
    "history_tool_names",
    "offered_tool_names",
    "parse_worker_reply",
    "render_worker_prompt",
    "strip_leading_template_wrappers",
    "strip_template_end_tokens",
    "strip_template_tokens",
    "strip_trailing_end_tokens",
]
