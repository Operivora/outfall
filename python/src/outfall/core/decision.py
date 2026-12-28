"""Port of `src/core/decision.ts` — pure routing-decision functions.

The only routing logic in the system: DELEGATE parsing + instruction/refusal
detection + ASK envelope parsing. Kept free of I/O so it stays trivially
testable and picklable.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from outfall.contracts import worker_protocol as _worker_protocol

# Case-insensitive: a model that means to escalate writes `Delegate:`, `delegate:`,
# or `DELEGATE`. Matching only uppercase meant a genuine escalation was returned to
# the user as prose instead of being routed — observed on qwen2.5:3b via /api/chat.
DELEGATE_RE = re.compile(r"^[ \t]*delegate[ \t]*:?[ \t]+(.+)$", re.MULTILINE | re.IGNORECASE)

# Small models sometimes emit a bare `DELEGATE` (or `DELEGATE:`) with no reason.
# That is still a delegation signal, and it must never surface as prose.
DELEGATE_BARE_RE = re.compile(r"^[ \t]*delegate[ \t]*:?[ \t]*$", re.MULTILINE | re.IGNORECASE)

ASK_RE = re.compile(r"^[ \t]*ask\b", re.MULTILINE | re.IGNORECASE)

#: Chat-template tokens a runtime or a base model can leak into a reply.
#: Only unambiguous template forms are stripped: generic pipe tokens
#: (``<|task|>``, ``<|/assistant|>``, ``<|/tool_call|>``, spaced
#: ``<| task_end |>``) and the assistant/response turn markers
#: (``<assistant>``, ``</assistant>``, ``</response>``) plus the reasoning
#: close markers (``</think>``, ``</thinking>``) handled as display delimiters.
#: Content-word tags that are valid XML/HTML/code (``<task>``, ``</task>``,
#: ``<user>``, ``<system>``, ``<deploy>``, ``<start>``, ``<end>``, ``<s>``,
#: ``</s>``, plain ``<response>``) are left alone so a coding answer survives.
#: The scan is linear: a token body is bounded and scanned in one pass rather
#: than a backtracking regex.
_PIPE_TOKEN_BODY_MAX = 64
_TURN_MARKER_RE = re.compile(
    r"</thinking>|</think>|</assistant>|</response>|<assistant>",
    re.IGNORECASE,
)
# Echo separators used only to split a repeated `DELEGATE ... <tag> DELEGATE`
# segment; normal display cleanup keeps content-word tags.
_ECHO_CLOSE_RE = re.compile(
    r"</(?:task_end|task|start|end|deploy|user|system|im_end|eot_id|s)>+",
    re.IGNORECASE,
)
_TASK_TAG_RE = re.compile(r"<task>|</task>", re.IGNORECASE)
#: The one turn-end marker that is conditional: it is also an HTML/SGML close
#: tag, so it only ends a reply when nothing but whitespace follows it.
_CONDITIONAL_END_TOKEN = "</s>"


def _turn_end_tokens() -> tuple[str, ...]:
    """Turn-ending tokens shared with local provider hygiene.

    ``contracts.worker_protocol.TURN_END_TOKENS`` (owned by Inference Eng) is
    the single source of truth for the tokens that end a worker turn
    (``<|task_end|>``, ``<|deploy|>`` and the template end markers). Read at
    call time so the router cuts exactly where a real provider cuts, instead of
    keeping a second list here. Until the constant exists this returns an empty
    tuple and the generic template matcher below still covers the measured
    tokens. ``</s>`` is excluded here and handled conditionally instead.
    """
    tokens = getattr(_worker_protocol, "TURN_END_TOKENS", ())
    return tuple(
        token
        for token in tokens
        if isinstance(token, str) and token.startswith("<") and token != _CONDITIONAL_END_TOKEN
    )


@dataclass(frozen=True)
class _TemplateToken:
    start: int
    end: int
    is_think: bool = False


def _match_token(text: str, i: int) -> tuple[int, bool, int]:
    """Match one template token at `i`; return (end, is_think, next_index).

    `end` is 0 when there is no token. `next_index` is a safe place to resume
    the single-pass scan so a run of `<|` prefixes or a too-long body cannot
    make the scan quadratic.
    """
    n = len(text)
    if i >= n or text[i] != "<":
        return 0, False, i + 1
    for token in _turn_end_tokens():
        if text.startswith(token, i):
            return i + len(token), "think" in token.lower(), i
    if text.startswith("<|", i):
        j = i
        while j + 2 <= n and text.startswith("<|", j):
            j += 2
        body_start = j
        limit = body_start + _PIPE_TOKEN_BODY_MAX
        k = body_start
        while k < n and k < limit and text[k] not in "<>\r\n":
            k += 1
        if k < n and text[k] == ">":
            end = k + 1
            return end, "think" in text[i:end].lower(), i
        return 0, False, k if k > i + 1 else i + 1
    if text.startswith("</|", i):
        body_start = i + 3
        limit = body_start + _PIPE_TOKEN_BODY_MAX
        k = body_start
        while k < n and k < limit and text[k] not in "<>\r\n":
            k += 1
        if k < n and text[k] == ">":
            end = k + 1
            return end, "think" in text[i:end].lower(), i
        return 0, False, k if k > i + 1 else i + 1
    marker = _TURN_MARKER_RE.match(text, i)
    if marker is not None:
        end = marker.end()
        if marker.group(0).startswith("</"):
            while end < n and text[end] == ">":
                end += 1
        return end, "think" in marker.group(0).lower(), i
    return 0, False, i + 1


def _iter_template_tokens(text: str) -> Iterator[_TemplateToken]:
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "<":
            end, is_think, next_i = _match_token(text, i)
            if end:
                yield _TemplateToken(i, end, is_think)
                i = end
                continue
            i = next_i if next_i > i else i + 1
        else:
            i += 1


def _space_template_tags(text: str) -> str:
    """Replace template tokens with a space so word/line boundaries survive."""
    parts: list[str] = []
    last = 0
    for token in _iter_template_tokens(text):
        parts.append(text[last : token.start])
        parts.append(" ")
        last = token.end
    if last == 0:
        return text
    parts.append(text[last:])
    return "".join(parts)


def _trim_dangling_openers(text: str) -> str:
    """Drop an incomplete ``<|``/``</`` opener left before a cut marker.

    Mirrors the local provider's turn-end hygiene: ``foo</<|task_end|>bar``
    cuts at the marker and leaves ``foo</``, whose trailing two characters are
    template debris, not content. Only a bare trailing opener is trimmed when a
    cut leaves it; unclosed debris in otherwise intact text (`hello <|`,
    `keep <|notag`, `x<|notag`) is preserved verbatim, matching the local
    provider (`clean_local_output`).
    """
    while text.endswith("<|") or text.endswith("</"):
        text = text[:-2]
    return text


def _strip_leading_template_tokens(text: str) -> str:
    i = 0
    n = len(text)
    while i < n and text[i].isspace():
        i += 1
    while i < n and text[i] == "<":
        end, _is_think, next_i = _match_token(text, i)
        if not end:
            break
        i = end
        while i < n and text[i].isspace():
            i += 1
    return text[i:]


def normalise_worker_text(text: str) -> str:
    """Template-token cleanup that keeps `DELEGATE` and its brief separated.

    Replacing a tag with a space is deliberate: removing it outright would turn
    ``DELEGATE<|task|>brief`` into ``DELEGATEbrief`` and lose the escalation.
    Content-word tags are preserved; only unambiguous template forms are
    removed.
    """
    if not text:
        return ""
    return _space_template_tags(text).strip()


def _is_delegate_word_at(text: str, i: int) -> bool:
    if text[i : i + 8].lower() != "delegate":
        return False
    after = i + 8
    return after >= len(text) or not (text[after].isalnum() or text[after] == "_")


def _skip_echo_gap(text: str, i: int) -> int:
    n = len(text)
    while i < n and text[i] in " \t\r\n>":
        i += 1
    return i


def _find_repeated_delegate(text: str, pos: int) -> int | None:
    """Index of a repeated DELEGATE after template/echo separators, if any."""
    j = _skip_echo_gap(text, pos)
    for _ in range(32):
        if j >= len(text):
            return None
        if _is_delegate_word_at(text, j):
            return j
        if text[j] != "<":
            return None
        end, _is_think, _next = _match_token(text, j)
        if end == 0:
            close = _ECHO_CLOSE_RE.match(text, j)
            if close is not None:
                end = close.end()
        if end == 0:
            return None
        j = _skip_echo_gap(text, end)
    return None


def _splice_delegate_echoes(text: str) -> str:
    """Split a tag-delimited repeated `DELEGATE` echo onto its own line.

    A model that closes its turn token and repeats the whole `DELEGATE ...` is
    split at the separator before the repeated token, so the line parser keeps
    the first brief. A bare mention of the word inside a brief is untouched.
    """
    if "<" not in text:
        return text
    n = len(text)
    parts: list[str] = []
    last = 0
    i = 0
    changed = False
    while i < n:
        if text[i] != "<":
            i += 1
            continue
        end, _is_think, next_i = _match_token(text, i)
        boundary_end = end
        if boundary_end == 0:
            close = _ECHO_CLOSE_RE.match(text, i)
            if close is not None:
                boundary_end = close.end()
        if boundary_end == 0:
            i = next_i if next_i > i else i + 1
            continue
        repeated = _find_repeated_delegate(text, boundary_end)
        if repeated is not None:
            parts.append(text[last:i])
            parts.append("\nDELEGATE")
            last = repeated + 8
            i = last
            changed = True
            continue
        i = boundary_end
    if not changed:
        return text
    parts.append(text[last:])
    return "".join(parts)


def _strip_unmatched_task_tags(text: str) -> str:
    """Drop stray template-echo `</task>` closers in a DELEGATE line.

    A balanced `<task>...</task>` pair is valid XML/code and is left intact;
    only an unmatched closing `</task>` (the template echo shape) is removed.
    """
    if "</task" not in text.lower():
        return text
    parts: list[str] = []
    last = 0
    depth = 0
    for match in _TASK_TAG_RE.finditer(text):
        if match.group(0).lower() == "<task>":
            depth += 1
            continue
        if depth > 0:
            depth -= 1
            continue
        parts.append(text[last : match.start()])
        end = match.end()
        while end < len(text) and text[end] == ">":
            end += 1
        parts.append(" ")
        last = end
    if last == 0:
        return text
    parts.append(text[last:])
    return "".join(parts)


def normalise_delegate_text(text: str) -> str:
    """Normalise worker output for DELEGATE parsing, keeping XML tags intact."""
    prepared = _splice_delegate_echoes(text)
    prepared = _strip_unmatched_task_tags(prepared)
    return normalise_worker_text(prepared)


def _cut_trailing_conditional_end(text: str) -> str:
    """Cut a trailing ``</s>`` only; an inline ``<s>old</s> new`` is content."""
    stripped = text.rstrip()
    if stripped.endswith(_CONDITIONAL_END_TOKEN):
        return _trim_dangling_openers(stripped[: -len(_CONDITIONAL_END_TOKEN)])
    return text


def clean_worker_output(text: str) -> str:
    """Worker prose with template tags kept out of the client-visible answer.

    Leading template tokens are dropped; the first remaining turn/echo tag ends
    the reply, because anything after it is template echo or the next turn's
    prompt (the E06 runaway reply repeated one sentence behind ``<|task_end|>``
    tags). Reasoning delimiters (``</think>``) are removed in place instead, so
    the final answer after them is kept. Content-word XML/HTML tags are not
    tokens here and pass through unchanged. A trailing ``</s>`` ends the reply;
    inline ``</s>`` (HTML ``<s>``) does not. Unclosed pipe debris in intact
    text (`hello <|`, `keep <|notag`) is preserved verbatim, matching the local
    provider's hygiene; an opener left dangling by a turn-end cut is trimmed.
    """
    if not text:
        return ""
    body = _strip_leading_template_tokens(text)
    body = _cut_trailing_conditional_end(body)
    for token in _iter_template_tokens(body):
        if token.is_think:
            continue
        body = _trim_dangling_openers(body[: token.start])
        break
    return _space_template_tags(body).strip()

ASK_ALLOWED_FIELDS = {"goal", "tools", "attempt", "errorClass"}

# Capability refusals only — instructional answers ("step 1", code fences) are
# legitimate worker output and must not force a paid remote call.
REFUSAL_MARKERS: list[re.Pattern[str]] = [
    re.compile(r"\bi (can'?t|cannot|am not able to|don'?t have)\b", re.IGNORECASE),
    re.compile(r"\bi'?m (sorry|just an?|a text[ -]based)", re.IGNORECASE),
    re.compile(r"\bno (tools|access|permissions)\b", re.IGNORECASE),
    re.compile(r"\bas an? (ai|assistant|language model)\b", re.IGNORECASE),
    re.compile(r"\bi'?m not sure\b|\bi am not sure\b", re.IGNORECASE),
    re.compile(r"\bi don'?t know\b|\bi do not know\b", re.IGNORECASE),
    re.compile(r"\bi'?m unable to\b|\bi am unable to\b", re.IGNORECASE),
    re.compile(r"\bcannot determine\b|\bcan'?t determine\b", re.IGNORECASE),
    re.compile(r"\bi have no way to\b", re.IGNORECASE),
]


def has_delegate_signal(text: str) -> bool:
    stripped = normalise_delegate_text(text)
    return bool(DELEGATE_RE.search(stripped)) or bool(DELEGATE_BARE_RE.search(stripped))


def _clean_reason(reason: str) -> str:
    """A parsed reason with template debris and repeated segments removed."""
    return normalise_delegate_text(reason).strip()


def extract_delegate_reason(text: str) -> str:
    stripped = normalise_delegate_text(text)
    m = DELEGATE_RE.search(stripped)
    if m:
        reason = _clean_reason(m.group(1))
        # Models sometimes wrap the reason as JSON: DELEGATE {"reason": "..."}.
        # Unwrap it so logs, events and the dashboard get a readable sentence.
        if reason.startswith("{"):
            try:
                parsed = json.loads(reason)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                inner = parsed.get("reason") or parsed.get("why") or parsed.get("task")
                if isinstance(inner, str) and inner.strip():
                    return _clean_reason(inner)
        return reason
    if DELEGATE_BARE_RE.search(stripped):
        # A worker that escalated without writing a task has authored nothing.
        # Returning an empty brief makes the router fall back to forwarding the
        # conversation, which at least carries the request. Returning this
        # human-readable placeholder instead meant it became the outbound payload
        # verbatim: the frontier model received "worker requested delegation
        # without a reason" as the entire task. An untrained worker emits a bare
        # DELEGATE often, so this was easy to hit.
        return ""
    return "complex task"


def is_refusal_or_instruction(text: str) -> bool:
    lower = normalise_worker_text(text).lower()
    return any(re_.search(lower) for re_ in REFUSAL_MARKERS)


def should_delegate(text: str) -> bool:
    return has_delegate_signal(text) or is_refusal_or_instruction(text)


def strip_control_tokens(text: str) -> str:
    normalised = normalise_delegate_text(text)
    without = DELEGATE_RE.sub("", normalised)
    return DELEGATE_BARE_RE.sub("", without).strip()


def has_ask_signal(text: str) -> bool:
    return bool(ASK_RE.search(normalise_worker_text(text)))


@dataclass
class AskParse:
    ok: bool
    payload: dict | None = None
    reason: str | None = None
    extras: list[str] = field(default_factory=list)


def parse_ask(text: str) -> AskParse | None:
    """Parse an ASK line from worker output.

    Returns None when no ASK signal is present; AskParse(ok=False) for a
    malformed envelope (never sent); AskParse(ok=True) with a validated,
    canonical payload.
    """
    stripped = normalise_worker_text(text)
    m = ASK_RE.search(stripped)
    if not m:
        return None
    body = stripped[m.end() :].lstrip()
    if not body:
        return AskParse(ok=False, reason="missing payload")
    try:
        raw, _end = json.JSONDecoder().raw_decode(body)
    except json.JSONDecodeError:
        return AskParse(ok=False, reason="unparseable JSON")
    if not isinstance(raw, dict):
        return AskParse(ok=False, reason="payload must be a JSON object")

    extras = [k for k in raw if k not in ASK_ALLOWED_FIELDS]
    if extras:
        return AskParse(ok=False, reason=f"disallowed fields: {', '.join(sorted(extras))}", extras=extras)
    goal = raw.get("goal")
    tools = raw.get("tools")
    if not isinstance(goal, str) or not goal.strip():
        return AskParse(ok=False, reason="'goal' is required and must be a non-empty string")
    if len(goal) > 300:
        return AskParse(ok=False, reason="'goal' exceeds 300 characters")
    if not isinstance(tools, list) or not all(isinstance(t, str) and t for t in tools):
        return AskParse(ok=False, reason="'tools' is required and must be a list of tool names")
    attempt = raw.get("attempt")
    err_class = raw.get("errorClass")
    if attempt is not None and not isinstance(attempt, str):
        return AskParse(ok=False, reason="'attempt' must be a string or null")
    if err_class is not None and not isinstance(err_class, str):
        return AskParse(ok=False, reason="'errorClass' must be a string or null")

    return AskParse(
        ok=True,
        payload={
            "goal": goal.strip(),
            "tools": [t.strip() for t in tools][:20],
            "attempt": attempt,
            "errorClass": err_class,
        },
        extras=extras,
    )


def canonical_envelope(payload: dict) -> str:
    """Re-serialize an ASK payload — the worker's raw text is never sent."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


__all__ = [
    "ASK_ALLOWED_FIELDS",
    "ASK_RE",
    "AskParse",
    "DELEGATE_BARE_RE",
    "DELEGATE_RE",
    "REFUSAL_MARKERS",
    "canonical_envelope",
    "clean_worker_output",
    "extract_delegate_reason",
    "has_ask_signal",
    "has_delegate_signal",
    "is_refusal_or_instruction",
    "normalise_delegate_text",
    "normalise_worker_text",
    "parse_ask",
    "should_delegate",
    "strip_control_tokens",
]
