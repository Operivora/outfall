"""How much of a private task may cross — pure, no I/O.

The worker owns the whole task and authors the handover. That fixes *who*
writes the outbound text; it does not, by itself, bound *how much* of the
private task that text may be. A worker that echoes the user's request into its
`DELEGATE` line would satisfy "the worker wrote it" while still handing the
specialist the whole thing.

This module is the deterministic ceiling underneath the worker prompt:

* **No handover, no crossing.** An empty brief is refused, not repaired by
  falling back to the conversation. There is no code path that turns "the
  worker said nothing" into "send everything".
* **Never the whole task.** A brief that is the task, or that restates nearly
  all of it, is refused. The worker may describe the problem; it may not
  forward the request wholesale.
* **A thin slice, not a document.** Material attached under a brief is capped
  at a quarter of the task and at `MAX_HANDOVER_CHARS` overall. When a thin
  slice would be too small to be useful (`MIN_ATTACHMENT_CHARS`), nothing is
  attached and the brief is judged on its own — the failure mode is a local
  corrective turn, never a larger upload.

The whole check is a pure function of `(task, handover)`, so the tests write
their own text and no model is involved in the decision.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

#: Hard ceiling on the user-visible handover: the brief plus anything attached
#: under it. This is not a cost guard — `core/policy.py` already bounds spend —
#: it is the product promise that a frontier model receives a slice, not a
#: transcript. Four thousand characters is roughly a page.
MAX_HANDOVER_CHARS = 4_000

#: Attachment ceiling as a fraction of the task. A quarter is deliberately
#: generous enough to carry a stack trace or a failing test without ever
#: approaching "the whole thing".
MAX_ATTACHMENT_FRACTION = 0.25

#: Below this, an attachment is noise: the brief already says more than the
#: material would, and the material is small enough that the worker could have
#: quoted the relevant lines in its one line.
MIN_ATTACHMENT_CHARS = 200

#: A handover that covers this share of the task's words and this share of its
#: length is an echo, not a description. Word overlap catches a light reword;
#: the length ratio keeps a short, genuinely different summary from tripping it.
WHOLE_TASK_OVERLAP = 0.9
WHOLE_TASK_LENGTH = 0.8

#: The opt-in few-shot block for the prose worker prompt (`worker.examples`).
#: It demonstrates the two moves instead of adding rules: one task answered
#: locally, one escalated with a self-sufficient brief, and one bad brief named
#: as bad. Only the existing `DELEGATE` line appears — no new protocol syntax.
#: Few-shot is the best-measured priming lever for small models and can also
#: hurt them, so it is off by default and meant to be measured
#: (measured in the local escalation research note).
WORKER_EXAMPLES = (
    "Example 1\n"
    "Task: What is 17 * 24?\n"
    "Reply: 408\n"
    "\n"
    "Example 2\n"
    "Task: Add retry with exponential backoff to an HTTP client that gives up on the first timeout.\n"
    "Reply: DELEGATE Add retry with exponential backoff to an HTTP client that currently fails on "
    "the first timeout. Goal: catch timeout and 5xx errors and retry up to three times with "
    "delays of 0.5s, 1s and 2s, returning the last error when every attempt fails. Constraints: "
    "keep the existing request and response types and do not retry 4xx errors. Done when a "
    "timed-out request is attempted again with backoff and a 4xx response fails immediately. "
    "Return the complete updated client code in one code block.\n"
    "\n"
    "Example 3\n"
    "Task: Fix the crash in the code I pasted.\n"
    "Reply: DELEGATE fix the bug in the code I gave you.\n"
    "Why it fails: the brief copied the user's message and points at material it did not\n"
    "carry, so the external model has no task. Rewrite the task in your own words: put the\n"
    "goal, the exact error text, the language, the constraints and what a fix must achieve\n"
    "into the line, and leave out names, paths and other machine details.\n"
    "\n"
)

# The prompt, relay prompt, rebrief nudge and few-shot examples each show an
# example handover. They live here so the handover guard and the prompts share
# one source of truth: a weak worker echoing any example verbatim (or only its
# first line, because the parser keeps one line) must never send it to a
# frontier model. Keep the line breaks as rendered — the prompt tests pin them.
BAD_PROMPT_EXAMPLE = (
    "here is the user's message copied word for word with names, paths\nand IDs."
)
GOOD_PROMPT_EXAMPLE = (
    "Create a one-page lesson for a new cafe worker on handling an angry\n"
    "customer. Goal: ready-to-use training page. Include steps, do/don't phrases and a\n"
    "role-play exchange. Constraints: plain text, no company names. Done when a new\n"
    "worker can follow it. Output: one page, plain text."
)
BAD_RELAY_EXAMPLE = (
    "here is the user's message copied word for word with names and\npaths."
)
GOOD_RELAY_EXAMPLE = (
    "Create a one-page lesson for a new cafe worker on handling an\n"
    "angry customer; goal=ready-to-use training page; include steps, do/don't\n"
    "phrases and a role-play exchange; plain text."
)
GOOD_NUDGE_EXAMPLE = (
    "Create a one-page lesson for a new cafe worker on handling an\n"
    "angry customer; goal=ready-to-use training page; include steps, do/don't phrases\n"
    "and a role-play exchange; plain text."
)

#: The worker prompt, the delegation nudges, the relay prompt and the rebrief
#: nudge each offer a `DELEGATE <...>` slot:
#:
#: * `<the task, written for someone who cannot see this machine>` (prompt)
#: * `<a complete brief for a model that cannot see this machine>` (nudges)
#: * `<the next step, written for a model that cannot see this machine>` (relay)
#:
#: Short slots (`<brief>`, `<a brief for a model that cannot see this machine>`)
#: are included too: a prompt edit or a model's own abbreviation can echo one,
#: and a placeholder is never a task. The Bad/Good examples and the few-shot
#: `Reply: DELEGATE ...` briefs are derived into the same set below, including
#: the first line of each line-wrapped example: `DELEGATE` is one line by
#: construction, so a verbatim copy arrives truncated at the prompt's line
#: break. A weak or untrained worker may wrap the echoed text in Markdown,
#: bullets, quotes or punctuation; `_placeholder_key` removes those wrappers
#: and any leading `Bad:`/`Good:` label before comparison. Keep this set in
#: step with every placeholder or example a prompt or nudge offers.
_PLACEHOLDER_SLOTS = (
    "brief",
    "a brief for a model that cannot see this machine",
    "the task, written for someone who cannot see this machine",
    "a complete brief for a model that cannot see this machine",
    "the next step, written for a model that cannot see this machine",
)

_WORD_RE = re.compile(r"[a-z0-9_]+")
#: Placeholder comparison tokens: ASCII alphanumerics only, so punctuation,
#: dashes, quotes and whitespace are all gaps.
_TOKEN_RE = re.compile(r"[a-z0-9]+")
#: Complete template pipe tokens (`<|task|>`, `</|assistant|>`) are gaps too: a
#: provider strips them to a space before the router sees the text, and a
#: direct check on raw text must read them the same way.
_PIPE_TAG_RE = re.compile(r"</?\|[^<>]*\|>")
_ATTACH_HEADER = "\n\nThe material this refers to, included verbatim:\n\n"
# `attach_material` appends a short "[truncated — N characters omitted]" note
# when it cuts. Reserve room for it so the final request stays under the cap.
_TRUNCATION_RESERVE = 64

_LIST_MARKER_RE = re.compile(r"(?:[-*+\u2022]|\d+[.)])\s+")
# A leading word label in any wrapper form: bad/good and any other short
# label a worker echoes (`Task:`, `Brief:`, a typo like `God:`), with
# backticks, bold, brackets, quotes, fullwidth colon (NFKC folds it to `:`),
# period/comma/semicolon, dash/en dash/em dash, pipe or equals as the
# separator. Wrapper chars between the word and the separator and after it are
# tolerated; the separator is required so an ordinary sentence that merely
# starts with "good" is left intact. Multi-word/numbered labels (`Good
# response:`, `Example 2:`) are matched by a second, bounded pattern so the
# scan stays linear and a comma inside a real sentence (or the placeholder
# `the task, written…`) is never consumed as a label. Only an exact
# placeholder/example body after stripping is refused.
_LABEL_TOKEN = r"(?:[a-z]{1,16}|\d{1,4})"
_LABEL_WRAP = r"[\s*_`'\"()\[\]<>]*"
_LABEL_RE = re.compile(rf"{_LABEL_TOKEN}{_LABEL_WRAP}[:,=|\-.;!]+\s*")
_MULTI_LABEL_RE = re.compile(
    rf"{_LABEL_TOKEN}(?:\s+{_LABEL_TOKEN}){{1,3}}{_LABEL_WRAP}"
    r"(?:[:,=|;.!]+|-+(?=\s|$))\s*"
)
# A leading DELEGATE keyword can be echoed before a placeholder (`Bad: DELEGATE
# <example>`) without being stripped by the DELEGATE line parser.
_DELEGATE_PREFIX_RE = re.compile(r"delegate(?![a-z0-9_])")
# Leading/trailing wrapper characters, and one non-alphanumeric run.
_WRAPPER_RE = re.compile(r"[^a-z0-9]+")
_TRAILING_WRAPPER_RE = re.compile(r"[^a-z0-9]+$")

#: Punctuation variants a model substitutes when echoing an example: Unicode
#: dashes and quotes collapse to the ASCII form. NFKC already folds fullwidth
#: forms (`：` → `:`), which is applied first.
_PUNCT_TRANSLATION = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
)


@dataclass(frozen=True)
class HandoverCheck:
    """The verdict on one handover, with the numbers that produced it."""

    ok: bool
    reason: str
    chars: int
    detail: str = ""

    @property
    def refused(self) -> bool:
        return not self.ok


def _normalise(text: str) -> str:
    """Case/space-insensitive comparison form.

    NFKC folds fullwidth/compatibility forms (`：`, `｜`, `＝`, fullwidth letters)
    to ASCII, Unicode format characters (category `Cf`: zero-width spaces/joins,
    soft hyphen, BOM) are dropped so they cannot split a label or example, and
    Unicode dashes/quotes collapse to ASCII. The result is casefolded with
    whitespace collapsed. Linear in the input length.
    """
    folded = unicodedata.normalize("NFKC", text).translate(_PUNCT_TRANSLATION)
    if any(unicodedata.category(ch) == "Cf" for ch in folded):
        folded = "".join(ch for ch in folded if unicodedata.category(ch) != "Cf")
    return re.sub(r"\s+", " ", folded).strip().casefold()


def _skip_leading_decorations(text_out: str, i: int) -> int:
    """Advance past leading labels, list markers, DELEGATE and wrappers."""
    n = len(text_out)
    while i < n:
        match = _MULTI_LABEL_RE.match(text_out, i)
        if match is None:
            match = _LABEL_RE.match(text_out, i)
        if match is None:
            match = _LIST_MARKER_RE.match(text_out, i)
        if match is None:
            match = _DELEGATE_PREFIX_RE.match(text_out, i)
        if match is None:
            match = _WRAPPER_RE.match(text_out, i)
        if match is None:
            break
        end = match.end()
        if end <= i:
            break
        i = end
    return i


def _strip_decorations(text_out: str) -> str:
    """Strip leading labels, list markers, DELEGATE and wrappers from normalised text.

    The scan advances an index over the already-normalised text and consumes
    one label, list marker or wrapper run per step, so a flood of `Good: ` or
    `1. ` prefixes is linear rather than a quadratic re-substitution loop.
    Multi-word/numbered labels and a leading DELEGATE keyword are consumed the
    same way; every pattern is bounded so each step is O(1).
    """
    return _TRAILING_WRAPPER_RE.sub("", text_out[_skip_leading_decorations(text_out, 0):])


def _placeholder_key(text: str) -> str:
    """Placeholder comparison key: case/space-insensitive, wrapper-tolerant.

    The prompt wraps the placeholder in angle brackets; a weak worker may echo
    it as a bullet, quote, inline code, bold label or trailing punctuation, and
    the line-wrapped prompt examples arrive truncated at the first line. Trim
    every leading/trailing non-alphanumeric wrapper and any leading Bad:/Good:
    label (repeatedly, since the label itself can be wrapped) before comparing.
    Only a string that is exactly a known placeholder/example once unwrapped is
    refused; a real brief that mentions one mid-sentence still passes.
    """
    return _strip_decorations(_normalise(text))


def _example_variants() -> list[str]:
    """Flattened examples plus each cumulative line prefix (first line etc.)."""
    variants: list[str] = []
    for example in (
        BAD_PROMPT_EXAMPLE,
        GOOD_PROMPT_EXAMPLE,
        BAD_RELAY_EXAMPLE,
        GOOD_RELAY_EXAMPLE,
        GOOD_NUDGE_EXAMPLE,
    ):
        lines = [line.strip() for line in example.splitlines() if line.strip()]
        for end in range(1, len(lines) + 1):
            variants.append(" ".join(lines[:end]))
    for brief in re.findall(r"^Reply: DELEGATE (.+)$", WORKER_EXAMPLES, re.M):
        variants.append(brief)
    return variants


def _token_tuple(text: str) -> tuple[str, ...]:
    """Canonical token sequence for placeholder matching.

    NFKC, Cf drop, casefold and punctuation-to-gap come from `_normalise`;
    complete template pipe tokens are gaps as well. Punctuation, wrappers,
    line breaks and list joiners vanish, so `Good. <ex>`, `[Good] <ex>`,
    `<slot>; <slot>` and `<slot><|task|><slot>` all reduce to the same token
    sequence as the prompt's own text.
    """
    return tuple(_TOKEN_RE.findall(_normalise(_PIPE_TAG_RE.sub(" ", text))))


#: Canonical token tuples for every placeholder slot and every prompt/nudge/
#: example variant (including cumulative line prefixes, because the protocol
#: keeps one line). Single source of truth: derived from the shared constants.
_PLACEHOLDER_SEQUENCES: frozenset[tuple[str, ...]] = frozenset(
    seq
    for seq in (_token_tuple(item) for item in (*_PLACEHOLDER_SLOTS, *_example_variants()))
    if seq
)


def _group_by_first(
    sequences: frozenset[tuple[str, ...]],
) -> dict[str, tuple[tuple[str, ...], ...]]:
    grouped: dict[str, list[tuple[str, ...]]] = {}
    for seq in sorted(sequences, key=len, reverse=True):
        grouped.setdefault(seq[0], []).append(seq)
    return {first: tuple(seqs) for first, seqs in grouped.items()}


_PLACEHOLDER_BY_FIRST = _group_by_first(_PLACEHOLDER_SEQUENCES)

#: Tokens allowed between/around placeholder pieces: joiners, repeated
#: DELEGATE/Bad/Good/Example labels and numbers. Punctuation gaps are already
#: dropped by tokenisation, so `,` `;` `|` `/` `-` `.` `:` and line breaks
#: need no entries here.
_FILLER_WORDS = frozenset({"and", "or", "delegate", "bad", "good", "example", "response"})
#: Tokens that on their own are a label, not a task (`Good:`, `Example 2:`).
_LABEL_ONLY_WORDS = frozenset({"good", "bad", "example", "response", "delegate"})

#: A bounded leading label run before an echoed placeholder/example:
#: `[Good] <ex>`, `**Good** <ex>`, `Good? <ex>`, `# Good <ex>`, `«Good»: <ex>`,
#: `Output: <ex>`. The separator is gone after tokenisation, so the run is
#: recognised by its words: known label words, digits, and at most one other
#: short word. Bounded at 4 tokens so a real sentence that happens to end in a
#: placeholder (e.g. "write a brief for <slot>") is not stripped down to it.
_LEADING_LABEL_WORDS = frozenset(
    {
        "good",
        "bad",
        "example",
        "response",
        "delegate",
        "task",
        "note",
        "goal",
        "output",
        "input",
        "brief",
        "answer",
        "reply",
        "sample",
        "label",
        "format",
        "draft",
        "prompt",
        "text",
        "message",
        "placeholder",
        "slot",
        "template",
        "expected",
        "actual",
        "correct",
        "wrong",
        "and",
        "or",
    }
)
_MAX_LEADING_LABEL_TOKENS = 4
_MAX_ARBITRARY_LABEL_LEN = 16


def _is_filler_token(token: str) -> bool:
    return token in _FILLER_WORDS or token.isdigit()


def _decomposes_to_placeholder(tokens: tuple[str, ...]) -> bool:
    """True when `tokens` is only placeholder sequences plus filler tokens.

    Forward memoised DP over token positions. At each reachable position a
    filler token advances one step and any canonical sequence starting with the
    current token advances to its end; a leading-token hash limits the sequence
    check to candidates. Requires at least one canonical sequence, and returns
    as soon as one reaches the end. O(tokens) on ordinary and filler-heavy
    input.
    """
    n = len(tokens)
    if n == 0:
        return False
    plain = bytearray(n + 1)
    canonical = bytearray(n + 1)
    plain[0] = 1
    for i in range(n):
        reach_plain = plain[i]
        reach_canonical = canonical[i]
        if not reach_plain and not reach_canonical:
            continue
        token = tokens[i]
        if _is_filler_token(token):
            if reach_plain:
                plain[i + 1] = 1
            if reach_canonical:
                canonical[i + 1] = 1
        for seq in _PLACEHOLDER_BY_FIRST.get(token, ()):
            end = i + len(seq)
            if end > n:
                continue
            if seq == tokens[i:end]:
                if end == n:
                    return True
                canonical[end] = 1
    return False


def _leading_label_suffixes(tokens: tuple[str, ...]) -> list[tuple[str, ...]]:
    """Suffixes left after skipping a bounded leading label run, longest first."""
    suffixes: list[tuple[str, ...]] = []
    arbitrary_used = False
    limit = min(_MAX_LEADING_LABEL_TOKENS, len(tokens) - 1)
    for skipped in range(limit):
        token = tokens[skipped]
        if token in _LEADING_LABEL_WORDS or token.isdigit():
            pass
        elif not arbitrary_used and len(token) <= _MAX_ARBITRARY_LABEL_LEN:
            arbitrary_used = True
        else:
            break
        suffixes.append(tokens[skipped + 1 :])
    return suffixes


def _is_placeholder_brief(text: str) -> bool:
    """True for the prompt's placeholder/example, including a repeated echo.

    Structural, token-based check (exact-match-only): a brief is refused when
    its normalised alphanumeric token sequence is a label-only stub, or
    decomposes completely into one or more placeholder/example sequences plus
    optional filler/joiner tokens — or does so after skipping a small bounded
    leading label run (`(Good)`, `[Good]`, `**Good**`, `Good?`, `# Good`,
    `«Good»:`). Punctuation, wrappers, whitespace, newlines and stripped
    template tokens are gaps, so repeated slots with any separator and
    wrapper-only labels reduce to the refused shapes. A real brief that merely
    mentions a placeholder/example among other words keeps those words and
    still passes.
    """
    tokens = _token_tuple(text)
    if not tokens:
        return True
    if all(token in _LABEL_ONLY_WORDS or token.isdigit() for token in tokens):
        return True
    if _decomposes_to_placeholder(tokens):
        return True
    return any(
        _decomposes_to_placeholder(suffix) for suffix in _leading_label_suffixes(tokens)
    )


def _words(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.casefold()))


def is_whole_task(handover: str, task: str) -> bool:
    """True when the handover forwards the task instead of describing it.

    Three shapes count: an exact copy, a handover that contains the entire
    (non-trivial) task, and a light reword that keeps nearly all of the task's
    words at nearly its length. The last one exists because "summarise this"
    with a comma moved is still the whole task.
    """
    h = _normalise(handover)
    t = _normalise(task)
    if not h or not t:
        return False
    if h == t:
        return True
    if len(t) >= 80 and t in h:
        return True
    if len(h) < WHOLE_TASK_LENGTH * len(t):
        return False
    task_words = _words(t)
    if not task_words:
        return False
    covered = len(task_words & _words(h)) / len(task_words)
    return covered >= WHOLE_TASK_OVERLAP


def check_handover(task: str, handover: str) -> HandoverCheck:
    """Can this handover leave? Empty, whole-task and over-cap text cannot."""
    text = handover.strip()
    if not text:
        return HandoverCheck(
            ok=False,
            reason="empty_brief",
            chars=0,
            detail="the worker wrote no handover, so there is nothing to send",
        )
    if _is_placeholder_brief(text):
        return HandoverCheck(
            ok=False,
            reason="placeholder_brief",
            chars=len(text),
            detail="the handover repeated the prompt's placeholder instead of a task",
        )
    if len(text) > MAX_HANDOVER_CHARS:
        return HandoverCheck(
            ok=False,
            reason="handover_too_large",
            chars=len(text),
            detail=f"{len(text)} characters exceeds the {MAX_HANDOVER_CHARS}-character cap",
        )
    if is_whole_task(text, task):
        return HandoverCheck(
            ok=False,
            reason="whole_task",
            chars=len(text),
            detail="the handover repeats the whole task instead of describing a slice of it",
        )
    return HandoverCheck(ok=True, reason="ok", chars=len(text))


def attachment_budget(task: str, brief: str) -> int:
    """How many characters of referenced material may be attached, or 0.

    The budget is the smaller of the room left under `MAX_HANDOVER_CHARS` and a
    quarter of the task. A task small enough that a quarter is below
    `MIN_ATTACHMENT_CHARS` gets no attachment at all: at that size the material
    is the task, and attaching it would defeat the rule this module exists to
    enforce.
    """
    if not task:
        # No task text to compare against (a harness turn with only system
        # messages). There is no whole-task risk, but there is still a cap.
        return max(0, MAX_HANDOVER_CHARS - len(brief) - len(_ATTACH_HEADER) - _TRUNCATION_RESERVE)
    room = MAX_HANDOVER_CHARS - len(brief) - len(_ATTACH_HEADER) - _TRUNCATION_RESERVE
    fraction = int(len(task) * MAX_ATTACHMENT_FRACTION)
    budget = min(room, fraction)
    if budget < MIN_ATTACHMENT_CHARS:
        return 0
    # Never the whole thing, even when the fraction arithmetic rounds past it.
    return max(0, min(budget, len(task) - 1))


def handover_nudge(reason: str) -> str:
    """What the worker is told after a refused handover.

    Bounded by `WorkerState.rebrief_turns` (at most `MAX_REBRIEF_TURNS`). If the
    worker still cannot produce a thin handover, the task stays and the user is
    told — the router never trims a brief itself, because a mechanically cut
    paragraph asks a specialist to act on a request nobody wrote.
    """
    if reason == "empty_brief":
        what = (
            "Your DELEGATE line carried no task. The external model receives only that one\n"
            "line, so an empty handover sends it nothing."
        )
    elif reason == "placeholder_brief":
        what = (
            "Your DELEGATE line copied the placeholder from these instructions instead of\n"
            "writing a task. The external model receives only that one line, so it would\n"
            "get no work it could act on."
        )
    elif reason == "handover_too_large":
        what = (
            f"Your DELEGATE line is longer than the {MAX_HANDOVER_CHARS}-character handover\n"
            "cap. The whole task never leaves this machine."
        )
    else:
        what = (
            "Your DELEGATE line repeated the whole task. The external model must never\n"
            "receive the whole task — only the thin part it needs."
        )
    return (
        f"{what}\n"
        "\n"
        "Either answer the request yourself, or write one DELEGATE line in your own words\n"
        "for a specialist who cannot see this machine. Do not copy the user's message or\n"
        "paste the whole task. Remove or generalise private details: names, emails, file\n"
        "paths, repository or project names, hostnames, IPs, IDs, keys and client names.\n"
        "Include the goal, concrete facts or exact error text, hard constraints, what done\n"
        "looks like, and the output format the receiver needs; there is no artificial length limit.\n"
        "\n"
        f"Bad: DELEGATE {BAD_PROMPT_EXAMPLE}\n"
        f"Good: DELEGATE {GOOD_NUDGE_EXAMPLE}\n"
        "\n"
        "If you cannot do either, say plainly what you could not do and why; nothing will\n"
        "be sent."
    )


__all__ = [
    "MAX_ATTACHMENT_FRACTION",
    "MAX_HANDOVER_CHARS",
    "MIN_ATTACHMENT_CHARS",
    "WHOLE_TASK_LENGTH",
    "WHOLE_TASK_OVERLAP",
    "HandoverCheck",
    "attachment_budget",
    "check_handover",
    "handover_nudge",
    "is_whole_task",
]
