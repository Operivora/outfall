"""Shape heuristics for a prose request — pure, no model, no I/O.

Classifies a request into conservative hard-task shapes: `build`, `architecture`,
`debug`, `research`, `long_form`, `reasoning`. It is used to give a worker that
answered a hard request too briefly **one** nudge to delegate; the worker still
writes the brief, so authorship is intact.

Deliberately crude. A false positive costs one local turn; a false negative
leaves the old behaviour. It never triggers a remote call by itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: Verbs that ask for something to be produced, not merely discussed.
_BUILD_VERB = re.compile(
    r"\b(build|create|implement|develop|design|make|scaffold)\b", re.IGNORECASE
)
#: Artifacts that are a whole deliverable rather than a one-line snippet.
_ARTIFACT = re.compile(
    r"\b(app|application|website|webapp|site|page|component|dashboard|game|"
    r"backend|frontend|api|service)\b",
    re.IGNORECASE,
)

#: Architecture, design, migration, refactor and strategy work.
_ARCH_CORE = re.compile(
    r"\b(architecture|architect|architectural|migration|migrate|refactor|"
    r"refactoring|trade-?offs?|system design|software design)\b",
    re.IGNORECASE,
)
_ARCH_INTENT = re.compile(r"\b(design|designing|plan|planning|strategy)\b", re.IGNORECASE)
_ARCH_CONTEXT = re.compile(
    r"\b(system|systems|service|services|api|platform|database|schema|module|"
    r"app|application|architecture|pipeline|migration|implementation|component|"
    r"backend|frontend|infrastructure)\b",
    re.IGNORECASE,
)

#: Unambiguous debugging signals: the request names debugging or a failure
#: artifact, not merely the word "error"/"exception".
_DEBUG_DIRECT = re.compile(
    r"\b(debug|debugging|traceback|stack trace|stacktrace|segfault|root cause|"
    r"race condition|memory leak)\b",
    re.IGNORECASE,
)
#: `why ...` about a failure asks for diagnosis. A bare "exception" or "crash"
#: only counts when a why/fix/debug intent is present: "What does this exception
#: mean in Python?" is a definition question, not a debugging task.
_DEBUG_WHY = re.compile(
    r"\bwhy\b[^.!?\n]{0,80}\b(?:fail|fails|failed|failing|crash|crashes|"
    r"error|errors|exception|exceptions|broken|not working|doesn'?t work)\b",
    re.IGNORECASE,
)
#: A fix/troubleshoot intent aimed at a crash, exception or bug. The verb carries
#: the intent, so a bare failure noun ("What does this exception mean?") stays
#: out while "Fix the crash in..." matches.
_DEBUG_REQUEST = re.compile(
    r"\b(?:fix|fixes|fixing|resolve|resolving|troubleshoot|troubleshooting|"
    r"diagnose|diagnosing|find|finding)\b[^.!?\n]{0,60}\b(?:crash|crashes|"
    r"crashing|crashed|exception|exceptions|error|errors|traceback|stack trace|"
    r"bug|failure|fails|failing|broken|not working)\b",
    re.IGNORECASE,
)

#: Research, comparison, evaluation and analysis.
_RESEARCH = re.compile(
    r"\b(research|researching|compare|comparing|comparison|evaluate|evaluation|"
    r"analyse|analyze|analysis|benchmark|benchmarking|investigate|investigation|"
    r"literature review|survey)\b",
    re.IGNORECASE,
)

#: Long-form writing: an explicit writing verb plus a document artifact.
_LONG_FORM_VERB = re.compile(
    r"\b(write|writing|generate|draft|compose|produce)\b", re.IGNORECASE
)
_LONG_FORM_NOUN = re.compile(
    r"\b(article|essay|report|document|documentation|guide|manual|spec|"
    r"specification|whitepaper|proposal|blog post|tutorial|book|chapter)\b",
    re.IGNORECASE,
)

#: Proving, deriving and algorithmic reasoning.
_REASONING = re.compile(
    r"\b(prove|proof|derive|derivation|optimi[sz]e|optimi[sz]ing|optimisation|"
    r"optimization|algorithm|complexity|big-?o|dynamic programming|"
    r"mathematical induction)\b",
    re.IGNORECASE,
)

_MIN_CHARS = 30
_MIN_RESEARCH_CHARS = 30


@dataclass(frozen=True)
class TaskShape:
    """The hard-task shapes a request reads like, if any."""

    complex: bool
    kinds: tuple[str, ...]


def classify_task(task: str) -> TaskShape:
    """Conservative shape classification for a prose request.

    Only shapes that a local one-shot answer rarely satisfies are reported. A
    short greeting, a quick math question or a small single-function request
    comes back `complex=False`.
    """
    text = task.strip()
    if len(text) < _MIN_CHARS:
        return TaskShape(complex=False, kinds=())

    kinds: list[str] = []
    if _BUILD_VERB.search(text) is not None and _ARTIFACT.search(text) is not None:
        kinds.append("build")
    if _ARCH_CORE.search(text) is not None or (
        _ARCH_INTENT.search(text) is not None and _ARCH_CONTEXT.search(text) is not None
    ):
        kinds.append("architecture")
    if (
        _DEBUG_DIRECT.search(text) is not None
        or _DEBUG_WHY.search(text) is not None
        or _DEBUG_REQUEST.search(text) is not None
    ):
        kinds.append("debug")
    if len(text) >= _MIN_RESEARCH_CHARS and _RESEARCH.search(text) is not None:
        kinds.append("research")
    if (
        _LONG_FORM_VERB.search(text) is not None
        and _LONG_FORM_NOUN.search(text) is not None
    ):
        kinds.append("long_form")
    if _REASONING.search(text) is not None:
        kinds.append("reasoning")
    return TaskShape(complex=bool(kinds), kinds=tuple(kinds))


def looks_complex(task: str) -> bool:
    """Backward-compatible boolean: does this read like a hard task?"""
    return classify_task(task).complex


__all__ = ["TaskShape", "classify_task", "looks_complex"]
