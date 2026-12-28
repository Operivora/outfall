"""Port of `src/privacy/detector.ts` — critical-info scanner (keys, emails, PII…)."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from outfall.contracts import PrivacyPatternConfig

from .types import DetectorHit, Severity

MAX_MATCHES_PER_HIT = 10

_SEVERITY_RANK: dict[Severity, int] = {"low": 0, "high": 1, "critical": 2}

_KEY_CHAR = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
_ALPHA = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
_LOCAL_CHAR = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._%+-")
_DOMAIN_CHAR = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-")
_ASCII_DIGITS = frozenset("0123456789")

#: Prefix family -> (literal prefix, minimum body length, word-chain excluded).
#: A body that reads as an identifier is rejected only for provider families
#: whose names collide with model names; generic `sk-`/`pk-`/`rk-`/`gk-` keys
#: stay matched regardless of shape.
_API_KEY_FAMILIES: tuple[tuple[str, int, bool], ...] = (
    ("sk-", 16, False),
    ("pk-", 16, False),
    ("rk-", 16, False),
    ("gk-", 16, False),
    ("gsk_", 16, True),
    ("csk-", 16, True),
    ("xai-", 24, True),
    ("pplx-", 24, True),
    ("nvapi-", 20, True),
    ("fw_", 16, True),
    ("jina_", 16, True),
    ("r8_", 16, True),
)


def _is_digits(s: str) -> bool:
    return bool(s) and all(c in _ASCII_DIGITS for c in s)


def _is_simple_word(s: str) -> bool:
    """`[A-Z]?[a-z]+` — the first segment of a word-chain identifier."""
    n = len(s)
    if n == 0:
        return False
    i = 1 if s[0] in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" else 0
    if i >= n:
        return False
    return all("a" <= c <= "z" for c in s[i:])


def _is_word_segment(s: str) -> bool:
    """`[A-Z]?[a-z]+(?:[A-Z][a-z]+)*` — a CamelCase word segment."""
    n = len(s)
    if n == 0:
        return False
    i = 1 if "A" <= s[0] <= "Z" else 0
    if i >= n or not ("a" <= s[i] <= "z"):
        return False
    while i < n:
        c = s[i]
        if "a" <= c <= "z":
            i += 1
        elif "A" <= c <= "Z":
            if i + 1 >= n or not ("a" <= s[i + 1] <= "z"):
                return False
            i += 2
        else:
            return False
    return True


def _is_repeat_segment(s: str) -> bool:
    return _is_word_segment(s) or _is_digits(s)


def _is_first_segment(s: str) -> bool:
    return _is_simple_word(s) or _is_digits(s)


def _is_segment_with_trailing_digits(s: str) -> bool:
    """`(?:[A-Z]?[a-z]+|\\d+)(?:[A-Z]?\\d+)?` — last segment of a chain."""
    if _is_repeat_segment(s):
        return True
    n = len(s)
    j = n
    while j > 0 and "0" <= s[j - 1] <= "9":
        j -= 1
    if j == n or j == 0:
        return False
    if _is_repeat_segment(s[:j]):
        return True
    return "A" <= s[j - 1] <= "Z" and _is_repeat_segment(s[: j - 1])


def _is_camel_case_chain(s: str) -> bool:
    """The no-separator word-chain shape (`ProviderConfigurationParser2`)."""
    n = len(s)
    j = n
    while j > 0 and "0" <= s[j - 1] <= "9":
        j -= 1
    if j == n:
        p = s
    else:
        if j == 0:
            return False
        p = s[:j]
        if "A" <= p[-1] <= "Z":
            p = p[:-1]
    if not _is_word_segment(p):
        return False
    return any("A" <= c <= "Z" for c in p[1:])


def _word_chain_flags(run: str) -> dict[int, bool]:
    """Whether `run[offset:]` is a model-name word chain, in one linear pass.

    Built once per key run so a long adversarial token with many candidate
    prefixes is never re-parsed per candidate (the old lookahead was
    quadratic on repeated prefixes such as `csk-csk-…` and on long chains).
    Keys are part start offsets; every candidate tail starts at one because
    each excluded prefix ends in `-` or `_`.
    """
    parts: list[tuple[int, int]] = []
    seg_start = 0
    for idx, ch in enumerate(run):
        if ch in "-_":
            parts.append((seg_start, idx))
            seg_start = idx + 1
    parts.append((seg_start, len(run)))
    nparts = len(parts)
    strings = [run[s:e] for s, e in parts]
    first_ok = [_is_first_segment(p) for p in strings]
    seg_ok = [_is_repeat_segment(p) for p in strings]
    last = nparts - 1
    last_ok = _is_segment_with_trailing_digits(strings[last])
    last_chain = _is_camel_case_chain(strings[last])
    suffix_seg = [False] * nparts
    suffix_seg[last] = True
    for p in range(last - 1, -1, -1):
        suffix_seg[p] = seg_ok[p] and suffix_seg[p + 1]
    flags: dict[int, bool] = {}
    for p, (start, _end) in enumerate(parts):
        ok = last_chain if p == last else first_ok[p] and suffix_seg[p + 1] and last_ok
        flags[start] = ok
    return flags


def _is_regex_word(ch: str) -> bool:
    """Python `\\w` approximation for `\\b` boundaries (ASCII key runs)."""
    return ch.isalnum() or ch == "_"


def _match_key_family(run: str, pos: int) -> tuple[int, int, bool] | None:
    for literal, minimum, excluded in _API_KEY_FAMILIES:
        if run.startswith(literal, pos):
            return len(literal), minimum, excluded
    return None


def _scan_api_keys(text: str) -> list[str]:
    """Find provider API keys in one linear pass per key-character run.

    Replaces the regex with a negative lookahead for a model-name word chain,
    which was both hard to read and quadratic on adversarial input. Semantics
    are unchanged: same prefixes and minimum body lengths, `\\b` boundaries,
    greedy body ending on a word character, non-overlapping left-to-right
    matches, and the word-chain exclusion for the named provider families.
    """
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n and len(out) < MAX_MATCHES_PER_HIT:
        if text[i] not in _KEY_CHAR:
            i += 1
            continue
        run_start = i
        while i < n and text[i] in _KEY_CHAR:
            i += 1
        run_end = i
        run = text[run_start:run_end]
        rn = len(run)
        last_dash = run.rfind("-")
        last_word = max((k for k in range(rn - 1, -1, -1) if run[k] != "-"), default=-1)
        next_out = text[run_end] if run_end < n else ""
        next_out_word = bool(next_out) and _is_regex_word(next_out)
        flags: dict[int, bool] | None = None
        pos = 0
        while pos < rn and len(out) < MAX_MATCHES_PER_HIT:
            if pos == 0:
                boundary = run_start == 0 or not _is_regex_word(text[run_start - 1])
            else:
                boundary = not _is_regex_word(run[pos - 1])
            if not boundary:
                pos += 1
                continue
            spec = _match_key_family(run, pos)
            if spec is None:
                pos += 1
                continue
            prefix_len, min_body, excluded = spec
            body_start = pos + prefix_len
            if next_out_word:
                end_rel = last_dash + 1 if last_dash >= body_start else None
            else:
                end_rel = last_word + 1 if last_word >= body_start else None
            if end_rel is None or end_rel - body_start < min_body:
                pos += 1
                continue
            if excluded:
                if flags is None:
                    flags = _word_chain_flags(run)
                if flags.get(body_start, False):
                    pos += 1
                    continue
            out.append(run[pos:end_rel])
            pos = end_rel
    return out


def _scan_emails(text: str) -> list[str]:
    """Find email addresses in one linear pass over the text.

    The regex `\\b[local]+@[domain]+\\.[alpha]{2,}\\b` backtracked quadratically
    over a long `@`-free token (60k chars of `pplx-aa-…` took 1.4s). This
    scanner starts at each `@`, walks its disjoint local and domain runs once,
    and reproduces the regex's leftmost/earliest-boundary and greedy-domain
    backtracking semantics.
    """
    out: list[str] = []
    n = len(text)
    for pos, ch in enumerate(text):
        if ch != "@" or len(out) >= MAX_MATCHES_PER_HIT:
            continue
        local_start = pos
        while local_start > 0 and text[local_start - 1] in _LOCAL_CHAR:
            local_start -= 1
        if local_start == pos:
            continue
        start: int | None = None
        prev_word = _is_regex_word(text[local_start - 1]) if local_start > 0 else False
        for i in range(local_start, pos):
            cur_word = _is_regex_word(text[i])
            if prev_word != cur_word:
                start = i
                break
            prev_word = cur_word
        if start is None:
            continue
        domain_start = pos + 1
        domain_end = domain_start
        while domain_end < n and text[domain_end] in _DOMAIN_CHAR:
            domain_end += 1
        if domain_end == domain_start:
            continue
        end: int | None = None
        k = domain_end - 1
        while k > domain_start:
            if text[k] == ".":
                t = k + 1
                while t < domain_end and text[t] in _ALPHA:
                    t += 1
                if t - (k + 1) >= 2:
                    nxt = text[t] if t < n else ""
                    if not nxt or not _is_regex_word(nxt):
                        end = t
                        break
            k -= 1
        if end is not None:
            out.append(text[start:end])
    return out


@dataclass(frozen=True)
class _Builtin:
    label: str
    re: re.Pattern[str] | None
    severity: Severity
    # Which capture group holds the value to redact. 0 means the whole match.
    # `password=hunter2` must keep the key name and redact only the value.
    value_group: int = 0
    # Linear scanner for patterns whose regex backtracked quadratically; when
    # present it replaces `re` and returns the same match values.
    scan: Callable[[str], list[str]] | None = None


BUILTIN_PATTERNS: list[_Builtin] = [
    _Builtin(
        "aws-access-key",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        "critical",
    ),
    _Builtin(
        "private-key",
        re.compile(
            r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----[\s\S]{0,400}?"
            r"-----END (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"
        ),
        "critical",
    ),
    # Dash-prefixed key families plus the provider-specific prefixes the
    # generic `sk-` rule never matched: Groq `gsk_`, Cerebras `csk-`, xAI
    # `xai-`, Perplexity `pplx-`, NVIDIA NIM `nvapi-`, Fireworks `fw_`, Jina
    # `jina_`, Replicate `r8_`. Each family matches a realistic key body — a
    # long run from the key alphabet — and rejects a word-like chain (any
    # case, hyphen/underscore separated or CamelCase), which is a model name or
    # identifier rather than a key (`xai-grok-4-fast-reasoning-0709`,
    # `pplx-Sonar-Reasoning-Pro-Online`, `csk-provider-configuration-parser`,
    # `gsk_TestProviderIdentifierWithWords`, `jina_EmbeddingModelIdentifierV2`).
    # Real keys are long unbroken alphanumeric/mixed-case runs; a synthetic
    # key that contains `_`/`-` with mixed case still matches. Vendor
    # alphabets are uncertain, so the classes stay conservative and exact
    # configured-key scrubbing in `providers/health.py` covers the rest
    # (Mistral, Together, Cohere, private hosts). Scanning lives in
    # `_scan_api_keys` (linear; the old word-chain lookahead was quadratic on
    # long adversarial tokens and repeated prefixes).
    _Builtin("api-key", None, "critical", scan=_scan_api_keys),
    # GitHub / GitLab tokens. The `sk-` family above never matched them, so a
    # `ghp_…` pasted into a conversation left the machine verbatim — caught by
    # kaggle/prove_gate.py, which sends one through a real delegation and asserts
    # on what the frontier provider was handed. `github_pat_` is the fine-grained
    # shape; `glpat-` is GitLab's.
    _Builtin(
        "github-token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{20,})\b"),
        "critical",
    ),
    _Builtin("gitlab-token", re.compile(r"\bglpat-[A-Za-z0-9_\-]{20,}\b"), "critical"),
    # Provider key families the generic `sk-` rule never matched. Each one was
    # verified to cross the gate verbatim before this rule existed — the prefix
    # is what makes the shape unmistakable, so no model or heuristic is needed.
    # (Stripe's `pk_` keys are publishable and deliberately not matched.)
    _Builtin(
        "stripe-key",
        re.compile(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b"),
        "critical",
    ),
    # Slack bot/user/app/refresh tokens: `xoxb-`, `xoxp-`, `xoxa-`, `xoxr-`, `xoxs-`.
    _Builtin("slack-token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"), "critical"),
    # Google API keys are exactly `AIza` + 35 URL-safe characters.
    _Builtin("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"), "critical"),
    _Builtin("huggingface-token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"), "critical"),
    _Builtin("npm-token", re.compile(r"\bnpm_[A-Za-z0-9]{30,}\b"), "critical"),
    _Builtin(
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b"),
        "critical",
    ),
    _Builtin(
        "database-url",
        re.compile(r"\b(?:postgres|mysql|mongodb|redis)(?:\+\w+)?:\/\/[^\s\"'`]+"),
        "critical",
    ),
    _Builtin("bearer-token", re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{16,}\b"), "high"),
    # Scanned in one linear pass: the regex was quadratic over a long token
    # without `@` (`pplx-aa-aa-…`). See `_scan_emails`.
    _Builtin("email", None, "high", scan=_scan_emails),
    _Builtin(
        "phone",
        # A leading `\b` cannot match *before* a `+` (space and plus are both non-word),
        # so the engine re-anchors after the sign and emits `+[REDACTED:phone]` — a
        # stranded plus in text the user reads. An explicit lookbehind instead lets
        # the whole number including its `+` be the match. The trailing guard stays a
        # permissive `\b`: a period-suffixed number must still be caught, because the
        # generaliser declines those (its `(?![\w.])` blocks a trailing sentence dot)
        # and this stage is the only thing standing behind it.
        re.compile(r"(?<![\w.+])(?:\+\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b"),
        "high",
    ),
    # International numbers. The 3-3-4 pattern above is North-American in shape, so
    # `+44 20 7946 0958` and `+33 1 42 68 53 00` slipped past it entirely — a PII
    # leak in a product whose only promise is that this does not leave the machine.
    # A literal `+` is a strong enough signal to allow looser grouping: erring
    # toward redaction is the correct bias for a gate, and false positives only
    # cost a placeholder in a brief the external model reads. Group sizes vary by
    # country (1 to 4 digits), so they are bounded rather than fixed; the final
    # group must still be 2-4 digits, which every real national number satisfies.
    _Builtin(
        "phone",
        re.compile(r"(?<![\w+])\+\d{1,3}[\s.-]?(?:\(?\d{1,4}\)?[\s.-]?){1,4}\d{2,4}\b"),
        "high",
    ),
    # Trunk-prefixed national format (`020 7946 0958`), which is how UK local
    # numbers are normally written — no `+` in sight. Explicit separators are
    # required so an unbroken 10-digit order or account number cannot match.
    _Builtin(
        "phone",
        re.compile(r"(?<![\w.])0\d{1,4}[\s.-]\(?\d{3,4}\)?[\s.-]\d{3,4}\b"),
        "high",
    ),
    _Builtin("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "critical"),
    _Builtin("credit-card", re.compile(r"\b(?:\d{4}[\s-]?){3}\d{4}\b"), "critical"),
    _Builtin(
        "ip-address",
        re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
        "high",
    ),
    _Builtin(
        "url-credentials",
        re.compile(r"\bhttps?:\/\/[^\s\"'`]*:[^\s\"'`@]*@[^\s\"'`]+\b"),
        "critical",
    ),
    # Plain-text credentials. A password is not key-shaped, so the rules above
    # never saw `password=Sup3rS3cret!` and "block on critical" never fired.
    # Keep the key name; redact only the value (value_group=1).
    #
    # The lookbehind excludes a *letter* but not `_` or a digit, because the
    # shape that actually appears in logs and compose files is prefixed:
    # `DB_PASSWORD=`, `MYSQL_ROOT_PASSWORD=`, `MY_REFRESH_TOKEN=`. A leading
    # `\b` could not match after `_` (a word character), so those env-var forms
    # were invisible to a rule that claimed to cover them.
    _Builtin(
        "password",
        re.compile(
            r"(?<![A-Za-z])(?:password|passwd|pass|pwd|secret|token|api[_-]?key)\s*[:=]\s*"
            r"(\"[^\"]+\"|'[^']+'|\S+)",
            re.IGNORECASE,
        ),
        "high",
        value_group=1,
    ),
    # Prose: "user admin pass hunter2". The negative lookahead keeps ordinary
    # instructions ("pass the tests", "pass it along") out. The value must also
    # look credential-shaped — contain a digit or a symbol — because otherwise
    # normal prose ("the tests pass alone and fail together") reads as a
    # password and the gate over-redacts every review comment. A purely
    # alphabetic password is still caught in its explicit form
    # (`password=correcthorse`), which is the shape that actually appears.
    _Builtin(
        "password",
        re.compile(
            r"\bpass(?:word)?\s+(?!the\b|a\b|an\b|it\b|this\b|that\b|your\b|my\b|"
            r"all\b|tests?\b|through\b|along\b|over\b|on\b|back\b)"
            r"(?=\S*[0-9!@#$%^&*_+=~-])(\S{4,})",
            re.IGNORECASE,
        ),
        "high",
        value_group=1,
    ),
]


@dataclass
class DetectOptions:
    custom: list[PrivacyPatternConfig] | None = None


def _luhn_ok(raw: str) -> bool:
    digits = [int(c) for c in raw if c.isdigit()]
    if len(digits) < 13 or len(digits) > 19:
        return False
    total = 0
    parity = len(digits) % 2
    for i, d in enumerate(digits):
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _collect(
    pattern: re.Pattern[str], text: str, *, luhn: bool = False, group: int = 0
) -> list[str]:
    out: list[str] = []
    for m in pattern.finditer(text):
        value = m.group(group)
        if not value:
            continue
        if luhn and not _luhn_ok(value):
            continue
        out.append(value)
        if len(out) >= MAX_MATCHES_PER_HIT:
            break
    return out


def _merge_hits(hits: list[DetectorHit]) -> list[DetectorHit]:
    """Collapse hits that share a label, and drop contained matches.

    Several built-in patterns describe overlapping shapes of the same value — an
    international number matches both the 3-3-4 rule and the looser country-code
    rule, and a credit card can also read as a phone. Left alone the audit log
    records the same secret twice, and the removal count overstates what was
    actually stripped. A shorter match wholly inside a longer one is redundant:
    `redact_text` replaces longest-first, so the short match is already gone by
    the time it would be applied.
    """
    order: list[str] = []
    merged: dict[str, DetectorHit] = {}
    for h in hits:
        existing = merged.get(h.label)
        if existing is None:
            merged[h.label] = DetectorHit(severity=h.severity, label=h.label, matches=list(h.matches))
            order.append(h.label)
            continue
        # Keep the most severe classification if two patterns disagree.
        if _SEVERITY_RANK[h.severity] > _SEVERITY_RANK[existing.severity]:
            existing.severity = h.severity
        existing.matches.extend(h.matches)

    for label in order:
        hit = merged[label]
        uniq = list(dict.fromkeys(hit.matches))
        kept = [m for m in uniq if not any(m != other and m in other for other in uniq)]
        hit.matches = kept
    return [merged[label] for label in order]


def detect_critical_info(text: str, opts: DetectOptions | None = None) -> list[DetectorHit]:
    hits: list[DetectorHit] = []
    for p in BUILTIN_PATTERNS:
        if p.scan is not None:
            matches = p.scan(text)
        elif p.re is not None:
            matches = _collect(p.re, text, luhn=p.label == "credit-card", group=p.value_group)
        else:
            continue
        if matches:
            hits.append(DetectorHit(severity=p.severity, label=p.label, matches=matches))
    for c in opts.custom if opts and opts.custom else []:
        try:
            re_ = re.compile(c.regex)
            matches = _collect(re_, text)
            if matches:
                hits.append(DetectorHit(severity=c.severity, label=c.label, matches=matches))
        except re.error:
            continue
    return _merge_hits(hits)


def redact_text(text: str, hits: list[DetectorHit]) -> str:
    out = text
    # Longest first so a full AWS key is replaced before a prefix fragment.
    replacements: list[tuple[str, str]] = []
    for hit in hits:
        for m in hit.matches:
            replacements.append((m, f"[REDACTED:{hit.label}]"))
    replacements.sort(key=lambda pair: len(pair[0]), reverse=True)
    for raw, placeholder in replacements:
        out = out.replace(raw, placeholder)
    return out


__all__ = ["BUILTIN_PATTERNS", "DetectOptions", "detect_critical_info", "redact_text"]
