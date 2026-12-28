"""Per-account health and backoff for remote providers.

A configured provider may have several accounts (several API keys). Round-robin
alone keeps drawing a dead key until it happens to be the one picked — so one
revoked key quietly burns a share of every request's latency and, worse, makes
requests fail that would otherwise have succeeded on the next account.

Each account therefore carries:

- `status` — `unknown` (untried), `ok`, `degraded` (failing intermittently),
  `dead` (credential rejected), `rate_limited` (provider asked us to wait)
- `last_error` — the most recent message, for the dashboard
- `backoff_level` — incremented on failure, reset on success
- `cooldown_until` — epoch seconds; the account is skipped until then

Backoff is `base * 2^level`, capped. Failure classes get different treatment,
because they are not equally likely to clear:

| class | examples | backoff |
|---|---|---|
| `auth` | 401, 403 | long — a revoked key does not fix itself; needs a human |
| `rate_limit` | 429 | honours `Retry-After` when present, else the ramp |
| `server` | 5xx | the standard ramp |
| `transport` | timeouts, DNS, connection reset | the standard ramp |
| `other` | 4xx (not 401/403/429), non-provider errors | none — a bad request is not a sick account |

`other` failures still record `last_error`, `last_failure_class`, `calls` and
`failures`, but leave `status`, `backoff_level` and `cooldown_until` untouched:
a caller-side 400 must not put the account (or every fallback model on the
provider) into backoff. `unknown` accounts are never skipped — a first failure
must not take a pool out of rotation before it has been tried.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from outfall.privacy.detector import detect_critical_info, redact_text

type AccountStatus = Literal["unknown", "ok", "degraded", "dead", "rate_limited"]
type FailureClass = Literal["auth", "rate_limit", "server", "transport", "other"]

# Exponential ramp, seconds. Level 5 at base 30s is ~16 min; the cap keeps a
# long-dead key from being parked forever in case someone fixes it out of band.
BACKOFF_BASE_SECONDS = 30.0
BACKOFF_MAX_SECONDS = 3600.0
BACKOFF_MAX_LEVEL = 7

# An auth failure is treated as near-terminal: hours, not minutes.
AUTH_BACKOFF_SECONDS = 900.0


def classify_error(err: BaseException) -> FailureClass:
    """Bucket a provider exception so it can be backed off appropriately."""
    status = getattr(getattr(err, "response", None), "status_code", None)
    if status is None:
        status = getattr(err, "status_code", None)
    if isinstance(status, int):
        if status in (401, 403):
            return "auth"
        if status == 429:
            return "rate_limit"
        if status >= 500:
            return "server"
        # 4xx that is not auth/rate-limit is a bad request, not a sick account.
        # Backing off would punish the account for the caller's mistake.
        return "other"
    name = type(err).__name__
    if name in ("TimeoutException", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout"):
        return "transport"
    if name in ("ConnectError", "ProxyError", "UnsupportedProtocol", "TransportError"):
        return "transport"
    return "other"


def _retry_after_seconds(err: BaseException) -> float | None:
    """Extract `Retry-After` from a 429, if the provider sent one."""
    response = getattr(err, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


@dataclass
class AccountHealth:
    """Mutable health record for one credential."""

    label: str
    status: AccountStatus = "unknown"
    last_error: str | None = None
    last_failure_class: FailureClass | None = None
    backoff_level: int = 0
    cooldown_until: float = 0.0
    calls: int = 0
    failures: int = 0
    # Set by an explicit live test (`POST /api/providers/test`) rather than
    # inferred from a real call.
    tested_at: float | None = None

    def available(self, now: float | None = None) -> bool:
        """True unless the account is cooling down."""
        return (now if now is not None else time.time()) >= self.cooldown_until

    def cooldown_remaining(self, now: float | None = None) -> float:
        t = now if now is not None else time.time()
        return max(0.0, self.cooldown_until - t)

    def record_success(self) -> None:
        self.status = "ok"
        self.last_error = None
        self.last_failure_class = None
        self.backoff_level = 0
        self.cooldown_until = 0.0
        self.calls += 1

    def record_failure(self, err: BaseException, now: float | None = None) -> None:
        t = now if now is not None else time.time()
        klass = classify_error(err)
        self.calls += 1
        self.failures += 1
        self.last_error = _message(err)
        self.last_failure_class = klass
        if klass == "other":
            # Bad request / non-provider error: record it, but do not cool the
            # account down. A caller-side 400 otherwise poisons every fallback
            # model on the same provider with "Every account in backoff".
            return
        self.backoff_level = min(self.backoff_level + 1, BACKOFF_MAX_LEVEL)
        if klass == "auth":
            self.status = "dead"
            delay = AUTH_BACKOFF_SECONDS
        elif klass == "rate_limit":
            self.status = "rate_limited"
            retry = _retry_after_seconds(err)
            delay = retry if retry is not None else _ramp(self.backoff_level)
        else:
            self.status = "degraded"
            delay = _ramp(self.backoff_level)
        self.cooldown_until = t + delay

    def to_dict(self, now: float | None = None) -> dict[str, Any]:
        t = now if now is not None else time.time()
        return {
            "label": self.label,
            "status": self.status,
            "lastError": self.last_error,
            "lastFailureClass": self.last_failure_class,
            "backoffLevel": self.backoff_level,
            "rateLimitedUntil": round(self.cooldown_until, 3) if self.cooldown_until > t else None,
            "cooldownRemainingSec": round(self.cooldown_remaining(t), 1),
            "calls": self.calls,
            "failures": self.failures,
            "testedAt": self.tested_at,
        }


def _ramp(level: int) -> float:
    """`base * 2^level`, capped."""
    delay: float = BACKOFF_BASE_SECONDS * (2 ** max(0, level - 1))
    return float(min(delay, BACKOFF_MAX_SECONDS))


#: Bound on the provider error message carried into the exception detail.
ERROR_DETAIL_LIMIT = 512
#: Bound on the raw error response body read before parsing.
_ERROR_BODY_LIMIT = 4096

# Exact configured credentials, remembered so arbitrary/unknown key formats
# (Mistral, Together, Cohere, or any private host's token) are scrubbed from
# provider-side error text even when no shape rule matches. Keyed dict keeps
# insertion order so the oldest entry can be dropped when the bound is hit;
# the value is the placeholder to substitute — the detector's own label when
# the whole configured value is a recognized key shape, else `[redacted]`.
_CONFIGURED_SECRETS: dict[str, str] = {}
_CONFIGURED_SECRETS_MAX = 256
#: Shorter secrets scrub only at whole-token boundaries so a placeholder key
#: cannot rewrite ordinary prose; longer values are literal replacements.
_WORD_BOUNDARY_BELOW = 8
#: A truncated echo of a configured key is only scrubbed when at least this
#: many leading characters match, so unrelated text cannot be rewritten.
_PARTIAL_PREFIX_MIN = 16
#: A provider may split an echoed configured key with punctuation or whitespace
#: where the key itself had another separator (or inserted one). The remainder
#: is scrubbed too only when it matches at least this many key characters, so
#: ordinary prose after a matched prefix is left alone.
_PARTIAL_SUFFIX_MIN = 4
#: Characters that make up a key-like token boundary.
_KEY_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
)


def _secret_placeholder(secret: str) -> str:
    """The substitution for a configured key value.

    Keep the detector's pinned `[REDACTED:<label>]` placeholder when the whole
    configured value is exactly one detector match, so a configured `sk-`/`gsk_`
    key looks the same as an unknown one. A value the detector does not fully
    recognise (unprefixed, or only partially matched) becomes `[redacted]`.
    """
    hits = detect_critical_info(secret)
    if len(hits) == 1 and hits[0].matches == [secret]:
        return f"[REDACTED:{hits[0].label}]"
    return "[redacted]"


def register_secret(value: str | None) -> None:
    """Remember a configured API key so its literal value is always redacted.

    Defense in depth beside the pattern detector: a provider can echo back an
    arbitrary key shape, and the configured value is known exactly. Any
    non-empty length is accepted — short values are matched only at token
    boundaries so a placeholder key cannot rewrite ordinary prose. Matching is
    case-insensitive, so an uppercased echo of a mixed-case key is scrubbed
    with the same placeholder label. Memory is bounded; the registry is
    in-process only.
    """
    if not isinstance(value, str):
        return
    secret = value.strip()
    if not secret:
        return
    folded = secret.lower()
    if any(existing.lower() == folded for existing in _CONFIGURED_SECRETS):
        return
    if len(_CONFIGURED_SECRETS) >= _CONFIGURED_SECRETS_MAX:
        oldest = next(iter(_CONFIGURED_SECRETS))
        del _CONFIGURED_SECRETS[oldest]
    _CONFIGURED_SECRETS[secret] = _secret_placeholder(secret)


def _replace_bounded(text: str, secret: str, replacement: str) -> str:
    """Replace `secret` (case-insensitively) only where it is a whole key-like token."""
    if not secret:
        return text
    pattern = re.compile(re.escape(secret), re.IGNORECASE)
    out: list[str] = []
    start = 0
    replaced = False
    for match in pattern.finditer(text):
        idx, end = match.start(), match.end()
        before_ok = idx == 0 or text[idx - 1] not in _KEY_CHARS
        after_ok = end >= len(text) or text[end] not in _KEY_CHARS
        if before_ok and after_ok:
            out.append(text[start:idx])
            out.append(replacement)
            start = end
            replaced = True
    if not replaced:
        return text
    out.append(text[start:])
    return "".join(out)


def _replace_any_case(text: str, secret: str, replacement: str) -> str:
    """Replace every case-insensitive occurrence of a long configured secret."""
    if not secret:
        return text
    return re.sub(re.escape(secret), lambda _m: replacement, text, flags=re.IGNORECASE)


def _continuation_end(text: str, start: int, remainder: str) -> int | None:
    """End of a split configured-key remainder echoed right after its prefix.

    A key registered with an internal separator (`SPLITKEY12345678 90ABCDEFGHIJ`)
    echoed with a different one (`SPLITKEY12345678.90ABCDEFGHIJ`) matches only
    its leading prefix. When the following text carries the rest of the
    configured key's alphanumerics (separators may differ or be skipped) the
    caller can scrub that too rather than leave the suffix behind. Returns
    `None` unless the whole remainder matches; never touches prose after an
    unrelated prefix because the alphanumeric tail must match the key itself.
    """
    wanted = [ch for ch in remainder.lower() if ch.isalnum()]
    if len(wanted) < _PARTIAL_SUFFIX_MIN:
        return None
    i = start
    n = len(text)
    for want in wanted:
        skipped = 0
        while i < n and not text[i].isalnum() and skipped < 3:
            i += 1
            skipped += 1
        if i >= n or text[i].lower() != want:
            return None
        i += 1
    return i


def _scrub_truncated_secret(text: str, secret: str, replacement: str) -> str:
    """Scrub a long echoed prefix of a configured secret.

    A provider that truncates an echoed key (for example echoing the first 500
    of 600 characters) or mangles the character after the prefix defeats exact
    matching. A run of at least `_PARTIAL_PREFIX_MIN` leading characters of the
    configured secret is scrubbed wherever it starts on a token boundary —
    even when more key-like characters follow, because a 16+ character match
    is specific enough not to collide with prose. Matching is case-insensitive
    so an uppercased echo is covered; prefixes shorter than the floor and
    prefixes embedded in a longer word are left alone. If the echoed text then
    continues with the rest of the configured key's alphanumerics (a separator
    swapped for punctuation/whitespace), that remainder is scrubbed with it.
    """
    if len(secret) <= _PARTIAL_PREFIX_MIN:
        return text
    limit = len(secret) - 1
    needle = secret.lower()
    out: list[str] = []
    cursor = 0
    idx = 0
    n = len(text)
    while idx < n:
        before_ok = idx == 0 or text[idx - 1] not in _KEY_CHARS
        if before_ok and text[idx].lower() == needle[0]:
            size = 0
            max_size = min(limit, n - idx)
            while size < max_size and text[idx + size].lower() == needle[size]:
                size += 1
            if size >= _PARTIAL_PREFIX_MIN:
                end = idx + size
                if size < len(secret):
                    continuation = _continuation_end(text, end, secret[size:])
                    if continuation is not None:
                        end = continuation
                out.append(text[cursor:idx])
                out.append(replacement)
                idx = end
                cursor = end
                continue
        idx += 1
    if cursor == 0:
        return text
    out.append(text[cursor:])
    return "".join(out)


def _scrub_configured_secrets(text: str) -> str:
    """Replace every registered credential value with its placeholder."""
    if not text or not _CONFIGURED_SECRETS:
        return text
    out = text
    for secret in sorted(_CONFIGURED_SECRETS, key=len, reverse=True):
        placeholder = _CONFIGURED_SECRETS[secret]
        if len(secret) < _WORD_BOUNDARY_BELOW:
            out = _replace_bounded(out, secret, placeholder)
        else:
            out = _replace_any_case(out, secret, placeholder)
            out = _scrub_truncated_secret(out, secret, placeholder)
    return out


def _clean_error_text(text: str) -> str:
    """Strip control characters, collapse whitespace and redact secrets.

    A provider error body is untrusted text that flows into `last_error`,
    `/api/status`, the crossing result, the request log and stdout. Providers
    echo credentials back (OpenAI's 401 literally repeats the presented key).
    Exact configured values are scrubbed both before and after the pattern
    detector, case-insensitively: scrubbing first means a partial detector
    match can never leave part of a configured key behind (a matched prefix
    with a stranded suffix), and the second pass removes anything the
    detector's replacements exposed. Long truncated echoes are scrubbed from a
    16+ character prefix even when followed by more key-like characters.
    """
    chars = [" " if ord(ch) < 32 or ord(ch) == 127 else ch for ch in text]
    collapsed = " ".join("".join(chars).split())
    scrubbed = _scrub_configured_secrets(collapsed)
    redacted = redact_text(scrubbed, detect_critical_info(scrubbed))
    return _scrub_configured_secrets(redacted)


def redact_error_text(text: str, *, limit: int | None = None) -> str:
    """Clean one error string for a log or API surface, optionally bounded."""
    cleaned = _clean_error_text(text)
    if limit is not None and len(cleaned) > limit:
        cleaned = cleaned[:limit] if limit <= 3 else cleaned[: limit - 3].rstrip() + "..."
    return cleaned


_ERROR_TEXT_KEYS = ("message", "msg", "detail", "error_description")


def _extract_error_message(data: Any, *, depth: int = 0) -> str:
    """Pull a human-readable message out of a decoded provider error body.

    Handles OpenAI and Anthropic shapes (`{"error": {"message": ...}}`,
    `{"error": "..."}`), nested `error` objects, top-level
    `message`/`detail`/`msg`/`error_description`, and plain strings. Bounded
    depth so a pathological body cannot recurse without end.
    """
    if isinstance(data, str):
        return data if data.strip() else ""
    if depth > 3 or not isinstance(data, dict):
        return ""
    error = data.get("error")
    if isinstance(error, dict):
        for key in _ERROR_TEXT_KEYS:
            candidate = error.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate
        candidate = error.get("error")
        if isinstance(candidate, (dict, str)):
            nested = _extract_error_message(candidate, depth=depth + 1)
            if nested:
                return nested
        nested = _extract_error_message(error, depth=depth + 1)
        if nested:
            return nested
    elif isinstance(error, str) and error.strip():
        return error
    for key in _ERROR_TEXT_KEYS:
        candidate = data.get(key)
        if isinstance(candidate, str) and candidate.strip():
            return candidate
    return ""


def parse_error_body(body: str, *, limit: int = ERROR_DETAIL_LIMIT) -> str:
    """Extract a bounded, sanitized message from a provider error body.

    Handles the OpenAI/Anthropic shapes (`{"error": {"message": "..."}}`), a
    string `error`, nested objects, top-level `message`/`detail`, and plain
    text. Never reads request headers or credentials; only the response body
    is used, and its text is credential-redacted and exact configured keys
    scrubbed before it is returned.
    """
    raw = (body or "").strip()
    message = ""
    if raw:
        try:
            data: Any = json.loads(raw)
        except (ValueError, TypeError):
            data = None
        message = _extract_error_message(data)
        if not message:
            message = raw
    cleaned = _clean_error_text(message)
    if len(cleaned) > limit:
        cleaned = cleaned[:limit] if limit <= 3 else cleaned[: limit - 3].rstrip() + "..."
    return cleaned


async def _read_error_body(response: Any, *, limit: int = _ERROR_BODY_LIMIT) -> str:
    """Read at most `limit` bytes of an error response body, streaming-safe."""
    text = ""
    try:
        candidate = response.text
        if isinstance(candidate, str):
            text = candidate
    except (httpx.ResponseNotRead, httpx.StreamError, AttributeError, RuntimeError):
        text = ""
    if not text:
        try:
            buf = bytearray()
            async for chunk in response.aiter_bytes():
                buf.extend(chunk)
                if len(buf) >= limit:
                    break
            text = bytes(buf[:limit]).decode("utf-8", errors="replace")
        except (httpx.HTTPError, httpx.StreamError, AttributeError, RuntimeError):
            text = ""
    return text[:limit]


async def http_error_detail(
    response: Any, *, limit: int = ERROR_DETAIL_LIMIT
) -> str:
    """Format a non-2xx response as `HTTP <status>: <bounded provider message>`."""
    body = await _read_error_body(response)
    message = parse_error_body(body, limit=limit)
    status = getattr(response, "status_code", 0)
    if message:
        return f"HTTP {status}: {message}"
    phrase = _clean_error_text(str(getattr(response, "reason_phrase", "") or ""))
    return f"HTTP {status} {phrase}".strip()


async def raise_for_status_detail(response: Any, *, limit: int = ERROR_DETAIL_LIMIT) -> None:
    """Raise `HTTPStatusError` with the provider's error message in the detail."""
    status = getattr(response, "status_code", 0)
    if not isinstance(status, int) or status < 400:
        return
    detail = await http_error_detail(response, limit=limit)
    raise httpx.HTTPStatusError(detail, request=response.request, response=response)


def _message(err: BaseException) -> str:
    detail = getattr(err, "response", None)
    status = getattr(detail, "status_code", None)
    text = str(err)
    # httpx embeds the whole request line, including the URL. Keys are in
    # headers, not the URL, so this is safe — but redact and keep it short.
    head = _clean_error_text(text.split("\n", 1)[0])
    if status is not None and f" {status}" not in head:
        return f"HTTP {status}: {head}"[:300]
    return head[:300]


@dataclass
class PoolHealth:
    """Health for every account of one provider."""

    provider: str
    accounts: list[AccountHealth] = field(default_factory=list)

    def order(self, now: float | None = None) -> list[int]:
        """Account indices ordered for a call: available first, then cooling.

        The tail is the cooling-down accounts sorted by soonest recovery; the
        registry skips them while unavailable, so the order is informational when
        every account is cooling down (no account is retried early).
        """
        t = now if now is not None else time.time()
        ready = [i for i, a in enumerate(self.accounts) if a.available(t)]
        cooling = sorted(
            (i for i, a in enumerate(self.accounts) if not a.available(t)),
            key=lambda i: self.accounts[i].cooldown_remaining(t),
        )
        return ready + cooling

    def summary(self, now: float | None = None) -> list[dict[str, Any]]:
        return [a.to_dict(now) for a in self.accounts]


__all__ = [
    "AUTH_BACKOFF_SECONDS",
    "BACKOFF_BASE_SECONDS",
    "BACKOFF_MAX_LEVEL",
    "BACKOFF_MAX_SECONDS",
    "ERROR_DETAIL_LIMIT",
    "AccountHealth",
    "AccountStatus",
    "FailureClass",
    "PoolHealth",
    "classify_error",
    "http_error_detail",
    "parse_error_body",
    "raise_for_status_detail",
    "redact_error_text",
    "register_secret",
]
