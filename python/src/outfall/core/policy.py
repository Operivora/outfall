"""Pure outbound policy — what may leave, and how much may be spent.

Everything here is a function of config and estimates: no I/O, no models, no
clock. The router calls it at chain-build time, so the delegation path and the
teacher path are governed by the same arithmetic instead of two hand-rolled
conditionals that can drift apart.

Two rules live here:

* **The gate.** `legacyDelegation` used to disable the privacy gate outright at
  two separate call sites. It no longer does. The only switch for the gate is
  `privacy.enabled`, and `gate_warnings` says so out loud when a config still
  carries the legacy key, so the dashboard can show the truth instead of a
  silent bypass.
* **The budget.** `maxCost` used to be prose in the prompt ("stay within a $X
  budget") that nothing measured. With per-provider pricing in config it
  becomes arithmetic: the dollar bound is converted into a hard output-token
  cap, and a target whose price already exceeds the budget before it answers is
  skipped before anything leaves. `maxCost` is opt-in — without it (or without
  pricing) there is no token cap and frontier calls use the provider's own
  model default (ADR-016).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from outfall.contracts import PrivacyConfig, ProviderConfig


class ConfigLike(Protocol):
    """The slice of config this module reads.

    Both `RouterConfig` and the `ConfigManager` view over it satisfy this, so
    policy stays decoupled from how config is held.
    """

    @property
    def providers(self) -> list[ProviderConfig]: ...

    @property
    def privacy(self) -> PrivacyConfig | None: ...

    @property
    def legacy_delegation(self) -> bool | None: ...


# Upper bound for the single bounded retry after a reasoning-only empty answer.
# A reasoning model can spend its whole provider-default output budget
# mid-thought and return no content; one retry at this failure-recovery cap lets
# it finish, while never becoming an unbounded spend. When the request was
# already capped numerically, the retry is at least half this ceiling (the old
# 4096 default) or twice the failed cap.
REASONING_RETRY_CEILING = 8192
_REASONING_RETRY_FLOOR = REASONING_RETRY_CEILING // 2

# Below this, an "enforced budget" is indistinguishable from a broken call:
# the target is skipped instead of being asked for a 3-token answer.
MIN_USEFUL_TOKENS = 64

# Conservative per-model maximum output-token limits. Used only to clamp a
# computed operator-budget cap or a required provider field (Anthropic) so a
# configured maxCost never turns every call into a provider 400. Provider
# config `maxOutputTokens` overrides these; unknown models use the safe
# 16384 default.
DEFAULT_MODEL_MAX_OUTPUT_TOKENS = 16384
MODEL_MAX_OUTPUT_TOKENS: dict[str, int] = {
    "claude-3-5-haiku-latest": 8192,
    "claude-3-5-haiku": 8192,
    "claude-3-haiku": 4096,
    "claude-3-7-sonnet-latest": 16384,
    "claude-3-7-sonnet": 16384,
    "claude-sonnet-4-20250514": 16384,
    "claude-sonnet-4": 16384,
    "claude-opus-4-20250514": 16384,
    "claude-opus-4": 16384,
    "claude-3-5-sonnet": 8192,
    "claude-3-opus": 4096,
    "claude-3-sonnet": 4096,
    "gpt-4o": 16384,
    "gpt-4o-mini": 16384,
    "gpt-4.1": 16384,
    "o3-mini": 16384,
    "deepseek-chat": 8192,
    "deepseek-reasoner": 8192,
}


def estimate_tokens(chars: int) -> int:
    """Chars→tokens at the usual ~4 chars/token heuristic."""
    return max(1, chars // 4)


def model_max_output_tokens(
    model: str,
    *,
    provider_type: str | None = None,
    configured: int | None = None,
) -> int:
    """Conservative default maximum output tokens for one model.

    A positive provider-level configuration always wins (and may raise the
    cap). Otherwise a small known-model map covers the catalog's requested
    families; date suffixes and vendor prefixes fall back to conservative
    family rules. Unknown models use ``DEFAULT_MODEL_MAX_OUTPUT_TOKENS``
    (16384). Map values are defaults and never exceed 16384; a configured
    provider override may.
    """
    if configured is not None and configured > 0:
        return configured
    name = (model or "").strip().lower()
    if "/" in name:
        # Vendor/model (OpenRouter) or nested path: match the leaf model id.
        name = name.rsplit("/", 1)[-1]
    if name in MODEL_MAX_OUTPUT_TOKENS:
        return MODEL_MAX_OUTPUT_TOKENS[name]
    if "claude-3-haiku" in name:
        return 4096
    if "haiku" in name:
        return 8192
    if "claude-3-5-sonnet" in name:
        return 8192
    if "claude-3-opus" in name or "claude-3-sonnet" in name or name.startswith("claude-2"):
        return 4096
    if "deepseek" in name:
        return 8192
    if provider_type == "anthropic" and "claude" in name:
        # Catalog Claude sonnet/opus families allow 16384; newer dated ids too.
        return 16384
    return DEFAULT_MODEL_MAX_OUTPUT_TOKENS


def provider_type_for(
    config: ConfigLike, provider_name: str, fallback: str | None = None
) -> str | None:
    """Configured provider type (``anthropic`` / ``openai-compat``) when known."""
    for p in config.providers:
        if p.name == provider_name:
            return p.type
    return fallback


def provider_model_max_output_tokens(
    config: ConfigLike,
    provider_name: str,
    model: str,
    *,
    provider_type: str | None = None,
) -> int:
    """Configured provider max if set, else the conservative model map."""
    ptype = provider_type
    for p in config.providers:
        if p.name == provider_name:
            ptype = ptype or p.type
            return model_max_output_tokens(
                model, provider_type=p.type, configured=p.max_output_tokens
            )
    return model_max_output_tokens(model, provider_type=ptype)


def effective_output_cap(
    cap: int | None,
    *,
    provider_type: str | None,
    model_max: int,
) -> int | None:
    """The cap actually sent/recorded for a provider call.

    Any requested/computed cap is clamped to the provider/model maximum so it
    is never rejected with a provider 400. Anthropic requires a `max_tokens`
    field: when uncapped, its required generous default is the model maximum
    (provider override, or haiku 8192 / others 16384) and is recorded in the
    ledger. OpenAI-compatible providers stay uncapped (None) so the field is
    omitted and the provider/model default applies.
    """
    if cap is not None:
        return min(cap, model_max)
    if provider_type == "anthropic":
        return model_max
    return None


def reasoning_retry_cap(
    previous_cap: int | None,
    *,
    allow: bool,
    priced_limit: int | None = None,
) -> int | None:
    """The failure-recovery cap for one bounded retry, or None when not allowed.

    `previous_cap` is the numeric cap that failed, or None when the request was
    uncapped (no `max_tokens` sent, so the provider's own default applied).
    `priced_limit` is the affordable output-token count from a configured
    dollar budget (None when no priced bound applies). The retry is at least
    `_REASONING_RETRY_FLOOR` or twice the failed cap, never above
    `REASONING_RETRY_CEILING`, and never above the priced budget.
    """
    if not allow:
        return None
    ceiling = REASONING_RETRY_CEILING
    if priced_limit is not None:
        ceiling = min(ceiling, priced_limit)
    if ceiling <= 0:
        return None
    if previous_cap is None:
        return ceiling
    if previous_cap <= 0:
        return None
    candidate = min(max(_REASONING_RETRY_FLOOR, previous_cap * 2), ceiling)
    return candidate if candidate > previous_cap else None


@dataclass(frozen=True)
class Budget:
    """The enforced bound for one remote attempt.

    `token_cap` is None when uncapped: the provider/model default applies and
    the ledger records `maxOutputTokens: null` with null cost estimates.
    """

    token_cap: int | None
    # The configured dollar cap this was derived from, when one exists.
    dollars: float | None
    # True when the token cap came from pricing arithmetic rather than being
    # absent.
    price_enforced: bool
    # Output tokens the priced budget can afford; None when no priced bound
    # exists. Lets a reasoning retry tell a budget-limited cap from a plain
    # uncapped/operator cap instead of overspending.
    affordable: int | None = None

    def cap_with(self, explicit: int | None) -> int | None:
        """The effective cap: caller's request, bounded by an operator cap.

        A non-positive value is not a usable cap (gateway ingress refuses it);
        treat it defensively as unset so a direct router caller cannot turn a
        provider's fallback into a 0-token request while the ledger says 0.
        With no operator cap and no explicit caller cap the result is None
        (uncapped, the provider/model default applies).
        """
        if explicit is None or explicit <= 0:
            return self.token_cap
        if self.token_cap is None:
            return explicit
        return min(explicit, self.token_cap)

    def retry_cap(self, explicit: int | None, previous_cap: int | None) -> int | None:
        """One bounded larger cap after a reasoning-only empty answer.

        Never stretches an explicit caller cap. When the request was uncapped,
        retries once at the bounded failure-recovery ceiling (recorded
        truthfully as the actual cap sent). When a priced budget limits the
        attempt, the retry never exceeds what remains affordable.
        """
        if explicit is not None:
            return None
        return reasoning_retry_cap(
            previous_cap,
            allow=True,
            priced_limit=self.affordable,
        )


def pricing_for(config: ConfigLike, provider_name: str) -> tuple[float, float] | None:
    """(input_per_mtok, output_per_mtok) for a provider, or None without pricing.

    Pricing is looked up regardless of `enabled`: a target can be reached
    through an injected/deps provider while its config entry is disabled, and
    the price table is what the budget arithmetic needs either way.
    """
    for p in config.providers:
        if p.name == provider_name and p.pricing is not None:
            return (p.pricing.input_per_mtok, p.pricing.output_per_mtok)
    return None


def budget_for(
    *,
    max_cost: float | None,
    pricing: tuple[float, float] | None,
    est_input_tokens: int,
) -> Budget | None:
    """Convert an opt-in dollar cap into a hard token cap.

    Returns None when the attempt cannot be afforded: the input alone already
    costs what the budget allows. The caller skips the target (and says so in
    the event stream) rather than sending a request that is over budget before
    the model writes a token.

    Without a configured `maxCost` or without pricing there is nothing to
    enforce: the attempt is uncapped (`token_cap=None`, `dollars=max_cost`).
    Pricing alone is not a budget. When `maxCost` + pricing are configured,
    the affordable output-token count becomes the cap (optional operator
    control). A zero output price still enforces the input-only dollar bound
    while leaving output uncapped.
    """
    if max_cost is None or pricing is None:
        return Budget(token_cap=None, dollars=max_cost, price_enforced=False)
    price_in, price_out = pricing
    spent_on_input = est_input_tokens / 1_000_000 * price_in
    remaining = max_cost - spent_on_input
    if remaining <= 0:
        return None
    if price_out <= 0:
        return Budget(token_cap=None, dollars=max_cost, price_enforced=True)
    affordable = int(remaining / price_out * 1_000_000)
    if affordable < MIN_USEFUL_TOKENS:
        return None
    return Budget(
        token_cap=affordable,
        dollars=max_cost,
        price_enforced=True,
        affordable=affordable,
    )


def gate_warnings(config: ConfigLike) -> list[str]:
    """Config combinations around the gate that deserve to be said out loud.

    Surfaced in `/api/status` (and therefore the dashboard), replacing the
    silent bypass `legacyDelegation` used to be.
    """
    warns: list[str] = []
    privacy = config.privacy
    if config.legacy_delegation:
        if privacy is not None and privacy.enabled:
            warns.append(
                "legacyDelegation is accepted but no longer bypasses the privacy gate — "
                "the gate only turns off with privacy.enabled=false"
            )
        else:
            warns.append("legacyDelegation is set and the privacy gate is off (privacy.enabled=false)")
    if privacy is not None and privacy.mode == "rewrite":
        warns.append('privacy.mode "rewrite" is a legacy alias and behaves as "redact"')
    return warns


__all__ = [
    "DEFAULT_MODEL_MAX_OUTPUT_TOKENS",
    "MIN_USEFUL_TOKENS",
    "MODEL_MAX_OUTPUT_TOKENS",
    "REASONING_RETRY_CEILING",
    "Budget",
    "budget_for",
    "effective_output_cap",
    "estimate_tokens",
    "gate_warnings",
    "model_max_output_tokens",
    "pricing_for",
    "provider_model_max_output_tokens",
    "provider_type_for",
    "reasoning_retry_cap",
]
