"""Base-URL-first connection hints for any harness (ADR-004).

The gateway has three wire surfaces under one host:

* OpenAI Chat Completions and OpenAI Responses live under ``<gateway>/v1``.
* Anthropic Messages live at the gateway root (Anthropic clients append
  ``/v1/messages`` themselves).

These are plain text/structured snippets for the CLI and dashboard. They never
embed a literal API key: callers show the generated/configured key through the
existing auth output, and snippets use env placeholders.
"""

from __future__ import annotations

from collections.abc import Sequence


def base_urls(gateway_url: str) -> dict[str, str]:
    """Return the canonical base URLs for the three wire families."""
    base = gateway_url.strip().rstrip("/")
    return {
        "gateway": base,
        "openai": f"{base}/v1",
        "anthropic": base,
    }


#: Default model ids advertised by the wire contract on every surface.
DEFAULT_MODEL_IDS: tuple[str, ...] = ("router", "guide", "local")

#: Static contract model ids for `/v1/capabilities` and connect snippets. These
#: are the ids that always route, independent of whatever provider models a
#: given install happens to configure.
SURFACE_MODEL_IDS: tuple[str, ...] = DEFAULT_MODEL_IDS


def base_paths() -> dict[str, str]:
    """The base paths only (no host), derived from `base_urls`.

    One definition per fact (ADR-007): `/v1` for OpenAI Chat + Responses and
    the gateway root (`""`) for Anthropic Messages. Used by `/v1/capabilities`
    so no handler has to repeat a path literal.
    """
    urls = base_urls("http://outfall.invalid")
    return {key: value.replace("http://outfall.invalid", "") for key, value in urls.items()}


def connect_lines(gateway_url: str, models: Sequence[str] | None = None) -> list[str]:
    """Generic harness connection info (BE-H2) — no secret is ever embedded."""
    urls = base_urls(gateway_url)
    ids = list(models) if models else list(DEFAULT_MODEL_IDS)
    return [
        f"gateway base:   {urls['gateway']}",
        f"OpenAI base:    {urls['openai']} (Chat Completions + Responses)",
        f"Anthropic base: {urls['anthropic']} (clients append /v1/messages)",
        f"models:         {_models_text(ids)}",
        "auth:           Authorization: Bearer <gateway-key> or x-api-key: <gateway-key>",
        "",
        "OpenAI Chat:",
        f"  export OPENAI_BASE_URL={urls['openai']}",
        "  export OPENAI_API_KEY=<gateway-key>",
        "  # model: router",
        "",
        "OpenAI Responses:",
        f"  base_url = {urls['openai']}  wire_api = responses  model = router",
        "",
        "Anthropic Messages:",
        f"  export ANTHROPIC_BASE_URL={urls['anthropic']}",
        "  export ANTHROPIC_API_KEY=<gateway-key>",
        "  # model: router",
        f"  curl {urls['anthropic']}/v1/messages -H 'x-api-key: <gateway-key>' "
        "-H 'anthropic-version: 2023-06-01' ...",
        "",
        f"contract:       GET {urls['openai']}/capabilities",
        "Pi is optional: outfall connect pi (reference client)",
    ]


def _models_text(models: Sequence[str], limit: int = 12) -> str:
    ids = list(dict.fromkeys(str(model).strip() for model in models if str(model).strip()))
    if not ids:
        return "router"
    shown = ids[:limit]
    text = ", ".join(shown)
    if len(ids) > limit:
        text += f", … (+{len(ids) - limit} more)"
    return text


def startup_lines(gateway_url: str, models: Sequence[str]) -> list[str]:
    """Short base-URL connection block printed when the gateway starts."""
    urls = base_urls(gateway_url)
    return [
        f"base url:  {urls['openai']} (OpenAI Chat + Responses) · "
        f"{urls['anthropic']} (Anthropic Messages)",
        f"models:    {_models_text(models)}",
        "auth:      Authorization: Bearer <gateway-key> or x-api-key "
        "(--llm-key scopes /v1/* only)",
        f"openai:    OPENAI_BASE_URL={urls['openai']} OPENAI_API_KEY=<gateway-key> model=router",
        f"responses: base_url={urls['openai']} wire_api=responses model=router",
        f"anthropic: ANTHROPIC_BASE_URL={urls['anthropic']} "
        "ANTHROPIC_API_KEY=<gateway-key> model=router",
        f"contract:  GET {urls['openai']}/capabilities · "
        "harness matrix: docs/HARNESS-ARCHITECTURE.md §6 (Certified / Recipe / Gap)",
        "harness:   any OpenAI/Anthropic-compatible client — Pi is optional "
        "(`outfall connect pi`)",
    ]


__all__ = [
    "DEFAULT_MODEL_IDS",
    "SURFACE_MODEL_IDS",
    "base_paths",
    "base_urls",
    "connect_lines",
    "startup_lines",
]
