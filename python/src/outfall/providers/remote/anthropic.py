"""Port of `src/providers/remote/anthropic.ts` — Anthropic provider via httpx."""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

from outfall.core.policy import model_max_output_tokens
from outfall.providers.health import raise_for_status_detail, register_secret

from .base import (
    IRemoteProvider,
    ProviderCallOptions,
    ProviderCallResult,
    _elapsed,
    _run_token_cb,
    estimate_cost,
)
from .sse import iter_sse_json

ANTHROPIC_BASE = "https://api.anthropic.com/v1"
API_VERSION = "2023-06-01"
# Anthropic requires `max_tokens` on every request (no omission allowed), so
# this is the generous field default when neither the caller nor the router
# supplied a cap — not an Outfall spending ceiling. A model-specific limit
# (e.g. claude-3-5-haiku-latest 8192) or configured provider maxOutputTokens
# lowers it; an explicit caller/operator cap overrides it downward.
MAX_TOKENS = 16384


@dataclass
class AnthropicConfig:
    name: str
    api_key: str
    models: list[str] = None  # type: ignore[assignment]
    default_model: str | None = None
    pricing: tuple[float, float] | None = None
    #: Fixed sampling temperature constraint for this provider. When set it is
    #: always sent and wins over any caller-supplied value (same pinned
    #: constraint semantics as OpenAI-compatible providers). None leaves the
    #: field to the caller value, or omitted (provider default) when unset.
    temperature: float | None = None
    max_output_tokens: int | None = None


class AnthropicProvider(IRemoteProvider):
    type = "anthropic"

    def __init__(self, config: AnthropicConfig) -> None:
        self.name = config.name
        self._config = config
        register_secret(config.api_key)
        self._client = httpx.AsyncClient(
            base_url=ANTHROPIC_BASE,
            headers={"x-api-key": config.api_key, "anthropic-version": API_VERSION},
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def call(
        self,
        model: str,
        messages: list[dict],
        options: ProviderCallOptions | None = None,
    ) -> ProviderCallResult:
        opts = options or ProviderCallOptions()
        start = time.perf_counter()
        system_msgs = [m for m in messages if m.get("role") == "system"]
        chat_msgs = [m for m in messages if m.get("role") != "system"]

        model_max = model_max_output_tokens(
            model,
            provider_type=self.type,
            configured=self._config.max_output_tokens,
        )
        required_cap = model_max if opts.max_tokens is None else min(opts.max_tokens, model_max)
        body: dict = {
            "model": model,
            "max_tokens": required_cap,
            "messages": [{"role": m.get("role", "user"), "content": m.get("content", "")} for m in chat_msgs],
        }
        if system_msgs:
            body["system"] = "\n".join(m.get("content", "") for m in system_msgs)
        # Provider config temperature is a fixed constraint and wins over a
        # caller value; with neither set the field stays omitted.
        pinned_temp = self._config.temperature
        temp = pinned_temp if pinned_temp is not None else opts.temperature
        if temp is not None:
            body["temperature"] = temp
        for key, value in (
            ("top_p", opts.top_p),
            ("top_k", opts.top_k),
            ("stop_sequences", opts.stop),
        ):
            if value is not None:
                body[key] = value
        # Anthropic has no seed field; leaving it out is honest rather than
        # sending a key the provider would ignore.

        content: list[str] = []
        tokens_in = 0
        tokens_out = 0

        if opts.stream:
            body["stream"] = True
            async with self._client.stream("POST", "/messages", json=body) as resp:
                await raise_for_status_detail(resp)
                async for ev in iter_sse_json(resp.aiter_text()):
                    etype = ev.get("type")
                    if etype == "message_start":
                        msg = ev.get("message") or {}
                        usage = msg.get("usage") or {}
                        tokens_in = usage.get("input_tokens", 0) or 0
                        tokens_out = usage.get("output_tokens", 0) or 0
                    elif etype == "content_block_delta":
                        delta = ev.get("delta") or {}
                        if delta.get("type") == "text_delta":
                            d = delta.get("text")
                            if d:
                                content.append(d)
                                if opts.on_token:
                                    await _run_token_cb(opts.on_token, d)
                    elif etype == "message_delta":
                        usage = ev.get("usage") or {}
                        if usage.get("output_tokens"):
                            tokens_out = usage["output_tokens"]
        else:
            resp = await self._client.post("/messages", json=body)
            await raise_for_status_detail(resp)
            data = resp.json()
            for block in data.get("content") or []:
                if isinstance(block, dict) and block.get("type") == "text":
                    content.append(block.get("text") or "")
            usage = data.get("usage") or {}
            tokens_in = usage.get("input_tokens", 0) or 0
            tokens_out = usage.get("output_tokens", 0) or 0

        pricing = self._config.pricing
        return ProviderCallResult(
            content="".join(content),
            model=model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=estimate_cost(tokens_in, tokens_out, pricing),
            latency_ms=_elapsed(start),
        )


__all__ = ["ANTHROPIC_BASE", "AnthropicConfig", "AnthropicProvider", "API_VERSION", "MAX_TOKENS"]
