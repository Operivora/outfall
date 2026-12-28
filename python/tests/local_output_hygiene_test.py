"""Local output hygiene: template end tokens never reach the harness.

Measured on the handoff box (2026-12-22, llama.cpp b11724, Granite-4.2-8B):
plain text came back as `pong</|assistant|>`, `4</response>` and
`96</|assistant|>  What is 12 * 8?`. Hygiene applies to LOCAL paths only —
`RemoteWorkerProvider` (a local worker on an OpenAI-compatible endpoint),
`CompletionHostProvider`, and the optional in-process llama-cpp-python
provider — never to remote/frontier answers.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from outfall.contracts.worker_protocol import (
    TEMPLATE_END_TOKENS,
    strip_template_end_tokens,
    strip_template_tokens,
)
from outfall.providers.local.base import FilteredTokenCallback, GenerateOptions
from outfall.providers.local.llama_cpp import LlamaCppProvider
from outfall.providers.local.remote_worker import RemoteWorkerProvider
from outfall.providers.remote.base import (
    ProviderCallOptions,
    ProviderCallResult,
)
from outfall.providers.remote.openai_compat import OpenAICompatConfig, OpenAICompatProvider

from .helpers import FakeRemote


class _StreamingRemote:
    """A remote that streams a fixed list of chunks through `on_token`."""

    type = "openai-compat"
    name = "stream-worker"

    def __init__(self, chunks: list[str]) -> None:
        self.chunks = chunks
        self.options: list[ProviderCallOptions | None] = []

    async def call(
        self,
        model: str,
        messages: list[dict],
        options: ProviderCallOptions | None = None,
    ) -> ProviderCallResult:
        self.options.append(options)
        for chunk in self.chunks:
            if options is not None and options.on_token is not None:
                res = options.on_token(chunk)
                if res is not None:
                    await res
        return ProviderCallResult(
            content="".join(self.chunks),
            model=model,
            tokens_in=10,
            tokens_out=len(self.chunks),
            latency_ms=5,
        )


@pytest.mark.parametrize(
    "token", [token for token in TEMPLATE_END_TOKENS if token != "</s>"]
)
async def test_remote_worker_strips_every_end_token_from_content(token: str) -> None:
    remote = FakeRemote("worker-host", result=f"pong{token}trailing")
    provider = RemoteWorkerProvider(remote, "granite-4.2-8b")
    await provider.load("granite-4.2-8b")
    result = await provider.generate([{"role": "user", "content": "ping"}], GenerateOptions())
    assert result.text == "pong"


async def test_remote_worker_preserves_inline_html_s_and_trailing_s() -> None:
    """``</s>`` is conditional: inline HTML survives, a trailing marker cuts."""
    inline = FakeRemote("worker-host", result="HTML <s>old</s> new")
    provider = RemoteWorkerProvider(inline, "granite-4.2-8b")
    await provider.load("granite-4.2-8b")
    result = await provider.generate([{"role": "user", "content": "ping"}], GenerateOptions())
    assert result.text == "HTML <s>old</s> new"

    trailing = FakeRemote("worker-host", result="pong</s>")
    provider = RemoteWorkerProvider(trailing, "granite-4.2-8b")
    await provider.load("granite-4.2-8b")
    result = await provider.generate([{"role": "user", "content": "ping"}], GenerateOptions())
    assert result.text == "pong"


async def test_remote_worker_keeps_tool_calls_verbatim() -> None:
    calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "bash", "arguments": '{"command": "ls"}'},
        }
    ]
    remote = FakeRemote("worker-host", result="Checking.</|assistant|>", tool_calls=calls)
    provider = RemoteWorkerProvider(remote, "granite-4.2-8b")
    await provider.load("granite-4.2-8b")
    result = await provider.generate(
        [{"role": "user", "content": "ls"}], GenerateOptions(tools=[{"type": "function"}])
    )
    assert result.text == "Checking."
    assert result.tool_calls == calls


async def test_remote_worker_streaming_holds_back_split_end_token() -> None:
    remote = _StreamingRemote(["po", "ng</|assi", "stant|>  Next question?"])
    provider = RemoteWorkerProvider(remote, "granite-4.2-8b")
    await provider.load("granite-4.2-8b")
    seen: list[str] = []
    result = await provider.generate(
        [{"role": "user", "content": "ping"}], GenerateOptions(on_token=seen.append)
    )
    assert result.text == "pong"
    assert "".join(seen) == result.text
    assert all("|>" not in chunk and "Next question" not in chunk for chunk in seen)
    assert remote.options[-1] is not None and remote.options[-1].stream is True


async def test_remote_worker_streamed_concatenation_matches_filtered_text() -> None:
    raw = "The capital of France is Paris.</response>  What is 2 + 2?"
    chunks = [raw[i : i + 3] for i in range(0, len(raw), 3)]
    remote = _StreamingRemote(chunks)
    provider = RemoteWorkerProvider(remote, "granite-4.2-8b")
    await provider.load("granite-4.2-8b")
    seen: list[str] = []
    result = await provider.generate(
        [{"role": "user", "content": "capital?"}], GenerateOptions(on_token=seen.append)
    )
    assert result.text == "The capital of France is Paris."
    assert "".join(seen) == result.text == strip_template_end_tokens(raw)


async def test_remote_worker_streaming_without_end_token_is_unchanged_in_order() -> None:
    chunks = ["Hel", "lo ", "there", ", friend."]
    remote = _StreamingRemote(chunks)
    provider = RemoteWorkerProvider(remote, "granite-4.2-8b")
    await provider.load("granite-4.2-8b")
    seen: list[str] = []
    result = await provider.generate(
        [{"role": "user", "content": "hi"}], GenerateOptions(on_token=seen.append)
    )
    assert result.text == "".join(chunks)
    assert "".join(seen) == result.text
    # No reordering and no invented characters; the only difference from the
    # raw chunks is the bounded hold-back flushed at the end.
    assert "".join(seen) == "".join(chunks)


async def test_filtered_token_callback_supports_async_callbacks() -> None:
    received: list[str] = []

    async def on_token(chunk: str) -> None:
        received.append(chunk)

    cb = FilteredTokenCallback(on_token)
    await cb.feed("4</res")
    await cb.feed("ponse>ignored")
    await cb.flush()
    assert received == ["4"]


@respx.mock
async def test_frontier_remote_provider_is_untouched() -> None:
    """Remote answers are frontier answers: hygiene must not rewrite them."""
    raw = "pong</|assistant|>"
    respx.post("https://api.example.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "frontier-1",
                "choices": [
                    {"message": {"role": "assistant", "content": raw}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5},
            },
        )
    )
    provider = OpenAICompatProvider(
        OpenAICompatConfig(name="frontier", api_key="test-key", base_url="https://api.example.com/v1")
    )
    try:
        res = await provider.call("frontier-1", [{"role": "user", "content": "ping"}])
    finally:
        await provider.aclose()
    assert res.content == raw


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<|task|>Answer</task>", "Answer</task>"),
        ("<|deploy|>", ""),
        ("DELEGATE<|task|>Create a plan", "DELEGATE Create a plan"),
        ("<|start|>hello<|task_end|>", "hello"),
        ("Reasoning</think>Final", "Reasoning Final"),
    ],
)
async def test_remote_worker_strips_template_control_tokens(raw: str, expected: str) -> None:
    remote = FakeRemote("worker-host", result=raw)
    provider = RemoteWorkerProvider(remote, "qwen3")
    await provider.load("qwen3")
    result = await provider.generate([{"role": "user", "content": "ping"}], GenerateOptions())
    assert result.text == expected


async def test_remote_worker_streaming_split_template_token_matches_filtered_text() -> None:
    raw = "DELEGATE<|task|>Create a plan<|end|>ignored"
    chunks = [raw[i : i + 2] for i in range(0, len(raw), 2)]
    remote = _StreamingRemote(chunks)
    provider = RemoteWorkerProvider(remote, "qwen3")
    await provider.load("qwen3")
    seen: list[str] = []
    result = await provider.generate(
        [{"role": "user", "content": "plan"}], GenerateOptions(on_token=seen.append)
    )
    expected = strip_template_tokens(strip_template_end_tokens(raw))
    assert result.text == expected == "DELEGATE Create a plan"
    assert "".join(seen) == result.text
    assert all("<|" not in chunk and "|>" not in chunk and "ignored" not in chunk for chunk in seen)


async def test_remote_worker_template_tokens_do_not_touch_structured_tool_calls() -> None:
    calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "bash", "arguments": '{"command": "ls"}'},
        }
    ]
    remote = FakeRemote("worker-host", result="<|assistant|>Checking.<|deploy|>", tool_calls=calls)
    provider = RemoteWorkerProvider(remote, "qwen3")
    await provider.load("qwen3")
    result = await provider.generate(
        [{"role": "user", "content": "ls"}], GenerateOptions(tools=[{"type": "function"}])
    )
    assert result.text == "Checking."
    assert result.tool_calls == calls


async def test_remote_worker_cuts_terminal_turn_markers_and_trim_leading_wrappers() -> None:
    """The provider cuts where the router splits, and trims wrapper/debris noise."""
    cases = [
        ("Paris<|task_end|>Paris", "Paris"),
        ("<|assistant|>Paris<|task_end|>Paris", "Paris"),
        ("<|deploy|>Austin", "Austin"),
        ("<|<|task_end|>", ""),
        ("DELEGATE <task><|task_end|>DELEGATE <task>", "DELEGATE <task>"),
        ("Plan<|task|>Create a map<|deploy|></assistant>", "Plan Create a map"),
    ]
    for raw, expected in cases:
        remote = FakeRemote("worker-host", result=raw)
        provider = RemoteWorkerProvider(remote, "granite-4.2-8b")
        await provider.load("granite-4.2-8b")
        result = await provider.generate(
            [{"role": "user", "content": "ping"}], GenerateOptions()
        )
        assert result.text == expected, raw


async def test_remote_worker_stream_split_matches_terminal_marker_text() -> None:
    raw = "Paris<|task_end|>Paris"
    for split in range(len(raw) + 1):
        remote = _StreamingRemote([raw[:split], raw[split:]])
        provider = RemoteWorkerProvider(remote, "granite-4.2-8b")
        await provider.load("granite-4.2-8b")
        seen: list[str] = []
        result = await provider.generate(
            [{"role": "user", "content": "ping"}], GenerateOptions(on_token=seen.append)
        )
        assert result.text == "Paris"
        assert "".join(seen) == result.text
        assert all("task_end" not in piece and "ParisParis" not in piece for piece in seen)


async def test_in_process_llama_cpp_provider_strips_template_tokens() -> None:
    class _FakeLlm:
        def create_chat_completion(self, **kwargs: object) -> dict:
            return {
                "choices": [
                    {"message": {"role": "assistant", "content": "DELEGATE<|task|>Create x</task>"}}
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4},
            }

        def close(self) -> None:
            pass

    provider = LlamaCppProvider(_FakeLlm())
    await provider.load("model.gguf")
    result = await provider.generate([{"role": "user", "content": "hi"}])
    assert result.text == "DELEGATE Create x</task>"
