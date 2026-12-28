"""Pure tests for the VRAM-aware llama.cpp context planner and runner flags.

Synthetic GGUF headers let the planner see a real metadata layout without a
multi-GB model; the numbers are the handoff's measured Granite-4.2-8B on a
Quadro M4000 (8 GB) box (2026-12-22): 40 blocks, 32 heads / 8 KV heads,
4096 embedding, ~4.9 GiB file. No GPU or real llama-server is required.
"""

from __future__ import annotations

import asyncio
import contextlib
import struct
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from outfall.core.runners import context_plan as context_plan_mod
from outfall.core.runners.context_plan import (
    GIB,
    KV_BYTES_PER_ELEMENT,
    kv_bytes_per_token,
    normalize_backend,
    normalize_kv_cache_type,
    plan_llama_context,
    read_gguf_metadata,
)
from outfall.core.runners.hardware import HardwareProbe
from outfall.core.runners.llama_release import DeviceCheck
from outfall.core.runners.llamacpp import LlamaCppRunner
from outfall.core.runners.manager import RunnerManager

# ---------------------------------------------------------------------------
# synthetic GGUF writer
# ---------------------------------------------------------------------------


def _gguf_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _gguf_kv(key: str, vtype: int, payload: bytes) -> bytes:
    return _gguf_string(key) + struct.pack("<I", vtype) + payload


def _write_gguf(
    path: Path,
    *,
    architecture: str = "granite",
    block_count: int = 40,
    head_count: int = 32,
    head_count_kv: int | list[int] = 8,
    embedding_length: int = 4096,
    context_length: int = 131072,
    extra: bytes = b"",
) -> Path:
    kv = bytearray()
    count = 0
    kv += _gguf_kv("general.architecture", 8, _gguf_string(architecture))
    count += 1
    kv += _gguf_kv(f"{architecture}.block_count", 4, struct.pack("<I", block_count))
    count += 1
    kv += _gguf_kv(f"{architecture}.attention.head_count", 4, struct.pack("<I", head_count))
    count += 1
    if isinstance(head_count_kv, list):
        payload = struct.pack("<IQ", 4, len(head_count_kv)) + b"".join(
            struct.pack("<I", n) for n in head_count_kv
        )
        kv += _gguf_kv(f"{architecture}.attention.head_count_kv", 9, payload)
    else:
        kv += _gguf_kv(
            f"{architecture}.attention.head_count_kv", 4, struct.pack("<I", head_count_kv)
        )
    count += 1
    kv += _gguf_kv(f"{architecture}.embedding_length", 4, struct.pack("<I", embedding_length))
    count += 1
    kv += _gguf_kv(f"{architecture}.context_length", 4, struct.pack("<I", context_length))
    count += 1
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", count)
    path.write_bytes(bytes(header + kv + extra))
    return path


# Handoff-like numbers: Granite-4.2-8B Q4_K_M ~5.1 GB (decimal), 8 GB GPU.
MODEL_BYTES = 5_100_000_000
GPU_GB = 8.0
AVAILABLE = int(GPU_GB * GIB)


@pytest.fixture
def granite_gguf(tmp_path: Path) -> Path:
    return _write_gguf(tmp_path / "granite-4.2-8b-q4_k_m.gguf")


# ---------------------------------------------------------------------------
# GGUF metadata + KV arithmetic
# ---------------------------------------------------------------------------


def test_read_gguf_metadata_parses_the_handoff_layout(granite_gguf: Path) -> None:
    meta = read_gguf_metadata(str(granite_gguf))
    assert meta["architecture"] == "granite"
    assert meta["block_count"] == 40
    assert meta["head_count"] == 32
    assert meta["head_count_kv"] == 8
    assert meta["embedding_length"] == 4096
    assert meta["context_length"] == 131072


def test_read_gguf_metadata_skips_unknown_values_and_arrays(tmp_path: Path) -> None:
    # Unknown KV values before/after the needed keys (string, array of strings,
    # scalar array) must be skipped, not abort the parse.
    tokens_array = struct.pack("<IQ", 8, 2) + _gguf_string("hello") + _gguf_string("world")
    extra_before = _gguf_kv("tokenizer.ggml.model", 8, _gguf_string("gpt2")) + _gguf_kv(
        "tokenizer.ggml.tokens", 9, tokens_array
    )
    path = tmp_path / "with-extra.gguf"
    kv = bytearray()
    count = 0
    kv += extra_before
    count += 2
    kv += _gguf_kv("llama.block_count", 4, struct.pack("<I", 32))
    kv += _gguf_kv("llama.attention.head_count", 4, struct.pack("<I", 32))
    kv += _gguf_kv("llama.attention.head_count_kv", 4, struct.pack("<I", 8))
    kv += _gguf_kv("llama.embedding_length", 4, struct.pack("<I", 4096))
    count += 4
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", count)
    path.write_bytes(bytes(header + kv))
    meta = read_gguf_metadata(str(path))
    assert meta["block_count"] == 32
    assert meta["head_count_kv"] == 8


def test_kv_bytes_per_token_matches_the_measured_granite_numbers(granite_gguf: Path) -> None:
    meta = read_gguf_metadata(str(granite_gguf))
    # 2 * 40 blocks * 8 KV heads * 128 head_dim * 34/32 = 87040 bytes/token:
    # 24576 tokens -> 2040 MiB of context, exactly the measured breakdown.
    assert KV_BYTES_PER_ELEMENT["q8_0"] == pytest.approx(34 / 32)
    assert kv_bytes_per_token(meta, "q8_0") == 87040
    assert 24576 * kv_bytes_per_token(meta, "q8_0") == 2040 * 1024 * 1024
    assert kv_bytes_per_token(meta, "f16") == 163840


def test_kv_bytes_per_token_handles_per_layer_kv_heads(tmp_path: Path) -> None:
    path = _write_gguf(tmp_path / "per-layer.gguf", block_count=2, head_count_kv=[4, 8])
    meta = read_gguf_metadata(str(path))
    # 2 * (4 + 8) * 128 * 1.0625 = 3264 bytes/token
    assert kv_bytes_per_token(meta, "q8_0") == 3264


def test_kv_bytes_per_token_falls_back_when_metadata_is_missing(tmp_path: Path) -> None:
    bad = tmp_path / "broken.gguf"
    bad.write_bytes(b"not a gguf at all")
    assert read_gguf_metadata(str(bad)) == {}
    assert kv_bytes_per_token({}, "f16") == 256 * 1024
    assert kv_bytes_per_token({}, "q8_0") == int(136 * 1024)
    assert read_gguf_metadata(str(tmp_path / "missing.gguf")) == {}
    assert read_gguf_metadata("") == {}


def test_normalize_kv_cache_type() -> None:
    assert normalize_kv_cache_type(None) is None
    assert normalize_kv_cache_type("  ") is None
    assert normalize_kv_cache_type("Q8_0") == "q8_0"
    assert normalize_kv_cache_type("f16") == "f16"
    with pytest.raises(ValueError, match="unsupported kvCacheType"):
        normalize_kv_cache_type("fp8")


# ---------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------


def test_q8_kv_with_flash_attention_allows_24k_on_8gb(granite_gguf: Path) -> None:
    plan = plan_llama_context(
        str(granite_gguf),
        24576,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        model_size_bytes=MODEL_BYTES,
    )
    assert plan.n_ctx == 24576
    assert plan.n_gpu_layers == -1
    assert plan.kv_cache_type == "q8_0"
    assert plan.flash_attn is True
    assert plan.note is None
    assert plan.estimated_vram_bytes <= AVAILABLE


def test_requested_16k_is_kept(granite_gguf: Path) -> None:
    plan = plan_llama_context(
        str(granite_gguf), 16384, -1, gpu=True, gpu_memory_gb=GPU_GB, model_size_bytes=MODEL_BYTES
    )
    assert plan.n_ctx == 16384
    assert plan.note is None
    assert plan.estimated_vram_bytes <= AVAILABLE


def test_requested_32k_is_capped_not_oom(granite_gguf: Path) -> None:
    plan = plan_llama_context(
        str(granite_gguf), 32768, -1, gpu=True, gpu_memory_gb=GPU_GB, model_size_bytes=MODEL_BYTES
    )
    assert plan.n_ctx < 32768
    assert plan.n_ctx % 1024 == 0
    assert plan.n_ctx == 30720
    assert plan.note is not None and "capped" in plan.note
    assert plan.estimated_vram_bytes <= AVAILABLE
    # The chosen context fits on the card by construction.
    assert plan.n_gpu_layers == -1
    assert plan.kv_cache_type == "q8_0"


def test_f16_kv_at_24k_is_capped_to_fit_8gb(granite_gguf: Path) -> None:
    plan = plan_llama_context(
        str(granite_gguf),
        24576,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        kv_cache_type="f16",
        model_size_bytes=MODEL_BYTES,
    )
    assert plan.kv_cache_type == "f16"
    assert plan.n_ctx == 16384
    assert plan.n_ctx < 24576
    assert plan.note is not None
    assert plan.estimated_vram_bytes <= AVAILABLE


def test_cpu_only_keeps_requested_context_and_no_kv_flags(granite_gguf: Path) -> None:
    plan = plan_llama_context(
        str(granite_gguf),
        24576,
        0,
        gpu=False,
        gpu_memory_gb=0.0,
        model_size_bytes=MODEL_BYTES,
    )
    assert plan.n_ctx == 24576
    assert plan.n_gpu_layers == 0
    assert plan.kv_cache_type is None
    assert plan.flash_attn is None
    assert plan.note is None


def test_missing_gpu_memory_keeps_legacy_defaults(granite_gguf: Path) -> None:
    plan = plan_llama_context(
        str(granite_gguf),
        24576,
        -1,
        gpu=True,
        gpu_memory_gb=0.0,
        model_size_bytes=MODEL_BYTES,
    )
    assert plan.n_ctx == 24576
    assert plan.n_gpu_layers == -1
    assert plan.note is None
    # Flags still follow the GPU-offload default policy.
    assert plan.kv_cache_type == "q8_0"
    assert plan.flash_attn is True


def test_explicit_flash_attention_override_is_respected(granite_gguf: Path) -> None:
    plan = plan_llama_context(
        str(granite_gguf),
        8192,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        kv_cache_type="f16",
        flash_attn=False,
        model_size_bytes=MODEL_BYTES,
    )
    assert plan.kv_cache_type == "f16"
    assert plan.flash_attn is False
    assert plan.n_ctx == 8192


def test_reduces_gpu_layers_when_min_context_cannot_fit(tmp_path: Path) -> None:
    gguf = _write_gguf(tmp_path / "huge.gguf")
    # An 8 GB model on an 8 GB card: full offload cannot fit even 2048 ctx,
    # so the planner drops layers proportionally instead of OOMing.
    plan = plan_llama_context(
        str(gguf),
        8192,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        model_size_bytes=8_000_000_000,
    )
    assert 0 < plan.n_gpu_layers < 40
    assert plan.n_ctx >= 2048
    assert plan.estimated_vram_bytes <= AVAILABLE
    assert plan.note is not None and "reduced" in plan.note


def test_falls_back_to_cpu_when_the_model_cannot_fit_at_all(granite_gguf: Path) -> None:
    plan = plan_llama_context(
        str(granite_gguf),
        8192,
        -1,
        gpu=True,
        gpu_memory_gb=0.5,
        model_size_bytes=MODEL_BYTES,
    )
    assert plan.n_gpu_layers == 0
    assert plan.kv_cache_type is None
    assert plan.flash_attn is None
    assert plan.n_ctx == 8192
    assert plan.note is not None and "CPU" in plan.note


def test_malformed_gguf_metadata_falls_back_safely(tmp_path: Path) -> None:
    bad = tmp_path / "broken.gguf"
    bad.write_bytes(b"GGUF" + b"\x03\x00\x00\x00" + b"\xff" * 32)
    plan = plan_llama_context(
        str(bad),
        24576,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        model_size_bytes=MODEL_BYTES,
    )
    # Conservative constant KV + file size still yields a safe, capped plan.
    assert plan.n_ctx < 24576
    assert plan.n_ctx % 1024 == 0
    assert plan.n_ctx >= 2048
    assert plan.estimated_vram_bytes <= AVAILABLE
    assert plan.note is not None


def test_missing_model_file_does_not_invent_a_plan(tmp_path: Path) -> None:
    plan = plan_llama_context(
        str(tmp_path / "absent.gguf"),
        24576,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
    )
    assert plan.n_ctx == 24576
    assert plan.n_gpu_layers == -1
    assert plan.note is not None


def test_trained_context_caps_a_larger_request(tmp_path: Path) -> None:
    gguf = _write_gguf(tmp_path / "short.gguf", context_length=8192)
    plan = plan_llama_context(
        str(gguf), 24576, -1, gpu=True, gpu_memory_gb=GPU_GB, model_size_bytes=MODEL_BYTES
    )
    assert plan.n_ctx == 8192
    assert plan.note is not None and "trained" in plan.note


# ---------------------------------------------------------------------------
# runner argv (mocked subprocess + /health)
# ---------------------------------------------------------------------------


class _FakeProc:
    def __init__(self) -> None:
        self.returncode: int | None = None

    def terminate(self) -> None:
        self.returncode = 0

    def kill(self) -> None:
        self.returncode = -9

    async def wait(self) -> int:
        return self.returncode if self.returncode is not None else 0


def _runner_for_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[LlamaCppRunner, list[tuple[str, ...]], httpx.AsyncClient]:
    models = tmp_path / "models"
    models.mkdir()
    model = models / "granite.gguf"
    model.write_bytes(b"GGUF")
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    binary.chmod(0o755)

    captured: list[tuple[str, ...]] = []
    proc = _FakeProc()

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        captured.append(tuple(str(a) for a in args))
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/completions":
            return httpx.Response(
                200, json={"choices": [{"text": "1", "finish_reason": "length"}]}
            )
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    runner = LlamaCppRunner(str(models), binary_hint=str(binary), http=client)
    return runner, captured, client


def test_runner_emits_q8_kv_and_flash_attention_on_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner, captured, client = _runner_for_args(tmp_path, monkeypatch)

    async def run() -> None:
        try:
            ok = await runner.start(
                str(tmp_path / "models" / "granite.gguf"),
                port=8899,
                n_ctx=24576,
                n_gpu_layers=-1,
                kv_cache_type="q8_0",
                flash_attn=True,
                cpu_threads=6,
            )
            assert ok is True
            await runner.stop()
        finally:
            await client.aclose()

    asyncio.run(run())
    args = list(captured[0])
    assert args[:2] == [str(tmp_path / "llama-server"), "-m"]
    for flag, value in (
        ("-ctk", "q8_0"),
        ("-ctv", "q8_0"),
        ("-fa", "on"),
        ("-ngl", "-1"),
        ("--ctx-size", "24576"),
        ("-t", "6"),
    ):
        idx = args.index(flag)
        assert args[idx + 1] == value


def test_runner_does_not_infer_kv_flags_from_n_gpu_layers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2-8: flags follow the plan, not `n_gpu_layers != 0`.

    A CPU-only host handed `n_gpu_layers=-1` must not get `-ctk q8_0`/`-fa on`.
    """
    runner, captured, client = _runner_for_args(tmp_path, monkeypatch)

    async def run() -> None:
        try:
            ok = await runner.start(
                str(tmp_path / "models" / "granite.gguf"), port=8899, n_ctx=4096, n_gpu_layers=-1
            )
            assert ok is True
            await runner.stop()
        finally:
            await client.aclose()

    asyncio.run(run())
    args = list(captured[0])
    assert args[args.index("-ngl") + 1] == "-1"
    assert "-ctk" not in args and "-ctv" not in args and "-fa" not in args and "-t" not in args


def test_runner_emits_optional_batch_and_ubatch_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, captured, client = _runner_for_args(tmp_path, monkeypatch)

    async def run() -> None:
        try:
            ok = await runner.start(
                str(tmp_path / "models" / "granite.gguf"),
                port=8899,
                n_ctx=4096,
                n_gpu_layers=-1,
                batch_size=2048,
                ubatch_size=512,
            )
            assert ok is True
            await runner.stop()
        finally:
            await client.aclose()

    asyncio.run(run())
    args = list(captured[0])
    assert args[args.index("-b") + 1] == "2048"
    assert args[args.index("-ub") + 1] == "512"
    assert "--batch-size" not in args and "--ubatch-size" not in args


def test_runner_omits_batch_flags_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, captured, client = _runner_for_args(tmp_path, monkeypatch)

    async def run() -> None:
        try:
            ok = await runner.start(
                str(tmp_path / "models" / "granite.gguf"), port=8899, n_ctx=4096, n_gpu_layers=-1
            )
            assert ok is True
            await runner.stop()
        finally:
            await client.aclose()

    asyncio.run(run())
    args = list(captured[0])
    assert "-b" not in args and "-ub" not in args


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"batch_size": 0}, "batch_size"),
        ({"batch_size": -1}, "batch_size"),
        ({"batch_size": True}, "batch_size"),
        ({"batch_size": "512"}, "batch_size"),
        ({"ubatch_size": 0}, "ubatch_size"),
        ({"ubatch_size": True}, "ubatch_size"),
    ],
)
def test_runner_rejects_invalid_batch_sizes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, Any],
    field: str,
) -> None:
    runner, captured, client = _runner_for_args(tmp_path, monkeypatch)
    try:
        ok = asyncio.run(
            runner.start(str(tmp_path / "models" / "granite.gguf"), **kwargs)
        )
    finally:
        asyncio.run(client.aclose())
    assert ok is False
    assert captured == []
    assert runner.last_error is not None and field in runner.last_error


def test_runner_rejects_invalid_cpu_threads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner, captured, client = _runner_for_args(tmp_path, monkeypatch)
    try:
        ok = asyncio.run(runner.start(str(tmp_path / "granite.gguf"), cpu_threads=0))
        ok_bool = asyncio.run(runner.start(str(tmp_path / "granite.gguf"), cpu_threads=True))
    finally:
        asyncio.run(client.aclose())
    assert ok is False and ok_bool is False
    assert captured == []
    assert runner.last_error is not None and "cpu_threads" in runner.last_error


def test_runner_omits_kv_flags_on_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner, captured, client = _runner_for_args(tmp_path, monkeypatch)

    async def run() -> None:
        try:
            ok = await runner.start(
                str(tmp_path / "models" / "granite.gguf"), port=8899, n_ctx=4096, n_gpu_layers=0
            )
            assert ok is True
            await runner.stop()
        finally:
            await client.aclose()

    asyncio.run(run())
    args = list(captured[0])
    assert "-ctk" not in args and "-ctv" not in args and "-fa" not in args and "-np" not in args
    assert args[args.index("-ngl") + 1] == "0"


def test_runner_respects_explicit_kv_flash_and_parallel_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, captured, client = _runner_for_args(tmp_path, monkeypatch)

    async def run() -> None:
        try:
            ok = await runner.start(
                str(tmp_path / "models" / "granite.gguf"),
                port=8899,
                n_ctx=8192,
                n_gpu_layers=-1,
                kv_cache_type="f16",
                flash_attn=False,
                parallel=2,
            )
            assert ok is True
            await runner.stop()
        finally:
            await client.aclose()

    asyncio.run(run())
    args = list(captured[0])
    assert args[args.index("-ctk") + 1] == "f16"
    assert args[args.index("-ctv") + 1] == "f16"
    assert args[args.index("-fa") + 1] == "off"
    assert args[args.index("-np") + 1] == "2"


def test_runner_rejects_an_invalid_kv_type(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner, captured, client = _runner_for_args(tmp_path, monkeypatch)
    try:
        ok = asyncio.run(runner.start(str(tmp_path / "granite.gguf"), n_gpu_layers=-1, kv_cache_type="fp8"))
    finally:
        asyncio.run(client.aclose())
    assert ok is False
    assert captured == []
    assert runner.last_error is not None and "kvCacheType" in runner.last_error


# ---------------------------------------------------------------------------
# manager wiring
# ---------------------------------------------------------------------------


class _StubRouter:
    def __init__(self) -> None:
        self.patches: list[dict] = []
        self.persisted: list[dict] = []
        self.local = None
        self.config = SimpleNamespace(persist_local_selection=self._persist)

    async def _persist(self, selection: dict) -> None:
        self.persisted.append(selection)

    async def apply_config(self, patch: dict) -> None:
        self.patches.append(patch)
        self.local = SimpleNamespace(model_id=patch["local"]["modelPath"])


class _FakeLlama:
    binary = "/usr/bin/llama-server"

    def __init__(self, model_path: Path, model_bytes: int) -> None:
        self.model_path = model_path
        self.model_bytes = model_bytes
        self.calls: list[dict[str, Any]] = []
        self.last_error: str | None = None

    def find_model(self, name: str) -> dict:
        return {"id": self.model_path.name, "path": str(self.model_path), "sizeBytes": self.model_bytes}

    @staticmethod
    def free_port() -> int:
        return 8899

    async def start(self, path: str, **kwargs: Any) -> bool:
        self.calls.append({"path": path, **kwargs})
        return True

    async def aclose(self) -> None:
        pass


def _manager_with_llama(
    model_path: Path, *, model_bytes: int = MODEL_BYTES
) -> tuple[RunnerManager, _StubRouter, _FakeLlama]:
    router = _StubRouter()
    manager = RunnerManager(router)  # type: ignore[arg-type]
    fake = _FakeLlama(model_path, model_bytes)
    manager.llamacpp = fake  # type: ignore[assignment]
    return manager, router, fake


def _patch_probe(monkeypatch: pytest.MonkeyPatch, hw: HardwareProbe) -> None:
    async def fake_probe() -> HardwareProbe:
        return hw

    monkeypatch.setattr("outfall.core.runners.manager.probe_async", fake_probe)


def test_manager_launch_applies_and_reports_the_plan(
    granite_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProbe(gpu=True, gpu_name="Quadro M4000", gpu_memory_gb=GPU_GB, cuda_available=True)
    _patch_probe(monkeypatch, hw)
    manager, router, fake = _manager_with_llama(granite_gguf)

    out = asyncio.run(
        manager.launch(granite_gguf.name, "llama.cpp", n_ctx=24576, n_gpu_layers=-1)
    )
    assert out["ok"] is True
    assert out["nCtx"] == 24576
    assert out["nGpuLayers"] == -1
    assert out["kvCacheType"] == "q8_0"
    assert out["flashAttention"] is True
    assert out["note"] is None
    assert fake.calls[0]["n_ctx"] == 24576
    assert fake.calls[0]["n_gpu_layers"] == -1
    assert fake.calls[0]["kv_cache_type"] == "q8_0"
    assert fake.calls[0]["flash_attn"] is True
    assert fake.calls[0]["parallel"] == 1
    patch = router.patches[0]["local"]
    assert patch["nCtx"] == 24576 and patch["nGpuLayers"] == -1
    assert patch["gpuLayersExplicit"] is False
    assert router.persisted[0]["nCtx"] == 24576
    assert router.persisted[0]["nGpuLayers"] == -1


def test_manager_launch_caps_32k_and_persists_the_applied_values(
    granite_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProbe(gpu=True, gpu_name="Quadro M4000", gpu_memory_gb=GPU_GB, cuda_available=True)
    _patch_probe(monkeypatch, hw)
    manager, router, fake = _manager_with_llama(granite_gguf)

    out = asyncio.run(
        manager.launch(granite_gguf.name, "llama.cpp", n_ctx=32768, n_gpu_layers=-1)
    )
    assert out["ok"] is True
    assert out["nCtx"] == 30720
    assert out["note"] is not None
    assert fake.calls[0]["n_ctx"] == 30720
    assert router.patches[0]["local"]["nCtx"] == 30720
    assert router.persisted[0]["nCtx"] == 30720


def test_manager_launch_forwards_explicit_kv_dtype(
    granite_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProbe(gpu=True, gpu_name="Quadro M4000", gpu_memory_gb=GPU_GB, cuda_available=True)
    _patch_probe(monkeypatch, hw)
    manager, _router, fake = _manager_with_llama(granite_gguf)

    out = asyncio.run(
        manager.launch(
            granite_gguf.name, "llama.cpp", n_ctx=24576, n_gpu_layers=-1, kv_dtype="f16"
        )
    )
    assert out["ok"] is True
    assert out["kvCacheType"] == "f16"
    assert out["nCtx"] == 16384
    assert fake.calls[0]["kv_cache_type"] == "f16"


def test_manager_launch_cpu_keeps_requested_context(
    granite_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProbe(gpu=False, cpu_cores=8)
    _patch_probe(monkeypatch, hw)
    manager, router, fake = _manager_with_llama(granite_gguf)

    out = asyncio.run(
        manager.launch(granite_gguf.name, "llama.cpp", n_ctx=4096, n_gpu_layers=0)
    )
    assert out["ok"] is True
    assert out["nCtx"] == 4096
    assert out["nGpuLayers"] == 0
    assert out["kvCacheType"] is None
    assert out["flashAttention"] is None
    assert fake.calls[0]["kv_cache_type"] is None
    assert fake.calls[0]["flash_attn"] is None
    assert router.patches[0]["local"]["nCtx"] == 4096


def test_manager_launch_refuses_an_invalid_llama_kv_dtype(
    granite_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProbe(gpu=True, gpu_name="Quadro M4000", gpu_memory_gb=GPU_GB, cuda_available=True)
    _patch_probe(monkeypatch, hw)
    manager, router, fake = _manager_with_llama(granite_gguf)

    out = asyncio.run(
        manager.launch(granite_gguf.name, "llama.cpp", n_ctx=8192, n_gpu_layers=-1, kv_dtype="fp8")
    )
    assert out["ok"] is False
    assert "unsupported kvCacheType" in out["error"]
    assert fake.calls == []
    assert router.patches == []


# ---------------------------------------------------------------------------
# free-VRAM planning, backend defaults, malformed metadata (ADR-012, QA)
# ---------------------------------------------------------------------------

FREE_HANDOFF_GB = 7305 / 1024  # measured free VRAM on the handoff box (MiB)


def test_free_vram_refuses_24k_but_keeps_16k(granite_gguf: Path) -> None:
    """Free VRAM is the budget: total 8 GB would admit 24k, free 7305 MiB does not."""
    refused = plan_llama_context(
        str(granite_gguf),
        24576,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        gpu_free_memory_gb=FREE_HANDOFF_GB,
        model_size_bytes=MODEL_BYTES,
    )
    assert refused.n_ctx == 19456
    assert refused.n_ctx < 24576
    assert refused.n_ctx % 1024 == 0
    assert refused.note is not None and "capped" in refused.note
    assert refused.estimated_vram_bytes <= int(FREE_HANDOFF_GB * GIB)

    kept = plan_llama_context(
        str(granite_gguf),
        16384,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        gpu_free_memory_gb=FREE_HANDOFF_GB,
        model_size_bytes=MODEL_BYTES,
    )
    assert kept.n_ctx == 16384
    assert kept.note is None

    enough = plan_llama_context(
        str(granite_gguf),
        24576,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        gpu_free_memory_gb=8.0,
        model_size_bytes=MODEL_BYTES,
    )
    assert enough.n_ctx == 24576
    assert enough.kv_cache_type == "q8_0"


@pytest.mark.parametrize("backend", ["cuda", "vulkan"])
def test_cuda_and_vulkan_default_to_q8_kv_and_flash_attention(
    granite_gguf: Path, backend: str
) -> None:
    plan = plan_llama_context(
        str(granite_gguf),
        24576,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        backend=backend,
        model_size_bytes=MODEL_BYTES,
    )
    assert plan.kv_cache_type == "q8_0"
    assert plan.flash_attn is True
    assert plan.n_ctx == 24576


def test_metal_keeps_the_safe_f16_kv_default_with_flash_attention(granite_gguf: Path) -> None:
    plan = plan_llama_context(
        str(granite_gguf),
        16384,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        backend="metal",
        model_size_bytes=MODEL_BYTES,
    )
    assert plan.kv_cache_type == "f16"
    assert plan.flash_attn is True
    assert plan.n_ctx == 16384

    explicit = plan_llama_context(
        str(granite_gguf),
        8192,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        backend="metal",
        kv_cache_type="q8_0",
        model_size_bytes=MODEL_BYTES,
    )
    assert explicit.kv_cache_type == "q8_0"


def test_cpu_backend_never_gets_gpu_kv_flags(granite_gguf: Path) -> None:
    plan = plan_llama_context(
        str(granite_gguf),
        24576,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        backend="cpu",
        model_size_bytes=MODEL_BYTES,
    )
    assert plan.kv_cache_type is None
    assert plan.flash_attn is None
    assert plan.n_ctx == 24576


# ---------------------------------------------------------------------------
# ADR-014 backend defaults (all backends + aliases)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("backend", "expected_kv"),
    [
        ("cuda", "q8_0"),
        ("vulkan", "q8_0"),
        ("metal", "f16"),
        ("rocm", "f16"),
        ("sycl", "f16"),
        ("openvino", "f16"),
        ("opencl", "f16"),
        ("snapdragon", "f16"),
    ],
)
def test_every_gpu_backend_has_its_kv_and_flash_attention_default(
    granite_gguf: Path, backend: str, expected_kv: str
) -> None:
    plan = plan_llama_context(
        str(granite_gguf),
        4096,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        backend=backend,
        model_size_bytes=MODEL_BYTES,
    )
    assert plan.kv_cache_type == expected_kv
    assert plan.flash_attn is True
    assert plan.n_ctx == 4096
    assert plan.n_gpu_layers == -1


@pytest.mark.parametrize("backend", sorted(context_plan_mod.BACKEND_KV_DEFAULTS))
def test_explicit_kv_type_wins_over_every_backend_default(
    granite_gguf: Path, backend: str
) -> None:
    default_kv = context_plan_mod.BACKEND_KV_DEFAULTS[backend]
    chosen = "f16" if default_kv == "q8_0" else "q8_0"
    plan = plan_llama_context(
        str(granite_gguf),
        4096,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        backend=backend,
        kv_cache_type=chosen,
        model_size_bytes=MODEL_BYTES,
    )
    assert plan.kv_cache_type == chosen


@pytest.mark.parametrize("backend", sorted(context_plan_mod.BACKEND_KV_DEFAULTS))
def test_explicit_flash_attention_off_wins_over_every_backend_default(
    granite_gguf: Path, backend: str
) -> None:
    plan = plan_llama_context(
        str(granite_gguf),
        4096,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        backend=backend,
        flash_attn=False,
        model_size_bytes=MODEL_BYTES,
    )
    assert plan.flash_attn is False


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("CUDA", "cuda"),
        ("cuda-13", "cuda"),
        ("cuda-12", "cuda"),
        ("cuda-12.8", "cuda"),
        ("cuda13", "cuda"),
        # Mixed separators must cut at the EARLIEST one, not the first kind.
        ("cuda.13-5", "cuda"),
        ("cuda/13.5", "cuda"),
        ("rocm/hip-10", "rocm"),
        ("rocm.hip/10", "rocm"),
        ("openvino.2026-5", "openvino"),
        ("sycl-fp16", "sycl"),
        ("sycl-fp32", "sycl"),
        ("rocm-10.0", "rocm"),
        ("hip", "rocm"),
        ("Rocm", "rocm"),
        ("openvino-2026.5.1", "openvino"),
        ("opencl-adreno", "opencl"),
        ("adreno", "opencl"),
        ("snapdragon", "snapdragon"),
        ("mtl", "metal"),
        ("cpu", "cpu"),
        ("tpu", "tpu"),
        # Separator-less digit suffixes (QA P3): aliases and canonical names.
        ("mtl0", "metal"),
        ("mtl1", "metal"),
        ("metal0", "metal"),
        ("hip0", "rocm"),
        ("rocm1", "rocm"),
        ("adreno0", "opencl"),
        ("hexagon0", "snapdragon"),
        ("sycl0", "sycl"),
        ("vulkan0", "vulkan"),
        ("openvino0", "openvino"),
        ("opencl0", "opencl"),
        ("cuda0", "cuda"),
        ("cpu0", "cpu"),
        # A non-digit suffix is not a backend variant; keep it conservative.
        ("tpu0", "tpu0"),
        ("metalhead", "metalhead"),
    ],
)
def test_normalize_backend_folds_aliases(raw: str | None, expected: str | None) -> None:
    assert normalize_backend(raw) == expected


@pytest.mark.parametrize(
    ("alias", "expected_kv"),
    [
        ("cuda-13", "q8_0"),
        ("cuda-12.8", "q8_0"),
        ("hip", "f16"),
        ("rocm-10.0", "f16"),
        ("sycl-fp16", "f16"),
        ("openvino-2026.5.1", "f16"),
        ("opencl-adreno", "f16"),
        ("mtl", "f16"),
    ],
)
def test_plan_accepts_backend_aliases(granite_gguf: Path, alias: str, expected_kv: str) -> None:
    plan = plan_llama_context(
        str(granite_gguf),
        4096,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        backend=alias,
        model_size_bytes=MODEL_BYTES,
    )
    assert plan.kv_cache_type == expected_kv
    assert plan.flash_attn is True


def test_unknown_explicit_backend_is_conservative_and_honours_overrides(
    granite_gguf: Path,
) -> None:
    plan = plan_llama_context(
        str(granite_gguf),
        4096,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        backend="tpu",
        model_size_bytes=MODEL_BYTES,
    )
    assert plan.kv_cache_type == "f16"
    assert plan.flash_attn is None

    explicit = plan_llama_context(
        str(granite_gguf),
        4096,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        backend="tpu",
        kv_cache_type="q8_0",
        flash_attn=True,
        model_size_bytes=MODEL_BYTES,
    )
    assert explicit.kv_cache_type == "q8_0"
    assert explicit.flash_attn is True


@pytest.mark.parametrize(
    "backend", [*sorted(context_plan_mod.BACKEND_KV_DEFAULTS), "cpu", None]
)
def test_cpu_or_zero_layers_never_inherits_backend_defaults(
    granite_gguf: Path, backend: str | None
) -> None:
    cpu = plan_llama_context(str(granite_gguf), 8192, -1, gpu=False, backend=backend)
    assert cpu.kv_cache_type is None
    assert cpu.flash_attn is None
    assert cpu.n_ctx == 8192

    zero_layers = plan_llama_context(
        str(granite_gguf),
        8192,
        0,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        backend=backend,
        model_size_bytes=MODEL_BYTES,
    )
    assert zero_layers.kv_cache_type is None
    assert zero_layers.flash_attn is None
    assert zero_layers.n_gpu_layers == 0


def test_non_finite_gpu_memory_is_rejected_not_crashed(granite_gguf: Path) -> None:
    for bad in (float("inf"), float("nan"), -8.0):
        plan = plan_llama_context(
            str(granite_gguf),
            24576,
            -1,
            gpu=True,
            gpu_memory_gb=bad,
            gpu_free_memory_gb=bad,
            model_size_bytes=MODEL_BYTES,
        )
        assert plan.n_ctx == 24576
        assert plan.n_gpu_layers == -1
        assert plan.kv_cache_type == "q8_0"


def test_non_finite_gguf_metadata_does_not_overflow(tmp_path: Path) -> None:
    """P2-5: inf/nan numeric metadata must not raise out of reader/planner."""
    kv = bytearray()
    kv += _gguf_kv("granite.block_count", 6, struct.pack("<f", float("inf")))
    kv += _gguf_kv("granite.attention.head_count", 12, struct.pack("<d", float("nan")))
    kv += _gguf_kv("granite.embedding_length", 4, struct.pack("<I", 4096))
    kv += _gguf_kv("granite.context_length", 4, struct.pack("<I", 131072))
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 4)
    path = tmp_path / "nonfinite.gguf"
    path.write_bytes(bytes(header + kv))

    meta = read_gguf_metadata(str(path))
    assert "block_count" not in meta
    assert "head_count" not in meta
    assert meta["embedding_length"] == 4096
    # Direct non-finite metadata passed to the arithmetic is sanitized too.
    assert kv_bytes_per_token({"block_count": float("inf")}, "q8_0") == int(136 * 1024)
    plan = plan_llama_context(
        str(path),
        24576,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        model_size_bytes=MODEL_BYTES,
    )
    assert plan.estimated_vram_bytes <= AVAILABLE
    assert plan.n_ctx >= 2048


def test_large_tokenizer_string_array_keeps_metadata(tmp_path: Path) -> None:
    """QA P1-3: a 2000-string tokenizer array is skipped, not fatal."""
    vocab_count = 2000
    tokens = struct.pack("<IQ", 8, vocab_count) + b"".join(
        _gguf_string(f"tok{i}") for i in range(vocab_count)
    )
    kv = bytearray()
    kv += _gguf_kv("tokenizer.ggml.tokens", 9, tokens)
    kv += _gguf_kv("granite.block_count", 4, struct.pack("<I", 40))
    kv += _gguf_kv("granite.attention.head_count", 4, struct.pack("<I", 32))
    kv += _gguf_kv("granite.attention.head_count_kv", 4, struct.pack("<I", 8))
    kv += _gguf_kv("granite.embedding_length", 4, struct.pack("<I", 4096))
    kv += _gguf_kv("granite.context_length", 4, struct.pack("<I", 131072))
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 6)
    path = tmp_path / "vocab.gguf"
    path.write_bytes(bytes(header + kv))
    meta = read_gguf_metadata(str(path))
    assert kv_bytes_per_token(meta, "q8_0") == 87040


# ---------------------------------------------------------------------------
# manager optimisation: threads, backend, legacy pin, device proof
# ---------------------------------------------------------------------------


def test_manager_passes_threads_backend_and_free_memory(
    granite_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProbe(
        gpu=True,
        gpu_name="Quadro M4000",
        gpu_memory_gb=GPU_GB,
        gpu_free_memory_gb=FREE_HANDOFF_GB,
        gpu_backend="cuda",
        cuda_available=True,
        cpu_cores=12,
        physical_cores=6,
    )
    _patch_probe(monkeypatch, hw)
    manager, _router, fake = _manager_with_llama(granite_gguf)

    out = asyncio.run(manager.launch(granite_gguf.name, "llama.cpp", n_ctx=24576, n_gpu_layers=-1))
    assert out["ok"] is True
    assert out["nCtx"] == 19456  # free VRAM, not total
    assert fake.calls[0]["cpu_threads"] == 6
    assert fake.calls[0]["kv_cache_type"] == "q8_0"
    assert out["deviceWarning"] is None


def test_manager_uses_metal_f16_and_cpu_threads(
    granite_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProbe(
        gpu=True,
        gpu_name="Apple M2",
        gpu_memory_gb=16.0,
        gpu_free_memory_gb=12.0,
        gpu_backend="metal",
        metal=True,
        cpu_cores=8,
        physical_cores=8,
    )
    _patch_probe(monkeypatch, hw)
    manager, _router, fake = _manager_with_llama(granite_gguf)

    out = asyncio.run(manager.launch(granite_gguf.name, "llama.cpp", n_ctx=8192, n_gpu_layers=-1))
    assert out["ok"] is True
    assert out["kvCacheType"] == "f16"
    assert out["flashAttention"] is True
    assert fake.calls[0]["cpu_threads"] == 8


def test_manager_upgrades_a_persisted_legacy_zero_pin_with_a_note(
    granite_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProbe(gpu=True, gpu_name="Quadro M4000", gpu_memory_gb=GPU_GB, gpu_backend="cuda")
    _patch_probe(monkeypatch, hw)
    manager, router, fake = _manager_with_llama(granite_gguf)
    router.config.local = SimpleNamespace(  # type: ignore[attr-defined]
        model_path=granite_gguf.name, n_gpu_layers=0, gpu_layers_explicit=False
    )

    out = asyncio.run(
        manager.launch(
            granite_gguf.name,
            "llama.cpp",
            n_ctx=8192,
            n_gpu_layers=0,
            from_persisted=True,
        )
    )
    assert out["ok"] is True
    assert out["nGpuLayers"] == -1
    assert "upgraded to auto" in (out["note"] or "")
    assert "gpuLayersExplicit: true" in (out["note"] or "")
    assert fake.calls[0]["n_gpu_layers"] == -1
    assert router.patches[0]["local"]["nGpuLayers"] == -1
    assert router.patches[0]["local"]["gpuLayersExplicit"] is False
    assert router.persisted[0]["gpuLayersExplicit"] is False


def test_manager_keeps_an_explicit_cpu_pin_even_with_a_gpu(
    granite_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProbe(gpu=True, gpu_name="Quadro M4000", gpu_memory_gb=GPU_GB, gpu_backend="cuda")
    _patch_probe(monkeypatch, hw)
    manager, router, fake = _manager_with_llama(granite_gguf)
    router.config.local = SimpleNamespace(  # type: ignore[attr-defined]
        model_path=granite_gguf.name, n_gpu_layers=0, gpu_layers_explicit=True
    )

    out = asyncio.run(manager.launch(granite_gguf.name, "llama.cpp", n_ctx=8192, n_gpu_layers=0))
    assert out["ok"] is True
    assert out["nGpuLayers"] == 0
    assert out["kvCacheType"] is None
    assert fake.calls[0]["n_gpu_layers"] == 0
    assert "CPU-only" in (out["deviceWarning"] or "")
    assert router.patches[0]["local"]["gpuLayersExplicit"] is True
    assert router.persisted[0]["gpuLayersExplicit"] is True


def test_manager_hot_applies_the_gpu_layers_explicit_marker(
    granite_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProbe(gpu=True, gpu_name="Quadro M4000", gpu_memory_gb=GPU_GB, gpu_backend="cuda")
    _patch_probe(monkeypatch, hw)
    manager, router, _fake = _manager_with_llama(granite_gguf)

    explicit = asyncio.run(
        manager.launch(granite_gguf.name, "llama.cpp", n_ctx=8192, n_gpu_layers=0)
    )
    assert explicit["gpuLayersExplicit"] is True
    assert router.patches[0]["local"]["gpuLayersExplicit"] is True

    auto = asyncio.run(
        manager.launch(granite_gguf.name, "llama.cpp", n_ctx=8192, n_gpu_layers=-1)
    )
    assert auto["gpuLayersExplicit"] is False
    assert router.patches[1]["local"]["gpuLayersExplicit"] is False


def test_manager_keeps_a_direct_explicit_zero_call(
    granite_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProbe(gpu=True, gpu_name="Quadro M4000", gpu_memory_gb=GPU_GB, gpu_backend="cuda")
    _patch_probe(monkeypatch, hw)
    manager, router, fake = _manager_with_llama(granite_gguf)
    # Even if the persisted config looks like a legacy zero pin, a direct
    # `launch(..., n_gpu_layers=0)` without the persisted marker is explicit CPU.
    router.config.local = SimpleNamespace(  # type: ignore[attr-defined]
        model_path=granite_gguf.name, n_gpu_layers=0, gpu_layers_explicit=False
    )

    out = asyncio.run(manager.launch(granite_gguf.name, "llama.cpp", n_ctx=8192, n_gpu_layers=0))
    assert out["ok"] is True
    assert out["nGpuLayers"] == 0
    assert out["note"] is None
    assert fake.calls[0]["n_gpu_layers"] == 0
    assert router.patches[0]["local"]["gpuLayersExplicit"] is True
    assert router.persisted[0]["gpuLayersExplicit"] is True


def test_persisted_explicit_cpu_pin_survives_the_persisted_launch_path(
    granite_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProbe(gpu=True, gpu_name="Quadro M4000", gpu_memory_gb=GPU_GB, gpu_backend="cuda")
    _patch_probe(monkeypatch, hw)
    manager, router, fake = _manager_with_llama(granite_gguf)
    router.config.local = SimpleNamespace(  # type: ignore[attr-defined]
        model_path=granite_gguf.name, n_gpu_layers=0, gpu_layers_explicit=True
    )

    out = asyncio.run(
        manager.launch(
            granite_gguf.name,
            "llama.cpp",
            n_ctx=8192,
            n_gpu_layers=0,
            from_persisted=True,
        )
    )
    assert out["ok"] is True
    assert out["nGpuLayers"] == 0
    assert out["note"] is None
    assert fake.calls[0]["n_gpu_layers"] == 0
    assert router.patches[0]["local"]["gpuLayersExplicit"] is True
    assert router.persisted[0]["gpuLayersExplicit"] is True


def test_manager_warns_when_a_gpu_host_launches_a_cpu_runtime(
    granite_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProbe(gpu=True, gpu_name="Quadro M4000", gpu_memory_gb=GPU_GB, gpu_backend="cuda")
    _patch_probe(monkeypatch, hw)
    manager, _router, fake = _manager_with_llama(granite_gguf)
    fake.tail_log = lambda lines=200: ["load_tensors: offloaded 0/40 layers to GPU"]  # type: ignore[attr-defined]

    out = asyncio.run(manager.launch(granite_gguf.name, "llama.cpp", n_ctx=8192, n_gpu_layers=-1))
    assert out["ok"] is True
    assert "running on CPU" in (out["deviceWarning"] or "")
    assert "outfall init" in (out["deviceWarning"] or "")


def test_manager_does_not_warn_when_the_log_proves_offload(
    granite_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProbe(gpu=True, gpu_name="Quadro M4000", gpu_memory_gb=GPU_GB, gpu_backend="cuda")
    _patch_probe(monkeypatch, hw)
    manager, _router, fake = _manager_with_llama(granite_gguf)
    fake.tail_log = lambda lines=200: ["load_tensors: offloaded 40/40 layers to GPU"]  # type: ignore[attr-defined]

    out = asyncio.run(manager.launch(granite_gguf.name, "llama.cpp", n_ctx=8192, n_gpu_layers=-1))
    assert out["ok"] is True
    assert out["deviceWarning"] is None


async def test_manager_treats_an_unrunnable_device_probe_as_unknown_not_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")

    class _FakeLlama:
        def __init__(self) -> None:
            self.binary = str(binary)

        def tail_log(self, lines: int = 200) -> list[str]:
            return []

        async def aclose(self) -> None:
            pass

    class _NoProps:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def __aenter__(self) -> _NoProps:
            return self

        async def __aexit__(self, *exc: object) -> None:
            return None

        async def get(self, *args: object, **kwargs: object) -> object:
            raise httpx.ConnectError("no props")

    class _Router:
        config = SimpleNamespace(local=None)
        local = None

    async def unknown_probe(
        binary: str, accelerator: str, *, timeout: float = 60.0
    ) -> DeviceCheck:
        return DeviceCheck(
            ok=False,
            reason="could not ask the CUDA build which devices it sees: timed out",
            probed=False,
        )

    monkeypatch.setattr(
        "outfall.core.runners.manager.httpx", SimpleNamespace(AsyncClient=_NoProps)
    )
    monkeypatch.setattr("outfall.core.runners.llama_release.probe_accelerator", unknown_probe)
    manager = RunnerManager(_Router())  # type: ignore[arg-type]
    manager.llamacpp = _FakeLlama()  # type: ignore[assignment]
    hw = HardwareProbe(
        gpu=True,
        gpu_name="Quadro M4000",
        gpu_memory_gb=GPU_GB,
        gpu_backend="cuda",
        cuda_available=True,
    )
    try:
        warning = await manager._device_warning(hw, SimpleNamespace(n_gpu_layers=-1), 8899)
    finally:
        await manager.aclose()
    assert warning is None, "an unprobed device state must not claim CPU"


def test_manager_launch_survives_inf_gpu_memory(
    granite_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProbe(gpu=True, gpu_name="Bad Probe", gpu_memory_gb=float("inf"), gpu_backend="cuda")
    _patch_probe(monkeypatch, hw)
    manager, _router, fake = _manager_with_llama(granite_gguf)

    out = asyncio.run(manager.launch(granite_gguf.name, "llama.cpp", n_ctx=8192, n_gpu_layers=-1))
    assert out["ok"] is True
    assert out["nCtx"] == 8192


def test_device_evidence_parsers() -> None:
    from outfall.core.runners.llamacpp import device_use_from_props, parse_device_use

    assert parse_device_use("load_tensors: offloaded 41/41 layers to GPU") is True
    assert parse_device_use("load_tensors: offloaded 0/41 layers to GPU") is False
    assert parse_device_use("offloading 40 repeating layers to GPU") is True
    assert parse_device_use("nothing useful here") is None
    assert parse_device_use("") is None
    assert device_use_from_props({"n_gpu_layers": 40}) is True
    assert device_use_from_props({"n_gpu_layers": 0}) is False
    assert device_use_from_props({"devices": ["CUDA0"]}) is True
    assert device_use_from_props({"devices": []}) is False
    assert device_use_from_props({}) is None


def test_manager_legacy_flag_kwarg_declares_the_value_legacy(
    granite_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProbe(gpu=True, gpu_name="Quadro M4000", gpu_memory_gb=GPU_GB, gpu_backend="cuda")
    _patch_probe(monkeypatch, hw)
    manager, _router, fake = _manager_with_llama(granite_gguf)

    out = asyncio.run(
        manager.launch(
            granite_gguf.name, "llama.cpp", n_ctx=8192, n_gpu_layers=0, gpu_layers_explicit=False
        )
    )
    assert out["nGpuLayers"] == -1
    assert "upgraded to auto" in (out["note"] or "")
    assert fake.calls[0]["n_gpu_layers"] == -1


def test_connect_endpoint_records_the_hardware_default_layers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    applied: list[dict] = []

    class _Router:
        config = None
        local = None

        async def apply_config(self, patch: dict) -> None:
            applied.append(patch)
            self.local = SimpleNamespace(model_id=patch["local"]["modelPath"])

    async def gpu_probe(*args: object, **kwargs: object) -> HardwareProbe:
        return HardwareProbe(gpu=True, gpu_backend="cuda", gpu_memory_gb=8.0)

    monkeypatch.setattr("outfall.core.runners.manager.probe_async", gpu_probe)
    manager = RunnerManager(_Router())  # type: ignore[arg-type]
    out = asyncio.run(manager.connect_endpoint("http://127.0.0.1:9/v1", "m"))
    assert out["ok"] is True
    assert applied[0]["local"]["nGpuLayers"] == -1

    async def cpu_probe(*args: object, **kwargs: object) -> HardwareProbe:
        return HardwareProbe(gpu=False, cpu_cores=4)

    monkeypatch.setattr("outfall.core.runners.manager.probe_async", cpu_probe)
    asyncio.run(manager.connect_endpoint("http://127.0.0.1:9/v1", "m"))
    assert applied[1]["local"]["nGpuLayers"] == 0


# ---------------------------------------------------------------------------
# QA round 2 (P2): planner robustness, off-loop planning, snapshot fields
# ---------------------------------------------------------------------------


def test_finite_huge_float64_metadata_never_overflows_the_planner(tmp_path: Path) -> None:
    kv = bytearray()
    for suffix, value in (
        ("block_count", 1e300),
        ("attention.head_count", 1e300),
        ("attention.head_count_kv", 1e300),
        ("embedding_length", 1e300),
        ("context_length", 1e300),
    ):
        kv += _gguf_kv(f"granite.{suffix}", 12, struct.pack("<d", value))
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 5)
    path = tmp_path / "huge-double.gguf"
    path.write_bytes(bytes(header + kv))

    meta = read_gguf_metadata(str(path))
    # Bounded values are rejected in the arithmetic, so the conservative
    # constant KV estimate is used instead of a float-overflowing plan.
    assert kv_bytes_per_token(meta, "q8_0") == int(136 * 1024)
    assert kv_bytes_per_token({"block_count": 10**400, "head_count": 10**400}, "q8_0") == int(
        136 * 1024
    )
    plan = plan_llama_context(
        str(path),
        24576,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        model_size_bytes=MODEL_BYTES,
    )
    assert plan.estimated_vram_bytes <= AVAILABLE
    assert plan.n_ctx >= 2048
    assert plan.n_gpu_layers != 0 or plan.note is not None


def test_nested_wanted_array_payload_is_refused_quickly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A wanted key whose value is a nested array of arrays: refused at the
    # header, before reading any element or materialising, so a pathological
    # GGUF cannot block the reader loop.
    payload = struct.pack("<IQ", 9, 4)
    kv = _gguf_kv("granite.attention.head_count_kv", 9, payload)
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 1)
    path = tmp_path / "nested.gguf"
    path.write_bytes(bytes(header + kv))

    calls = 0
    real_read_value = context_plan_mod._read_value

    def counting(f: Any, vtype: int, budget: list[int], depth: int = 0) -> Any:
        nonlocal calls
        calls += 1
        return real_read_value(f, vtype, budget, depth)

    monkeypatch.setattr(context_plan_mod, "_read_value", counting)
    meta = read_gguf_metadata(str(path))
    assert meta == {}
    assert calls == 1, "the nested array was walked instead of refused at the header"
    plan = plan_llama_context(
        str(path),
        24576,
        -1,
        gpu=True,
        gpu_memory_gb=GPU_GB,
        model_size_bytes=MODEL_BYTES,
    )
    assert plan.estimated_vram_bytes <= AVAILABLE


def test_manager_plans_context_off_the_event_loop(
    granite_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProbe(gpu=True, gpu_name="Quadro M4000", gpu_memory_gb=GPU_GB, cuda_available=True)
    _patch_probe(monkeypatch, hw)
    manager, _router, _fake = _manager_with_llama(granite_gguf)
    real_plan = plan_llama_context
    loop_ran = threading.Event()

    def guarded_plan(*args: Any, **kwargs: Any) -> Any:
        # If planning ran on the event loop, the ticker task could not run
        # while this blocks and the timeout expires with loop_ran unset.
        loop_ran.wait(timeout=2.0)
        return real_plan(*args, **kwargs)

    monkeypatch.setattr("outfall.core.runners.manager.plan_llama_context", guarded_plan)

    async def scenario() -> dict:
        async def ticker() -> None:
            loop_ran.set()

        task = asyncio.create_task(ticker())
        try:
            return await manager.launch(
                granite_gguf.name, "llama.cpp", n_ctx=8192, n_gpu_layers=-1
            )
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    out = asyncio.run(scenario())
    assert out["ok"] is True
    assert out["nCtx"] == 8192
    assert loop_ran.is_set(), "planning blocked the event loop instead of running in a thread"


def test_manager_turns_a_planner_overflow_into_a_refusal(
    granite_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProbe(gpu=True, gpu_name="Quadro M4000", gpu_memory_gb=GPU_GB, cuda_available=True)
    _patch_probe(monkeypatch, hw)
    manager, router, fake = _manager_with_llama(granite_gguf)

    def exploding_plan(*args: Any, **kwargs: Any) -> Any:
        raise OverflowError("metadata too large")

    monkeypatch.setattr("outfall.core.runners.manager.plan_llama_context", exploding_plan)
    out = asyncio.run(manager.launch(granite_gguf.name, "llama.cpp", n_ctx=8192, n_gpu_layers=-1))
    assert out["ok"] is False
    assert "metadata too large" in out["error"]
    assert fake.calls == []
    assert router.patches == []


def test_snapshot_exposes_the_last_applied_launch_plan(
    granite_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProbe(gpu=True, gpu_name="Quadro M4000", gpu_memory_gb=GPU_GB, cuda_available=True)
    _patch_probe(monkeypatch, hw)

    class _Router:
        def __init__(self) -> None:
            self.local: Any = None
            self.config = SimpleNamespace(
                local=SimpleNamespace(
                    provider="completions",
                    model_path=granite_gguf.name,
                    n_ctx=30720,
                    n_gpu_layers=-1,
                    base_url="http://127.0.0.1:8899/v1",
                ),
                persist_local_selection=self._persist,
            )

        async def _persist(self, selection: dict) -> None:
            self.persisted = selection

        async def apply_config(self, patch: dict) -> None:
            self.local = SimpleNamespace(
                model_id=patch["local"]["modelPath"],
                stats=lambda: SimpleNamespace(status="ready"),
            )

    class _SnapLlama:
        binary = "/usr/bin/llama-server"
        models_dir = str(granite_gguf.parent)
        last_error = None

        def find_model(self, name: str) -> dict:
            return {"id": name, "path": str(granite_gguf), "sizeBytes": MODEL_BYTES}

        def list_models(self) -> list[dict]:
            return [{"id": granite_gguf.name, "path": str(granite_gguf), "sizeBytes": MODEL_BYTES}]

        def running(self) -> bool:
            return False

        def server_url(self) -> str | None:
            return None

        @staticmethod
        def free_port() -> int:
            return 8899

        async def start(self, path: str, **kwargs: Any) -> bool:
            return True

        async def aclose(self) -> None:
            pass

    class _NoVllm:
        binary = None

        def running(self) -> bool:
            return False

        def server_url(self) -> str | None:
            return None

        async def aclose(self) -> None:
            pass

    class _NoUnsloth:
        python = None

        async def available_async(self) -> bool:
            return False

        def install_hint(self) -> list[str]:
            return []

    router = _Router()
    manager = RunnerManager(router)  # type: ignore[arg-type]
    manager.llamacpp = _SnapLlama()  # type: ignore[assignment]
    manager.vllm = _NoVllm()  # type: ignore[assignment]
    manager.unsloth = _NoUnsloth()  # type: ignore[assignment]

    async def alive_true() -> bool:
        return True

    monkeypatch.setattr(manager, "_worker_alive", alive_true)
    out = asyncio.run(manager.launch(granite_gguf.name, "llama.cpp", n_ctx=32768, n_gpu_layers=-1))
    assert out["ok"] is True
    assert out["note"] is not None
    snap = asyncio.run(manager.snapshot_async())
    worker = snap["worker"]
    assert worker["kvCacheType"] == "q8_0"
    assert worker["flashAttention"] is True
    assert worker["note"] == out["note"]
    assert "deviceWarning" in worker and "gpuLayersExplicit" not in worker
    asyncio.run(manager.aclose())
