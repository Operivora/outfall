"""QA wave — ADR-014 (llama.cpp b13710, all-OS/all-hardware).

The first group of tests encodes an **open P1**: an explicit concrete-variant
accelerator request (`cuda-12`, `cuda-13`, `sycl-fp32`, …) is enforced when an
asset is downloaded, but `acquire()` maps the alias to its bare tier before it
looks at a system binary or a cached runtime tree. A machine that already has a
system or cached same-tier build therefore has the requested variant silently
replaced by whatever tree is already there (`--accelerator cuda-12` returns a
cached CUDA 13.5 tree; `--accelerator cuda-13` adopts a system CUDA 12 binary;
`--accelerator sycl-fp32` adopts a cached fp16 tree). These tests fail on the
current build and pass once concrete selectors are carried through the
system/cached checks (or the cached variant is recorded and matched).

Everything here is hermetic: fake binaries, mocked smoke/device gates, and an
`httpx.MockTransport` release listing. No network, no real GPU.
"""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import httpx
import pytest

from outfall.core.runners import llama_release as lr
from outfall.core.runners.hardware import _parse_nvidia_smi
from outfall.core.runners.llama_release import (
    PINNED_BUILD,
    Device,
    DeviceCheck,
    Smoke,
    Target,
    acquire,
    choose_asset,
)

PINNED = PINNED_BUILD
CUDA12_ASSET = f"llama-{PINNED}-bin-ubuntu-cuda-12.8-x64.tar.gz"
CUDA13_ASSET = f"llama-{PINNED}-bin-ubuntu-cuda-13.5-x64.tar.gz"

GPU_TARGET = Target(
    os="linux", arch="x64", simd="avx2", gpu=True, gpu_backend="cuda",
    gpu_vendor="nvidia", cuda_major=13,
)
INTEL_TARGET = Target(
    os="linux", arch="x64", simd="avx2", gpu=True, gpu_backend="vulkan",
    gpu_vendor="intel", cuda_major=0,
)


def _tarball(content: str) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        data = content.encode("utf-8")
        info = tarfile.TarInfo(f"llama-{PINNED}/llama-server")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _cache_tree(root: Path, content: str, lib: str) -> Path:
    tree = root / "llama.cpp" / PINNED / f"llama-{PINNED}"
    tree.mkdir(parents=True, exist_ok=True)
    server = tree / "llama-server"
    server.write_text(content, encoding="utf-8")
    server.chmod(0o755)
    (tree / lib).write_text("", encoding="utf-8")
    return server


async def _smoke_ok(binary: str, *, timeout: float = 20.0) -> Smoke:
    return Smoke(ok=True, reason="version: b13710")


def _probe_ok(accelerator: str):
    async def probe(binary: str, accel: str, *, timeout: float = 60.0) -> DeviceCheck:
        assert accel == accelerator
        device = Device(backend=accelerator, label=f"{accelerator.upper()}0: Test GPU")
        return DeviceCheck(ok=True, reason=device.label, devices=(device,), probed=True)

    return probe


# ---------------------------------------------------------------------------
# Open P1: concrete variant aliases are dropped for system/cached runtimes
# ---------------------------------------------------------------------------


async def test_explicit_cuda12_downloads_its_variant_instead_of_reusing_a_cached_cuda_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--accelerator cuda-12 must not silently yield a cached CUDA 13.5 tree."""
    root = tmp_path / "runtime"
    _cache_tree(root, "cached-unknown-variant", "libggml-cuda.so")
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if "api.github.com" in request.url.host:
            return httpx.Response(
                200,
                json={"assets": [{"name": CUDA12_ASSET}, {"name": CUDA13_ASSET}]},
            )
        if request.url.path.endswith(CUDA12_ASSET):
            return httpx.Response(200, content=_tarball("cuda-12.8"))
        if request.url.path.endswith(CUDA13_ASSET):
            return httpx.Response(200, content=_tarball("cuda-13.5"))
        return httpx.Response(404)

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [])
    monkeypatch.setattr(lr, "smoke_test", _smoke_ok)
    monkeypatch.setattr(lr, "probe_accelerator", _probe_ok("cuda"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await acquire(
            GPU_TARGET,
            http=http,
            root=str(root),
            env={"PATH": ""},
            hints=(),
            accelerator="cuda-12",
        )

    assert result.ok, result.reason
    assert result.source == "downloaded", (
        "explicit cuda-12 reused a cached tree whose CUDA variant cannot be proven: "
        f"source={result.source} variant={result.variant}"
    )
    assert result.variant == "cuda-12.8"
    assert any(CUDA12_ASSET in url for url in seen)
    assert not any(CUDA13_ASSET in url for url in seen)


async def test_explicit_cuda13_does_not_adopt_an_unverifiable_system_cuda_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--accelerator cuda-13 must not accept a system CUDA build of unknown major."""
    bindir = tmp_path / "sysbin"
    bindir.mkdir()
    binary = bindir / "llama-server"
    binary.write_text("#!/bin/sh\necho 'version: system'\n", encoding="utf-8")
    binary.chmod(0o755)
    (bindir / "libggml-cuda.so").write_text("", encoding="utf-8")

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [str(binary)])
    monkeypatch.setattr(lr, "smoke_test", _smoke_ok)
    monkeypatch.setattr(lr, "probe_accelerator", _probe_ok("cuda"))

    result = await acquire(
        GPU_TARGET,
        root=str(tmp_path / "runtime"),
        env={"PATH": ""},
        hints=(),
        accelerator="cuda-13",
        allow_download=False,
    )
    assert result.ok is False, (
        "explicit cuda-13 adopted a system binary without proving its CUDA major: "
        f"binary={result.binary}"
    )
    assert result.binary is None


async def test_explicit_sycl_fp32_does_not_adopt_a_cached_sycl_fp16_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--accelerator sycl-fp32 must not silently return a cached fp16 tree."""
    root = tmp_path / "runtime"
    _cache_tree(root, "cached-sycl-unknown-flavour", "libggml-sycl.so")

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [])
    monkeypatch.setattr(lr, "smoke_test", _smoke_ok)
    monkeypatch.setattr(lr, "probe_accelerator", _probe_ok("sycl"))

    result = await acquire(
        INTEL_TARGET,
        root=str(root),
        env={"PATH": ""},
        hints=(),
        accelerator="sycl-fp32",
        allow_download=False,
    )
    assert result.ok is False, (
        "explicit sycl-fp32 adopted a cached SYCL tree whose flavour cannot be proven: "
        f"source={result.source} variant={result.variant}"
    )
    assert result.binary is None


# ---------------------------------------------------------------------------
# Guards that must keep holding once concrete selectors are enforced
# ---------------------------------------------------------------------------


async def test_bare_cuda_still_reuses_a_proved_cached_tree_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "runtime"
    server = _cache_tree(root, "cached-cuda", "libggml-cuda.so")

    def no_network(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"the network was touched: {request.url}")

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [])
    monkeypatch.setattr(lr, "smoke_test", _smoke_ok)
    monkeypatch.setattr(lr, "probe_accelerator", _probe_ok("cuda"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(no_network)) as http:
        result = await acquire(
            GPU_TARGET,
            http=http,
            root=str(root),
            env={"PATH": ""},
            hints=(),
            accelerator="cuda",
        )
    assert result.ok, result.reason
    assert result.source == "cached"
    assert result.accelerator == "cuda"
    assert result.binary == str(server)


async def test_unknown_accelerator_is_refused_before_any_network_or_cache_read() -> None:
    result = await acquire(
        GPU_TARGET,
        env={"PATH": ""},
        hints=(),
        accelerator="tpu",
        allow_download=False,
    )
    assert result.ok is False
    assert result.reason is not None and "unknown accelerator" in result.reason
    assert result.binary is None


# ---------------------------------------------------------------------------
# Asset matrix + probe sanitisation invariants (passing guard tests)
# ---------------------------------------------------------------------------

_REAL_B13710_KEYS = (
    ("linux", "x64"),
    ("linux", "arm64"),
    ("linux", "s390x"),
    ("windows", "x64"),
    ("windows", "arm64"),
    ("macos", "arm64"),
    ("macos", "x64"),
)


def test_real_b13710_matrix_never_selects_cudart_or_a_foreign_platform_asset() -> None:
    from tests.llama_release_test import B13710_ASSETS

    for os_name, arch in _REAL_B13710_KEYS:
        for gpu in (False, True):
            for backend in (None, "cuda", "vulkan", "metal", "rocm", "sycl",
                            "openvino", "opencl", "snapdragon", "cpu"):
                for vendor in (None, "nvidia", "amd", "intel", "apple", "qualcomm"):
                    for major in (0, 12, 13):
                        target = Target(
                            os=os_name, arch=arch,
                            simd="avx2" if arch == "x64" else None,
                            gpu=gpu, gpu_backend=backend,
                            gpu_vendor=vendor, cuda_major=major,
                        )
                        choice = choose_asset(B13710_ASSETS, target)
                        if choice is None:
                            continue
                        assert choice.name.startswith("llama-"), choice.name
                        assert not choice.name.startswith("cudart-"), choice.name
                        assert choice.name.endswith((".tar.gz", ".zip")), choice.name
                        if (os_name, arch) == ("macos", "x64"):
                            raise AssertionError(f"macos/x64 has no asset: {choice.name}")
                        if (os_name, arch) == ("windows", "x64"):
                            assert "win-" in choice.name and choice.name.endswith("-x64.zip"), choice.name
                        if (os_name, arch) == ("windows", "arm64"):
                            assert "win-" in choice.name and choice.name.endswith("-arm64.zip"), choice.name
                        if (os_name, arch) == ("linux", "x64"):
                            assert "x64" in choice.name and "arm64" not in choice.name, choice.name
                            assert "win-" not in choice.name and "s390x" not in choice.name, choice.name
                        if (os_name, arch) == ("linux", "arm64"):
                            assert "arm64" in choice.name, choice.name
                            assert "x64" not in choice.name and "s390x" not in choice.name, choice.name
                        if (os_name, arch) == ("linux", "s390x"):
                            assert "s390x" in choice.name and "zdnn" not in choice.name, choice.name
                        assert choice.accelerator in (
                            "cuda", "vulkan", "metal", "rocm", "sycl",
                            "openvino", "opencl", "snapdragon", "cpu",
                        )


def test_explicit_cpu_never_selects_an_accelerated_asset_except_honest_apple_metal() -> None:
    from tests.llama_release_test import B13710_ASSETS

    for os_name, arch in _REAL_B13710_KEYS:
        target = Target(os=os_name, arch=arch, simd=None, gpu=False)
        choice = choose_asset(B13710_ASSETS, target, accelerator="cpu")
        if choice is None:
            assert (os_name, arch) in (("macos", "x64"),)
            continue
        if (os_name, arch) == ("macos", "arm64"):
            assert choice.accelerator == "metal"
            assert choice.requested_accelerator == "cpu"
            assert choice.note is not None and "CPU mode" in choice.note
        else:
            assert choice.accelerator == "cpu", (os_name, arch, choice.name)


def test_nvidia_smi_parse_boundaries_and_non_finite_values() -> None:
    def parsed(line: str) -> dict:
        out = _parse_nvidia_smi(line)
        assert out is not None, line
        return out

    assert parsed("GPU, 1024, 512, 524.99")["cuda_major"] == 0
    assert parsed("GPU, 1024, 512, 525.0")["cuda_major"] == 12
    assert parsed("GPU, 1024, 512, 579.99")["cuda_major"] == 12
    assert parsed("GPU, 1024, 512, 580.0")["cuda_major"] == 13

    inf_free = parsed("GPU, 1024, inf, 580.65.06")
    assert inf_free["free_memory_gb"] == 0.0
    assert inf_free["memory_gb"] == pytest.approx(1.0)
    assert inf_free["cuda_major"] == 13

    nan_total = parsed("GPU, nan, 512, 580.65.06")
    assert nan_total["memory_gb"] == 0.0
    assert nan_total["free_memory_gb"] == pytest.approx(0.5)

    # A comma in the name must not shift the right-aligned columns.
    comma = parsed("NVIDIA RTX A5000, NV, 24564, 20000, 580.65.06")
    assert comma["name"] == "NVIDIA RTX A5000, NV"
    assert comma["memory_gb"] == pytest.approx(24564 / 1024)
    assert comma["free_memory_gb"] == pytest.approx(20000 / 1024)
    assert comma["cuda_major"] == 13
