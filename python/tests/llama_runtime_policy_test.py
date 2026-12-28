"""Cross-platform runtime policy: a GPU host must not stay on a cached CPU build.

Hermetic: the release listing and downloads use `httpx.MockTransport`, and the
candidate smoke/device gates are monkeypatched so the same test runs on Windows
too (the shell-script fixtures in `llama_acquire_test.py` are POSIX-only).
"""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import httpx
import pytest

from outfall.core.runners import llama_release as lr
from outfall.core.runners.llama_release import Device, DeviceCheck, Smoke, Target

PINNED = lr.PINNED_BUILD
CUDA_ASSET = f"llama-{PINNED}-bin-ubuntu-cuda-12.8-x64.tar.gz"
COMPANION_ASSET = f"cudart-llama-{PINNED}-bin-ubuntu-cuda-12.8-x64.tar.gz"
GPU_TARGET = Target(os="linux", arch="x64", simd="avx2", gpu=True, gpu_name="Test GPU")
CPU_TARGET = Target(os="linux", arch="x64", simd="avx2", gpu=False)


def _tarball_bytes(members: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, content in members.items():
            data = content.encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _cache_cpu_tree(root) -> tuple:
    tree = root / "llama.cpp" / PINNED / f"llama-{PINNED}"
    tree.mkdir(parents=True, exist_ok=True)
    server = tree / "llama-server"
    server.write_text("cpu", encoding="utf-8")
    return tree, server


def _cache_cuda_tree(root) -> tuple:
    tree = root / "llama.cpp" / PINNED / f"llama-{PINNED}"
    tree.mkdir(parents=True, exist_ok=True)
    server = tree / "llama-server"
    server.write_text("cuda", encoding="utf-8")
    (tree / "libggml-cuda.so").write_text("", encoding="utf-8")
    return tree, server


def _patch_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_smoke(binary: str, *, timeout: float = 20.0) -> Smoke:
        return Smoke(ok=True, reason="version: test")

    async def fake_probe(binary: str, accelerator: str, *, timeout: float = 60.0) -> DeviceCheck:
        assert accelerator == "cuda"
        device = Device(backend="cuda", label="CUDA0: Test GPU (8192 MiB)")
        return DeviceCheck(ok=True, reason=device.label, devices=(device,), probed=True)

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [])
    monkeypatch.setattr(lr, "smoke_test", fake_smoke)
    monkeypatch.setattr(lr, "probe_accelerator", fake_probe)


def _release_handler(*, fail_download: bool = False):
    build_bytes = _tarball_bytes({f"llama-{PINNED}/llama-server": "cuda"})

    def handler(request: httpx.Request) -> httpx.Response:
        if "api.github.com" in request.url.host:
            return httpx.Response(
                200,
                json={"assets": [{"name": CUDA_ASSET}, {"name": COMPANION_ASSET}]},
            )
        if request.url.path.endswith(CUDA_ASSET):
            if fail_download:
                return httpx.Response(500, text="download failed")
            return httpx.Response(200, content=build_bytes)
        return httpx.Response(404)

    return handler


@pytest.mark.parametrize(
    ("target", "cached_accel", "accelerator", "expected"),
    [
        (GPU_TARGET, None, None, True),
        (CPU_TARGET, None, None, False),
        (GPU_TARGET, "cuda", None, False),
        (GPU_TARGET, "vulkan", None, False),
        (GPU_TARGET, None, "cpu", False),
        (GPU_TARGET, None, "cuda", False),
    ],
)
def test_cached_cpu_runtime_upgrade_policy(
    target: Target, cached_accel: str | None, accelerator: str | None, expected: bool
) -> None:
    assert lr.cached_cpu_runtime_wants_upgrade(target, cached_accel, accelerator) is expected


async def test_a_cached_cpu_runtime_on_a_gpu_host_is_upgraded(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_gates(monkeypatch)
    root = tmp_path / "runtime"
    _, server = _cache_cpu_tree(root)
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return _release_handler()(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(GPU_TARGET, http=http, root=str(root), env={"PATH": ""}, hints=())

    assert result.ok, result.reason
    assert result.source == "downloaded"
    assert result.accelerator == "cuda"
    assert result.accelerator_verified is True
    assert result.binary == str(server)
    assert server.read_text(encoding="utf-8") == "cuda"
    assert any(CUDA_ASSET in url for url in seen)
    assert any("cached CPU-only" in line for line in result.tried)


async def test_cached_cpu_runtime_is_the_fallback_when_the_gpu_build_is_unavailable(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_gates(monkeypatch)
    root = tmp_path / "runtime"
    _, server = _cache_cpu_tree(root)

    handler = _release_handler(fail_download=True)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(GPU_TARGET, http=http, root=str(root), env={"PATH": ""}, hints=())

    assert result.ok, result.reason
    assert result.source == "cached"
    assert result.accelerator is None
    assert result.binary == str(server)
    assert any("cached CPU-only" in line for line in result.tried)
    assert any("accelerated build unavailable" in line for line in result.tried)


async def test_an_explicit_cpu_choice_keeps_the_cached_cpu_runtime(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_gates(monkeypatch)
    root = tmp_path / "runtime"
    _, server = _cache_cpu_tree(root)

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"the network was touched: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(
            GPU_TARGET,
            http=http,
            root=str(root),
            env={"PATH": ""},
            hints=(),
            accelerator="cpu",
        )

    assert result.ok
    assert result.source == "cached"
    assert result.binary == str(server)
    assert result.accelerator == "cpu"


async def test_allow_download_false_keeps_a_cached_cpu_runtime_without_the_network(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_gates(monkeypatch)
    root = tmp_path / "runtime"
    _, server = _cache_cpu_tree(root)

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"the network was touched: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(
            GPU_TARGET,
            http=http,
            root=str(root),
            env={"PATH": ""},
            hints=(),
            allow_download=False,
        )

    assert result.ok
    assert result.source == "cached"
    assert result.binary == str(server)


async def test_a_cached_cuda_runtime_on_a_gpu_host_is_reused_without_the_network(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_gates(monkeypatch)
    root = tmp_path / "runtime"
    _, server = _cache_cuda_tree(root)

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"the network was touched: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(GPU_TARGET, http=http, root=str(root), env={"PATH": ""}, hints=())

    assert result.ok
    assert result.source == "cached"
    assert result.accelerator == "cuda"
    assert result.accelerator_verified is True
    assert result.binary == str(server)


# ---------------------------------------------------------------------------
# multi-backend acquisition (ADR-012) + P2-9 explicit accelerator honesty
# ---------------------------------------------------------------------------

VULKAN_ASSET = f"llama-{PINNED}-bin-ubuntu-vulkan-x64.tar.gz"
CPU_ASSET = f"llama-{PINNED}-bin-ubuntu-x64.tar.gz"
VULKAN_TARGET = Target(
    os="linux", arch="x64", simd="avx2", gpu=True, gpu_name="AMD Radeon", gpu_backend="vulkan"
)


async def test_a_cached_cpu_runtime_on_a_vulkan_host_is_upgraded_to_vulkan(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "runtime"
    _, server = _cache_cpu_tree(root)
    seen_accels: list[str] = []

    async def fake_smoke(binary: str, *, timeout: float = 20.0) -> Smoke:
        return Smoke(ok=True, reason="version: test")

    async def fake_probe(binary: str, accelerator: str, *, timeout: float = 60.0) -> DeviceCheck:
        seen_accels.append(accelerator)
        device = Device(backend=accelerator, label=f"{accelerator.upper()}0: Test GPU")
        return DeviceCheck(ok=True, reason=device.label, devices=(device,), probed=True)

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [])
    monkeypatch.setattr(lr, "smoke_test", fake_smoke)
    monkeypatch.setattr(lr, "probe_accelerator", fake_probe)

    build_bytes = _tarball_bytes({f"llama-{PINNED}/llama-server": "vulkan"})
    assets = [{"name": CUDA_ASSET}, {"name": VULKAN_ASSET}, {"name": CPU_ASSET}]

    def handler(request: httpx.Request) -> httpx.Response:
        if "api.github.com" in request.url.host:
            return httpx.Response(200, json={"assets": assets})
        if request.url.path.endswith(VULKAN_ASSET):
            return httpx.Response(200, content=build_bytes)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(VULKAN_TARGET, http=http, root=str(root), env={"PATH": ""}, hints=())

    assert result.ok, result.reason
    assert result.source == "downloaded"
    assert result.accelerator == "vulkan"
    assert result.accelerator_verified is True
    assert seen_accels == ["vulkan"]
    assert server.read_text(encoding="utf-8") == "vulkan"
    assert any("cached CPU-only" in line for line in result.tried)


async def test_a_vulkan_host_keeps_the_cached_cpu_runtime_when_vulkan_is_unavailable(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "runtime"
    _, server = _cache_cpu_tree(root)

    async def fake_smoke(binary: str, *, timeout: float = 20.0) -> Smoke:
        return Smoke(ok=True, reason="version: test")

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [])
    monkeypatch.setattr(lr, "smoke_test", fake_smoke)
    monkeypatch.setattr(lr, "probe_accelerator", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no probe")))

    def handler(request: httpx.Request) -> httpx.Response:
        if "api.github.com" in request.url.host:
            return httpx.Response(200, json={"assets": [{"name": VULKAN_ASSET}]})
        return httpx.Response(500, text="download failed")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(VULKAN_TARGET, http=http, root=str(root), env={"PATH": ""}, hints=())

    assert result.ok, result.reason
    assert result.source == "cached"
    assert result.accelerator is None
    assert result.binary == str(server)
    assert any("accelerated build unavailable" in line for line in result.tried)


async def test_an_explicit_cpu_choice_never_labels_a_cached_cuda_tree_as_cpu(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2-9: explicit accelerator=cpu must not adopt a cached CUDA tree."""
    _patch_gates(monkeypatch)
    root = tmp_path / "runtime"
    _, server = _cache_cuda_tree(root)

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"the network was touched: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(
            GPU_TARGET,
            http=http,
            root=str(root),
            env={"PATH": ""},
            hints=(),
            accelerator="cpu",
            allow_download=False,
        )

    assert result.ok is False
    assert result.accelerator is None
    assert result.binary is None
    assert any("not the requested cpu" in line for line in result.tried)


async def test_an_explicit_cpu_choice_downloads_the_cpu_build_over_a_cached_cuda_tree(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "runtime"
    _, server = _cache_cuda_tree(root)
    build_bytes = _tarball_bytes({f"llama-{PINNED}/llama-server": "cpu"})

    async def fake_smoke(binary: str, *, timeout: float = 20.0) -> Smoke:
        return Smoke(ok=True, reason="version: test")

    async def fake_probe(binary: str, accelerator: str, *, timeout: float = 60.0) -> DeviceCheck:
        raise AssertionError("a CPU build has nothing to prove")

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [])
    monkeypatch.setattr(lr, "smoke_test", fake_smoke)
    monkeypatch.setattr(lr, "probe_accelerator", fake_probe)

    def handler(request: httpx.Request) -> httpx.Response:
        if "api.github.com" in request.url.host:
            return httpx.Response(
                200, json={"assets": [{"name": CUDA_ASSET}, {"name": CPU_ASSET}]}
            )
        if request.url.path.endswith(CPU_ASSET):
            return httpx.Response(200, content=build_bytes)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(
            GPU_TARGET,
            http=http,
            root=str(root),
            env={"PATH": ""},
            hints=(),
            accelerator="cpu",
        )

    assert result.ok, result.reason
    assert result.accelerator == "cpu"
    assert server.read_text(encoding="utf-8") == "cpu"
    assert any("not the requested cpu" in line for line in result.tried)


# ---------------------------------------------------------------------------
# Q2-5: explicit accelerator honesty (system binaries, Apple CPU mode)
# ---------------------------------------------------------------------------

MAC_ASSET = f"llama-{PINNED}-bin-macos-arm64.tar.gz"
MAC_TARGET = Target(os="macos", arch="arm64", simd=None, gpu=False)


def _system_script(directory, body: str):
    directory.mkdir(parents=True, exist_ok=True)
    binary = directory / "llama-server"
    binary.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    binary.chmod(0o755)
    return binary


async def test_explicit_cpu_rejects_a_system_cuda_build_and_records_it(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = _system_script(tmp_path / "bin", 'echo "version: 11724"')
    (tmp_path / "bin" / "libggml-cuda.so").write_text("", encoding="utf-8")

    async def no_network(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"the network was touched: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(no_network)) as http:
        result = await lr.acquire(
            GPU_TARGET,
            http=http,
            root=str(tmp_path / "rt"),
            env={"PATH": "", "OUTFALL_LLAMACPP_BIN": str(binary)},
            hints=(),
            accelerator="cpu",
            allow_download=False,
        )
    assert result.ok is False
    assert any("not the requested cpu" in line for line in result.tried)
    assert binary.read_text(encoding="utf-8").startswith("#!/bin/sh")


async def test_explicit_gpu_requires_a_matching_system_build(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cpu_binary = _system_script(tmp_path / "bin", 'echo "version: 11724"')
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(404))) as http:
        rejected = await lr.acquire(
            GPU_TARGET,
            http=http,
            root=str(tmp_path / "rt"),
            env={"PATH": "", "OUTFALL_LLAMACPP_BIN": str(cpu_binary)},
            hints=(),
            accelerator="cuda",
            allow_download=False,
        )
    assert rejected.ok is False
    assert any("not the requested cuda" in line for line in rejected.tried)

    cuda_binary = _system_script(
        tmp_path / "cuda",
        'case "$1" in\n'
        '  --version) echo "version: 11724" ;;\n'
        '  --list-devices) echo "Available devices:"; echo "  CUDA0: Test GPU" ;;\n'
        "esac",
    )
    (tmp_path / "cuda" / "libggml-cuda.so").write_text("", encoding="utf-8")
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(404))) as http:
        accepted = await lr.acquire(
            GPU_TARGET,
            http=http,
            root=str(tmp_path / "rt"),
            env={"PATH": "", "OUTFALL_LLAMACPP_BIN": str(cuda_binary)},
            hints=(),
            accelerator="cuda",
            allow_download=False,
        )
    assert accepted.ok, accepted.reason
    assert accepted.accelerator == "cuda"
    assert accepted.accelerator_verified is True


def test_explicit_cpu_on_apple_chooses_the_metal_build_honestly() -> None:
    choice = lr.choose_asset([MAC_ASSET], MAC_TARGET, accelerator="cpu")
    assert choice is not None
    assert choice.name == MAC_ASSET
    assert choice.accelerator == "metal"
    assert choice.requested_accelerator == "cpu"
    assert choice.note is not None and "CPU mode" in choice.note


async def test_explicit_cpu_on_apple_acquires_the_metal_build_in_cpu_mode(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_smoke(binary: str, *, timeout: float = 20.0) -> Smoke:
        return Smoke(ok=True, reason="version: ok")

    async def no_probe(binary: str, accelerator: str, *, timeout: float = 60.0) -> DeviceCheck:
        raise AssertionError("CPU mode must not demand a device proof")

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [])
    monkeypatch.setattr(lr, "smoke_test", fake_smoke)
    monkeypatch.setattr(lr, "probe_accelerator", no_probe)

    build_bytes = _tarball_bytes({f"llama-{PINNED}/llama-server": "mac"})

    def handler(request: httpx.Request) -> httpx.Response:
        if "api.github.com" in request.url.host:
            return httpx.Response(200, json={"assets": [{"name": MAC_ASSET}]})
        if request.url.path.endswith(MAC_ASSET):
            return httpx.Response(200, content=build_bytes)
        return httpx.Response(404)

    root = tmp_path / "rt"
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(
            MAC_TARGET,
            http=http,
            root=str(root),
            env={"PATH": ""},
            hints=(),
            accelerator="cpu",
        )

    assert result.ok, result.reason
    assert result.accelerator == "metal"
    assert result.requested_accelerator == "cpu"
    assert result.accelerator_verified is False
    assert result.binary is not None and Path(result.binary).is_file()
    assert "CPU mode" in (result.reason or "")
    assert any("CPU mode" in line for line in result.tried)


async def test_explicit_cpu_on_apple_adopts_a_cached_metal_tree_without_relabelling(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_gates(monkeypatch)
    root = tmp_path / "runtime"
    tree = root / "llama.cpp" / PINNED / f"llama-{PINNED}"
    tree.mkdir(parents=True, exist_ok=True)
    server = tree / "llama-server"
    server.write_text("metal", encoding="utf-8")
    (tree / "libggml-metal.dylib").write_text("", encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"the network was touched: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(
            MAC_TARGET,
            http=http,
            root=str(root),
            env={"PATH": ""},
            hints=(),
            accelerator="cpu",
        )
    assert result.ok, result.reason
    assert result.source == "cached"
    assert result.accelerator == "metal"
    assert result.requested_accelerator == "cpu"
    assert result.accelerator_verified is False
    assert result.binary == str(server)


@pytest.mark.parametrize("fail_stage", ["smoke", "proof"])
async def test_a_failed_accelerated_build_leaves_the_cache_and_no_staging_behind(
    tmp_path, monkeypatch: pytest.MonkeyPatch, fail_stage: str
) -> None:
    root = tmp_path / "runtime"
    tree, server = _cache_cpu_tree(root)
    (tree / "libggml-cpu.so").write_text("", encoding="utf-8")

    async def fake_smoke(binary: str, *, timeout: float = 20.0) -> Smoke:
        content = Path(binary).read_text(encoding="utf-8")
        if content == "cuda" and fail_stage == "smoke":
            return Smoke(ok=False, reason="SIGILL")
        return Smoke(ok=True, reason="version: ok")

    async def fake_probe(binary: str, accelerator: str, *, timeout: float = 60.0) -> DeviceCheck:
        return DeviceCheck(ok=False, reason="no CUDA device", devices=(), probed=True)

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [])
    monkeypatch.setattr(lr, "smoke_test", fake_smoke)
    monkeypatch.setattr(lr, "probe_accelerator", fake_probe)

    build_bytes = _tarball_bytes({f"llama-{PINNED}/llama-server": "cuda"})

    def handler(request: httpx.Request) -> httpx.Response:
        if "api.github.com" in request.url.host:
            return httpx.Response(200, json={"assets": [{"name": CUDA_ASSET}]})
        return httpx.Response(200, content=build_bytes)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(GPU_TARGET, http=http, root=str(root), env={"PATH": ""}, hints=())

    assert result.ok is True
    assert result.source == "cached"
    assert result.accelerator is None
    assert result.binary == str(server)
    assert server.read_text(encoding="utf-8") == "cpu"
    staging = [p for p in (root / "llama.cpp").iterdir() if p.name.startswith(".")]
    assert staging == [], f"staging directories left behind: {staging}"
    assert any("accelerated build unavailable" in line for line in result.tried)


async def test_a_failed_accelerated_build_without_a_cache_fails_with_reasons(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "runtime"

    async def fake_smoke(binary: str, *, timeout: float = 20.0) -> Smoke:
        return Smoke(ok=False, reason="SIGILL")

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [])
    monkeypatch.setattr(lr, "smoke_test", fake_smoke)
    monkeypatch.setattr(lr, "probe_accelerator", lambda *a, **k: None)

    build_bytes = _tarball_bytes({f"llama-{PINNED}/llama-server": "cuda"})

    def handler(request: httpx.Request) -> httpx.Response:
        if "api.github.com" in request.url.host:
            return httpx.Response(200, json={"assets": [{"name": CUDA_ASSET}]})
        return httpx.Response(200, content=build_bytes)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(GPU_TARGET, http=http, root=str(root), env={"PATH": ""}, hints=())

    assert result.ok is False
    assert result.binary is None
    assert result.reason is not None and "does not run here" in result.reason
    assert any("SIGILL" in line for line in result.tried)
    assert not (root / "llama.cpp" / PINNED / f"llama-{PINNED}" / "llama-server").exists()
    staging = [p for p in (root / "llama.cpp").iterdir() if p.name.startswith(".")]
    assert staging == [], f"staging directories left behind: {staging}"


@pytest.mark.parametrize("accelerated", ["cuda", "vulkan"])
async def test_a_gpu_build_that_fails_device_proof_falls_back_to_the_cpu_asset(
    tmp_path, monkeypatch: pytest.MonkeyPatch, accelerated: str
) -> None:
    """A false-positive/virtual GPU (or missing driver) must not fail first-run setup."""
    root = tmp_path / "runtime"
    if accelerated == "cuda":
        target = GPU_TARGET
        accelerated_asset = CUDA_ASSET
    else:
        target = VULKAN_TARGET
        accelerated_asset = VULKAN_ASSET
    accel_bytes = _tarball_bytes({f"llama-{PINNED}/llama-server": accelerated})
    cpu_bytes = _tarball_bytes({f"llama-{PINNED}/llama-server": "cpu"})
    seen: list[str] = []

    async def fake_smoke(binary: str, *, timeout: float = 20.0) -> Smoke:
        return Smoke(ok=True, reason="version: test")

    async def fake_probe(binary: str, accelerator: str, *, timeout: float = 60.0) -> DeviceCheck:
        return DeviceCheck(
            ok=False,
            reason=f"no {accelerator.upper()} device",
            devices=(),
            probed=True,
        )

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [])
    monkeypatch.setattr(lr, "smoke_test", fake_smoke)
    monkeypatch.setattr(lr, "probe_accelerator", fake_probe)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if "api.github.com" in request.url.host:
            return httpx.Response(
                200,
                json={"assets": [{"name": accelerated_asset}, {"name": CPU_ASSET}]},
            )
        if request.url.path.endswith(CPU_ASSET):
            return httpx.Response(200, content=cpu_bytes)
        if request.url.path.endswith(accelerated_asset):
            return httpx.Response(200, content=accel_bytes)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(target, http=http, root=str(root), env={"PATH": ""}, hints=())

    assert result.ok, result.reason
    assert result.source == "downloaded"
    assert result.accelerator == "cpu"
    assert result.binary is not None
    assert Path(result.binary).read_text(encoding="utf-8") == "cpu"
    assert any(accelerated_asset in url for url in seen)
    assert any(CPU_ASSET in url for url in seen)
    assert any("failed device proof" in line for line in result.tried)
    assert any("falling back to the CPU build" in line for line in result.tried)
    assert result.reason is not None and "failed device proof" in result.reason
    staging = [p for p in (root / "llama.cpp").iterdir() if p.name.startswith(".")]
    assert staging == [], f"staging directories left behind: {staging}"


async def test_an_explicit_gpu_accelerator_never_falls_back_to_cpu(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit accelerator=... stays strict: no silent CPU substitution."""
    root = tmp_path / "runtime"
    accel_bytes = _tarball_bytes({f"llama-{PINNED}/llama-server": "cuda"})
    cpu_bytes = _tarball_bytes({f"llama-{PINNED}/llama-server": "cpu"})
    seen: list[str] = []

    async def fake_smoke(binary: str, *, timeout: float = 20.0) -> Smoke:
        return Smoke(ok=True, reason="version: test")

    async def fake_probe(binary: str, accelerator: str, *, timeout: float = 60.0) -> DeviceCheck:
        return DeviceCheck(
            ok=False,
            reason="no CUDA device",
            devices=(),
            probed=True,
        )

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [])
    monkeypatch.setattr(lr, "smoke_test", fake_smoke)
    monkeypatch.setattr(lr, "probe_accelerator", fake_probe)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if "api.github.com" in request.url.host:
            return httpx.Response(
                200,
                json={"assets": [{"name": CUDA_ASSET}, {"name": CPU_ASSET}]},
            )
        if request.url.path.endswith(CPU_ASSET):
            return httpx.Response(200, content=cpu_bytes)
        if request.url.path.endswith(CUDA_ASSET):
            return httpx.Response(200, content=accel_bytes)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(
            GPU_TARGET,
            http=http,
            root=str(root),
            env={"PATH": ""},
            hints=(),
            accelerator="cuda",
        )

    assert result.ok is False
    assert result.binary is None
    assert result.reason is not None and "no CUDA device" in result.reason
    assert not any(CPU_ASSET in url for url in seen)
    assert not (root / "llama.cpp" / PINNED / f"llama-{PINNED}" / "llama-server").exists()
