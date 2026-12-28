"""QA round 2 (ADR-012 hardware/engine wave) — regression tests for P1 findings.

Each test fails on the current working tree and documents an open P1:

1. Device-use proof: `check_devices()` returns `probed=False` when
   `--list-devices` ran and reported no matching device. `RunnerManager.
   _gpu_in_use()` only trusts a check when `probed` is true, so the decisive
   "this is a CPU-only runtime" answer is discarded and `_device_warning()`
   returns None — a silent CPU launch on a GPU host (ADR-012 D says never).
2. Hardware probe false positives: a software Vulkan device (`llvmpipe`) is
   reported as a GPU, virtual WMI display adapters are reported as GPUs, and
   the Linux sysfs Vulkan fallback claims `vulkan` for an NVIDIA PCI vendor
   even with no NVIDIA driver (the CUDA path would have found a driver).
3. Runtime acquisition fallback: when a cached CPU runtime is upgraded on a GPU
   host and the downloaded accelerated build extracts over it but then fails
   smoke or device proof, `acquire()` returns `ok=True`, `source="cached"`
   pointing at the overwritten (failed) binary instead of the cached CPU build.
   The working CPU fallback is destroyed and the failed candidate is adopted.
"""

from __future__ import annotations

import io
import tarfile
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from outfall.core.runners import hardware
from outfall.core.runners import llama_release as lr
from outfall.core.runners import manager as manager_mod
from outfall.core.runners.hardware import HardwareProbe
from outfall.core.runners.llama_release import (
    Device,
    DeviceCheck,
    Smoke,
    Target,
    check_devices,
)
from outfall.core.runners.manager import RunnerManager

# ---------------------------------------------------------------------------
# 1. P1: the `--list-devices` negative proof must reach `deviceWarning`
# ---------------------------------------------------------------------------


async def test_a_negative_list_devices_proof_surfaces_a_device_warning(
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

    async def fake_probe_accelerator(binary: str, accelerator: str, *, timeout: float = 60.0) -> DeviceCheck:
        # The real pure verdict for a binary whose --list-devices says (none).
        return check_devices("cuda", [], output="Available devices:\n  (none)\n")

    monkeypatch.setattr(manager_mod, "httpx", SimpleNamespace(AsyncClient=_NoProps))
    monkeypatch.setattr(lr, "probe_accelerator", fake_probe_accelerator)

    manager = RunnerManager(_Router())  # type: ignore[arg-type]
    manager.llamacpp = _FakeLlama()  # type: ignore[assignment]
    hw = HardwareProbe(
        gpu=True,
        gpu_name="Quadro M4000",
        gpu_memory_gb=8.0,
        gpu_backend="cuda",
        cuda_available=True,
    )
    try:
        warning = await manager._device_warning(hw, SimpleNamespace(n_gpu_layers=-1), 8899)
    finally:
        await manager.aclose()

    assert warning is not None, (
        "a CPU-only runtime proved by `--list-devices` produced no deviceWarning "
        "(silent CPU launch on a GPU host)"
    )
    assert "CPU" in warning and "outfall init" in warning


# ---------------------------------------------------------------------------
# 2. P1: hardware probe must not invent a GPU from software/virtual devices
# ---------------------------------------------------------------------------


def test_llvmpipe_only_is_not_a_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    software = (
        "Devices:\n"
        "GPU0:\n"
        "\tdeviceName = llvmpipe (LLVM 19.1.7, 256 bits)\n"
        "\tsize = 1024 MiB\n"
    )
    parsed = hardware._parse_vulkaninfo(software)
    assert parsed is None, f"software Vulkan renderer reported as a GPU: {parsed}"

    # And through the full probe: no GPU / CPU fallback.
    monkeypatch.setattr(hardware.platform, "system", lambda: "Linux")
    monkeypatch.setattr(hardware.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(hardware, "_mem_gb", lambda: 16.0)
    monkeypatch.setattr(hardware, "_cpu_cores", lambda: 8)
    monkeypatch.setattr(hardware, "_sysfs_drm_devices", lambda: [])
    monkeypatch.setattr(hardware, "_path_exists", lambda path: False)
    monkeypatch.setattr(hardware, "_read_text", lambda path: None)
    monkeypatch.setattr(hardware, "_nvidia_smi_info", lambda: None)
    monkeypatch.setattr(hardware, "_nvidia_fallback_info", lambda: None)
    monkeypatch.setattr(hardware, "_vulkaninfo_info", lambda: hardware._parse_vulkaninfo(software))
    monkeypatch.setattr(hardware, "_wmi_video_info", lambda: None)
    hw = hardware.probe()
    assert hw.gpu is False and hw.gpu_backend is None


def test_a_real_gpu_is_still_detected_next_to_llvmpipe() -> None:
    output = (
        "Devices:\n"
        "GPU0:\n"
        "\tdeviceName = llvmpipe (LLVM 19.1.7, 256 bits)\n"
        "GPU1:\n"
        "\tdeviceName = AMD Radeon RX 6600 (RADV NAVI23)\n"
        "\tsize = 8192 MiB\n"
    )
    parsed = hardware._parse_vulkaninfo(output)
    assert parsed is not None
    assert parsed["name"].startswith("AMD Radeon")
    assert parsed["count"] == 1


def test_virtual_wmi_adapters_are_not_gpus() -> None:
    for payload in (
        '[{"Name":"VMware SVGA 3D","AdapterRAM":268435456}]',
        '[{"Name":"Parsec Virtual Display Adapter","AdapterRAM":0}]',
        '[{"Name":"Microsoft Basic Display Adapter","AdapterRAM":0}]',
    ):
        assert hardware._parse_wmi_video(payload) is None, payload


def test_sysfs_vulkan_fallback_does_not_claim_nvidia_without_a_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hardware.platform, "system", lambda: "Linux")
    monkeypatch.setattr(hardware, "_sysfs_drm_devices", lambda: ["/sys/class/drm/card0/device"])
    files = {
        "/sys/class/drm/card0/device/vendor": "0x10de\n",
        "/sys/class/drm/card0/device/mem_info_vram_total": str(8 * 1024**3),
    }
    monkeypatch.setattr(hardware, "_read_text", lambda path: files.get(path))
    assert hardware._sysfs_vulkan_info() is None, (
        "NVIDIA PCI vendor with no loaded driver was reported as a Vulkan GPU"
    )


# ---------------------------------------------------------------------------
# 3. P1: a failed accelerated build must not destroy or masquerade as the
#    cached CPU fallback
# ---------------------------------------------------------------------------

PINNED = lr.PINNED_BUILD
CUDA_ASSET = f"llama-{PINNED}-bin-ubuntu-cuda-12.8-x64.tar.gz"
GPU_TARGET = Target(os="linux", arch="x64", simd="avx2", gpu=True, gpu_name="Test GPU")


def _tarball_bytes(content: str) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        data = content.encode("utf-8")
        info = tarfile.TarInfo(f"llama-{PINNED}/llama-server")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _cached_cpu_tree(root: Path) -> Path:
    tree = root / "llama.cpp" / PINNED / f"llama-{PINNED}"
    tree.mkdir(parents=True, exist_ok=True)
    server = tree / "llama-server"
    server.write_text("cpu", encoding="utf-8")
    return server


@pytest.mark.parametrize("fail_stage", ["smoke", "proof"])
async def test_failed_accelerated_build_preserves_the_cached_cpu_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_stage: str
) -> None:
    root = tmp_path / "runtime"
    server = _cached_cpu_tree(root)

    async def fake_smoke(binary: str, *, timeout: float = 20.0) -> Smoke:
        content = Path(binary).read_text(encoding="utf-8")
        if content == "cuda" and fail_stage == "smoke":
            return Smoke(ok=False, reason="SIGILL")
        return Smoke(ok=True, reason="version: ok")

    async def fake_probe(binary: str, accelerator: str, *, timeout: float = 60.0) -> DeviceCheck:
        if fail_stage == "proof":
            return DeviceCheck(ok=False, reason="no CUDA device", devices=(), probed=True)
        device = Device(backend="cuda", label="CUDA0: Test GPU")
        return DeviceCheck(ok=True, reason=device.label, devices=(device,), probed=True)

    def handler(request: httpx.Request) -> httpx.Response:
        if "api.github.com" in request.url.host:
            return httpx.Response(200, json={"assets": [{"name": CUDA_ASSET}]})
        return httpx.Response(200, content=_tarball_bytes("cuda"))

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [])
    monkeypatch.setattr(lr, "smoke_test", fake_smoke)
    monkeypatch.setattr(lr, "probe_accelerator", fake_probe)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(
            GPU_TARGET, http=http, root=str(root), env={"PATH": ""}, hints=()
        )

    assert result.ok is True, "the proved CPU cache should be returned as the fallback"
    assert result.source == "cached"
    assert result.binary == str(server)
    assert server.read_text(encoding="utf-8") == "cpu", (
        f"the cached CPU runtime was overwritten by the failed accelerated build ({fail_stage} failure)"
    )
