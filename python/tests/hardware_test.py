"""Hermetic multi-vendor hardware probe tests (ADR-012 HW-1).

Every subprocess and sysfs/proc read goes through an injectable helper in
`outfall.core.runners.hardware`, so these tests describe machines they are not
running on — no GPU, no network, no dependence on the test host.
"""

from __future__ import annotations

import asyncio
import json
import platform
import shutil
import sys

import pytest

from outfall.core.runners import hardware
from outfall.core.runners.hardware import (
    HardwareProbe,
    default_cpu_threads,
    default_n_gpu_layers,
    probe,
    probe_async,
)

CPUINFO = """processor\t: 0
physical id\t: 0
core id\t\t: 0
model name\t: Test Ryzen 9
cpu cores\t: 4
flags\t\t: fpu vme avx avx2 fma

processor\t: 1
physical id\t: 0
core id\t\t: 1
model name\t: Test Ryzen 9
cpu cores\t: 4
flags\t\t: fpu vme avx avx2 fma

processor\t: 2
physical id\t: 1
core id\t\t: 0
model name\t: Test Ryzen 9
cpu cores\t: 4
flags\t\t: fpu vme avx avx2 fma
"""


def _hermetic(
    monkeypatch: pytest.MonkeyPatch,
    *,
    system: str = "Linux",
    machine: str = "x86_64",
    mem_gb: float = 16.0,
    cpu_cores: int = 12,
    cpuinfo: str | None = CPUINFO,
) -> dict[str, list]:
    """Install empty detection seams; return a dict of recorded command calls."""
    calls: dict[str, list] = {"cmd": []}
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setattr(hardware, "_mem_gb", lambda: mem_gb)
    monkeypatch.setattr(hardware, "_cpu_cores", lambda: cpu_cores)
    monkeypatch.setattr(hardware, "_sysfs_drm_devices", lambda: [])
    monkeypatch.setattr(hardware, "_path_exists", lambda path: False)

    def read_text(path: str) -> str | None:
        if path == "/proc/cpuinfo":
            return cpuinfo
        return None

    monkeypatch.setattr(hardware, "_read_text", read_text)

    def run_cmd(cmd: list[str], *, timeout: float = 5.0) -> str | None:
        calls["cmd"].append(list(cmd))
        return None

    monkeypatch.setattr(hardware, "_run_cmd", run_cmd)
    return calls


def _patch_which(monkeypatch: pytest.MonkeyPatch, found: dict[str, str]) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: found.get(name))


# ---------------------------------------------------------------------------
# NVIDIA / CUDA
# ---------------------------------------------------------------------------


def test_nvidia_smi_reports_name_total_and_free(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _hermetic(monkeypatch)
    _patch_which(monkeypatch, {"nvidia-smi": "/usr/bin/nvidia-smi"})

    def run_cmd(cmd: list[str], *, timeout: float = 5.0) -> str | None:
        calls["cmd"].append(list(cmd))
        return "NVIDIA GeForce RTX 4090, 24215, 21000\n"

    monkeypatch.setattr(hardware, "_run_cmd", run_cmd)
    hw = probe()
    assert hw.gpu and hw.gpu_backend == "cuda"
    assert hw.gpu_name == "NVIDIA GeForce RTX 4090"
    assert hw.gpu_memory_gb == pytest.approx(24215 / 1024)
    assert hw.gpu_free_memory_gb == pytest.approx(21000 / 1024)
    assert hw.gpu_count == 1
    assert hw.cuda_available is True
    assert hw.vulkan is False and hw.metal is False
    assert "memory.free" in calls["cmd"][0][1]


def test_multiple_gpus_pick_the_largest_free_and_count_them(monkeypatch: pytest.MonkeyPatch) -> None:
    _hermetic(monkeypatch)
    _patch_which(monkeypatch, {"nvidia-smi": "/usr/bin/nvidia-smi"})
    monkeypatch.setattr(
        hardware,
        "_run_cmd",
        lambda cmd, timeout=5.0: "GPU A, 8192, 1000\nGPU B, 8192, 6000\n",
    )
    hw = probe()
    assert hw.gpu_name == "GPU B"
    assert hw.gpu_count == 2
    assert hw.gpu_free_memory_gb == pytest.approx(6000 / 1024)


def test_windows_nvsmi_path_is_used_when_not_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _hermetic(monkeypatch, system="Windows", machine="AMD64")
    _patch_which(monkeypatch, {})
    win = r"C:\Windows\System32\nvidia-smi.exe"
    monkeypatch.setattr(hardware, "_path_exists", lambda path: path == win)

    def run_cmd(cmd: list[str], *, timeout: float = 5.0) -> str | None:
        calls["cmd"].append(list(cmd))
        if cmd[0] == win:
            return "NVIDIA RTX A2000, 6144, 5800\n"
        return None

    monkeypatch.setattr(hardware, "_run_cmd", run_cmd)
    hw = probe()
    assert hw.gpu and hw.gpu_backend == "cuda"
    assert hw.gpu_name == "NVIDIA RTX A2000"
    assert calls["cmd"] and calls["cmd"][0][0] == win


def test_nvidia_driver_proc_fallback_without_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    _hermetic(monkeypatch)
    _patch_which(monkeypatch, {})
    monkeypatch.setattr(hardware, "_path_exists", lambda path: path == "/dev/nvidia0")

    def read_text(path: str) -> str | None:
        if path == "/proc/cpuinfo":
            return CPUINFO
        if path == "/proc/driver/nvidia/version":
            return "NVRM version: NVIDIA UNIX x86_64 Kernel Module 550.54\n"
        return None

    monkeypatch.setattr(hardware, "_read_text", read_text)
    hw = probe()
    assert hw.gpu and hw.gpu_backend == "cuda" and hw.cuda_available
    assert hw.gpu_memory_gb == 0.0 and hw.gpu_free_memory_gb == 0.0
    assert hw.gpu_count == 1


def test_nvidia_nan_and_negative_values_are_sanitized(monkeypatch: pytest.MonkeyPatch) -> None:
    _hermetic(monkeypatch)
    _patch_which(monkeypatch, {"nvidia-smi": "/usr/bin/nvidia-smi"})
    monkeypatch.setattr(
        hardware,
        "_run_cmd",
        lambda cmd, timeout=5.0: "GPU A, 8192, inf\nGPU B, nan, -500\n",
    )
    hw = probe()
    assert hw.gpu is True
    assert hw.gpu_memory_gb == pytest.approx(8.0)  # GPU A chosen, free sanitized to 0
    assert hw.gpu_free_memory_gb == 0.0
    data = hw.to_dict()
    assert data["gpuMemoryGb"] == 8.0
    assert data["gpuFreeMemoryGb"] == 0.0


# ---------------------------------------------------------------------------
# Apple Metal
# ---------------------------------------------------------------------------


def test_apple_silicon_is_detected_as_metal_with_unified_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _hermetic(monkeypatch, system="Darwin", machine="arm64", mem_gb=16.0, cpuinfo=None)
    _patch_which(monkeypatch, {})
    hw = probe()
    assert hw.gpu and hw.gpu_backend == "metal"
    assert hw.metal is True and hw.vulkan is False and hw.cuda_available is False
    assert hw.gpu_memory_gb == 16.0
    assert hw.gpu_free_memory_gb == pytest.approx(12.0)
    assert hw.gpu_count == 1
    assert default_n_gpu_layers(hw) == -1


def test_intel_mac_is_not_metal(monkeypatch: pytest.MonkeyPatch) -> None:
    _hermetic(monkeypatch, system="Darwin", machine="x86_64", cpuinfo=None)
    _patch_which(monkeypatch, {})
    hw = probe()
    assert hw.gpu is False and hw.gpu_backend is None


# ---------------------------------------------------------------------------
# Vulkan / AMD / Intel
# ---------------------------------------------------------------------------


def test_vulkaninfo_detects_a_vulkan_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    _hermetic(monkeypatch)
    _patch_which(monkeypatch, {"vulkaninfo": "/usr/bin/vulkaninfo"})
    summary = (
        "Devices:\n"
        "GPU0:\n"
        "\tdeviceName         = AMD Radeon Graphics (RADV RENOIR)\n"
        "\tsize               = 8192 MiB\n"
        "GPU1:\n"
        "\tdeviceName         = AMD Radeon RX 6600 (RADV NAVI23)\n"
        "\tsize               = 4096 MiB\n"
    )
    monkeypatch.setattr(hardware, "_run_cmd", lambda cmd, timeout=5.0: summary)
    hw = probe()
    assert hw.gpu and hw.gpu_backend == "vulkan" and hw.vulkan is True
    assert hw.gpu_name == "AMD Radeon Graphics (RADV RENOIR)"
    assert hw.gpu_count == 2


def test_linux_sysfs_detects_amd_and_intel_with_vram(monkeypatch: pytest.MonkeyPatch) -> None:
    _hermetic(monkeypatch)
    _patch_which(monkeypatch, {})
    monkeypatch.setattr(
        hardware,
        "_sysfs_drm_devices",
        lambda: ["/sys/class/drm/card0/device", "/sys/class/drm/card1/device"],
    )
    files = {
        "/proc/cpuinfo": CPUINFO,
        "/sys/class/drm/card0/device/vendor": "0x1002\n",
        "/sys/class/drm/card0/device/mem_info_vram_total": str(8 * 1024**3),
        "/sys/class/drm/card1/device/vendor": "0x8086\n",
        "/sys/class/drm/card1/device/mem_info_vram_total": str(2 * 1024**3),
    }
    monkeypatch.setattr(hardware, "_read_text", lambda path: files.get(path))
    hw = probe()
    assert hw.gpu and hw.gpu_backend == "vulkan" and hw.vulkan is True
    assert hw.gpu_name == "AMD Radeon GPU"
    assert hw.gpu_memory_gb == pytest.approx(8.0)
    assert hw.gpu_count == 2


def test_windows_wmi_detects_a_video_controller(monkeypatch: pytest.MonkeyPatch) -> None:
    _hermetic(monkeypatch, system="Windows", machine="AMD64", cpuinfo=None)
    _patch_which(monkeypatch, {"powershell": "powershell"})
    payload = json.dumps(
        [
            {"Name": "Microsoft Basic Display Adapter", "AdapterRAM": 0},
            {"Name": "AMD Radeon RX 6600", "AdapterRAM": 8 * 1024**3},
        ]
    )
    monkeypatch.setattr(hardware, "_run_cmd", lambda cmd, timeout=5.0: payload)
    hw = probe()
    assert hw.gpu and hw.gpu_backend == "vulkan" and hw.vulkan is True
    assert hw.gpu_name == "AMD Radeon RX 6600"
    assert hw.gpu_memory_gb == pytest.approx(8.0)


def test_cuda_wins_over_vulkan_when_both_exist(monkeypatch: pytest.MonkeyPatch) -> None:
    _hermetic(monkeypatch)
    _patch_which(monkeypatch, {"nvidia-smi": "/usr/bin/nvidia-smi", "vulkaninfo": "/usr/bin/vulkaninfo"})

    def run_cmd(cmd: list[str], *, timeout: float = 5.0) -> str | None:
        if "nvidia-smi" in cmd[0]:
            return "NVIDIA RTX 4090, 24215, 22000\n"
        return "deviceName = AMD Radeon\n"

    monkeypatch.setattr(hardware, "_run_cmd", run_cmd)
    hw = probe()
    assert hw.gpu_backend == "cuda"
    assert hw.vulkan is False


# ---------------------------------------------------------------------------
# CPU detail + defaults + cache
# ---------------------------------------------------------------------------


def test_cpu_model_simd_and_physical_cores(monkeypatch: pytest.MonkeyPatch) -> None:
    _hermetic(monkeypatch, cpu_cores=12)
    _patch_which(monkeypatch, {})
    hw = probe()
    assert hw.gpu is False and hw.gpu_backend is None
    assert hw.cpu_model == "Test Ryzen 9"
    assert hw.physical_cores == 3  # 2 sockets × core ids 0,1 + socket 1 core 0
    assert hw.simd == "avx2"
    assert hw.cpu_cores == 12


def test_default_cpu_threads_prefers_physical_and_bounds() -> None:
    assert default_cpu_threads(HardwareProbe(cpu_cores=12, physical_cores=6)) == 6
    assert default_cpu_threads(HardwareProbe(cpu_cores=8, physical_cores=0)) == 8
    assert default_cpu_threads(HardwareProbe(cpu_cores=0, physical_cores=0)) == 1
    assert default_cpu_threads(HardwareProbe(cpu_cores=4, physical_cores=16)) == 4


def test_to_dict_keeps_old_keys_and_adds_new_ones() -> None:
    data = HardwareProbe(
        gpu=True,
        gpu_name="GPU",
        gpu_memory_gb=8.0,
        gpu_backend="vulkan",
        gpu_free_memory_gb=7.0,
        gpu_count=2,
        vulkan=True,
        cpu_cores=8,
        physical_cores=4,
        simd="avx2",
        cpu_model="CPU",
    ).to_dict()
    for key in ("gpu", "gpuName", "gpuMemoryGb", "cpuCores", "cudaAvailable", "memGb"):
        assert key in data
    assert data["gpuBackend"] == "vulkan"
    assert data["gpuFreeMemoryGb"] == 7.0
    assert data["gpuCount"] == 2
    assert data["vulkan"] is True and data["metal"] is False
    assert data["simd"] == "avx2" and data["cpuModel"] == "CPU"
    assert data["physicalCores"] == 4


def test_probe_async_force_refreshes(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def fake_probe() -> HardwareProbe:
        calls["n"] += 1
        return HardwareProbe(cpu_cores=calls["n"])

    monkeypatch.setattr(hardware, "probe", fake_probe)
    monkeypatch.setattr(hardware, "_hw_cached", None)
    monkeypatch.setattr(hardware, "_hw_cached_at", 0.0)

    async def run() -> tuple[int, int, int]:
        first = await probe_async(max_age=999)
        second = await probe_async(max_age=999)
        forced = await probe_async(force=True)
        return first.cpu_cores, second.cpu_cores, forced.cpu_cores

    assert asyncio.run(run()) == (1, 1, 2)
    assert calls["n"] == 2


# ---------------------------------------------------------------------------
# QA round 2 (P1): software/virtual devices are not GPUs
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
        '[{"Name":"Microsoft Basic Render Driver","AdapterRAM":0}]',
        '[{"Name":"Parallels Display Adapter (WDDM)","AdapterRAM":0}]',
        '[{"Name":"Standard VGA Graphics Adapter","AdapterRAM":0}]',
        '[{"Name":"Remote Desktop Display","AdapterRAM":0}]',
        '[{"Name":"Rdpdd Chained DD","AdapterRAM":0}]',
        '[{"Name":"softpipe","AdapterRAM":0}]',
        '[{"Name":"Citrix Indirect Display Adapter","AdapterRAM":0}]',
        '[{"Name":"Microsoft Hyper-V Video","AdapterRAM":0}]',
        '[{"Name":"DisplayLink USB Device","AdapterRAM":0}]',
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


def test_nvidia_proc_version_without_the_device_node_is_not_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _hermetic(monkeypatch)
    _patch_which(monkeypatch, {})
    monkeypatch.setattr(
        hardware,
        "_read_text",
        lambda path: (
            "model name\t: Test CPU\n"
            if path == "/proc/cpuinfo"
            else "NVRM version: NVIDIA UNIX x86_64 Kernel Module 550.54\n"
            if path == "/proc/driver/nvidia/version"
            else None
        ),
    )
    hw = probe()
    assert hw.gpu is False and hw.cuda_available is False


# ---------------------------------------------------------------------------
# QA round 2 (P2): parser robustness + bounded probe capture
# ---------------------------------------------------------------------------


def test_nvidia_smi_name_with_a_comma_does_not_shift_columns() -> None:
    parsed = hardware._parse_nvidia_smi("GPU A, 80GB, 8192, 7000\n")
    assert parsed is not None
    assert parsed["name"] == "GPU A, 80GB"
    assert parsed["memory_gb"] == pytest.approx(8.0)
    assert parsed["free_memory_gb"] == pytest.approx(7000 / 1024)


def test_run_cmd_reads_normal_output_and_bounds_huge_output() -> None:
    out = hardware._run_cmd([sys.executable, "-c", "print('hello')"])
    assert out is not None and out.strip() == "hello"
    huge = hardware._run_cmd(
        [sys.executable, "-c", "import sys; sys.stdout.write('x' * (4 * 1024 * 1024))"],
        timeout=10.0,
    )
    assert huge is not None
    assert len(huge) <= hardware._MAX_PROBE_OUTPUT_CHARS


# ---------------------------------------------------------------------------
# ADR-014: vendor/driver/CUDA major probe, accelerators, OS CPU detail
# ---------------------------------------------------------------------------


def test_nvidia_smi_reports_driver_and_cuda_major_13(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _hermetic(monkeypatch)
    _patch_which(monkeypatch, {"nvidia-smi": "/usr/bin/nvidia-smi"})

    def run_cmd(cmd: list[str], *, timeout: float = 5.0) -> str | None:
        calls["cmd"].append(list(cmd))
        return "NVIDIA GeForce RTX 4090, 24564, 22000, 582.99\n"

    monkeypatch.setattr(hardware, "_run_cmd", run_cmd)
    hw = probe()
    assert hw.gpu and hw.gpu_backend == "cuda" and hw.cuda_available is True
    assert hw.gpu_vendor == "nvidia"
    assert hw.gpu_driver == "582.99"
    assert hw.cuda_major == 13
    assert hw.accelerators == ("cuda", "vulkan", "cpu")
    assert "driver_version" in calls["cmd"][0][1]
    data = hw.to_dict()
    assert data["gpuVendor"] == "nvidia"
    assert data["gpuDriver"] == "582.99"
    assert data["cudaMajor"] == 13
    assert data["accelerators"] == ["cuda", "vulkan", "cpu"]


def test_nvidia_smi_driver_550_is_cuda_12(monkeypatch: pytest.MonkeyPatch) -> None:
    _hermetic(monkeypatch)
    _patch_which(monkeypatch, {"nvidia-smi": "/usr/bin/nvidia-smi"})
    monkeypatch.setattr(
        hardware,
        "_run_cmd",
        lambda cmd, timeout=5.0: "NVIDIA RTX A4000, 16384, 12000, 550.54.14\n",
    )
    hw = probe()
    assert hw.gpu_backend == "cuda"
    assert hw.cuda_major == 12
    assert hw.gpu_driver == "550.54.14"
    assert hw.accelerators == ("cuda", "vulkan", "cpu")


def test_nvidia_smi_old_driver_falls_to_vulkan_not_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    _hermetic(monkeypatch)
    _patch_which(monkeypatch, {"nvidia-smi": "/usr/bin/nvidia-smi"})
    monkeypatch.setattr(
        hardware,
        "_run_cmd",
        lambda cmd, timeout=5.0: "NVIDIA GeForce GTX 1080, 8192, 7000, 470.239.06\n",
    )
    hw = probe()
    assert hw.gpu is True and hw.gpu_vendor == "nvidia"
    assert hw.gpu_driver == "470.239.06"
    assert hw.cuda_major == 0
    assert hw.gpu_backend == "vulkan" and hw.vulkan is True
    assert hw.cuda_available is False
    assert hw.accelerators == ("vulkan", "cpu")


def test_nvidia_smi_three_column_output_is_still_unknown_driver_cuda_12(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _hermetic(monkeypatch)
    _patch_which(monkeypatch, {"nvidia-smi": "/usr/bin/nvidia-smi"})
    monkeypatch.setattr(
        hardware,
        "_run_cmd",
        lambda cmd, timeout=5.0: "NVIDIA GeForce RTX 3080, 10240, 9000\n",
    )
    hw = probe()
    assert hw.gpu_backend == "cuda"
    assert hw.gpu_driver is None
    assert hw.cuda_major == 12
    assert hw.accelerators == ("cuda", "vulkan", "cpu")


def test_nvidia_smi_four_columns_with_comma_in_name() -> None:
    parsed = hardware._parse_nvidia_smi("NVIDIA RTX A5000, NV, 24564, 20000, 582.99\n")
    assert parsed is not None
    assert parsed["name"] == "NVIDIA RTX A5000, NV"
    assert parsed["driver"] == "582.99"
    assert parsed["cuda_major"] == 13


def test_nvidia_proc_fallback_reports_vendor_and_cuda_12(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _hermetic(monkeypatch)
    _patch_which(monkeypatch, {})
    monkeypatch.setattr(hardware, "_path_exists", lambda path: path == "/dev/nvidia0")
    hw = probe()
    assert hw.gpu_vendor == "nvidia"
    assert hw.gpu_driver is None
    assert hw.cuda_major == 12
    assert hw.gpu_backend == "cuda"
    assert hw.accelerators == ("cuda", "vulkan", "cpu")


def test_apple_silicon_reports_vendor_and_metal_accelerators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _hermetic(monkeypatch, system="Darwin", machine="arm64", mem_gb=16.0, cpuinfo=None)
    _patch_which(monkeypatch, {})
    hw = probe()
    assert hw.gpu_vendor == "apple"
    assert hw.cuda_major == 0 and hw.gpu_driver is None
    assert hw.accelerators == ("metal", "cpu")
    assert hw.to_dict()["accelerators"] == ["metal", "cpu"]


@pytest.mark.parametrize(
    ("vendor", "backend", "os_name", "arch", "cuda_major", "expected"),
    [
        ("nvidia", "cuda", "linux", "x64", 13, ("cuda", "vulkan", "cpu")),
        ("nvidia", "cuda", "windows", "arm64", 12, ("cuda", "vulkan", "cpu")),
        ("nvidia", "vulkan", "linux", "x64", 0, ("vulkan", "cpu")),
        ("apple", "metal", "macos", "arm64", 0, ("metal", "cpu")),
        ("amd", "vulkan", "windows", "x64", 0, ("vulkan", "rocm", "cpu")),
        ("amd", "vulkan", "linux", "x64", 0, ("vulkan", "cpu")),
        ("intel", "vulkan", "linux", "x64", 0, ("vulkan", "sycl", "openvino", "cpu")),
        ("intel", "vulkan", "windows", "x64", 0, ("vulkan", "sycl", "openvino", "cpu")),
        ("intel", "vulkan", "linux", "arm64", 0, ("vulkan", "cpu")),
        ("qualcomm", "vulkan", "windows", "arm64", 0, ("vulkan", "opencl", "cpu")),
        ("qualcomm", "vulkan", "linux", "arm64", 0, ("vulkan", "snapdragon", "cpu")),
        ("qualcomm", "vulkan", "linux", "x64", 0, ("vulkan", "cpu")),
        (None, None, "linux", "x64", 0, ("cpu",)),
    ],
)
def test_accelerator_choices_matrix(
    vendor: str | None,
    backend: str | None,
    os_name: str,
    arch: str,
    cuda_major: int,
    expected: tuple[str, ...],
) -> None:
    assert hardware._accelerator_choices(vendor, backend, os_name, arch, cuda_major) == expected


def test_vulkaninfo_vendor_id_classifies_without_a_marker_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = (
        "Devices:\n"
        "GPU0:\n"
        "\tdeviceName         = Generic Renderer\n"
        "\tvendorID           = 0x10de\n"
        "\tsize               = 8192 MiB\n"
        "GPU1:\n"
        "\tdeviceName         = llvmpipe\n"
        "\tvendorID           = 0x1002\n"
    )
    parsed = hardware._parse_vulkaninfo(output)
    assert parsed is not None
    assert parsed["vendor"] == "nvidia"
    assert parsed["count"] == 1


def test_vulkaninfo_name_heuristics_cover_intel_amd_qualcomm() -> None:
    for name, vendor in (
        ("Intel(R) UHD Graphics 770", "intel"),
        ("AMD Radeon RX 7900 XTX", "amd"),
        ("Qualcomm Adreno (TM) 750", "qualcomm"),
        ("NVIDIA GeForce RTX 4070", "nvidia"),
    ):
        output = f"Devices:\nGPU0:\n\tdeviceName = {name}\n\tsize = 4096 MiB\n"
        parsed = hardware._parse_vulkaninfo(output)
        assert parsed is not None and parsed["vendor"] == vendor, (name, parsed)


def test_sysfs_vendor_ids_report_amd_and_intel_vendors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hardware.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        hardware,
        "_sysfs_drm_devices",
        lambda: ["/sys/class/drm/card0/device", "/sys/class/drm/card1/device"],
    )
    files = {
        "/sys/class/drm/card0/device/vendor": "0x1002\n",
        "/sys/class/drm/card0/device/mem_info_vram_total": str(4 * 1024**3),
        "/sys/class/drm/card1/device/vendor": "0x8086\n",
        "/sys/class/drm/card1/device/mem_info_vram_total": str(8 * 1024**3),
    }
    monkeypatch.setattr(hardware, "_read_text", lambda path: files.get(path))
    info = hardware._sysfs_vulkan_info()
    assert info is not None
    assert info["name"] == "Intel GPU"
    assert info["vendor"] == "intel"


def test_wmi_video_parses_vendor_and_driver_version() -> None:
    payload = json.dumps(
        [
            {"Name": "Microsoft Basic Display Adapter", "AdapterRAM": 0, "DriverVersion": "1.0"},
            {
                "Name": "NVIDIA GeForce RTX 3060",
                "AdapterRAM": 12 * 1024**3,
                "DriverVersion": "582.99",
            },
        ]
    )
    parsed = hardware._parse_wmi_video(payload)
    assert parsed is not None
    assert parsed["vendor"] == "nvidia"
    assert parsed["driver"] == "582.99"
    assert parsed["cuda_major"] == 0
    no_driver = hardware._parse_wmi_video(
        json.dumps([{"Name": "AMD Radeon RX 6600", "AdapterRAM": 0, "DriverVersion": None}])
    )
    assert no_driver is not None
    assert no_driver["vendor"] == "amd" and no_driver["driver"] is None


def test_wmi_powershell_query_asks_for_driver_version(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _hermetic(monkeypatch, system="Windows", machine="AMD64", cpuinfo=None)
    _patch_which(monkeypatch, {"powershell": "powershell"})
    payload = json.dumps(
        [{"Name": "AMD Radeon RX 6600", "AdapterRAM": 8 * 1024**3, "DriverVersion": "31.0.12027.9001"}]
    )

    def run_cmd(cmd: list[str], *, timeout: float = 5.0) -> str | None:
        calls["cmd"].append(list(cmd))
        if "Win32_VideoController" in " ".join(cmd):
            return payload
        return None

    monkeypatch.setattr(hardware, "_run_cmd", run_cmd)
    hw = probe()
    assert hw.gpu_vendor == "amd"
    assert hw.gpu_driver == "31.0.12027.9001"
    assert hw.accelerators == ("vulkan", "rocm", "cpu")
    assert any("DriverVersion" in " ".join(cmd) for cmd in calls["cmd"])


def test_macos_cpu_probe_reads_sysctl_cores_and_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _hermetic(monkeypatch, system="Darwin", machine="arm64", mem_gb=16.0, cpuinfo=None)
    _patch_which(monkeypatch, {})

    def run_cmd(cmd: list[str], *, timeout: float = 5.0) -> str | None:
        if cmd[0] == "sysctl":
            return "8\n10\nApple M2 Pro\n"
        return None

    monkeypatch.setattr(hardware, "_run_cmd", run_cmd)
    hw = probe()
    assert hw.cpu_model == "Apple M2 Pro"
    assert hw.physical_cores == 8
    assert hw.cpu_cores == 10
    assert default_cpu_threads(hw) == 8


def test_windows_cpu_probe_reads_cim_cores_and_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _hermetic(monkeypatch, system="Windows", machine="AMD64", cpuinfo=None)
    _patch_which(monkeypatch, {"powershell": "powershell"})
    payload = json.dumps(
        {"Name": "Intel(R) Xeon(R) W-2295", "NumberOfCores": 18, "NumberOfLogicalProcessors": 36}
    )

    def run_cmd(cmd: list[str], *, timeout: float = 5.0) -> str | None:
        if "Win32_Processor" in " ".join(cmd):
            return payload
        return None

    monkeypatch.setattr(hardware, "_run_cmd", run_cmd)
    hw = probe()
    assert hw.cpu_model == "Intel(R) Xeon(R) W-2295"
    assert hw.physical_cores == 18
    assert hw.cpu_cores == 36


def test_windows_simd_uses_processor_feature_bits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        hardware,
        "_windows_processor_feature",
        lambda feature: {39: True, 40: True, 41: False}.get(feature, False),
    )
    assert hardware._windows_simd() == "avx2"
    monkeypatch.setattr(
        hardware,
        "_windows_processor_feature",
        lambda feature: {39: True, 40: True, 41: True}.get(feature, False),
    )
    assert hardware._windows_simd() == "avx512"
    monkeypatch.setattr(hardware, "_windows_processor_feature", lambda feature: None)
    assert hardware._windows_simd() is None


def test_wmi_cpu_junk_is_sanitized() -> None:
    assert hardware._parse_wmi_cpu("not json") == (None, 0, 0)
    model, physical, logical = hardware._parse_wmi_cpu(
        '[{"Name": "CPU", "NumberOfCores": -4, "NumberOfLogicalProcessors": "inf"}]'
    )
    assert model == "CPU" and physical == 0 and logical == 0


# ---------------------------------------------------------------------------
# compute capability probe (CUDA 13 drops GPUs below 7.5)
# ---------------------------------------------------------------------------


def test_nvidia_smi_five_column_line_reports_compute_cap_and_m4000_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _hermetic(monkeypatch)
    _patch_which(monkeypatch, {"nvidia-smi": "/usr/bin/nvidia-smi"})

    def run_cmd(cmd: list[str], *, timeout: float = 5.0) -> str | None:
        calls["cmd"].append(list(cmd))
        return "Quadro M4000, 8192, 6000, 582.99, 5.2\n"

    monkeypatch.setattr(hardware, "_run_cmd", run_cmd)
    hw = probe()
    assert hw.gpu_name == "Quadro M4000"
    assert hw.gpu_driver == "582.99"
    assert hw.cuda_major == 13
    assert hw.compute_cap == "5.2"
    assert "compute_cap" in calls["cmd"][0][1]
    data = hw.to_dict()
    assert data["cudaComputeCap"] == "5.2"
    assert data["cudaMajor"] == 13


def test_nvidia_smi_compute_cap_parser_tolerates_comma_names_and_junk() -> None:
    comma = hardware._parse_nvidia_smi(
        "NVIDIA RTX A5000, NV, 24564, 20000, 582.99, 8.6\n"
    )
    assert comma is not None
    assert comma["name"] == "NVIDIA RTX A5000, NV"
    assert comma["driver"] == "582.99"
    assert comma["compute_cap"] == "8.6"

    na = hardware._parse_nvidia_smi("GPU, 8192, 7000, 582, N/A\n")
    assert na is not None
    assert na["driver"] == "582" and na["compute_cap"] is None

    junk = hardware._parse_nvidia_smi("GPU, 8192, 7000, 582.99, junk\n")
    assert junk is not None
    assert junk["name"] == "GPU" and junk["driver"] == "582.99"
    assert junk["compute_cap"] is None

    no_dot = hardware._parse_nvidia_smi("GPU, 8192, 7000, 582, 5.2\n")
    assert no_dot is not None
    assert no_dot["driver"] == "582" and no_dot["compute_cap"] == "5.2"


def test_four_column_line_without_compute_cap_stays_four_column() -> None:
    parsed = hardware._parse_nvidia_smi("NVIDIA RTX A5000, NV, 24564, 20000, 582.99\n")
    assert parsed is not None
    assert parsed["name"] == "NVIDIA RTX A5000, NV"
    assert parsed["driver"] == "582.99"
    assert parsed["compute_cap"] is None
    assert hardware._nvidia_smi_compute_cap_column(
        ["NVIDIA RTX A5000", "NV", "24564", "20000", "582.99"]
    ) is False


def test_clean_compute_cap_accepts_real_values_and_rejects_junk() -> None:
    assert hardware._clean_compute_cap("5.2") == "5.2"
    assert hardware._clean_compute_cap("12.0") == "12.0"
    assert hardware._clean_compute_cap("[8.9]") == "8.9"
    for junk in (None, True, "N/A", "na", "5.2.1", "999.1", "", "5", "x.y"):
        assert hardware._clean_compute_cap(junk) is None, junk


def test_nvidia_proc_fallback_compute_cap_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _hermetic(monkeypatch)
    _patch_which(monkeypatch, {})
    monkeypatch.setattr(hardware, "_path_exists", lambda path: path == "/dev/nvidia0")
    hw = probe()
    assert hw.gpu and hw.cuda_major == 12
    assert hw.compute_cap is None
    assert hw.to_dict()["cudaComputeCap"] is None


def test_nvidia_smi_two_column_comma_name_and_empty_compute_cap_fields() -> None:
    two = hardware._parse_nvidia_smi("NVIDIA A100, 80GB, 81920\n")
    assert two is not None
    assert two["name"] == "NVIDIA A100, 80GB"
    assert two["memory_gb"] == pytest.approx(81920 / 1024)

    trailing_empty = hardware._parse_nvidia_smi("GPU, 8192, 7000, 582.99, \n")
    assert trailing_empty is not None
    assert trailing_empty["name"] == "GPU"
    assert trailing_empty["memory_gb"] == pytest.approx(8.0)
    assert trailing_empty["free_memory_gb"] == pytest.approx(7000 / 1024)
    assert trailing_empty["driver"] == "582.99"
    assert trailing_empty["compute_cap"] is None

    comma_empty = hardware._parse_nvidia_smi("NVIDIA A100, 80GB, 81920, 80000, 535.54, \n")
    assert comma_empty is not None
    assert comma_empty["name"] == "NVIDIA A100, 80GB"
    assert comma_empty["compute_cap"] is None
    assert comma_empty["driver"] == "535.54"
