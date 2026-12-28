"""Hardware detection — the smart-launch flag source.

`probe()` decides GPU/CPU defaults for any runner. It detects the machine's
accelerators across vendors — NVIDIA (`cuda`), Apple Silicon (`metal`) and
Vulkan-capable AMD/Intel GPUs (`vulkan`) — and falls back to CPU with the CPU
model, physical core count and x86 SIMD tier where knowable. Every subprocess
and file read is bounded and routed through a small injectable helper so tests
stay hermetic (no real GPU needed).

No GPU → the panel picks small models; GPU → it suggests big-layer launches and
plans against the GPU's free memory, not just its total.
"""

from __future__ import annotations

import asyncio
import ctypes
import glob
import json
import math
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Any

#: Bound for any probe subprocess (nvidia-smi, vulkaninfo, PowerShell WMI).
_PROBE_TIMEOUT_SECONDS = 5.0

#: Characters of probe output kept. A hostile or broken `nvidia-smi` /
#: `vulkaninfo` must not be able to buffer unbounded output into memory; the
#: device lines these probes need are at the start of their output.
_MAX_PROBE_OUTPUT_CHARS = 256 * 1024

#: Standard Windows locations for nvidia-smi when it is not on PATH.
_NVIDIA_SMI_WINDOWS_PATHS = (
    r"C:\Windows\System32\nvidia-smi.exe",
    r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
)

#: PCI vendor ids seen in `/sys/class/drm/card*/device/vendor`. NVIDIA is
#: deliberately absent: a driverless NVIDIA GPU must be claimed by the CUDA
#: path, never as a Vulkan GPU from sysfs alone.
_VENDOR_NAMES = {
    "0x1002": "AMD Radeon GPU",
    "0x8086": "Intel GPU",
}

#: sysfs PCI vendor id → machine vendor label (`gpu_vendor`). NVIDIA stays out
#: of the sysfs fallback for the same reason it is absent from `_VENDOR_NAMES`.
_SYSFS_VENDOR_KINDS = {"0x1002": "amd", "0x8086": "intel"}

#: PCI vendor ids → vendor label for `vulkaninfo` blocks (vendorID = 0x…).
_PCI_VENDOR_IDS = {
    0x10DE: "nvidia",
    0x1002: "amd",
    0x8086: "intel",
    0x5143: "qualcomm",
}

#: Name heuristics when a vendor id is not in the probe output.
_VENDOR_NAME_MARKERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("nvidia", ("nvidia", "geforce", "quadro", "rtx")),
    ("amd", ("amd", "radeon", "firepro")),
    ("intel", ("intel", "iris", "uhd", "arc")),
    ("qualcomm", ("qualcomm", "adreno")),
    ("apple", ("apple",)),
)

#: Substrings that identify a software rasteriser or virtual display adapter
#: rather than a real GPU. Case-insensitive; filtered from every parser so a
#: `llvmpipe` Vulkan device or a VMware/Remote Desktop adapter is not reported
#: as an accelerator.
_SOFTWARE_GPU_MARKERS = (
    "llvmpipe",
    "lavapipe",
    "swiftshader",
    "software",
    "vmware",
    "virtual",
    "vbox",
    "virtualbox",
    "parsec",
    "basic display",
    "basic render",
    "microsoft basic",
    "standard vga",
    "remote display",
    "remote desktop",
    "rdpdd",
    "softpipe",
    "displaylink",
    "parallels",
    "citrix",
    "microsoft hyper-v",
    "hyper-v",
    "qxl",
    "virtio",
)


def _is_software_gpu_name(name: str) -> bool:
    """True for a software renderer or virtual display adapter name."""
    low = name.strip().lower()
    return any(marker in low for marker in _SOFTWARE_GPU_MARKERS)


def _vendor_from_name(name: str | None) -> str | None:
    """Map a GPU device name to a machine vendor label when recognisable."""
    low = (name or "").strip().lower()
    if not low:
        return None
    for vendor, markers in _VENDOR_NAME_MARKERS:
        if any(marker in low for marker in markers):
            return vendor
    return None


def _clean_label(value: Any, *, limit: int = 120) -> str | None:
    """One bounded, printable label from probe output, or None."""
    if value is None:
        return None
    try:
        text = str(value)
    except Exception:  # noqa: BLE001 - a probe must never crash the app
        return None
    text = " ".join(text.split())
    text = "".join(ch for ch in text if ch.isprintable()).strip()
    if not text:
        return None
    return text[:limit]


def _positive_int(value: Any, *, maximum: int = 65536) -> int:
    """A finite, positive integer from probe output; junk/negative/inf is 0."""
    if isinstance(value, bool):
        return 0
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    if not math.isfinite(number) or number <= 0:
        return 0
    return min(int(number), maximum)


def _normalise_os_name(system: str) -> str:
    raw = system.strip().lower()
    if raw == "darwin":
        return "macos"
    if raw.startswith("win"):
        return "windows"
    return raw or "unknown"


def _normalise_arch_name(machine: str) -> str:
    raw = machine.strip().lower()
    if raw in ("x86_64", "amd64", "x64"):
        return "x64"
    if raw in ("arm64", "aarch64"):
        return "arm64"
    return raw or "unknown"


def _platform_os() -> str:
    return _normalise_os_name(platform.system())


def _platform_arch() -> str:
    return _normalise_arch_name(platform.machine())


def _accelerator_choices(
    vendor: str | None,
    backend: str | None,
    os: str,
    arch: str,
    cuda_major: int,
) -> tuple[str, ...]:
    """Ordered accelerator choices this hardware/OS can use (logical, not a claim).

    Measured safe defaults stay in `gpu_backend`; this advertises the explicit
    overrides (`--accelerator`) available on the platform, in preference order.
    """
    kind = (vendor or "").strip().lower() or None
    os_name = _normalise_os_name(os)
    arch_name = _normalise_arch_name(arch)
    major = cuda_major if isinstance(cuda_major, int) else 0
    if kind == "nvidia":
        if arch_name in ("x64", "arm64"):
            if major > 0:
                return ("cuda", "vulkan", "cpu")
            return ("vulkan", "cpu")
        return ("vulkan", "cpu")
    if kind == "apple":
        if arch_name == "arm64":
            return ("metal", "cpu")
        return ("cpu",)
    if kind == "amd":
        if os_name == "windows" and arch_name == "x64":
            return ("vulkan", "rocm", "cpu")
        return ("vulkan", "cpu")
    if kind == "intel":
        if arch_name == "x64":
            return ("vulkan", "sycl", "openvino", "cpu")
        return ("vulkan", "cpu")
    if kind == "qualcomm":
        if arch_name == "arm64":
            if os_name == "windows":
                return ("vulkan", "opencl", "cpu")
            if os_name == "linux":
                return ("vulkan", "snapdragon", "cpu")
        return ("vulkan", "cpu")
    # A GPU whose vendor we could not classify is still Vulkan/CUDA capable.
    effective = (backend or "").strip().lower() or None
    if effective == "cuda":
        return ("cuda", "vulkan", "cpu")
    if effective == "metal":
        return ("metal", "cpu")
    if effective == "vulkan":
        return ("vulkan", "cpu")
    return ("cpu",)


@dataclass
class HardwareProbe:
    gpu: bool = False
    gpu_name: str | None = None
    gpu_memory_gb: float = 0.0
    cpu_cores: int = 0
    cuda_available: bool = False
    mem_gb: float = 0.0
    gpu_backend: str | None = None
    gpu_free_memory_gb: float = 0.0
    gpu_count: int = 0
    vulkan: bool = False
    metal: bool = False
    simd: str | None = None
    cpu_model: str | None = None
    physical_cores: int = 0
    gpu_vendor: str | None = None
    gpu_driver: str | None = None
    cuda_major: int = 0
    compute_cap: str | None = None
    accelerators: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "gpu": self.gpu,
            "gpuName": self.gpu_name,
            "gpuMemoryGb": round(_finite_nonneg(self.gpu_memory_gb), 1),
            "cpuCores": self.cpu_cores,
            "cudaAvailable": self.cuda_available,
            "memGb": round(_finite_nonneg(self.mem_gb), 1),
            "gpuBackend": self.gpu_backend,
            "gpuFreeMemoryGb": round(_finite_nonneg(self.gpu_free_memory_gb), 1),
            "gpuCount": self.gpu_count,
            "vulkan": self.vulkan,
            "metal": self.metal,
            "simd": self.simd,
            "cpuModel": self.cpu_model,
            "physicalCores": self.physical_cores,
            "gpuVendor": self.gpu_vendor,
            "gpuDriver": self.gpu_driver,
            "cudaMajor": self.cuda_major,
            "cudaComputeCap": self.compute_cap,
            "accelerators": list(self.accelerators),
        }


# ---------------------------------------------------------------------------
# bounded, injectable primitives (tests monkeypatch these)
# ---------------------------------------------------------------------------


def _finite_nonneg(value: Any) -> float:
    """A finite, non-negative float; anything else (inf/nan/negative/junk) is 0."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(number) or number < 0:
        return 0.0
    return number


def _read_text(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _path_exists(path: str) -> bool:
    try:
        return os.path.exists(path)
    except OSError:
        return False


def _run_cmd(cmd: list[str], *, timeout: float = _PROBE_TIMEOUT_SECONDS) -> str | None:
    """Run a bounded probe command; return bounded stdout on exit 0, else None.

    Output is captured to an anonymous temporary file and only a bounded prefix
    is read back, so a hostile or broken probe command cannot buffer unbounded
    output into memory. `timeout` kills a hung probe.
    """
    try:
        with tempfile.TemporaryFile() as sink:
            out = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=sink,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                check=False,
            )
            if out.returncode != 0:
                return None
            sink.seek(0)
            data = sink.read(_MAX_PROBE_OUTPUT_CHARS + 1)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None
    if len(data) > _MAX_PROBE_OUTPUT_CHARS:
        data = data[:_MAX_PROBE_OUTPUT_CHARS]
    return data.decode("utf-8", errors="replace")


def _sysfs_drm_devices() -> list[str]:
    return sorted(glob.glob("/sys/class/drm/card*/device"))


# ---------------------------------------------------------------------------
# NVIDIA / CUDA
# ---------------------------------------------------------------------------


def _nvidia_smi_candidates() -> list[str]:
    out: list[str] = []
    on_path = shutil.which("nvidia-smi")
    if on_path:
        out.append(on_path)
    for path in _NVIDIA_SMI_WINDOWS_PATHS:
        if _path_exists(path) and path not in out:
            out.append(path)
    return out


def _parse_csv_number(text: str) -> float:
    """Parse a nvidia-smi number; reject inf/nan/negative as 0."""
    try:
        return _finite_nonneg(float(text.strip()))
    except (TypeError, ValueError, OverflowError):
        return 0.0


_NUMBER_FIELD = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_COMPUTE_CAP_FIELD = re.compile(r"^(\d{1,2})\.(\d)$")
_NONFINITE_MEMORY = frozenset({"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity"})


def _is_number_like(text: str) -> bool:
    return bool(_NUMBER_FIELD.fullmatch((text or "").strip()))


def _is_memory_like(text: str) -> bool:
    plain = (text or "").strip().lower()
    return _is_number_like(plain) or plain in _NONFINITE_MEMORY


def _clean_compute_cap(value: Any) -> str | None:
    """An NVIDIA compute capability like `5.2` or `12.0`; N/A/junk -> None."""
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip().strip("[]() ")
    match = _COMPUTE_CAP_FIELD.fullmatch(text)
    if match is None:
        return None
    major, minor = int(match.group(1)), int(match.group(2))
    if major < 1 or major > 20:
        return None
    return f"{major}.{minor}"


def _clean_driver(value: Any) -> str | None:
    """A bounded driver version string; N/A/junk collapses to None."""
    if value is None:
        return None
    text = _clean_label(value, limit=40)
    if text is None:
        return None
    text = text.strip("[]() ").strip()
    if not text or text.lower() in ("n/a", "na", "none", "null", "unknown"):
        return None
    if not re.search(r"\d", text) or not re.fullmatch(r"[0-9A-Za-z._\-]+", text):
        return None
    return text[:40]


def _cuda_major_from_driver(driver: str | None) -> int:
    """CUDA major a driver supports: >=580 → 13, >=525 or unknown → 12, else 0."""
    if not driver:
        return 12
    match = re.match(r"(\d+)", driver.strip())
    if match is None:
        return 12
    major = int(match.group(1))
    if major >= 580:
        return 13
    if major >= 525:
        return 12
    return 0


def _nvidia_smi_compute_cap_column(parts: list[str]) -> bool:
    """True when `parts` has the 5-column shape: name, total, free, driver, cc.

    Read from the right: two memory columns immediately before the driver and
    compute-capability columns, so a GPU name containing commas or a 4-column
    line whose driver is the last field stays a 4-column line. N/A/junk or a
    driver without a dot is tolerated (the cleaned value may be None); an empty
    trailing compute-capability field is still the 5-column shape.
    """
    if len(parts) < 5:
        return False
    return _is_memory_like(parts[-4]) and _is_memory_like(parts[-3])


def _parse_nvidia_smi(output: str) -> dict | None:
    """Parse `name, memory.total, memory.free[, driver_version[, compute_cap]]`.

    Columns are read from the right, so a GPU name containing a comma does not
    shift them: with 5 columns the last two are driver and compute capability,
    the previous two are memory and the rest is the name; a 4-column line takes
    the last field as the driver, and the older 3-column (no driver) and
    2-column forms stay accepted. N/A/junk fields collapse to None.
    """
    gpus: list[dict[str, Any]] = []
    for raw in output.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        driver: str | None = None
        compute_cap: str | None = None
        if _nvidia_smi_compute_cap_column(parts):
            driver = _clean_driver(parts[-2])
            compute_cap = _clean_compute_cap(parts[-1])
            name = ", ".join(parts[:-4]).strip()
            total_mib = _parse_csv_number(parts[-4])
            free_mib = _parse_csv_number(parts[-3])
        elif len(parts) >= 4 and _is_memory_like(parts[-3]) and _is_memory_like(parts[-2]):
            driver = _clean_driver(parts[-1])
            name = ", ".join(parts[:-3]).strip()
            total_mib = _parse_csv_number(parts[-3])
            free_mib = _parse_csv_number(parts[-2])
        elif (
            len(parts) >= 3
            and _is_memory_like(parts[-2])
            and _is_memory_like(parts[-1])
        ):
            name = ", ".join(parts[:-2]).strip()
            total_mib = _parse_csv_number(parts[-2])
            free_mib = _parse_csv_number(parts[-1])
        else:
            # Two columns (`name, total`), where the name itself may hold a
            # comma; a 3-column line whose trailing fields are both memory is
            # handled above, so a non-numeric middle field is part of the name.
            name = ", ".join(parts[:-1]).strip()
            total_mib = _parse_csv_number(parts[-1])
            free_mib = 0.0
        if not name:
            continue
        clean_name = _clean_label(name)
        if not clean_name:
            continue
        gpus.append(
            {
                "name": clean_name,
                "memory_gb": total_mib / 1024.0,
                "free_memory_gb": free_mib / 1024.0,
                "driver": driver,
                "compute_cap": compute_cap,
            }
        )
    if not gpus:
        return None
    primary = max(gpus, key=lambda g: (g["free_memory_gb"], g["memory_gb"]))
    driver = primary.get("driver")
    return {
        "name": primary["name"],
        "memory_gb": primary["memory_gb"],
        "free_memory_gb": primary["free_memory_gb"],
        "count": len(gpus),
        "vendor": "nvidia",
        "driver": driver,
        "cuda_major": _cuda_major_from_driver(driver),
        "compute_cap": primary.get("compute_cap"),
    }


def _nvidia_smi_info() -> dict | None:
    for path in _nvidia_smi_candidates():
        output = _run_cmd(
            [
                path,
                "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ]
        )
        if output:
            parsed = _parse_nvidia_smi(output)
            if parsed is not None:
                return parsed
    return None


def _nvidia_fallback_info() -> dict | None:
    """Driver present without a working nvidia-smi: /proc or /dev evidence.

    A GPU device node (`/dev/nvidia0`) is required. A container can have the
    host driver's `/proc/driver/nvidia/version` visible while no GPU device
    node is exposed; claiming CUDA there would launch a worker that cannot offload.
    """
    if not _path_exists("/dev/nvidia0"):
        return None
    return {
        "name": "NVIDIA GPU",
        "memory_gb": 0.0,
        "free_memory_gb": 0.0,
        "count": 1,
        "vendor": "nvidia",
        "driver": None,
        "cuda_major": 12,
        "compute_cap": None,
    }


# ---------------------------------------------------------------------------
# Apple Metal
# ---------------------------------------------------------------------------


def _apple_metal_info(mem_gb: float) -> dict | None:
    if platform.system().strip().lower() != "darwin":
        return None
    if platform.machine().strip().lower() not in ("arm64", "aarch64"):
        return None
    memory = _finite_nonneg(mem_gb)
    # Unified memory: the GPU shares system RAM. Reserve a quarter for the OS.
    free = memory * 0.75 if memory > 0 else 0.0
    return {
        "name": "Apple Silicon GPU",
        "memory_gb": memory,
        "free_memory_gb": free,
        "count": 1,
        "vendor": "apple",
        "driver": None,
        "cuda_major": 0,
    }


# ---------------------------------------------------------------------------
# Vulkan (AMD / Intel, and any Vulkan-visible GPU)
# ---------------------------------------------------------------------------


def _parse_size_gb(number: str, unit: str) -> float:
    try:
        value = float(number)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(value) or value <= 0:
        return 0.0
    scale = {
        "b": 1.0,
        "bytes": 1.0,
        "kib": 1024.0,
        "kb": 1000.0,
        "mib": 1024.0**2,
        "mb": 1000.0**2,
        "gib": 1024.0**3,
        "gb": 1000.0**3,
    }.get(unit.strip().lower())
    if scale is None:
        return 0.0
    return value * scale / (1024.0**3)


def _parse_vulkaninfo(output: str) -> dict | None:
    """Parse `vulkaninfo --summary`, ignoring software renderers.

    Each `GPU<n>:` block carries its own deviceName and size; software
    rasterisers (`llvmpipe`, `lavapipe`, `swiftshader`, …) are ignored even
    when they sit beside a real GPU, and a software-only list means no GPU.
    """
    blocks = re.split(r"(?im)^\s*GPU\d+\s*:\s*$", output)
    if len(blocks) == 1:
        blocks = [output]
    devices: list[dict[str, Any]] = []
    for block in blocks:
        names = [m.strip() for m in re.findall(r"deviceName\s*=\s*(.+)", block) if m.strip()]
        if not names:
            continue
        name = _clean_label(names[0]) or ""
        if not name:
            continue
        if _is_software_gpu_name(name):
            continue
        vendor = None
        id_match = re.search(r"vendorID\s*=\s*(0x[0-9A-Fa-f]+|\d+)", block)
        if id_match is not None:
            try:
                value = int(id_match.group(1), 0)
            except ValueError:
                value = None
            if value is not None:
                vendor = _PCI_VENDOR_IDS.get(value)
        if vendor is None:
            vendor = _vendor_from_name(name)
        memory = 0.0
        for number, unit in re.findall(
            r"size\s*=\s*([\d.]+)\s*(bytes|KiB|MiB|GiB|KB|MB|GB)", block
        ):
            memory = max(memory, _parse_size_gb(number, unit))
        devices.append({"name": name, "memory_gb": memory, "vendor": vendor})
    if not devices:
        return None
    primary = max(devices, key=lambda g: g["memory_gb"])
    return {
        "name": primary["name"],
        "memory_gb": primary["memory_gb"],
        "free_memory_gb": 0.0,
        "count": len(devices),
        "vendor": primary.get("vendor") or _vendor_from_name(primary["name"]),
        "driver": None,
        "cuda_major": 0,
    }


def _vulkaninfo_info() -> dict | None:
    path = shutil.which("vulkaninfo")
    if not path:
        return None
    output = _run_cmd([path, "--summary"])
    if not output:
        return None
    return _parse_vulkaninfo(output)


def _sysfs_vulkan_info() -> dict | None:
    if platform.system().strip().lower() != "linux":
        return None
    found: list[dict[str, Any]] = []
    for device in _sysfs_drm_devices():
        vendor_id = (_read_text(os.path.join(device, "vendor")) or "").strip().lower()
        name = _VENDOR_NAMES.get(vendor_id)
        if name is None:
            continue
        vendor_kind = _SYSFS_VENDOR_KINDS.get(vendor_id)
        raw = _read_text(os.path.join(device, "mem_info_vram_total"))
        memory = 0.0
        if raw:
            try:
                memory = _finite_nonneg(float(raw.strip())) / (1024.0**3)
            except (TypeError, ValueError, OverflowError):
                memory = 0.0
        found.append({"name": name, "memory_gb": memory, "vendor": vendor_kind})
    if not found:
        return None
    primary = max(found, key=lambda g: g["memory_gb"])
    return {
        "name": primary["name"],
        "memory_gb": primary["memory_gb"],
        "free_memory_gb": 0.0,
        "count": len(found),
        "vendor": primary.get("vendor"),
        "driver": None,
        "cuda_major": 0,
    }


def _parse_wmi_video(output: str) -> dict | None:
    try:
        data = json.loads(output)
    except ValueError:
        return None
    entries = data if isinstance(data, list) else [data]
    gpus: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        name = _clean_label(entry.get("Name")) or ""
        if not name or _is_software_gpu_name(name):
            continue
        try:
            adapter_bytes = float(entry.get("AdapterRAM") or 0)
        except (TypeError, ValueError, OverflowError):
            adapter_bytes = 0.0
        memory = _finite_nonneg(adapter_bytes) / (1024.0**3)
        gpus.append(
            {
                "name": name,
                "memory_gb": memory,
                "vendor": _vendor_from_name(name),
                "driver": _clean_driver(entry.get("DriverVersion")),
            }
        )
    if not gpus:
        return None
    primary = max(gpus, key=lambda g: g["memory_gb"])
    return {
        "name": primary["name"],
        "memory_gb": primary["memory_gb"],
        "free_memory_gb": 0.0,
        "count": len(gpus),
        "vendor": primary.get("vendor"),
        "driver": primary.get("driver"),
        "cuda_major": 0,
    }


def _wmi_video_info() -> dict | None:
    if not platform.system().strip().lower().startswith("win"):
        return None
    exe = shutil.which("powershell") or shutil.which("powershell.exe") or "powershell"
    output = _run_cmd(
        [
            exe,
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,DriverVersion "
            "| ConvertTo-Json -Compress",
        ]
    )
    if not output:
        return None
    return _parse_wmi_video(output)


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------


def _parse_cpuinfo(text: str) -> tuple[str | None, int]:
    """Model name and physical core count from Linux `/proc/cpuinfo`."""
    if not text:
        return None, 0
    blocks: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            if current:
                blocks.append(current)
                current = {}
            continue
        key, _, value = line.partition(":")
        if _:
            current[key.strip().lower()] = value.strip()
    if current:
        blocks.append(current)

    model: str | None = None
    for block in blocks:
        for key in ("model name", "hardware"):
            candidate = _clean_label(block.get(key))
            if candidate:
                model = candidate
                break
        if model:
            break

    pairs = {
        (block.get("physical id", "0"), block.get("core id"))
        for block in blocks
        if block.get("core id") is not None
    }
    if pairs:
        physical = len(pairs)
    else:
        cores_per_socket = 0
        sockets: set[str] = set()
        for block in blocks:
            raw = block.get("cpu cores")
            if raw and raw.isdigit():
                cores_per_socket = max(cores_per_socket, int(raw))
            sockets.add(block.get("physical id", "0"))
        physical = cores_per_socket * max(1, len(sockets)) if cores_per_socket else 0
    return model, physical


def _cpu_simd(proc_cpuinfo: str | None) -> str | None:
    if platform.system().strip().lower() != "linux" or not proc_cpuinfo:
        return None
    try:
        from outfall.core.runners.llama_release import _simd_tier, cpu_simd_flags
    except Exception:  # noqa: BLE001 - a probe must never crash the app
        return None
    machine = platform.machine().strip().lower()
    if machine in ("x86_64", "amd64", "x64"):
        arch = "x64"
    elif machine in ("arm64", "aarch64"):
        arch = "arm64"
    else:
        arch = machine
    return _simd_tier(arch, cpu_simd_flags(proc_cpuinfo=proc_cpuinfo))


def _parse_sysctl_cpu(output: str) -> tuple[int, int, str | None]:
    """Physical cores, logical cores and model from `sysctl -n` lines."""
    lines = [line.strip() for line in output.splitlines()]
    physical = _positive_int(lines[0]) if lines else 0
    logical = _positive_int(lines[1]) if len(lines) > 1 else 0
    model = _clean_label(" ".join(line for line in lines[2:] if line)) if len(lines) > 2 else None
    return physical, logical, model


def _macos_cpu() -> tuple[int, int, str | None]:
    if _platform_os() != "macos":
        return 0, 0, None
    output = _run_cmd(
        ["sysctl", "-n", "hw.physicalcpu", "hw.logicalcpu", "machdep.cpu.brand_string"]
    )
    if not output:
        return 0, int(os.cpu_count() or 0), None
    physical, logical, model = _parse_sysctl_cpu(output)
    if logical <= 0:
        logical = int(os.cpu_count() or 0)
    return physical, logical, model


def _parse_wmi_cpu(output: str) -> tuple[str | None, int, int]:
    """CPU model, physical cores and logical cores from Win32_Processor JSON."""
    try:
        data = json.loads(output)
    except ValueError:
        return None, 0, 0
    entries = data if isinstance(data, list) else [data]
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if "NumberOfCores" not in entry and "NumberOfLogicalProcessors" not in entry:
            continue
        model = _clean_label(entry.get("Name"))
        physical = _positive_int(entry.get("NumberOfCores"))
        logical = _positive_int(entry.get("NumberOfLogicalProcessors"))
        if model or physical or logical:
            return model, physical, logical
    return None, 0, 0


def _windows_cpu() -> tuple[str | None, int, int]:
    if _platform_os() != "windows":
        return None, 0, 0
    exe = shutil.which("powershell") or shutil.which("powershell.exe") or "powershell"
    output = _run_cmd(
        [
            exe,
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Get-CimInstance Win32_Processor "
            "| Select-Object Name,NumberOfCores,NumberOfLogicalProcessors "
            "| ConvertTo-Json -Compress",
        ]
    )
    if not output:
        return None, 0, 0
    return _parse_wmi_cpu(output)


def _windows_processor_feature(feature: int) -> bool | None:
    """Ask kernel32.IsProcessorFeaturePresent; None when the API cannot be asked."""
    try:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return None
        kernel32 = getattr(windll, "kernel32", None)
        if kernel32 is None:
            return None
        probe_feature = getattr(kernel32, "IsProcessorFeaturePresent", None)
        if probe_feature is None:
            return None
        return bool(probe_feature(feature))
    except Exception:  # noqa: BLE001 - a probe must never crash the app
        return None


def _windows_simd() -> str | None:
    """x86 SIMD tier from Windows processor feature bits (39/40/41)."""
    avx = _windows_processor_feature(39)
    if avx is None:
        return None
    if _windows_processor_feature(41):
        return "avx512"
    if _windows_processor_feature(40):
        return "avx2"
    if avx:
        return "avx"
    return "none"


def _cpu_cores() -> int:
    # `sched_getaffinity` exists only on some platforms (not Windows), so look
    # it up dynamically; mypy's linux-stub run would otherwise flag the
    # guarded access as missing on Windows.
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        try:
            return len(affinity(0))
        except OSError:
            pass
    return os.cpu_count() or 1


def _mem_gb() -> float:
    """Total physical RAM in GB, on Linux, macOS and Windows.

    `/proc/meminfo` is Linux-only; Windows previously came back as 0 GB
    ("? GB" in the dashboard). POSIX falls back to `sysconf`; Windows asks the
    Win32 API through ctypes, no dependency needed.
    """
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    sysconf = getattr(os, "sysconf", None)
    if sysconf is not None:
        try:
            page = int(sysconf("SC_PAGE_SIZE"))
            pages = int(sysconf("SC_PHYS_PAGES"))
            if page > 0 and pages > 0:
                return page * pages / 1024 / 1024 / 1024
        except (ValueError, OSError, KeyError):
            pass
    try:
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        windll = getattr(ctypes, "windll", None)
        if windll is not None and windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return float(status.ullTotalPhys) / 1024 / 1024 / 1024
    except Exception:  # noqa: BLE001 - a probe must never crash the app
        pass
    return 0.0


def _detect_accelerator(mem_gb: float) -> tuple[dict | None, str | None]:
    """Return (info, backend), preferring cuda > metal > vulkan.

    An NVIDIA GPU whose driver is older than CUDA 12 (or whose driver truth is
    unknown at the old tier) still gets vendor/driver fields; backend falls to
    `vulkan` when `cuda_major == 0` so we never launch a CUDA build the driver
    cannot load.
    """
    nvidia = _nvidia_smi_info() or _nvidia_fallback_info()
    if nvidia is not None:
        major = int(nvidia["cuda_major"]) if "cuda_major" in nvidia else 12
        return nvidia, ("cuda" if major > 0 else "vulkan")
    apple = _apple_metal_info(mem_gb)
    if apple is not None:
        return apple, "metal"
    vulkan = _vulkaninfo_info()
    sysfs = _sysfs_vulkan_info()
    if vulkan is None:
        vulkan = sysfs
    elif sysfs is not None and vulkan["memory_gb"] == 0 and sysfs["memory_gb"] > 0:
        # `vulkaninfo --summary` omits memory heaps; sysfs knows the VRAM size.
        merged = {**sysfs, **vulkan}
        merged["memory_gb"] = sysfs["memory_gb"]
        merged["free_memory_gb"] = vulkan.get("free_memory_gb", 0.0)
        merged["count"] = vulkan.get("count", sysfs.get("count", 1))
        if not merged.get("vendor"):
            merged["vendor"] = sysfs.get("vendor")
        vulkan = merged
    if vulkan is None:
        vulkan = _wmi_video_info()
    if vulkan is not None:
        return vulkan, "vulkan"
    return None, None


def probe() -> HardwareProbe:
    mem = _mem_gb()
    os_name = _platform_os()
    arch_name = _platform_arch()
    cpuinfo = _read_text("/proc/cpuinfo")
    info, backend = _detect_accelerator(mem)

    cpu_model: str | None = None
    physical_cores = 0
    logical: int | None = None
    if os_name == "linux":
        cpu_model, physical_cores = _parse_cpuinfo(cpuinfo or "")
    elif os_name == "macos":
        physical_cores, mac_logical, cpu_model = _macos_cpu()
        if mac_logical > 0:
            logical = mac_logical
    elif os_name == "windows":
        win_model, win_physical, win_logical = _windows_cpu()
        cpu_model = win_model
        physical_cores = win_physical
        if win_logical > 0:
            logical = win_logical

    if os_name == "linux":
        simd = _cpu_simd(cpuinfo)
    elif os_name == "windows":
        simd = _windows_simd()
    else:
        simd = None

    if info is not None:
        vendor = info.get("vendor")
        driver = info.get("driver")
        cuda_major = int(info.get("cuda_major") or 0)
        raw_cap = info.get("compute_cap")
        compute_cap = _clean_compute_cap(raw_cap) if isinstance(raw_cap, str) else None
    else:
        vendor = None
        driver = None
        cuda_major = 0
        compute_cap = None
    accelerators = _accelerator_choices(vendor, backend, os_name, arch_name, cuda_major)
    gpu = info is not None
    return HardwareProbe(
        gpu=gpu,
        gpu_name=info["name"] if info else None,
        gpu_memory_gb=_finite_nonneg(info["memory_gb"]) if info else 0.0,
        cpu_cores=logical if logical else _cpu_cores(),
        cuda_available=backend == "cuda",
        mem_gb=_finite_nonneg(mem),
        gpu_backend=backend,
        gpu_free_memory_gb=_finite_nonneg(info.get("free_memory_gb", 0.0)) if info else 0.0,
        gpu_count=int(info.get("count", 0)) if info else 0,
        vulkan=backend == "vulkan",
        metal=backend == "metal",
        simd=simd,
        cpu_model=cpu_model,
        physical_cores=physical_cores,
        gpu_vendor=vendor if isinstance(vendor, str) else None,
        gpu_driver=driver if isinstance(driver, str) else None,
        cuda_major=cuda_major,
        compute_cap=compute_cap,
        accelerators=accelerators,
    )


_HW_CACHE_SECONDS = 20.0
_hw_cached: HardwareProbe | None = None
_hw_cached_at = 0.0


async def probe_async(max_age: float = _HW_CACHE_SECONDS, *, force: bool = False) -> HardwareProbe:
    """`probe()` without blocking the event loop, cached for a dashboard refresh.

    `nvidia-smi` can take seconds. Called synchronously from an API handler it
    froze every streaming completion on the gateway while the panel refreshed.
    The cache is 20 s: hardware does not change between two page loads, and a
    probe that is stale by seconds is still true about the machine. `force=True`
    refreshes immediately (used after runtime acquisition and by refresh).
    """
    global _hw_cached, _hw_cached_at
    now = time.monotonic()
    if not force and _hw_cached is not None and now - _hw_cached_at < max_age:
        return _hw_cached
    result = await asyncio.to_thread(probe)
    _hw_cached = result
    _hw_cached_at = now
    return result


def default_n_gpu_layers(hw: HardwareProbe) -> int:
    """-1 (auto/offload-everything) when a GPU exists, else 0 (CPU-only)."""
    return -1 if hw.gpu else 0


def default_n_ctx(hw: HardwareProbe) -> int:
    return 8192 if hw.gpu else 4096


def default_cpu_threads(hw: HardwareProbe) -> int:
    """Threads for `-t`: physical cores when known, else logical, bounded.

    Physical cores avoid oversubscribing SMT by default; a machine where the
    count is unknown (non-Linux) falls back to the logical count. Always at
    least 1 and never above the logical core count.
    """
    logical = hw.cpu_cores if hw.cpu_cores and hw.cpu_cores > 0 else 1
    threads = hw.physical_cores if hw.physical_cores and hw.physical_cores > 0 else logical
    return max(1, min(threads, logical))


# ---------------------------------------------------------------------------
# viability advisory
# ---------------------------------------------------------------------------

# Rough decode throughput (tokens/sec) for a 4-bit quantised model on CPU-only
# hardware. Deliberately conservative: these are *floor* estimates for a modern
# laptop-class CPU, so a machine that lands below them is genuinely too slow.
_CPU_TOKENS_PER_SEC_PER_BILLION = 0.32
_HEAVY_MODEL_B = 7.0


def _parse_billions(model_id: str) -> float:
    """Pull the parameter count out of ids like `qwen2.5:7b` / `qwen3:4b`."""
    tail = model_id.split(":")[-1].lower()
    digits = ""
    for ch in tail:
        if ch.isdigit() or ch == ".":
            digits += ch
        elif digits and ch in "bm":
            break
    try:
        n = float(digits)
    except ValueError:
        return 0.0
    if tail.endswith("m"):
        return n / 1000.0
    if tail.endswith("b") or n >= 1:
        return n
    return n


def estimate_cpu_tps(model_id: str, hw: HardwareProbe) -> float | None:
    """Estimated decode tokens/sec for `model_id` on this CPU. None if unknown."""
    billions = _parse_billions(model_id)
    if billions <= 0:
        return None
    cores = hw.cpu_cores or 1
    scale = cores / 4.0
    if scale < 0.25:
        scale = 0.25
    return round(_CPU_TOKENS_PER_SEC_PER_BILLION * billions * scale, 2)


def advise(hw: HardwareProbe, model_id: str | None = None) -> dict[str, Any]:
    """Warn before the user picks a worker this machine cannot actually run.

    Detection alone was not enough: the panel would happily let someone select a
    1.7B model on a machine that decodes at ~1 token/sec and discover it only
    when a single question takes minutes.
    """
    warnings: list[str] = []
    tps = estimate_cpu_tps(model_id, hw) if model_id else None

    if hw.gpu:
        if model_id and tps is not None:
            warnings.append(
                f"GPU detected ({hw.gpu_name or 'unknown'}, {hw.gpu_memory_gb:.0f}GB) — "
                f"{model_id} should run comfortably."
            )
    else:
        msg = (
            "No GPU detected — the worker will run on CPU. A typical reply takes "
            f"tens of seconds{'' if tps is None else f' (about {tps:g} tokens/sec for {model_id})'}."
        )
        warnings.append(msg)
        if hw.cpu_cores and hw.cpu_cores <= 2:
            warnings.append(
                f"Only {hw.cpu_cores} CPU threads available — expect minutes per turn. "
                "Use a 0.5B–1.5B worker, or run the worker on another machine and connect over the API."
            )
        if hw.mem_gb and hw.mem_gb < 8 and model_id:
            billions = _parse_billions(model_id)
            if billions >= _HEAVY_MODEL_B:
                warnings.append(
                    f"{model_id} needs roughly {billions * 0.8:.0f}GB of RAM but this machine has "
                    f"{hw.mem_gb:.0f}GB — expect swapping. Pick something smaller."
                )
        if tps is not None and tps < 2.0 and model_id:
            warnings.append(
                f"Estimated {tps:g} tokens/sec for {model_id}: interactive use will feel broken. "
                "Prefer a smaller worker for this machine."
            )

    return {
        "gpu": hw.gpu,
        "cpuCores": hw.cpu_cores,
        "memGb": round(hw.mem_gb, 1),
        "estimatedTokensPerSec": tps,
        "warnings": warnings,
    }


__all__ = [
    "HardwareProbe",
    "advise",
    "default_cpu_threads",
    "default_n_ctx",
    "default_n_gpu_layers",
    "estimate_cpu_tps",
    "probe",
    "probe_async",
]
