"""Acquiring `llama-server` — the price of one runner, paid deliberately.

One runner means outfall owns the binary matrix: OS × architecture ×
accelerator × SIMD level (docs/history/ROADMAP.md §1). This module is that ownership,
and it is deliberately split from `llamacpp.py`, which *runs* a server it was
handed. Here we decide which build this machine can run, get it, and prove it
executes before anything depends on it.

Three decisions shape the code.

**The asset is resolved, not constructed.** Upstream's asset names drift
between builds — `.zip` became `.tar.gz`, the Windows CUDA tag has been both
`cu12` and `cuda-12.4`, and Linux has been labelled both `linux` and `ubuntu`.
Building a filename from a template works until a build renames something and
then 404s at install time, on a user's machine, with no way to tell a renamed
asset from a deleted release. So we read the release's actual asset list and
match a *pattern* against it, and when nothing matches we say what the release
does contain.

**The build is pinned**, and it is the same pin the codespace host uses. That is
what makes a measurement taken on one transferable to the other: the rope-factor
cliff that turns tool calls into prose is a property of a particular llama.cpp
build and GGUF, so "the worker scored 37.5" means nothing without naming the
runtime it scored on (docs/WORKER-CONTRACT.md §5).

**A binary is proven before it is adopted.** `--version` is run first, and a
machine that cannot execute the build is detected *before* a 100 MB download
where possible. This is the same trap `docs/FAILURES.md` records for the
quantiser probe: a tool that exits non-zero may be working fine (`--help` often
exits 1), while a tool that dies on a loader error or an illegal instruction has
told you something fatal. Exit status alone is not the signal.

**Running is not the same as running on the accelerator.** A CUDA build with no
CUDA runtime loaded starts, binds, answers, and generates — on the CPU, with no
error at any level. Measured on a Colab T4: 2.7 tok/s instead of ~50, and both
`--version` and a one-token completion pass. So an accelerated build is asked
what devices it sees (`--list-devices`) before it is adopted, and a build chosen
for an accelerator that exposes none is refused. The CUDA runtime is published
separately as `cudart-llama-…`; when a CUDA build cannot see its device the
companion is fetched and unpacked beside it, then the question is asked again
(docs/history/ROADMAP.md §1, R23 — ask the runtime what it did).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import tarfile
import tempfile
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import httpx

#: The llama.cpp build the product runs. Shared with the codespace host so both
#: serve the worker on the same runtime; a measurement on one therefore means
#: something on the other.
PINNED_BUILD = "b13710"

#: The worker model the product ships, and the context it is served at. Shared
#: with the codespace host (`codespace.py`) so the two serve the same thing:
#: `nCtx` above phi4-mini's `rope.scaling.original_context_length` makes
#: llama.cpp pick the long-rope factors and tool calls come back as prose —
#: measured 15/15 at 4096 vs 0/20 at 8192 (docs/MODEL-RUNNERS.md).
DEFAULT_WORKER_MODEL_URL = (
    "https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF/resolve/main/Phi-4-mini-instruct-Q4_K_M.gguf"
)
DEFAULT_WORKER_MODEL_ID = "phi4-mini-Q4_K_M.gguf"
DEFAULT_WORKER_N_CTX = 4096

RELEASE_REPO = "ggml-org/llama.cpp"
RELEASE_API = "https://api.github.com/repos/{repo}/releases/tags/{build}"
RELEASE_DOWNLOAD = "https://github.com/{repo}/releases/download/{build}/{asset}"

#: A release tag/build id is a single path segment; anything else (a slash,
#: `..`, an absolute path) must never reach a URL or a runtime cache path.
_BUILD_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _validate_build(build: str) -> str:
    if not isinstance(build, str) or ".." in build or not _BUILD_RE.fullmatch(build):
        raise ValueError(f"invalid llama.cpp build id: {build!r}")
    return build

#: Known-good digests, keyed by asset name. Verification is enforced for an
#: asset listed here and skipped — loudly — for one that is not, because a
#: fabricated digest is worse than an absent one. Pinning the build is the
#: integrity floor; fill this in when a deployment pins its own.
KNOWN_DIGESTS: dict[str, str] = {}

#: Per (os, arch): ordered (accelerator, variant, pattern) rows matching
#: upstream's real asset names (ADR-014, build b13710). Patterns are anchored
#: to `^llama-…-bin-` and to the archive suffix, so CPU patterns never match
#: CUDA/Vulkan/SYCL/OpenVINO/ROCm/s390x/snapdragon/android assets and the
#: `cudart-llama-…` runtime companions (same archive tail, no `llama-server`)
#: never match any build row. `macos/x64` is deliberately absent: upstream
#: publishes no asset for it.
_LLAMA_BUILD = r"^llama-(?:[\w.]+-)?bin-"
_ASSET_PREFERENCE: dict[tuple[str, str], tuple[tuple[str, str, str], ...]] = {
    ("linux", "x64"): (
        ("cuda", "cuda-13.5", _LLAMA_BUILD + r"(?:ubuntu|linux)-cuda-13\.5-x64\.tar\.gz$"),
        ("cuda", "cuda-13", _LLAMA_BUILD + r"(?:ubuntu|linux)-cuda-13(?:\.\d+)?-x64\.tar\.gz$"),
        ("cuda", "cuda-12.8", _LLAMA_BUILD + r"(?:ubuntu|linux)-cuda-12\.8-x64\.tar\.gz$"),
        ("cuda", "cuda-12", _LLAMA_BUILD + r"(?:ubuntu|linux)-cuda-12(?:\.\d+)?-x64\.tar\.gz$"),
        ("vulkan", "vulkan", _LLAMA_BUILD + r"(?:ubuntu|linux)-vulkan-x64\.tar\.gz$"),
        ("sycl", "sycl-fp16", _LLAMA_BUILD + r"(?:ubuntu|linux)-sycl-fp16-x64\.tar\.gz$"),
        ("sycl", "sycl-fp32", _LLAMA_BUILD + r"(?:ubuntu|linux)-sycl-fp32-x64\.tar\.gz$"),
        ("openvino", "openvino", _LLAMA_BUILD + r"(?:ubuntu|linux)-openvino-[\w.]+-x64\.tar\.gz$"),
        ("cpu", "cpu", _LLAMA_BUILD + r"(?:ubuntu|linux)-x64\.(?:tar\.gz|zip)$"),
    ),
    ("linux", "arm64"): (
        ("cuda", "cuda-13.5", _LLAMA_BUILD + r"(?:ubuntu|linux)-cuda-13\.5-arm64\.tar\.gz$"),
        ("cuda", "cuda-13", _LLAMA_BUILD + r"(?:ubuntu|linux)-cuda-13(?:\.\d+)?-arm64\.tar\.gz$"),
        ("vulkan", "vulkan", _LLAMA_BUILD + r"(?:ubuntu|linux)-vulkan-arm64\.tar\.gz$"),
        ("snapdragon", "snapdragon", _LLAMA_BUILD + r"(?:ubuntu|linux)-arm64-snapdragon\.tar\.gz$"),
        ("cpu", "cpu", _LLAMA_BUILD + r"(?:ubuntu|linux)-arm64\.tar\.gz$"),
    ),
    ("linux", "s390x"): (
        ("cpu", "s390x-26.04", _LLAMA_BUILD + r"(?:ubuntu|linux)-26\.04-s390x\.tar\.gz$"),
        ("cpu", "s390x", _LLAMA_BUILD + r"(?:ubuntu|linux)-s390x\.tar\.gz$"),
    ),
    ("windows", "x64"): (
        ("cuda", "cuda-13.5", _LLAMA_BUILD + r"win-cu(?:da)?-?13(?:\.\d+)?-x64\.zip$"),
        ("cuda", "cuda-12.4", _LLAMA_BUILD + r"win-cu(?:da)?-?12(?:\.\d+)?-x64\.zip$"),
        ("vulkan", "vulkan", _LLAMA_BUILD + r"win-vulkan-x64\.zip$"),
        ("rocm", "rocm-10.0", _LLAMA_BUILD + r"win-rocm-[\w.]+-x64\.zip$"),
        ("sycl", "sycl", _LLAMA_BUILD + r"win-sycl-x64\.zip$"),
        ("openvino", "openvino", _LLAMA_BUILD + r"win-openvino-[\w.]+-x64\.zip$"),
        ("cpu", "cpu", _LLAMA_BUILD + r"win-cpu-x64\.zip$"),
    ),
    ("windows", "arm64"): (
        ("cuda", "cuda-13.5", _LLAMA_BUILD + r"win-cu(?:da)?-?13(?:\.\d+)?-arm64\.zip$"),
        ("vulkan", "vulkan", _LLAMA_BUILD + r"win-vulkan-arm64\.zip$"),
        ("opencl", "opencl-adreno", _LLAMA_BUILD + r"win-opencl-adreno-arm64\.zip$"),
        ("cpu", "cpu", _LLAMA_BUILD + r"win-cpu-arm64\.zip$"),
    ),
    # Metal is compiled into the macOS arm64 build; there is no separate asset.
    # macos/x64 is absent on purpose: upstream publishes no build for it.
    ("macos", "arm64"): (("metal", "metal", _LLAMA_BUILD + r"macos-arm64\.tar\.gz$"),),
}

#: Accelerators that need a GPU to be present. Retained for gating logic; an
#: explicit `accelerator=` override is still honoured on any target.
_GPU_ACCELERATORS = frozenset(
    {"cuda", "vulkan", "metal", "rocm", "sycl", "openvino", "opencl", "snapdragon"}
)

#: Archive suffixes we can unpack. Ordered longest-first so `.tar.gz` is not
#: mistaken for `.gz`.
_ARCHIVE_SUFFIXES = (".tar.gz", ".tar.xz", ".tar.bz2", ".tgz", ".zip")


@dataclass(frozen=True)
class Target:
    """What this machine can run.

    `simd` is the highest x86 SIMD tier the CPU advertises, or None where the
    question does not apply (Apple Silicon, arm64) or cannot be answered on
    this platform. None is not "fine": `unsupported_reason` treats an unknown
    x64 tier as unknown rather than assuming AVX2.
    """

    os: str
    arch: str
    simd: str | None
    gpu: bool
    gpu_name: str | None = None
    #: Which accelerator the GPU is: "cuda", "vulkan", "metal", "rocm",
    #: "sycl", "openvino", "opencl", "snapdragon" or "cpu". None keeps the
    #: original NVIDIA-class behaviour (any GPU → cuda preferred).
    gpu_backend: str | None = None
    #: GPU vendor ("nvidia"|"amd"|"intel"|"apple"|"qualcomm") when known.
    gpu_vendor: str | None = None
    #: CUDA major the driver supports: 13, 12 or 0 (older / unsupported).
    cuda_major: int = 0
    #: NVIDIA compute capability ("5.2", "8.9", ...) when the probe knows it.
    #: CUDA 13 dropped GPUs below 7.5, so a newer driver alone must not pick 13.
    compute_cap: str | None = None

    def __post_init__(self) -> None:
        # Direct-constructor users may pass an accelerator alias/variant
        # (`hip`, `rocm-10.0`, `opencl-adreno`, `sycl-fp16`, `cuda-13.5`).
        # Normalise it to the canonical backend so matching never falls into
        # the wrong (CUDA) chain.
        backend = _normalise_backend(self.gpu_backend)
        if backend != self.gpu_backend:
            object.__setattr__(self, "gpu_backend", backend)
        vendor = (self.gpu_vendor or "").strip().lower() or None
        if vendor != self.gpu_vendor:
            object.__setattr__(self, "gpu_vendor", vendor)
        cap = _normalise_compute_cap(self.compute_cap)
        if cap != self.compute_cap:
            object.__setattr__(self, "compute_cap", cap)

    def key(self) -> tuple[str, str]:
        return (self.os, self.arch)

    def describe(self) -> str:
        bits = [self.os, self.arch]
        if self.simd:
            bits.append(self.simd)
        if self.gpu:
            label = self.gpu_name or "yes"
            if self.gpu_backend:
                label = f"{label} ({self.gpu_backend})"
            bits.append(f"gpu={label}")
        else:
            bits.append("cpu-only")
        if self.gpu_vendor:
            bits.append(f"vendor={self.gpu_vendor}")
        if self.cuda_major:
            bits.append(f"cuda={self.cuda_major}")
        if self.compute_cap:
            bits.append(f"cc={self.compute_cap}")
        return " / ".join(bits)


# ---------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------


def _normalise_os(system: str) -> str:
    s = system.strip().lower()
    if s == "darwin":
        return "macos"
    if s.startswith("win"):
        return "windows"
    return s or "unknown"


def _normalise_arch(machine: str) -> str:
    m = machine.strip().lower()
    if m in ("x86_64", "amd64", "x64"):
        return "x64"
    if m in ("arm64", "aarch64"):
        return "arm64"
    return m or "unknown"


def cpu_simd_flags(*, proc_cpuinfo: str | None = None) -> frozenset[str]:
    """x86 SIMD feature flags this CPU advertises, lowercased.

    Linux only, from /proc/cpuinfo. Returns an empty set elsewhere, which
    callers must read as "unknown", never as "absent" — the difference decides
    whether a download is refused or merely unverified.
    """
    text = proc_cpuinfo
    if text is None:
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            return frozenset()
    flags: set[str] = set()
    for line in text.splitlines():
        name, _, value = line.partition(":")
        if name.strip().lower() in ("flags", "features"):
            flags.update(tok.lower() for tok in value.split())
    return frozenset(flags)


def _simd_tier(arch: str, flags: frozenset[str]) -> str | None:
    if arch != "x64" or not flags:
        return None
    if "avx512f" in flags:
        return "avx512"
    if "avx2" in flags:
        return "avx2"
    if "avx" in flags:
        return "avx"
    return "none"


def _normalise_cuda_major(value: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    if number >= 13:
        return 13
    if number >= 12:
        return 12
    return 0


def _normalise_compute_cap(value: str | None) -> str | None:
    """A valid NVIDIA compute capability like `5.2`; invalid/junk -> None."""
    if not isinstance(value, str):
        return None
    cap = value.strip()
    match = re.fullmatch(r"(\d{1,2})\.(\d)", cap)
    if match is None:
        return None
    major = int(match.group(1))
    if major < 1 or major > 20:
        return None
    return cap


def detect_target(
    *,
    gpu: bool = False,
    gpu_name: str | None = None,
    gpu_backend: str | None = None,
    system: str | None = None,
    machine: str | None = None,
    proc_cpuinfo: str | None = None,
    gpu_vendor: str | None = None,
    cuda_major: int = 0,
    compute_cap: str | None = None,
) -> Target:
    """Describe this machine. Every input is injectable so tests stay hermetic.

    `gpu` comes from the caller rather than being probed here, so this module
    does not duplicate `hardware.probe()` — and so a test can describe a box it
    is not running on. `gpu_backend` narrows the asset tier (`cuda` / `vulkan` /
    `metal` / …); leaving it None with `gpu=True` keeps the NVIDIA-class default
    (cuda preferred, then vulkan). `gpu_vendor`, `cuda_major` and `compute_cap`
    carry the probe's vendor/driver/GPU verdict so asset selection picks a CUDA
    tier the card can actually execute.
    """
    os_name = _normalise_os(system if system is not None else platform.system())
    arch = _normalise_arch(machine if machine is not None else platform.machine())
    flags = cpu_simd_flags(proc_cpuinfo=proc_cpuinfo) if os_name == "linux" else frozenset()
    backend = (gpu_backend or "").strip().lower() or None
    vendor = (gpu_vendor or "").strip().lower() or None
    return Target(
        os=os_name,
        arch=arch,
        simd=_simd_tier(arch, flags),
        gpu=gpu,
        gpu_name=gpu_name,
        gpu_backend=backend,
        gpu_vendor=vendor,
        cuda_major=_normalise_cuda_major(cuda_major),
        compute_cap=_normalise_compute_cap(compute_cap),
    )


def unsupported_reason(target: Target) -> str | None:
    """Why no upstream build is *published* for `target`, or None if one is.

    This answers availability, not capability. It used to refuse every x64 CPU
    without AVX2 on the theory that upstream builds are compiled for AVX2/FMA —
    and that stopped being true when llama.cpp began shipping per-microarchitecture
    CPU backends (`libggml-cpu-ivybridge.so` and friends) and dispatching at
    runtime. Measured on the development box (Ivy Bridge, AVX but no AVX2/FMA):
    b11724 loads a model and generates. Predicting from CPU flags refused a
    download that works, so the question "can this machine execute it?" is left
    to `smoke_test`, which runs the binary and classifies a real SIGILL.

    Refusing a *platform* upstream does not publish for is still done here: the
    alternative is fetching ~100 MB to discover there was nothing to fetch.
    """
    if target.key() not in _ASSET_PREFERENCE:
        return (
            f"no upstream llama.cpp build is published for {target.os}/{target.arch}. "
            "Build from source and point OUTFALL_LLAMACPP_BIN at the result."
        )
    return None


# ---------------------------------------------------------------------------
# choosing the asset
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AssetChoice:
    """A release asset chosen for a target.

    `accelerator` is always the build's *actual* backend tier, normalised
    (`cuda|vulkan|metal|rocm|sycl|openvino|opencl|snapdragon|cpu`).
    `variant` names the concrete upstream build (e.g. `cuda-13.5`,
    `cuda-12.8`, `rocm-10.0`, `sycl-fp16`, `openvino-2026.5.1`,
    `opencl-adreno`, `s390x-26.04`). `requested_accelerator` is set with a note
    when the caller asked for a different tier and only another build is
    published — currently `accelerator="cpu"` on macOS/arm64, where the only
    asset is the Metal-compiled build. It is acquired and used in CPU mode
    rather than mislabelled "cpu".
    """

    name: str
    accelerator: str
    url: str
    requested_accelerator: str | None = None
    note: str | None = None
    variant: str | None = None


#: Explicit `--accelerator` aliases → (canonical accelerator, selector).
#: Selector None matches any variant of that accelerator in matrix order;
#: `tier:N` matches every CUDA variant of major N; an exact string matches one
#: matrix variant; `auto` on cuda resolves from the target's CUDA major/arch.
_ACCELERATOR_REQUESTS: dict[str, tuple[str, str | None]] = {
    "cuda": ("cuda", "auto"),
    "cuda-13": ("cuda", "tier:13"),
    "cuda-12": ("cuda", "tier:12"),
    "cuda-13.5": ("cuda", "cuda-13.5"),
    "cuda-12.8": ("cuda", "cuda-12.8"),
    "cuda-12.4": ("cuda", "cuda-12.4"),
    "rocm": ("rocm", None),
    "rocm-10.0": ("rocm", "rocm-10.0"),
    "hip": ("rocm", None),
    "sycl": ("sycl", None),
    "sycl-fp16": ("sycl", "sycl-fp16"),
    "sycl-fp32": ("sycl", "sycl-fp32"),
    "openvino": ("openvino", None),
    "opencl": ("opencl", None),
    "opencl-adreno": ("opencl", "opencl-adreno"),
    "adreno": ("opencl", None),
    "snapdragon": ("snapdragon", None),
    "vulkan": ("vulkan", None),
    "metal": ("metal", None),
    "cpu": ("cpu", None),
}


def _parse_explicit(accelerator: str) -> tuple[str, str | None] | None:
    raw = accelerator.strip().lower()
    if not raw:
        return None
    return _ACCELERATOR_REQUESTS.get(raw)


#: Every accelerator name/alias the resolver accepts, in declaration order.
#: CLI/API allowlists read this so they cannot drift from the resolver.
SUPPORTED_ACCELERATORS: tuple[str, ...] = tuple(_ACCELERATOR_REQUESTS)


def _normalise_accelerator(value: str | None) -> str | None:
    raw = (value or "").strip().lower()
    if not raw:
        return None
    parsed = _parse_explicit(raw)
    return parsed[0] if parsed is not None else raw


def _normalise_backend(value: str | None) -> str | None:
    """Canonical backend for `Target.gpu_backend` (aliases/variants collapse)."""
    raw = (value or "").strip().lower()
    if not raw:
        return None
    parsed = _parse_explicit(raw)
    return parsed[0] if parsed is not None else raw


def _target_cuda_major(target: Target) -> int:
    try:
        major = int(target.cuda_major)
    except (TypeError, ValueError):
        return 0
    return major if major >= 0 else 0


def _target_compute_cap(target: Target) -> tuple[int, int] | None:
    raw = getattr(target, "compute_cap", None)
    if not isinstance(raw, str):
        return None
    match = re.fullmatch(r"(\d{1,2})\.(\d)", raw.strip())
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def _cuda_selector(target: Target) -> str:
    """CUDA asset tier for `target`: 13 only when the GPU can execute it.

    CUDA 13 dropped Maxwell, Pascal and Volta (compute capability below 7.5).
    A current driver on such a card still reports a CUDA 13 major, and the
    13.x build loads until the first kernel call, then dies. When the probe
    knows the compute capability, it caps the tier at 12.
    """
    if target.arch == "arm64":
        return "tier:13"
    cap = _target_compute_cap(target)
    if cap is not None and cap < (7, 5):
        return "tier:12"
    if _target_cuda_major(target) >= 13:
        return "tier:13"
    return "tier:12"


def _matrix_entries(
    preference: Sequence[tuple[str, str, str]],
    accelerator: str,
    selector: str | None,
) -> list[tuple[str, str, str]]:
    entries: list[tuple[str, str, str]] = []
    for entry_accel, variant, fragment in preference:
        if entry_accel != accelerator:
            continue
        if selector is not None:
            if selector.startswith("tier:"):
                tier = selector.split(":", 1)[1]
                if not re.match(rf"^cuda-{re.escape(tier)}(?:\.|$)", variant):
                    continue
            elif variant != selector:
                continue
        entries.append((entry_accel, variant, fragment))
    return entries


def _variant_label(accelerator: str, entry_variant: str, name: str) -> str:
    lower = name.lower()
    if accelerator == "cuda":
        match = re.search(r"cuda-(\d+(?:\.\d+)*)", lower)
        if match is not None:
            return f"cuda-{match.group(1)}"
        match = re.search(r"-cu(\d+(?:\.\d+)*)-", lower)
        if match is not None:
            return f"cuda-{match.group(1)}"
        return entry_variant
    if accelerator == "openvino":
        match = re.search(r"openvino-([\w.]+)", lower)
        return f"openvino-{match.group(1)}" if match is not None else entry_variant
    if accelerator == "rocm":
        match = re.search(r"rocm-([\w.]+)", lower)
        return f"rocm-{match.group(1)}" if match is not None else entry_variant
    if accelerator == "sycl":
        if "sycl-fp16" in lower:
            return "sycl-fp16"
        if "sycl-fp32" in lower:
            return "sycl-fp32"
        return "sycl"
    if accelerator == "opencl":
        if "adreno" in lower:
            return "opencl-adreno"
        return "opencl"
    return entry_variant


def _match_entry(
    archives: Sequence[str],
    entries: Sequence[tuple[str, str, str]],
    *,
    build: str,
    repo: str,
    requested_accelerator: str | None = None,
    note: str | None = None,
) -> AssetChoice | None:
    for accel, variant, fragment in entries:
        pattern = re.compile(fragment, re.IGNORECASE)
        for name in archives:
            if pattern.search(name):
                return AssetChoice(
                    name=name,
                    accelerator=accel,
                    url=RELEASE_DOWNLOAD.format(repo=repo, build=build, asset=name),
                    requested_accelerator=requested_accelerator,
                    note=note,
                    variant=_variant_label(accel, variant, name),
                )
    return None


def _auto_specs(target: Target, backend: str | None) -> list[tuple[str, str | None]]:
    """Ordered (accelerator, selector) candidates for an automatic acquisition."""
    key = target.key()
    backend = _normalise_backend(backend)
    if key == ("macos", "arm64") and backend in (None, "metal"):
        # Metal is the only upstream Mac asset; it is used for CPU mode too.
        return [("metal", None)]
    effective = backend
    if effective is None:
        vendor = (target.gpu_vendor or "").strip().lower() or None
        if vendor == "nvidia":
            effective = "cuda"
        elif vendor == "apple":
            effective = "metal"
        elif vendor in ("amd", "intel", "qualcomm"):
            effective = "vulkan"
        elif target.gpu:
            effective = "cuda"  # NVIDIA-class default for an unclassified GPU
    if effective is None:
        return [("cpu", None)]
    if effective not in _GPU_ACCELERATORS | {"cpu"}:
        # An unknown explicit backend must not fall into the CUDA chain.
        return [("vulkan", None), ("cpu", None)] if target.gpu else [("cpu", None)]
    if effective == "cuda":
        return [("cuda", _cuda_selector(target)), ("vulkan", None), ("cpu", None)]
    if effective == "rocm":
        return [("rocm", None), ("vulkan", None), ("cpu", None)]
    if effective == "sycl":
        sycl_selector: str | None = (
            "sycl-fp16"
            if key == ("linux", "x64")
            else "sycl"
            if key == ("windows", "x64")
            else None
        )
        return [("sycl", sycl_selector), ("vulkan", None), ("cpu", None)]
    if effective == "openvino":
        return [("openvino", None), ("vulkan", None), ("cpu", None)]
    if effective == "opencl":
        return [("opencl", None), ("vulkan", None), ("cpu", None)]
    if effective == "snapdragon":
        return [("snapdragon", None), ("cpu", None)]
    if effective == "vulkan":
        return [("vulkan", None), ("cpu", None)]
    if effective == "metal":
        return [("metal", None)]
    if effective == "cpu":
        return [("cpu", None)]
    return [("cpu", None)]


def _build_choices(
    asset_names: Sequence[str],
    target: Target,
    *,
    build: str,
    repo: str,
    accelerator: str | None,
) -> list[AssetChoice]:
    """Every matching candidate for `target`, in acquisition preference order.

    Automatic selection returns the fallback chain (e.g. CUDA → Vulkan → CPU)
    so `acquire` can try the next build when one fails download/smoke/device
    proof. An explicit accelerator request restricts to that tier only.
    """
    preference = _ASSET_PREFERENCE.get(target.key())
    if not preference:
        return []
    _validate_build(build)
    archives = [n for n in asset_names if n.lower().endswith(_ARCHIVE_SUFFIXES)]
    raw = (accelerator or "").strip().lower() or None
    if raw is not None:
        parsed = _parse_explicit(raw)
        if parsed is None:
            return []
        canonical, selector = parsed
        if canonical == "cuda" and selector == "auto":
            selector = _cuda_selector(target)
        # Concrete variant/tier selectors match matrix rows in order; an exact
        # concrete row (e.g. cuda-13.5) comes before its flexible tier row.
        entries = _matrix_entries(preference, canonical, selector)
        if canonical == "cpu":
            choice = _match_entry(archives, entries, build=build, repo=repo)
            if choice is not None:
                return [choice]
            if target.key() == ("macos", "arm64"):
                metal_entries = _matrix_entries(preference, "metal", None)
                metal_choice = _match_entry(archives, metal_entries, build=build, repo=repo)
                if metal_choice is not None:
                    note = (
                        f"no CPU-only llama.cpp asset is published for "
                        f"{target.os}/{target.arch}; using the {metal_choice.accelerator}-compiled "
                        "build in CPU mode"
                    )
                    return [
                        AssetChoice(
                            name=metal_choice.name,
                            accelerator=metal_choice.accelerator,
                            url=metal_choice.url,
                            requested_accelerator="cpu",
                            note=note,
                            variant=metal_choice.variant,
                        )
                    ]
            return []
        choice = _match_entry(archives, entries, build=build, repo=repo)
        return [choice] if choice is not None else []

    backend = _normalise_backend(target.gpu_backend)
    specs: list[tuple[str, str | None]] = (
        [("cpu", None)] if backend == "cpu" else _auto_specs(target, backend)
    )
    choices: list[AssetChoice] = []
    seen: set[str] = set()
    for canonical, selector in specs:
        entries = _matrix_entries(preference, canonical, selector)
        if not entries:
            continue
        choice = _match_entry(archives, entries, build=build, repo=repo)
        if choice is not None and choice.name not in seen:
            seen.add(choice.name)
            choices.append(choice)
    return choices


def choose_asset(
    asset_names: Sequence[str],
    target: Target,
    *,
    build: str = PINNED_BUILD,
    repo: str = RELEASE_REPO,
    accelerator: str | None = None,
) -> AssetChoice | None:
    """Pick the best asset for `target` out of a release's real asset list.

    `accelerator` forces one tier — for the case where Vulkan works on a box
    whose GPU we could not detect, or where CUDA is present but broken. Aliases
    (`cuda-13`, `cuda-12`, `sycl-fp32`, `adreno`, …) restrict to that concrete
    variant, and an explicit non-CPU accelerator never falls back to another
    tier. Without an override the target's `gpu_backend`/`gpu_vendor`/`cuda_major`
    decide the automatic chain (CUDA 13.5/12.8 by driver on x64, Vulkan, CPU).

    An explicit `accelerator="cpu"` never selects a CUDA/Vulkan build. On a
    platform where upstream publishes no CPU asset at all (macOS/arm64 only ships
    the Metal-compiled build), the only build is returned with its real tier in
    `accelerator`, `requested_accelerator="cpu"` and a note saying it is used in
    CPU mode.
    """
    _validate_build(build)
    choices = _build_choices(
        asset_names, target, build=build, repo=repo, accelerator=accelerator
    )
    return choices[0] if choices else None


def _bin_tail(name: str) -> str | None:
    """The `bin-…<archive suffix>` tail shared by a build and its CUDA runtime.

    The pair is not always the same name with a prefix: Linux ships
    `llama-b11724-bin-ubuntu-cuda-12.8-x64.tar.gz` and
    `cudart-llama-b11724-bin-ubuntu-cuda-12.8-x64.tar.gz`, while Windows drops
    the build id from the companion (`cudart-llama-bin-win-cuda-12.4-x64.zip`).
    Everything from `bin-` onward is identical, so that is what is matched.
    """
    match = re.search(r"(bin-.*)$", name, re.IGNORECASE)
    return match.group(1) if match else None


def choose_companion_asset(
    asset_names: Sequence[str],
    choice: AssetChoice,
    *,
    build: str = PINNED_BUILD,
    repo: str = RELEASE_REPO,
) -> AssetChoice | None:
    """The CUDA runtime to unpack beside a CUDA build, if the release ships one.

    The build archive links `libcudart`/`libcublas` and does not contain them;
    upstream publishes them separately as `cudart-llama-…` and expects both
    unpacked into one directory. `None` means the release publishes no companion
    for this build — the device probe then decides whether the build works,
    since a machine with its own CUDA installation may not need one.
    """
    _validate_build(build)
    if choice.accelerator != "cuda":
        return None
    tail = _bin_tail(choice.name)
    if tail is None:
        return None
    for name in asset_names:
        if not name.lower().startswith("cudart-llama-"):
            continue
        if not name.lower().endswith(_ARCHIVE_SUFFIXES):
            continue
        if _bin_tail(name) == tail:
            return AssetChoice(
                name=name,
                accelerator="cuda",
                url=RELEASE_DOWNLOAD.format(repo=repo, build=build, asset=name),
                variant=_variant_label("cuda", choice.variant or "cuda", name),
            )
    return None


# ---------------------------------------------------------------------------
# runtime variant marker
# ---------------------------------------------------------------------------

#: Written at the root of a proved/staged runtime tree so a later cached reuse
#: can prove which concrete build is installed. System binaries have no marker;
#: an explicit concrete variant request must not adopt an unverifiable one.
_RUNTIME_MARKER = ".outfall-runtime.json"


def _write_runtime_marker(
    directory: str,
    *,
    build: str,
    accelerator: str,
    variant: str | None,
) -> None:
    payload = {"build": build, "accelerator": accelerator, "variant": variant}
    path = os.path.join(directory, _RUNTIME_MARKER)
    try:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)
    except OSError:
        # Best-effort recording: the runtime itself is already proved.
        return


def _read_runtime_marker(directory: str, *, build: str | None = None) -> dict[str, object] | None:
    path = os.path.join(directory, _RUNTIME_MARKER)
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, RecursionError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    recorded_build = data.get("build")
    if not isinstance(recorded_build, str) or not recorded_build.strip():
        return None
    if build is not None and recorded_build != build:
        return None
    return {str(key): value for key, value in data.items()}


def _find_runtime_marker(root: str, *, build: str | None = None) -> dict[str, object] | None:
    """Read the runtime marker at `root` or the first one under it (bounded)."""
    marker = _read_runtime_marker(root, build=build)
    if marker is not None:
        return marker
    try:
        for visited, (dirpath, _dirnames, filenames) in enumerate(os.walk(root), start=1):
            if visited > 64:
                break
            if _RUNTIME_MARKER in filenames:
                found = _read_runtime_marker(dirpath, build=build)
                if found is not None:
                    return found
    except OSError:
        return None
    return None


def _marker_variant(marker: Mapping[str, object] | None, accelerator: str | None) -> str | None:
    if not isinstance(marker, Mapping):
        return None
    variant = marker.get("variant")
    if not isinstance(variant, str) or not variant.strip():
        return None
    recorded_accel = _normalise_accelerator(str(marker.get("accelerator") or ""))
    if recorded_accel and accelerator and recorded_accel != _normalise_accelerator(accelerator):
        return None
    return variant.strip()


def _selector_matches_variant(selector: str | None, variant: str | None) -> bool:
    if selector is None or selector == "auto":
        return True
    if not isinstance(variant, str) or not variant.strip():
        return False
    value = variant.strip().lower()
    if selector.startswith("tier:"):
        tier = selector.split(":", 1)[1]
        return bool(re.match(rf"^cuda-{re.escape(tier)}(?:\.|$)", value))
    return value == selector.lower()


def _marker_matches_request(
    marker: Mapping[str, object] | None,
    *,
    requested_accelerator: str | None,
    selector: str | None,
    build: str,
) -> bool:
    if not isinstance(marker, Mapping):
        return False
    recorded_accel = _normalise_accelerator(str(marker.get("accelerator") or ""))
    if recorded_accel is None or recorded_accel != _normalise_accelerator(requested_accelerator):
        return False
    recorded_build = marker.get("build")
    if not isinstance(recorded_build, str) or not recorded_build.strip():
        return False
    if recorded_build != build:
        return False
    variant = marker.get("variant")
    return _selector_matches_variant(selector, variant if isinstance(variant, str) else None)


async def list_release_assets(
    http: httpx.AsyncClient,
    *,
    build: str = PINNED_BUILD,
    repo: str = RELEASE_REPO,
) -> list[str]:
    """Asset names published for a pinned release tag.

    Raises `httpx.HTTPError` on a transport failure and returns an empty list
    for a release that exists but publishes nothing, so a caller can tell
    "could not ask" from "nothing there".
    """
    _validate_build(build)
    url = RELEASE_API.format(repo=repo, build=build)
    response = await http.get(url, headers={"accept": "application/vnd.github+json"})
    response.raise_for_status()
    body = response.json()
    assets = body.get("assets") if isinstance(body, dict) else None
    if not isinstance(assets, list):
        return []
    return [str(a["name"]) for a in assets if isinstance(a, dict) and a.get("name")]


# ---------------------------------------------------------------------------
# proving a binary before adopting it
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Smoke:
    """The outcome of executing a candidate binary."""

    ok: bool
    reason: str
    returncode: int | None = None


#: Substrings that mean the binary could not be loaded at all, whatever it
#: exited with. From docs/FAILURES.md: the quantiser probe had to distinguish a
#: loader failure from a tool that simply exits 1 on --help.
_LOADER_ERRORS = (
    "error while loading shared libraries",
    "cannot open shared object file",
    "is not a valid win32 application",
    "dyld: library not loaded",
    "symbol not found",
)

#: Anything a working llama-server prints for --version. Checked because exit
#: status is not the signal: --version and --help legitimately exit non-zero on
#: some builds, while an empty success tells us nothing ran.
_VERSION_MARKERS = ("version", "build", "llama", "usage")


def classify_smoke(returncode: int | None, output: str) -> Smoke:
    """Turn a `--version` run into a verdict. Pure, so the rules are testable.

    The three failures that matter are distinguished because they need
    different answers from the user: a build for a newer CPU, a missing shared
    library, and a binary that is not executable at all.
    """
    text = output.lower()

    for marker in _LOADER_ERRORS:
        if marker in text:
            return Smoke(
                ok=False,
                reason=f"the binary could not be loaded: {marker}",
                returncode=returncode,
            )

    # A process killed by a signal is reported as a negative return code.
    # SIGILL (4) is the AVX2-on-a-pre-Haswell-CPU death, and it is the reason
    # this smoke test exists at all.
    if returncode is not None and returncode < 0:
        signo = -returncode
        if signo == 4:
            return Smoke(
                ok=False,
                reason=(
                    "the binary died with SIGILL (illegal instruction): it was compiled for "
                    "CPU features this machine does not have. Build from source with "
                    "-DGGML_AVX2=OFF -DGGML_FMA=OFF."
                ),
                returncode=returncode,
            )
        return Smoke(
            ok=False,
            reason=f"the binary was killed by signal {signo}",
            returncode=returncode,
        )

    if any(marker in text for marker in _VERSION_MARKERS):
        # Deliberately not `returncode == 0`: some builds exit 1 from --version.
        # It printed what a working binary prints, so it ran.
        first_line = output.strip().splitlines()[0][:200] if output.strip() else "ran"
        return Smoke(ok=True, reason=first_line, returncode=returncode)

    if returncode == 0:
        return Smoke(
            ok=False,
            reason="the binary exited 0 but printed nothing a llama-server prints — wrong file?",
            returncode=returncode,
        )
    return Smoke(
        ok=False,
        reason=f"the binary exited {returncode} with no recognisable output: {output.strip()[:200]!r}",
        returncode=returncode,
    )


async def smoke_test(binary: str, *, timeout: float = 20.0) -> Smoke:
    """Execute `binary --version` and classify what happened.

    Never raises for a bad binary: an unusable candidate is a verdict, not an
    exception, because the caller's next move is to try another one.
    """
    run = await _run_capture(binary, "--version", timeout=timeout)
    if run.error is not None:
        return Smoke(ok=False, reason=run.error)
    return classify_smoke(run.returncode, run.output)


@dataclass(frozen=True)
class _Run:
    """One candidate execution. `error` is how it failed to run, not what it printed."""

    returncode: int | None = None
    output: str = ""
    error: str | None = None


#: Characters of candidate output kept. A broken candidate must not be able to
#: buffer unbounded stdout/stderr into memory; the version line and device list
#: these gates read are at the start of the output.
_MAX_CAPTURE_BYTES = 256 * 1024


def _bounded_output(data: bytes) -> str:
    return data[:_MAX_CAPTURE_BYTES].decode("utf-8", "replace")


async def _run_capture(binary: str, *args: str, timeout: float) -> _Run:
    """Run a candidate with `args` and capture a bounded stdout+stderr prefix.

    Its own process group, so a hung candidate can be killed whole. Killing
    only the leader leaves its children holding the stdout pipe, and the wait
    below then blocks for as long as the *child* runs — a 0.5s timeout took 30s
    before this was here.

    Output goes to an anonymous temporary file and only a bounded prefix is
    read back, so a broken candidate cannot buffer unbounded output into memory.
    """
    if not os.path.isfile(binary):
        return _Run(error=f"{binary} is not a file")
    try:
        with tempfile.TemporaryFile() as sink:
            try:
                proc = await asyncio.create_subprocess_exec(
                    binary,
                    *args,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=sink,
                    stderr=asyncio.subprocess.STDOUT,
                    start_new_session=True,
                )
            except OSError as err:
                return _Run(error=f"{binary} could not be executed: {err}")
            try:
                await asyncio.wait_for(proc.wait(), timeout=timeout)
            except TimeoutError:
                await _kill_tree(proc)
                return _Run(error=f"{binary} {' '.join(args)} did not finish within {timeout:g}s")
            sink.seek(0)
            return _Run(
                returncode=proc.returncode,
                output=_bounded_output(sink.read(_MAX_CAPTURE_BYTES + 1)),
            )
    except OSError as err:
        return _Run(error=f"could not capture output from {binary}: {err}")


# ---------------------------------------------------------------------------
# proving the accelerator, not just liveness
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Device:
    """One line of `llama-server --list-devices`, split into backend and text."""

    backend: str
    label: str


@dataclass(frozen=True)
class DeviceCheck:
    """Whether the runtime exposes the accelerator its build was chosen for.

    `probed` distinguishes "asked and the answer was yes" from "there was no
    accelerator to ask about", which is the difference between a CUDA build
    proved on this machine and a CPU build that has nothing to prove.
    """

    ok: bool
    reason: str
    devices: tuple[Device, ...] = ()
    probed: bool = False


#: What each accelerator's devices are called in `--list-devices` output. The
#: names come from each backend: `CUDA0: …`, `Vulkan0: …`, and `MTL0: …` for
#: Metal (the backend is called MTL upstream, not "Metal").
_ACCELERATOR_BACKENDS: dict[str, tuple[str, ...]] = {
    "cuda": ("cuda",),
    "vulkan": ("vulkan",),
    "metal": ("metal", "mtl"),
    "rocm": ("rocm", "hip"),
    "sycl": ("sycl",),
    "openvino": ("openvino",),
    "opencl": ("opencl", "adreno"),
    "snapdragon": ("snapdragon", "adreno", "hexagon"),
}

#: How each accelerator is spelled in a message to a person.
_ACCELERATOR_LABELS = {
    "cuda": "CUDA",
    "vulkan": "Vulkan",
    "metal": "Metal",
    "rocm": "ROCm",
    "sycl": "SYCL",
    "openvino": "OpenVINO",
    "opencl": "OpenCL",
    "snapdragon": "Snapdragon",
    "cpu": "CPU",
}


def parse_devices(output: str) -> list[Device]:
    """Devices from `llama-server --list-devices`.

    The build prints a header, then one `NAME[<n>]: description` line per
    device, or `(none)` when no backend loaded. Only lines after the header are
    read, so unrelated output cannot invent a device.
    """
    devices: list[Device] = []
    after_header = False
    for raw in output.splitlines():
        line = raw.strip()
        if not after_header:
            after_header = "available devices" in line.lower()
            continue
        if not line or line.startswith("("):
            continue
        match = re.match(r"([A-Za-z][A-Za-z0-9_-]*?)\d*:\s*(.*)$", line)
        if match is None:
            continue
        devices.append(Device(backend=match.group(1).lower(), label=line))
    return devices


def check_devices(accelerator: str, devices: Sequence[Device], *, output: str = "") -> DeviceCheck:
    """Does the runtime see a device of the kind the build was chosen for?

    Pure. A CPU build has nothing to prove, so it passes without a probe — the
    check exists because an accelerated build that cannot load its backend
    falls back to the CPU *silently*, and both `--version` and a completion
    still succeed.
    """
    wanted = _ACCELERATOR_BACKENDS.get(accelerator)
    if wanted is None:
        return DeviceCheck(ok=True, reason="no accelerator to prove")
    matching = tuple(d for d in devices if d.backend in wanted)
    if matching:
        return DeviceCheck(
            ok=True,
            reason=", ".join(d.label for d in matching),
            devices=tuple(devices),
            probed=True,
        )
    seen = ", ".join(d.label for d in devices) if devices else (output.strip() or "nothing")
    label = _ACCELERATOR_LABELS.get(accelerator, accelerator)
    if accelerator == "cuda":
        hint = (
            "the CUDA build links libcudart and libcublas, which upstream publishes "
            "separately as cudart-llama-… and expects unpacked beside llama-server; "
            "without them the backend cannot load and llama.cpp would run on the CPU "
            "without saying so"
        )
    else:
        hint = f"the {label} backend did not load"
    # A completed `--list-devices` run that names no matching device is
    # negative proof: the runtime is CPU-only. `probed=True` carries that
    # verdict to callers instead of treating "not ok" as "never asked".
    return DeviceCheck(
        ok=False,
        reason=(
            f"a {label} build was chosen, but llama.cpp reports no {label} device — "
            f"{hint}. `llama-server --list-devices` said: {seen!r}"
        ),
        devices=tuple(devices),
        probed=True,
    )


async def probe_accelerator(binary: str, accelerator: str, *, timeout: float = 60.0) -> DeviceCheck:
    """Ask the runtime which devices it actually sees, and judge the answer.

    `--list-devices` is the only cheap question that distinguishes "this build
    loaded its GPU backend" from "this build is on the CPU and will not say
    so". It does not initialise a model, so it costs a fraction of a second.
    """
    if accelerator not in _ACCELERATOR_BACKENDS:
        return DeviceCheck(ok=True, reason="no accelerator to prove")
    run = await _run_capture(binary, "--list-devices", timeout=timeout)
    if run.error is not None:
        # Could not ask (timeout, cannot execute): the device state is unknown,
        # not proven absent. Callers must not report "running on CPU" from this.
        label = _ACCELERATOR_LABELS.get(accelerator, accelerator)
        return DeviceCheck(
            ok=False,
            reason=f"could not ask the {label} build which devices it sees: {run.error}",
            probed=False,
        )
    return check_devices(
        accelerator,
        parse_devices(run.output),
        output=run.output or f"no output (exit {run.returncode})",
    )


_ACCELERATOR_LIBRARY_FRAGMENTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cuda", ("ggml-cuda",)),
    ("rocm", ("ggml-hip", "ggml-rocm")),
    ("sycl", ("ggml-sycl",)),
    ("vulkan", ("ggml-vulkan",)),
    ("metal", ("ggml-metal",)),
    ("openvino", ("ggml-openvino",)),
    ("opencl", ("ggml-opencl",)),
)


def _accelerator_from_names(names: Sequence[str]) -> str | None:
    joined = "\n".join(name.lower() for name in names)
    for accelerator, fragments in _ACCELERATOR_LIBRARY_FRAGMENTS:
        if any(fragment in joined for fragment in fragments):
            return accelerator
    return None


def tree_accelerator(tree: str) -> str | None:
    """Which accelerator a cached runtime tree was built for, from its libraries.

    A tree a previous run downloaded has no record of the asset it came from,
    so the backend shared library is the evidence: `libggml-cuda.so` means this
    is a CUDA build whatever the machine reports today.
    """
    names: list[str] = []
    for _dirpath, _dirnames, filenames in os.walk(tree):
        names.extend(filenames)
    return _accelerator_from_names(names)


def binary_accelerator(binary: str) -> str | None:
    """Which accelerator the libraries beside a binary show it was built for.

    Used to keep an explicitly CPU acquisition from labelling a CUDA/Vulkan/Metal
    build as "cpu" (and an explicit GPU request from adopting a CPU binary). The
    binary's own directory is checked without walking the whole directory tree,
    so a system install like `/usr/bin/llama-server` stays cheap.
    """
    if os.path.isdir(binary):
        return tree_accelerator(binary)
    directory = os.path.dirname(os.path.abspath(binary))
    try:
        names = os.listdir(directory)
    except OSError:
        return None
    return _accelerator_from_names(names)


async def _kill_tree(proc: asyncio.subprocess.Process) -> None:
    """Kill a candidate and everything it started, then reap it.

    `proc.kill()` alone signals the leader only. A binary that forked before
    hanging would keep running, keep the pipes open, and keep the event loop
    waiting on them at shutdown.
    """
    killpg = getattr(os, "killpg", None)
    getpgid = getattr(os, "getpgid", None)
    if killpg is not None and getpgid is not None:
        with contextlib.suppress(OSError):
            killpg(getpgid(proc.pid), getattr(signal, "SIGKILL", signal.SIGTERM))
    with contextlib.suppress(OSError, ProcessLookupError):
        proc.kill()
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(proc.wait(), timeout=2.0)


# ---------------------------------------------------------------------------
# where a binary may already be
# ---------------------------------------------------------------------------

#: OS-aware system-package locations for `llama-server`. Checked after PATH so
#: a user who manages their own runtime keeps it, and before any download.
#: `_SYSTEM_HINTS` stays the configurable default list (tests may replace it);
#: the per-OS tuples are what the OS-aware lookup uses when it is untouched.
_MACOS_SYSTEM_HINTS = (
    "/opt/homebrew/bin/llama-server",  # brew, Apple Silicon
    "/usr/local/bin/llama-server",  # brew, Intel mac + manual installs
    "/opt/local/bin/llama-server",  # macports
)
_LINUX_SYSTEM_HINTS = (
    "/usr/local/bin/llama-server",  # manual installs
    "/usr/bin/linuxbrew/llama-server",  # linuxbrew
    "/home/linuxbrew/.linuxbrew/bin/llama-server",  # brew on Linux
    "/usr/bin/llama-server",
)
_SYSTEM_HINTS = (
    "/opt/homebrew/bin/llama-server",
    "/usr/local/bin/llama-server",
    "/opt/local/bin/llama-server",
    "/home/linuxbrew/.linuxbrew/bin/llama-server",
)
_DEFAULT_SYSTEM_HINTS = _SYSTEM_HINTS


def _win_join(base: str, *parts: str) -> str:
    head = base.rstrip("\\/")
    tail = "\\".join(part.strip("\\/") for part in parts if part)
    return f"{head}\\{tail}" if tail else head


def _windows_system_hints(environ: Mapping[str, str]) -> tuple[str, ...]:
    """Bounded Windows install locations (Program Files, chocolatey, winget)."""

    def env_value(*keys: str) -> str | None:
        for key in keys:
            value = environ.get(key)
            if value and value.strip():
                return value.strip()
        return None

    program_files = env_value("PROGRAMFILES", "ProgramFiles") or r"C:\Program Files"
    program_files_x86 = (
        env_value("PROGRAMFILES(X86)", "ProgramFiles(x86)") or r"C:\Program Files (x86)"
    )
    program_data = env_value("PROGRAMDATA", "ProgramData") or r"C:\ProgramData"
    local_app_data = (
        env_value("LOCALAPPDATA", "LocalAppData") or r"C:\Users\Default\AppData\Local"
    )
    candidates = [
        _win_join(program_files, "llama.cpp", "llama-server.exe"),
        _win_join(program_files, "llama.cpp", "build", "bin", "Release", "llama-server.exe"),
        _win_join(program_files, "Llama.cpp", "llama-server.exe"),
        _win_join(program_files_x86, "llama.cpp", "llama-server.exe"),
        _win_join(program_data, "chocolatey", "bin", "llama-server.exe"),
        _win_join(
            program_data, "chocolatey", "lib", "llama.cpp", "tools", "llama-server.exe"
        ),
        r"C:\ProgramData\chocolatey\bin\llama-server.exe",
        _win_join(local_app_data, "Microsoft", "WinGet", "Links", "llama-server.exe"),
    ]
    out: list[str] = []
    seen: set[str] = set()
    for path in candidates:
        if path and path not in seen:
            seen.add(path)
            out.append(path)
        if len(out) >= 10:
            break
    return tuple(out)


def _system_hints(environ: Mapping[str, str]) -> tuple[str, ...]:
    system = platform.system().strip().lower()
    overridden = _SYSTEM_HINTS != _DEFAULT_SYSTEM_HINTS
    if system.startswith("win"):
        hints = list(_windows_system_hints(environ))
        if overridden:
            hints.extend(_SYSTEM_HINTS)
        return tuple(dict.fromkeys(hints))
    if overridden:
        return tuple(_SYSTEM_HINTS)
    if system == "darwin":
        return _MACOS_SYSTEM_HINTS
    if system == "linux":
        return _LINUX_SYSTEM_HINTS
    return tuple(_SYSTEM_HINTS)


def system_candidates(
    *,
    env: dict[str, str] | None = None,
    hints: Sequence[str] | None = None,
) -> list[str]:
    """Existing `llama-server` binaries, most-explicitly-chosen first.

    `OUTFALL_LLAMACPP_BIN` wins over everything: a user who set it has already
    answered this question, and silently preferring a download would override
    them.

    `env` governs PATH lookup as well as the variable, and `hints` replaces the
    package-manager locations — without both, a test's result would depend on
    whether the machine running it happens to have llama.cpp installed.
    """
    environ: Mapping[str, str]
    search_path: str | None
    if env is None:
        environ = os.environ
        search_path = environ.get("PATH")
    else:
        environ = env
        search_path = environ.get("PATH", "")
    out: list[str] = []
    system = platform.system().strip().lower()
    is_windows = system.startswith("win")

    explicit = environ.get("OUTFALL_LLAMACPP_BIN")
    if explicit:
        resolved = explicit if os.path.isfile(explicit) else shutil.which(explicit, path=search_path)
        if resolved:
            out.append(resolved)

    which_names = ("llama-server", "llama-server.exe") if is_windows else ("llama-server",)
    for name in which_names:
        on_path = shutil.which(name, path=search_path)
        if on_path and on_path not in out:
            out.append(on_path)

    locations = _system_hints(environ) if hints is None else hints
    out.extend(p for p in locations if os.path.isfile(p))

    seen: set[str] = set()
    unique: list[str] = []
    for path in out:
        real = os.path.realpath(path)
        if real not in seen:
            seen.add(real)
            unique.append(path)
    return unique


def runtime_dir(*, build: str = PINNED_BUILD, root: str | None = None) -> str:
    """Where a downloaded runtime for `build` lives.

    Keyed by build, so changing the pin does not overwrite a runtime a previous
    measurement was taken on. A build id is one path segment; traversal
    (`../x`, `/abs`, `a/b`) is rejected with `ValueError`.
    """
    _validate_build(build)
    base = root or os.environ.get("OUTFALL_RUNTIME_DIR") or "~/.outfall/runtime"
    return os.path.join(os.path.expanduser(base), "llama.cpp", build)


def find_server_binary(tree: str) -> str | None:
    """Locate `llama-server` inside an extracted release tree.

    Release archives have put it at the root and under `build/bin/` at
    different times, so the layout is searched rather than assumed.
    """
    names = ("llama-server", "llama-server.exe")
    for dirpath, _dirnames, filenames in os.walk(tree):
        for name in names:
            if name in filenames:
                return os.path.join(dirpath, name)
    return None


# ---------------------------------------------------------------------------
# fetching and unpacking
# ---------------------------------------------------------------------------

#: A runtime archive is tens to hundreds of MB; a CUDA one can approach 2 GB.
#: 4 GiB is far beyond any real asset and stops a redirected or wrong URL from
#: filling the disk.
MAX_ARCHIVE_BYTES = 4 * 1024 * 1024 * 1024

ProgressFn = Callable[[int, str], None]


class AcquireFailed(Exception):
    """A step of the acquisition failed with something worth showing a user."""


def _sha256_of(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 256):
            digest.update(chunk)
    return digest.hexdigest()


async def download_asset(
    http: httpx.AsyncClient,
    url: str,
    dest: str,
    *,
    expected_sha256: str | None = None,
    on_progress: ProgressFn | None = None,
) -> str:
    """Stream `url` to `dest`, size-capped, and verify a digest when we have one.

    Writes to `dest.part` and renames on success, so an interrupted download
    never looks like a complete runtime to the next run. That is the same trap
    `docs/FAILURES.md` records from the other direction: a file that was
    *present* but truncated, reported as `file too short` by a loader rather
    than as a failed download.
    """
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    tmp = f"{dest}.part"
    digest = hashlib.sha256()
    written = 0
    try:
        async with http.stream("GET", url, follow_redirects=True) as response:
            response.raise_for_status()
            declared = int(response.headers.get("content-length") or 0)
            if declared and declared > MAX_ARCHIVE_BYTES:
                raise AcquireFailed(f"{url} declares {declared} bytes, over the {MAX_ARCHIVE_BYTES} cap")
            with open(tmp, "wb") as f:
                async for chunk in response.aiter_bytes(1024 * 256):
                    written += len(chunk)
                    if written > MAX_ARCHIVE_BYTES:
                        raise AcquireFailed(f"{url} exceeded the {MAX_ARCHIVE_BYTES} byte cap mid-stream")
                    digest.update(chunk)
                    f.write(chunk)
                    if on_progress and declared:
                        on_progress(int(written * 100 / declared), f"{written // (1024 * 1024)} MB")
        if declared and written < declared:
            raise AcquireFailed(f"{url} ended early: {written} of {declared} bytes")
        got = digest.hexdigest()
        if expected_sha256 and got != expected_sha256:
            raise AcquireFailed(
                f"digest mismatch for {os.path.basename(dest)}: expected {expected_sha256}, got {got}"
            )
        os.replace(tmp, dest)
        return got
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _is_within(root: str, candidate: str) -> bool:
    root_real = os.path.realpath(root)
    cand_real = os.path.realpath(candidate)
    return cand_real == root_real or cand_real.startswith(root_real + os.sep)


def safe_extract(archive: str, dest: str) -> None:
    """Unpack `archive` into `dest`, refusing any member that escapes it.

    An archive is untrusted input even from a pinned release: a member named
    `../../.ssh/authorized_keys` or an absolute path would otherwise be written
    wherever it asked. Links are checked too — a symlink pointing out of the
    tree turns a later write into a write anywhere.
    """
    os.makedirs(dest, exist_ok=True)
    lower = archive.lower()
    if lower.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                target = os.path.join(dest, member)
                if not _is_within(dest, target):
                    raise AcquireFailed(f"archive member escapes the destination: {member!r}")
            zf.extractall(dest)
        return
    if any(lower.endswith(suffix) for suffix in (".tar.gz", ".tgz", ".tar.xz", ".tar.bz2", ".tar")):
        with tarfile.open(archive) as tf:
            for entry in tf.getmembers():
                target = os.path.join(dest, entry.name)
                if not _is_within(dest, target):
                    raise AcquireFailed(f"archive member escapes the destination: {entry.name!r}")
                if entry.islnk() or entry.issym():
                    link_target = os.path.join(dest, os.path.dirname(entry.name), entry.linkname)
                    if not _is_within(dest, link_target):
                        raise AcquireFailed(f"archive link escapes the destination: {entry.name!r}")
            # `filter="data"` refuses absolute paths, traversal and device
            # nodes. The containment check above is kept anyway: it is cheap,
            # and it names the offending member instead of raising from inside
            # tarfile.
            tf.extractall(dest, filter="data")
        return
    raise AcquireFailed(f"unsupported archive format: {os.path.basename(archive)}")


# ---------------------------------------------------------------------------
# acquisition
# ---------------------------------------------------------------------------


@dataclass
class Acquisition:
    """What `acquire` settled on, and everything it rejected getting there.

    `tried` is not decoration. The failure mode this whole module exists to
    prevent is a binary adopted without being run, so when nothing works the
    user needs to see which candidates were considered and why each was
    refused — not a single "llama-server not found".
    """

    ok: bool
    binary: str | None = None
    source: str | None = None
    accelerator: str | None = None
    build: str | None = None
    digest: str | None = None
    digest_verified: bool = False
    companion: str | None = None
    accelerator_verified: bool = False
    devices: list[str] = field(default_factory=list)
    reason: str | None = None
    tried: list[str] = field(default_factory=list)
    #: Set when the caller asked for a different tier than the build's actual
    #: one (explicit `cpu` on macOS/arm64, where only the Metal build ships).
    requested_accelerator: str | None = None
    #: Concrete upstream variant label of the chosen asset (e.g. `cuda-13.5`).
    variant: str | None = None

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "binary": self.binary,
            "source": self.source,
            "accelerator": self.accelerator,
            "variant": self.variant,
            "requestedAccelerator": self.requested_accelerator,
            "acceleratorVerified": self.accelerator_verified,
            "devices": list(self.devices),
            "companion": self.companion,
            "build": self.build,
            "digest": self.digest,
            "digestVerified": self.digest_verified,
            "reason": self.reason,
            "tried": list(self.tried),
        }


@dataclass(frozen=True)
class _AcceleratorProof:
    """The device verdict, and the companion archive installed to reach it."""

    check: DeviceCheck
    companion: str | None = None


#: Files inside a CUDA runtime archive that must end up where the dynamic
#: loader looks: `$ORIGIN` of libggml-cuda.so on Linux, the executable's own
#: directory on Windows.
_RUNTIME_LIBRARY_PREFIXES = ("libcudart", "cudart", "libcublas", "cublas")


def _runtime_loader_dirs(tree: str, binary: str) -> list[str]:
    """Directories the loader searches for the CUDA runtime: the binary's first, then the backend's."""
    binary_dir = os.path.dirname(binary)
    dirs = {binary_dir}
    for dirpath, _dirnames, filenames in os.walk(tree):
        if any(name.lower() in ("libggml-cuda.so", "ggml-cuda.dll") for name in filenames):
            dirs.add(dirpath)
    return [binary_dir, *sorted(dirs - {binary_dir})]


def install_companion(archive: str, tree: str, binary: str) -> list[str]:
    """Unpack a CUDA runtime archive and place its libraries where the loader looks.

    The companion is wrapped in its own directory (`cudart-llama-b11724-…/`), so
    extracting it beside the build leaves the libraries in a *sibling* of
    `libggml-cuda.so` — and `$ORIGIN` does not look there. The T4 needed
    `LD_LIBRARY_PATH` pointing into that sibling to see them; unpacking both
    archives into one parent is not enough. The libraries are moved next to the
    backend and the executable instead, so nothing at launch needs an
    environment variable and the archive is not duplicated on disk (it is
    ~594 MB, and a copy would double the peak).

    The archive is consumed: it is deleted once unpacked, successfully or not.
    Returns the directories written to, so the caller can say what it did.
    """
    staging = f"{archive}.unpacked"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        safe_extract(archive, staging)
        Path(archive).unlink(missing_ok=True)
        source = None
        for dirpath, _dirnames, filenames in os.walk(staging):
            if any(name.lower().startswith(_RUNTIME_LIBRARY_PREFIXES) for name in filenames):
                source = dirpath
                break
        if source is None:
            raise AcquireFailed(f"{os.path.basename(archive)} contains no CUDA runtime libraries")

        primary, *rest = _runtime_loader_dirs(tree, binary)
        moved: list[str] = []
        for name in os.listdir(source):
            src = os.path.join(source, name)
            if not os.path.isfile(src):
                continue
            dest = os.path.join(primary, name)
            with contextlib.suppress(FileNotFoundError):
                os.unlink(dest)
            shutil.move(src, dest)
            moved.append(name)
        for target in rest:
            for name in moved:
                shutil.copy2(os.path.join(primary, name), os.path.join(target, name))
        return [primary, *rest]
    finally:
        shutil.rmtree(staging, ignore_errors=True)


async def _ensure_accelerator(
    client: httpx.AsyncClient,
    names: Sequence[str],
    choice: AssetChoice,
    binary: str,
    cache: str,
    *,
    build: str,
    repo: str,
    on_progress: ProgressFn | None,
) -> _AcceleratorProof:
    """Prove an accelerated build sees its device, fetching the CUDA runtime if not.

    The CUDA runtime is ~594 MB, so it is only fetched when the first probe says
    the device is missing — a machine with its own CUDA installation never pays
    for it, and a machine without one gets the archive that makes the build it
    already downloaded work.
    """
    if choice.requested_accelerator == "cpu":
        # The caller asked for CPU mode. On macOS/arm64 the only published build
        # is Metal-compiled; it is acquired for CPU use and needs no device proof.
        return _AcceleratorProof(
            DeviceCheck(ok=True, reason="CPU mode requested — no accelerator proof required")
        )
    if choice.accelerator not in _ACCELERATOR_BACKENDS:
        return _AcceleratorProof(DeviceCheck(ok=True, reason="no accelerator to prove"))

    check = await probe_accelerator(binary, choice.accelerator)
    if check.ok or choice.accelerator != "cuda":
        return _AcceleratorProof(check)

    companion = choose_companion_asset(names, choice, build=build, repo=repo)
    if companion is None:
        # No companion published: the machine may have its own CUDA runtime, and
        # the probe above has already answered whether it does.
        return _AcceleratorProof(check)

    def companion_progress(pct: int, detail: str) -> None:
        if on_progress is not None:
            on_progress(pct, f"CUDA runtime: {detail}")

    expected = KNOWN_DIGESTS.get(companion.name)
    if expected is None and on_progress is not None:
        on_progress(
            0,
            f"no pinned digest for {companion.name} — verifying size only "
            "(add one to KNOWN_DIGESTS to enforce it)",
        )

    archive = os.path.join(cache, companion.name)
    try:
        await download_asset(
            client,
            companion.url,
            archive,
            expected_sha256=expected,
            on_progress=companion_progress,
        )
        install_companion(archive, cache, binary)
    except (AcquireFailed, httpx.HTTPError, tarfile.TarError, zipfile.BadZipFile, OSError) as err:
        return _AcceleratorProof(
            DeviceCheck(
                ok=False,
                reason=f"the CUDA runtime {companion.name} could not be installed beside the build: {err}",
                probed=True,
            ),
            companion.name,
        )
    finally:
        Path(archive).unlink(missing_ok=True)

    return _AcceleratorProof(await probe_accelerator(binary, "cuda"), companion.name)


def _install_tree(staging: str, cache: str) -> None:
    """Move a proved staging tree into `cache`, replacing any previous tree.

    The replacement happens only after the candidate has been proved, so a
    failed accelerated build can never overwrite the working cached runtime.
    Same-filesystem rename is a single atomic step; if the platform refuses a
    directory replace (Windows with files open) the previous tree is moved aside
    and restored if the move fails. If that restore itself fails, the previous
    tree is preserved beside the cache and the failure names it — it is never
    deleted.
    """
    parent = os.path.dirname(cache)
    os.makedirs(parent, exist_ok=True)
    backup: str | None = None
    preserve_backup = False
    if os.path.exists(cache):
        backup = f"{cache}.old-{os.getpid()}-{os.urandom(4).hex()}"
        try:
            os.replace(cache, backup)
        except OSError as err:
            # Do not delete the old tree (Windows may refuse to rename a
            # directory with open files); it is still the working runtime.
            raise AcquireFailed(
                f"could not move the existing cached runtime aside at {cache} "
                f"({err}); the previous tree was left untouched"
            ) from err
    try:
        try:
            os.replace(staging, cache)
        except OSError:
            # With the old tree safely moved aside, try a cross-device move.
            try:
                shutil.move(staging, cache)
            except OSError as move_err:
                if backup is not None:
                    if not os.path.exists(cache):
                        try:
                            os.replace(backup, cache)
                            backup = None
                        except OSError as restore_err:
                            preserve_backup = True
                            raise AcquireFailed(
                                f"could not install the proved runtime into {cache} ({move_err}) "
                                f"and could not restore the previous tree from {backup} "
                                f"({restore_err}); the previous tree is preserved at {backup}"
                            ) from restore_err
                    else:
                        preserve_backup = True
                raise
    finally:
        if backup is not None and not preserve_backup and os.path.exists(backup):
            shutil.rmtree(backup, ignore_errors=True)


def cached_cpu_runtime_wants_upgrade(
    target: Target,
    cached_accel: str | None,
    accelerator: str | None,
) -> bool:
    """Whether a cached CPU-only tree on a GPU host should try an accelerated build.

    A GPU of *any* backend (CUDA, Metal, Vulkan) was detected and the caller did
    not ask for a specific backend or explicitly CPU, yet the cache only holds a
    CPU build. That is the state a previous CPU-only install (or a driver/hardware
    change) leaves behind; the cached runtime stays as the fallback if the
    accelerated build cannot be proved. Explicit ``accelerator="cpu"`` is
    respected; an explicit GPU accelerator is already handled by the cached
    device probe.
    """
    return bool(target.gpu and accelerator is None and cached_accel is None)


async def acquire(
    target: Target,
    *,
    http: httpx.AsyncClient | None = None,
    build: str = PINNED_BUILD,
    repo: str = RELEASE_REPO,
    accelerator: str | None = None,
    root: str | None = None,
    allow_download: bool = True,
    env: dict[str, str] | None = None,
    hints: Sequence[str] | None = None,
    on_progress: ProgressFn | None = None,
) -> Acquisition:
    """Find a `llama-server` this machine can actually run *and* accelerate on.

    In order: a binary the user already has, a runtime we downloaded before,
    then the pinned release. Every candidate passes `smoke_test` before it is
    adopted, and an accelerated build also has to show the device it was chosen
    for — a CUDA build that cannot load its runtime runs on the CPU and says
    nothing, which is the failure this gate exists for.
    """
    tried: list[str] = []
    fallback_cached: Acquisition | None = None

    try:
        _validate_build(build)
    except ValueError as err:
        return Acquisition(ok=False, reason=str(err), tried=tried)

    raw_accelerator = accelerator.strip().lower() if accelerator and accelerator.strip() else None
    parsed_request = _parse_explicit(raw_accelerator) if raw_accelerator is not None else None
    if raw_accelerator is not None and parsed_request is None:
        return Acquisition(ok=False, reason=f"unknown accelerator {accelerator!r}", tried=tried)
    requested = parsed_request[0] if parsed_request is not None else None
    requested_selector = parsed_request[1] if parsed_request is not None else None
    # A bare tier (`cuda`, `vulkan`, `sycl`, …) keeps reusing an already-proved
    # same-tier binary/tree. A concrete/tier request (`cuda-13`, `cuda-13.5`,
    # `sycl-fp32`, …) must verify the installed variant via a marker.
    variant_wanted = requested_selector is not None and requested_selector != "auto"

    def unavailable(reason: str) -> Acquisition:
        """An accelerated acquisition failed; keep a proved CPU cache if present."""
        if fallback_cached is None:
            return Acquisition(ok=False, reason=reason, tried=tried)
        fallback_cached.tried = [*tried, f"accelerated build unavailable: {reason}"]
        return fallback_cached

    async def first_working(paths: Sequence[str], source: str) -> Acquisition | None:
        for path in paths:
            detected = binary_accelerator(path)
            if requested == "cpu" and detected not in (None, "cpu"):
                tried.append(
                    f"{path} ({source}): the binary is a {detected} build, "
                    "not the requested cpu"
                )
                continue
            if requested in _ACCELERATOR_BACKENDS and detected != requested:
                found_label = f"a {detected} build" if detected else "backend unknown"
                tried.append(
                    f"{path} ({source}): {found_label}, not the requested {requested}"
                )
                continue
            marker = _find_runtime_marker(os.path.dirname(path), build=build)
            if variant_wanted and not _marker_matches_request(
                marker,
                requested_accelerator=requested,
                selector=requested_selector,
                build=build,
            ):
                tried.append(
                    f"{path} ({source}): the requested {raw_accelerator} variant is unknown "
                    "(no matching runtime variant marker); not adopted"
                )
                continue
            smoke = await smoke_test(path)
            if smoke.ok:
                proof = DeviceCheck(ok=True, reason="no accelerator to prove")
                proof_accel: str | None = None
                if requested in _ACCELERATOR_BACKENDS:
                    proof_accel = requested
                elif requested is None and detected in _ACCELERATOR_BACKENDS:
                    proof_accel = detected
                if proof_accel is not None:
                    proof = await probe_accelerator(path, proof_accel)
                    if not proof.ok:
                        tried.append(f"{path} ({source}): {proof.reason}")
                        continue
                actual = requested if requested is not None else detected
                variant = _marker_variant(marker, actual)
                return Acquisition(
                    ok=True,
                    binary=path,
                    source=source,
                    accelerator=actual,
                    variant=variant,
                    build=build if source == "cached" else None,
                    accelerator_verified=proof.probed,
                    devices=[d.label for d in proof.devices],
                    reason=smoke.reason,
                    tried=list(tried),
                )
            tried.append(f"{path} ({source}): {smoke.reason}")
        return None

    # 1. the user's own binary, which may be the only one that runs here.
    found = await first_working(system_candidates(env=env, hints=hints), "system")
    if found is not None:
        return found

    # 2. a runtime a previous run downloaded and proved.
    cache = runtime_dir(build=build, root=root)
    cached = find_server_binary(cache) if os.path.isdir(cache) else None
    if cached is not None:
        smoke = await smoke_test(cached)
        cached_tree_accel = tree_accelerator(cache)
        cached_marker = _find_runtime_marker(cache, build=build)
        if cached_tree_accel is None and _normalise_backend(target.gpu_backend) == "metal":
            # Metal is compiled into the mac arm64 build — there is no separate
            # backend library to find, so a cached tree on a Metal host is the
            # Metal build, not a CPU one.
            cached_tree_accel = "metal"
        # On macOS/arm64 the only build upstream ships is Metal-compiled; an
        # explicit cpu request adopts it in CPU mode without relabelling it.
        cpu_on_apple_metal = (
            requested == "cpu"
            and target.key() == ("macos", "arm64")
            and cached_tree_accel == "metal"
        )
        cached_accel = (
            cached_tree_accel
            if cpu_on_apple_metal
            else requested or cached_tree_accel
        )
        # An explicit accelerator tier must not adopt a cached tree built for a
        # different accelerator (never label a CUDA tree as "cpu").
        mismatch = (
            requested is not None
            and cached_tree_accel is not None
            and cached_tree_accel != requested
            and not cpu_on_apple_metal
        )
        variant_mismatch = (
            variant_wanted
            and not cpu_on_apple_metal
            and not _marker_matches_request(
                cached_marker,
                requested_accelerator=requested,
                selector=requested_selector,
                build=build,
            )
        )
        cached_proof = DeviceCheck(ok=True, reason="no accelerator to prove")
        if (
            smoke.ok
            and not mismatch
            and not variant_mismatch
            and not cpu_on_apple_metal
            and cached_accel in _ACCELERATOR_BACKENDS
        ):
            cached_proof = await probe_accelerator(cached, cached_accel)
        if smoke.ok and not mismatch and not variant_mismatch and cached_proof.ok:
            cached_reason = smoke.reason
            if cpu_on_apple_metal:
                cached_reason = (
                    f"{smoke.reason}; CPU mode requested — using the {cached_tree_accel}-compiled "
                    f"build for {target.os}/{target.arch} in CPU mode"
                )
            cached_result = Acquisition(
                ok=True,
                binary=cached,
                source="cached",
                accelerator=cached_accel,
                variant=_marker_variant(cached_marker, cached_accel),
                requested_accelerator="cpu" if cpu_on_apple_metal else None,
                build=build,
                accelerator_verified=cached_proof.probed,
                devices=[d.label for d in cached_proof.devices],
                reason=cached_reason,
                tried=list(tried),
            )
            if allow_download and cached_cpu_runtime_wants_upgrade(
                target, cached_tree_accel, requested
            ):
                # A CPU-only cache on a GPU host is kept as the fallback while
                # the accelerated build is fetched and proved. A machine that
                # once ran CPU-only must not stay that way after a GPU appears.
                fallback_cached = cached_result
                tried.append(
                    f"{cached} (cached CPU-only): a GPU is present; trying an accelerated build"
                )
            else:
                return cached_result
        elif variant_mismatch:
            recorded = _marker_variant(cached_marker, cached_accel)
            tried.append(
                f"{cached} (cached): the cached runtime variant is {recorded or 'unknown'}, "
                f"not the requested {raw_accelerator}"
            )
        elif smoke.ok and mismatch:
            tried.append(
                f"{cached} (cached): the cached runtime is a {cached_tree_accel} build, "
                f"not the requested {requested}"
            )
        else:
            tried.append(
                f"{cached} (cached): {smoke.reason if not smoke.ok else cached_proof.reason}"
            )
        # An accelerated tree whose device cannot be seen is not adopted; the
        # download path below re-unpacks the build and can add the companion.

    if not allow_download:
        return Acquisition(
            ok=False,
            reason="no usable llama-server was found and downloading is disabled",
            tried=tried,
        )

    # 3. the pinned release — but only if a build for this machine exists.
    blocked = unsupported_reason(target)
    if blocked is not None:
        return unavailable(blocked)

    client = http or httpx.AsyncClient(timeout=httpx.Timeout(connect=15.0, read=None, write=60.0, pool=15.0))
    try:
        try:
            names = await list_release_assets(client, build=build, repo=repo)
        except httpx.HTTPError as err:
            return unavailable(
                f"could not read the llama.cpp {build} release listing: {err}"
            )
        if not names:
            return unavailable(
                f"the llama.cpp {build} release publishes no assets"
            )

        choices = _build_choices(
            names, target, build=build, repo=repo, accelerator=raw_accelerator
        )
        if not choices:
            return unavailable(
                f"no asset in llama.cpp {build} matches {target.describe()}. "
                f"The release contains: {', '.join(sorted(names)[:12])}"
            )

        # Download, extract and prove a candidate in a staging directory beside
        # the cache. Only after smoke + device proof pass does it replace the
        # cache, so a failed accelerated build never overwrites the working CPU
        # fallback (or a previous proved tree).
        parent = os.path.dirname(cache)
        try:
            os.makedirs(parent, exist_ok=True)
        except OSError as err:
            return unavailable(f"could not create a staging directory for {choices[0].name}: {err}")

        async def stage_and_prove(
            candidate: AssetChoice, stage_dir: str
        ) -> tuple[Acquisition | None, str | None, bool]:
            """Download, extract, smoke-test and prove `candidate` in `stage_dir`.

            Returns `(acquisition, failure_reason, device_proof_failed)`.
            """
            expected = KNOWN_DIGESTS.get(candidate.name)
            if expected is None and on_progress is not None:
                on_progress(
                    0,
                    f"no pinned digest for {candidate.name} — verifying size only "
                    "(add one to KNOWN_DIGESTS to enforce it)",
                )
            archive = os.path.join(stage_dir, candidate.name)
            try:
                digest = await download_asset(
                    client,
                    candidate.url,
                    archive,
                    expected_sha256=expected,
                    on_progress=on_progress,
                )
                safe_extract(archive, stage_dir)
            except (
                AcquireFailed,
                httpx.HTTPError,
                tarfile.TarError,
                zipfile.BadZipFile,
                OSError,
            ) as err:
                return None, f"{candidate.name}: {err}", False
            finally:
                Path(archive).unlink(missing_ok=True)

            binary = find_server_binary(stage_dir)
            if binary is None:
                return None, f"{candidate.name} unpacked but contains no llama-server", False
            with contextlib.suppress(OSError):
                os.chmod(binary, os.stat(binary).st_mode | 0o755)

            smoke = await smoke_test(binary)
            if not smoke.ok:
                tried.append(f"{binary} (downloaded): {smoke.reason}")
                label = _ACCELERATOR_LABELS.get(candidate.accelerator, candidate.accelerator)
                return (
                    None,
                    f"the {build} {label} build downloaded but does not run here: "
                    f"{smoke.reason}",
                    False,
                )

            proof = await _ensure_accelerator(
                client,
                names,
                candidate,
                binary,
                stage_dir,
                build=build,
                repo=repo,
                on_progress=on_progress,
            )
            if not proof.check.ok:
                tried.append(f"{binary} (downloaded): {proof.check.reason}")
                return None, proof.check.reason, True

            _write_runtime_marker(
                stage_dir,
                build=build,
                accelerator=candidate.accelerator,
                variant=candidate.variant,
            )
            try:
                _install_tree(stage_dir, cache)
            except (OSError, AcquireFailed) as err:
                return (
                    None,
                    f"{candidate.name} was proved but could not be installed into {cache}: {err}",
                    False,
                )
            installed = find_server_binary(cache)
            if installed is None:
                return (
                    None,
                    f"{candidate.name} was installed into {cache} but contains no llama-server",
                    False,
                )
            with contextlib.suppress(OSError):
                os.chmod(installed, os.stat(installed).st_mode | 0o755)

            reason = smoke.reason
            if candidate.note:
                reason = f"{reason}; {candidate.note}"
                tried.append(candidate.note)
            return (
                Acquisition(
                    ok=True,
                    binary=installed,
                    source="downloaded",
                    accelerator=candidate.accelerator,
                    variant=candidate.variant,
                    requested_accelerator=candidate.requested_accelerator,
                    build=build,
                    digest=digest,
                    digest_verified=expected is not None,
                    companion=proof.companion,
                    accelerator_verified=proof.check.probed,
                    devices=[d.label for d in proof.check.devices],
                    reason=reason,
                    tried=tried,
                ),
                None,
                False,
            )

        async def acquire_choice(
            candidate: AssetChoice,
        ) -> tuple[Acquisition | None, str | None, bool]:
            try:
                stage_dir = tempfile.mkdtemp(prefix=f".{build}.staging-", dir=parent)
            except OSError as err:
                return (
                    None,
                    f"could not create a staging directory for {candidate.name}: {err}",
                    False,
                )
            try:
                return await stage_and_prove(candidate, stage_dir)
            finally:
                shutil.rmtree(stage_dir, ignore_errors=True)

        last_failure: str | None = None
        first_failure: str | None = None
        first_proof_failed = False
        first_choice: AssetChoice | None = None
        for index, candidate in enumerate(choices):
            if fallback_cached is not None and candidate.accelerator == "cpu":
                # A proved cached CPU runtime is the fallback; no need to
                # download another CPU build over it.
                if first_failure is not None:
                    last_failure = first_failure
                elif last_failure is None:
                    last_failure = "no accelerated build is available in the release"
                continue
            if index > 0 and first_choice is not None and first_failure is not None:
                label = _ACCELERATOR_LABELS.get(first_choice.accelerator, first_choice.accelerator)
                next_label = _ACCELERATOR_LABELS.get(candidate.accelerator, candidate.accelerator)
                if first_proof_failed:
                    tried.append(
                        f"{candidate.name}: the {label} build failed device proof; "
                        f"falling back to the {next_label} build (reason: {first_failure})"
                    )
                else:
                    tried.append(
                        f"{candidate.name}: the {label} build failed ({first_failure}); "
                        f"falling back to the {next_label} build"
                    )
            result, failure, proof_failed = await acquire_choice(candidate)
            if result is not None:
                if index > 0 and first_choice is not None and first_failure is not None:
                    label = _ACCELERATOR_LABELS.get(
                        first_choice.accelerator, first_choice.accelerator
                    )
                    next_label = _ACCELERATOR_LABELS.get(
                        candidate.accelerator, candidate.accelerator
                    )
                    if first_proof_failed:
                        note = (
                            f"the {label} build failed device proof, so the {next_label} build "
                            f"({candidate.name}) was used"
                        )
                    else:
                        note = (
                            f"the {label} build failed, so the {next_label} build "
                            f"({candidate.name}) was used"
                        )
                    result.reason = f"{result.reason}; {note}" if result.reason else note
                return result
            last_failure = failure
            if (
                proof_failed
                and raw_accelerator is None
                and fallback_cached is None
                and index == 0
                and target.key() == ("macos", "arm64")
                and candidate.accelerator == "metal"
                and candidate.requested_accelerator is None
            ):
                tried.append(
                    f"{candidate.name}: the Metal build failed device proof; "
                    f"falling back to the same build in CPU mode (reason: {failure})"
                )
                cpu_note = (
                    "the Metal build failed device proof; using the Metal-compiled build "
                    f"for {target.os}/{target.arch} in CPU mode"
                )
                cpu_choice = AssetChoice(
                    name=candidate.name,
                    accelerator=candidate.accelerator,
                    url=candidate.url,
                    requested_accelerator="cpu",
                    note=cpu_note,
                    variant=candidate.variant,
                )
                cpu_result, cpu_failure, _ = await acquire_choice(cpu_choice)
                if cpu_result is not None:
                    return cpu_result
                if cpu_failure is not None:
                    last_failure = f"{failure}; CPU-mode fallback also failed: {cpu_failure}"
                continue
            if index == 0:
                first_failure = failure
                first_proof_failed = proof_failed
                first_choice = candidate
        assert last_failure is not None
        return unavailable(last_failure)
    finally:
        if http is None:
            await client.aclose()


__all__ = [
    "DEFAULT_WORKER_MODEL_ID",
    "DEFAULT_WORKER_MODEL_URL",
    "DEFAULT_WORKER_N_CTX",
    "KNOWN_DIGESTS",
    "MAX_ARCHIVE_BYTES",
    "PINNED_BUILD",
    "RELEASE_DOWNLOAD",
    "RELEASE_REPO",
    "SUPPORTED_ACCELERATORS",
    "AcquireFailed",
    "Acquisition",
    "AssetChoice",
    "Device",
    "DeviceCheck",
    "Smoke",
    "Target",
    "acquire",
    "binary_accelerator",
    "cached_cpu_runtime_wants_upgrade",
    "check_devices",
    "choose_asset",
    "choose_companion_asset",
    "classify_smoke",
    "cpu_simd_flags",
    "detect_target",
    "download_asset",
    "find_server_binary",
    "install_companion",
    "list_release_assets",
    "parse_devices",
    "probe_accelerator",
    "runtime_dir",
    "safe_extract",
    "smoke_test",
    "system_candidates",
    "tree_accelerator",
    "unsupported_reason",
]
