"""llama.cpp b13710 asset matrix — OS × arch × accelerator selection.

Hermetic: the real b13710 asset-name fixture (from the verified GitHub release
listing) is matched without any network; acquire tests use httpx.MockTransport
and mocked smoke/device gates.
"""

from __future__ import annotations

import io
import json
import os
import tarfile
from pathlib import Path

import httpx
import pytest

from outfall.core.runners import llama_release as lr
from outfall.core.runners.llama_release import (
    PINNED_BUILD,
    AssetChoice,
    Device,
    DeviceCheck,
    Smoke,
    Target,
    check_devices,
    choose_asset,
    choose_companion_asset,
    detect_target,
    parse_devices,
    tree_accelerator,
    unsupported_reason,
)
from tests.llama_release_test import B13710_ASSETS

CPU_LINUX = Target(os="linux", arch="x64", simd="avx2", gpu=False)
NVIDIA_LINUX = Target(
    os="linux", arch="x64", simd="avx2", gpu=True, gpu_name="RTX 4090",
    gpu_backend="cuda", gpu_vendor="nvidia",
)


@pytest.mark.parametrize(
    ("target", "name", "accelerator", "variant"),
    [
        (NVIDIA_LINUX, "llama-b13710-bin-ubuntu-cuda-12.8-x64.tar.gz", "cuda", "cuda-12.8"),
        (
            Target(os="linux", arch="x64", simd="avx2", gpu=True, gpu_backend="cuda", cuda_major=13),
            "llama-b13710-bin-ubuntu-cuda-13.5-x64.tar.gz",
            "cuda",
            "cuda-13.5",
        ),
        (
            Target(os="windows", arch="x64", simd="avx2", gpu=True, gpu_backend="cuda"),
            "llama-b13710-bin-win-cuda-12.4-x64.zip",
            "cuda",
            "cuda-12.4",
        ),
        (
            Target(os="windows", arch="x64", simd="avx2", gpu=True, gpu_backend="cuda", cuda_major=13),
            "llama-b13710-bin-win-cuda-13.5-x64.zip",
            "cuda",
            "cuda-13.5",
        ),
        (
            Target(os="linux", arch="arm64", simd=None, gpu=True, gpu_backend="cuda"),
            "llama-b13710-bin-ubuntu-cuda-13.5-arm64.tar.gz",
            "cuda",
            "cuda-13.5",
        ),
        (
            Target(os="windows", arch="arm64", simd=None, gpu=True, gpu_backend="cuda"),
            "llama-b13710-bin-win-cuda-13.5-arm64.zip",
            "cuda",
            "cuda-13.5",
        ),
        (
            Target(os="linux", arch="x64", simd="avx2", gpu=True, gpu_backend="vulkan"),
            "llama-b13710-bin-ubuntu-vulkan-x64.tar.gz",
            "vulkan",
            "vulkan",
        ),
        (
            Target(os="linux", arch="arm64", simd=None, gpu=True, gpu_backend="vulkan"),
            "llama-b13710-bin-ubuntu-vulkan-arm64.tar.gz",
            "vulkan",
            "vulkan",
        ),
        (
            Target(os="windows", arch="x64", simd="avx2", gpu=True, gpu_backend="vulkan"),
            "llama-b13710-bin-win-vulkan-x64.zip",
            "vulkan",
            "vulkan",
        ),
        (
            Target(os="windows", arch="arm64", simd=None, gpu=True, gpu_backend="vulkan"),
            "llama-b13710-bin-win-vulkan-arm64.zip",
            "vulkan",
            "vulkan",
        ),
        (
            Target(os="macos", arch="arm64", simd=None, gpu=True, gpu_backend="metal"),
            "llama-b13710-bin-macos-arm64.tar.gz",
            "metal",
            "metal",
        ),
        (CPU_LINUX, "llama-b13710-bin-ubuntu-x64.tar.gz", "cpu", "cpu"),
        (
            Target(os="linux", arch="arm64", simd=None, gpu=False),
            "llama-b13710-bin-ubuntu-arm64.tar.gz",
            "cpu",
            "cpu",
        ),
        (
            Target(os="windows", arch="x64", simd="avx2", gpu=False),
            "llama-b13710-bin-win-cpu-x64.zip",
            "cpu",
            "cpu",
        ),
        (
            Target(os="windows", arch="arm64", simd=None, gpu=False),
            "llama-b13710-bin-win-cpu-arm64.zip",
            "cpu",
            "cpu",
        ),
        (
            Target(os="linux", arch="s390x", simd=None, gpu=False),
            "llama-b13710-bin-ubuntu-26.04-s390x.tar.gz",
            "cpu",
            "s390x-26.04",
        ),
    ],
)
def test_matrix_selects_the_real_upstream_asset(
    target: Target, name: str, accelerator: str, variant: str
) -> None:
    choice = choose_asset(B13710_ASSETS, target)
    assert choice is not None, (target, target.describe())
    assert choice.name == name
    assert choice.accelerator == accelerator
    assert choice.variant == variant
    assert choice.url.endswith(choice.name)
    assert PINNED_BUILD in choice.url


def test_generic_s390x_is_the_second_cpu_choice_and_zdnn_is_never_taken() -> None:
    target = Target(os="linux", arch="s390x", simd=None, gpu=False)
    generic = choose_asset(["llama-b13710-bin-ubuntu-s390x.tar.gz"], target)
    assert generic is not None
    assert generic.variant == "s390x"
    assert choose_asset(["llama-b13710-bin-ubuntu-zdnn-s390x.tar.gz"], target) is None
    assert unsupported_reason(target) is None


def test_macos_x64_is_honestly_unsupported() -> None:
    target = Target(os="macos", arch="x64", simd=None, gpu=False)
    assert choose_asset(B13710_ASSETS, target) is None
    reason = unsupported_reason(target)
    assert reason is not None
    assert "macos/x64" in reason
    assert "OUTFALL_LLAMACPP_BIN" in reason


@pytest.mark.parametrize(
    ("accelerator", "expected_name", "expected_variant", "expected_accel"),
    [
        ("cuda-13", "llama-b13710-bin-ubuntu-cuda-13.5-x64.tar.gz", "cuda-13.5", "cuda"),
        ("cuda-12", "llama-b13710-bin-ubuntu-cuda-12.8-x64.tar.gz", "cuda-12.8", "cuda"),
        ("cuda", "llama-b13710-bin-ubuntu-cuda-12.8-x64.tar.gz", "cuda-12.8", "cuda"),
        ("vulkan", "llama-b13710-bin-ubuntu-vulkan-x64.tar.gz", "vulkan", "vulkan"),
        ("sycl", "llama-b13710-bin-ubuntu-sycl-fp16-x64.tar.gz", "sycl-fp16", "sycl"),
        ("sycl-fp16", "llama-b13710-bin-ubuntu-sycl-fp16-x64.tar.gz", "sycl-fp16", "sycl"),
        ("sycl-fp32", "llama-b13710-bin-ubuntu-sycl-fp32-x64.tar.gz", "sycl-fp32", "sycl"),
        (
            "openvino",
            "llama-b13710-bin-ubuntu-openvino-2026.5.1-x64.tar.gz",
            "openvino-2026.5.1",
            "openvino",
        ),
        ("cpu", "llama-b13710-bin-ubuntu-x64.tar.gz", "cpu", "cpu"),
    ],
)
def test_linux_x64_explicit_overrides(
    accelerator: str, expected_name: str, expected_variant: str, expected_accel: str
) -> None:
    choice = choose_asset(B13710_ASSETS, CPU_LINUX, accelerator=accelerator)
    assert choice is not None, accelerator
    assert choice.name == expected_name
    assert choice.accelerator == expected_accel
    assert choice.variant == expected_variant


@pytest.mark.parametrize(
    ("accelerator", "expected_name", "expected_variant", "expected_accel"),
    [
        ("cuda-13", "llama-b13710-bin-win-cuda-13.5-x64.zip", "cuda-13.5", "cuda"),
        ("cuda-12", "llama-b13710-bin-win-cuda-12.4-x64.zip", "cuda-12.4", "cuda"),
        ("rocm", "llama-b13710-bin-win-rocm-10.0-x64.zip", "rocm-10.0", "rocm"),
        ("sycl", "llama-b13710-bin-win-sycl-x64.zip", "sycl", "sycl"),
        (
            "openvino",
            "llama-b13710-bin-win-openvino-2026.5.1-x64.zip",
            "openvino-2026.5.1",
            "openvino",
        ),
        ("vulkan", "llama-b13710-bin-win-vulkan-x64.zip", "vulkan", "vulkan"),
        ("cpu", "llama-b13710-bin-win-cpu-x64.zip", "cpu", "cpu"),
    ],
)
def test_windows_x64_explicit_overrides(
    accelerator: str, expected_name: str, expected_variant: str, expected_accel: str
) -> None:
    target = Target(os="windows", arch="x64", simd="avx2", gpu=True, gpu_vendor="amd")
    choice = choose_asset(B13710_ASSETS, target, accelerator=accelerator)
    assert choice is not None, accelerator
    assert choice.name == expected_name
    assert choice.accelerator == expected_accel
    assert choice.variant == expected_variant


def test_windows_arm64_opencl_adreno_and_snapdragon_rules() -> None:
    target = Target(os="windows", arch="arm64", simd=None, gpu=True, gpu_vendor="qualcomm")
    choice = choose_asset(B13710_ASSETS, target, accelerator="opencl")
    assert choice is not None
    assert choice.name == "llama-b13710-bin-win-opencl-adreno-arm64.zip"
    assert choice.accelerator == "opencl"
    assert choice.variant == "opencl-adreno"
    assert choose_asset(B13710_ASSETS, target, accelerator="adreno") == choice
    assert choose_asset(B13710_ASSETS, target, accelerator="snapdragon") is None
    assert (
        choose_asset(B13710_ASSETS, target, accelerator="sycl-fp32") is None
    ), "an unsupported explicit variant must not fall back to another tier"


def test_linux_arm64_snapdragon_choice_and_cpu_anchor() -> None:
    target = Target(os="linux", arch="arm64", simd=None, gpu=False)
    snap = choose_asset(B13710_ASSETS, target, accelerator="snapdragon")
    assert snap is not None
    assert snap.name == "llama-b13710-bin-linux-arm64-snapdragon.tar.gz"
    assert snap.accelerator == "snapdragon"
    assert snap.variant == "snapdragon"
    assert choose_asset(["llama-b13710-bin-android-arm64-snapdragon.tar.gz"], target) is None
    assert choose_asset(["llama-b13710-bin-linux-arm64-snapdragon.tar.gz"], target) is None


def test_apple_explicit_cpu_is_honest_and_other_explicit_tiers_do_not_invent_assets() -> None:
    target = Target(os="macos", arch="arm64", simd=None, gpu=False)
    cpu = choose_asset(B13710_ASSETS, target, accelerator="cpu")
    assert cpu is not None
    assert cpu.name == "llama-b13710-bin-macos-arm64.tar.gz"
    assert cpu.accelerator == "metal"
    assert cpu.requested_accelerator == "cpu"
    assert cpu.note is not None and "CPU mode" in cpu.note
    assert choose_asset(B13710_ASSETS, target, accelerator="vulkan") is None
    assert choose_asset(B13710_ASSETS, target, accelerator="cuda-13") is None


@pytest.mark.parametrize(
    "accelerator",
    ["rocm", "opencl", "snapdragon", "metal", "cuda-12.4"],
)
def test_explicit_missing_variant_is_none_not_another_tier(accelerator: str) -> None:
    choice = choose_asset(B13710_ASSETS, CPU_LINUX, accelerator=accelerator)
    assert choice is None, accelerator


def test_automatic_fallback_chain_when_cuda_asset_is_absent() -> None:
    target = Target(
        os="linux", arch="x64", simd="avx2", gpu=True, gpu_backend="cuda", cuda_major=13
    )
    no_cuda = [n for n in B13710_ASSETS if "-cuda-" not in n and not n.startswith("cudart-")]
    vulkan = choose_asset(no_cuda, target)
    assert vulkan is not None and vulkan.accelerator == "vulkan"
    cpu_only = ["llama-b13710-bin-ubuntu-x64.tar.gz"]
    cpu = choose_asset(cpu_only, target)
    assert cpu is not None and cpu.accelerator == "cpu"


@pytest.mark.parametrize("target", [CPU_LINUX, Target(os="windows", arch="x64", simd="avx2", gpu=False)])
@pytest.mark.parametrize(
    "accelerated",
    [
        "llama-b13710-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "llama-b13710-bin-ubuntu-vulkan-x64.tar.gz",
        "llama-b13710-bin-ubuntu-sycl-fp16-x64.tar.gz",
        "llama-b13710-bin-ubuntu-openvino-2026.5.1-x64.tar.gz",
        "llama-b13710-bin-android-arm64-snapdragon.tar.gz",
        "llama-b13710-bin-linux-arm64-snapdragon.tar.gz",
        "llama-b13710-bin-ubuntu-26.04-s390x.tar.gz",
        "llama-b13710-bin-ubuntu-zdnn-s390x.tar.gz",
        "llama-b13710-bin-win-cuda-12.4-x64.zip",
        "llama-b13710-bin-win-vulkan-x64.zip",
        "llama-b13710-bin-win-rocm-10.0-x64.zip",
        "llama-b13710-bin-win-sycl-x64.zip",
        "llama-b13710-bin-win-openvino-2026.5.1-x64.zip",
        "cudart-llama-b13710-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "llama-b13710-ui.tar.gz",
        "llama-b13710-xcframework.zip",
    ],
)
def test_cpu_patterns_never_cross_match_other_assets(target: Target, accelerated: str) -> None:
    assert choose_asset([accelerated], target) is None, accelerated
    assert choose_asset([accelerated], target, accelerator="cpu") is None, accelerated


def test_no_asset_is_selected_from_non_build_or_cudart_only_listing() -> None:
    non_build = [
        "llama-b13710-ui.tar.gz",
        "llama-b13710-xcframework.zip",
        "nightly-tag.txt",
        "cudart-llama-b13710-bin-ubuntu-cuda-12.8-x64.tar.gz",
    ]
    for target in (CPU_LINUX, NVIDIA_LINUX):
        assert choose_asset(non_build, target) is None


def test_s390x_only_chooses_cpu_assets_even_with_other_platforms_present() -> None:
    target = Target(os="linux", arch="s390x", simd=None, gpu=False)
    choice = choose_asset(B13710_ASSETS, target)
    assert choice is not None
    assert choice.name == "llama-b13710-bin-ubuntu-26.04-s390x.tar.gz"
    assert choice.accelerator == "cpu"


@pytest.mark.parametrize(
    ("target", "build", "companion"),
    [
        (
            Target(os="linux", arch="x64", simd="avx2", gpu=True, cuda_major=12),
            "llama-b13710-bin-ubuntu-cuda-12.8-x64.tar.gz",
            "cudart-llama-b13710-bin-ubuntu-cuda-12.8-x64.tar.gz",
        ),
        (
            Target(os="linux", arch="x64", simd="avx2", gpu=True, cuda_major=13),
            "llama-b13710-bin-ubuntu-cuda-13.5-x64.tar.gz",
            "cudart-llama-b13710-bin-ubuntu-cuda-13.5-x64.tar.gz",
        ),
        (
            Target(os="linux", arch="arm64", simd=None, gpu=True, cuda_major=13),
            "llama-b13710-bin-ubuntu-cuda-13.5-arm64.tar.gz",
            "cudart-llama-b13710-bin-ubuntu-cuda-13.5-arm64.tar.gz",
        ),
        (
            Target(os="windows", arch="x64", simd="avx2", gpu=True, cuda_major=12),
            "llama-b13710-bin-win-cuda-12.4-x64.zip",
            "cudart-llama-bin-win-cuda-12.4-x64.zip",
        ),
        (
            Target(os="windows", arch="x64", simd="avx2", gpu=True, cuda_major=13),
            "llama-b13710-bin-win-cuda-13.5-x64.zip",
            "cudart-llama-bin-win-cuda-13.5-x64.zip",
        ),
        (
            Target(os="windows", arch="arm64", simd=None, gpu=True, cuda_major=13),
            "llama-b13710-bin-win-cuda-13.5-arm64.zip",
            "cudart-llama-bin-win-cuda-13.5-arm64.zip",
        ),
    ],
)
def test_every_cuda_variant_finds_its_companion_by_tail(
    target: Target, build: str, companion: str
) -> None:
    choice = choose_asset(B13710_ASSETS, target)
    assert choice is not None and choice.name == build
    found = choose_companion_asset(B13710_ASSETS, choice)
    assert found is not None
    assert found.name == companion
    assert found.accelerator == "cuda"
    assert found.variant == choice.variant


def test_bin_tail_matches_cudart_and_no_build_id_windows() -> None:
    assert lr._bin_tail("cudart-llama-b13710-bin-ubuntu-cuda-13.5-arm64.tar.gz") == (
        "bin-ubuntu-cuda-13.5-arm64.tar.gz"
    )
    assert lr._bin_tail("llama-b13710-bin-ubuntu-cuda-13.5-arm64.tar.gz") == (
        "bin-ubuntu-cuda-13.5-arm64.tar.gz"
    )
    assert lr._bin_tail("cudart-llama-bin-win-cuda-13.5-arm64.zip") == (
        "bin-win-cuda-13.5-arm64.zip"
    )


@pytest.mark.parametrize(
    ("accelerator", "lib", "expected"),
    [
        ("rocm", "libggml-hip.so", "rocm"),
        ("rocm", "libggml-rocm.so", "rocm"),
        ("sycl", "libggml-sycl.so", "sycl"),
        ("openvino", "libggml-openvino.so", "openvino"),
        ("opencl", "libggml-opencl.so", "opencl"),
    ],
)
def test_tree_accelerator_knows_new_backend_libraries(
    tmp_path: Path, accelerator: str, lib: str, expected: str
) -> None:
    (tmp_path / lib).write_text("", encoding="utf-8")
    assert tree_accelerator(str(tmp_path)) == expected
    assert expected == accelerator


@pytest.mark.parametrize(
    ("accelerator", "device_line"),
    [
        ("rocm", "  ROCm0: Radeon RX 7900"),
        ("sycl", "  SYCL0: Intel Arc A770"),
        ("openvino", "  OpenVINO0: Intel GPU"),
        ("opencl", "  OpenCL0: Adreno 750"),
        ("snapdragon", "  Hexagon0: Snapdragon NPU"),
    ],
)
def test_device_proof_recognises_new_accelerator_backends(
    accelerator: str, device_line: str
) -> None:
    devices = parse_devices(f"Available devices:\n{device_line}\n")
    check = check_devices(accelerator, devices)
    assert check.ok is True
    assert check.probed is True
    assert check_devices("cuda", devices).ok is False


def test_detect_target_carries_vendor_and_cuda_major() -> None:
    target = detect_target(
        system="Linux",
        machine="x86_64",
        proc_cpuinfo="",
        gpu=True,
        gpu_name="RTX 4090",
        gpu_backend="CUDA",
        gpu_vendor="NVIDIA",
        cuda_major=13,
    )
    assert target.gpu_vendor == "nvidia"
    assert target.cuda_major == 13
    text = target.describe()
    assert "cuda" in text and "nvidia" in text and "13" in text

    older = detect_target(system="Linux", machine="x86_64", proc_cpuinfo="", cuda_major=99)
    assert older.cuda_major == 13
    plain = detect_target(system="Linux", machine="x86_64", proc_cpuinfo="")
    assert plain.gpu_vendor is None and plain.cuda_major == 0


def _b13710_cuda_assets() -> list[str]:
    """Real b13710 x64 CUDA/Vulkan/CPU assets, in the release listing order.

    Windows x64 ships `cuda-13.5` and `cuda-12.4` only; Linux x64 ships
    `cuda-13.5` and `cuda-12.8`. An invented `win-cuda-12.8`/`13.0` entry let
    the tier-12 preference row pick a build Windows does not publish.
    """
    return [
        "llama-b13710-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "llama-b13710-bin-ubuntu-cuda-13.5-x64.tar.gz",
        "llama-b13710-bin-ubuntu-vulkan-x64.tar.gz",
        "llama-b13710-bin-ubuntu-x64.tar.gz",
        "llama-b13710-bin-win-cuda-12.4-x64.zip",
        "llama-b13710-bin-win-cuda-13.5-x64.zip",
        "llama-b13710-bin-win-vulkan-x64.zip",
        "llama-b13710-bin-win-cpu-x64.zip",
    ]


def test_detect_target_carries_compute_cap_and_describes_it() -> None:
    target = detect_target(
        system="Windows",
        machine="AMD64",
        proc_cpuinfo="",
        gpu=True,
        gpu_backend="cuda",
        gpu_vendor="nvidia",
        cuda_major=13,
        compute_cap="5.2",
    )
    assert target.compute_cap == "5.2"
    assert "cc=5.2" in target.describe()
    for junk in ("N/A", "junk", "5.2.1", "", None):
        assert detect_target(compute_cap=junk).compute_cap is None, junk
    assert Target(os="linux", arch="x64", simd="avx2", gpu=True, compute_cap="bad").compute_cap is None


def test_cuda_selector_picks_tier_12_for_compute_cap_below_7_5() -> None:
    assets = _b13710_cuda_assets()
    m4000_win = Target(
        os="windows",
        arch="x64",
        simd="avx2",
        gpu=True,
        gpu_backend="cuda",
        gpu_vendor="nvidia",
        cuda_major=13,
        compute_cap="5.2",
    )
    win = choose_asset(assets, m4000_win)
    assert win is not None
    assert win.name == "llama-b13710-bin-win-cuda-12.4-x64.zip", win.name

    m4000_linux = Target(
        os="linux",
        arch="x64",
        simd="avx2",
        gpu=True,
        gpu_backend="cuda",
        gpu_vendor="nvidia",
        cuda_major=13,
        compute_cap="5.2",
    )
    linux = choose_asset(assets, m4000_linux)
    assert linux is not None
    assert linux.name == "llama-b13710-bin-ubuntu-cuda-12.8-x64.tar.gz", linux.name

    # Explicit `cuda` uses the same auto selector; concrete requests stay strict.
    explicit_auto = choose_asset(assets, m4000_linux, accelerator="cuda")
    assert explicit_auto is not None and "cuda-12.8" in explicit_auto.name
    explicit_13 = choose_asset(assets, m4000_linux, accelerator="cuda-13")
    assert explicit_13 is not None and "cuda-13" in explicit_13.name
    assert explicit_13.variant == "cuda-13.5"


def test_cuda_selector_keeps_tier_13_for_supported_cards_and_unknown_cap() -> None:
    assets = _b13710_cuda_assets()
    rtx4090 = Target(
        os="linux",
        arch="x64",
        simd="avx2",
        gpu=True,
        gpu_backend="cuda",
        gpu_vendor="nvidia",
        cuda_major=13,
        compute_cap="8.9",
    )
    chosen = choose_asset(assets, rtx4090)
    assert chosen is not None and chosen.variant == "cuda-13.5"

    unknown_cap = Target(
        os="linux",
        arch="x64",
        simd="avx2",
        gpu=True,
        gpu_backend="cuda",
        gpu_vendor="nvidia",
        cuda_major=13,
        compute_cap=None,
    )
    chosen_unknown = choose_asset(assets, unknown_cap)
    assert chosen_unknown is not None and chosen_unknown.variant == "cuda-13.5"

    # 7.5 is the CUDA 13 floor: it stays on 13.
    cc_75 = Target(
        os="linux",
        arch="x64",
        simd="avx2",
        gpu=True,
        gpu_backend="cuda",
        gpu_vendor="nvidia",
        cuda_major=13,
        compute_cap="7.5",
    )
    chosen_75 = choose_asset(assets, cc_75)
    assert chosen_75 is not None and chosen_75.variant == "cuda-13.5"

    arm64 = Target(
        os="linux",
        arch="arm64",
        simd=None,
        gpu=True,
        gpu_backend="cuda",
        gpu_vendor="nvidia",
        cuda_major=12,
        compute_cap="5.2",
    )
    assert lr._cuda_selector(arm64) == "tier:13"
    arm_assets = [
        "llama-b13710-bin-ubuntu-cuda-13.5-arm64.tar.gz",
        "llama-b13710-bin-ubuntu-cuda-12.8-arm64.tar.gz",
    ]
    arm_chosen = choose_asset(arm_assets, arm64, build="b13710")
    assert arm_chosen is not None and arm_chosen.variant == "cuda-13.5"


def test_cuda_selector_rule_for_old_cards_and_driver_majors() -> None:
    from outfall.core.runners.llama_release import _cuda_selector

    def target(**kwargs: object) -> Target:
        base: dict[str, object] = {
            "os": "linux",
            "arch": "x64",
            "simd": "avx2",
            "gpu": True,
            "gpu_backend": "cuda",
        }
        base.update(kwargs)
        return Target(**base)  # type: ignore[arg-type]

    assert _cuda_selector(target(cuda_major=13, compute_cap="5.2")) == "tier:12"
    assert _cuda_selector(target(cuda_major=12, compute_cap="5.2")) == "tier:12"
    assert _cuda_selector(target(cuda_major=13, compute_cap="7.5")) == "tier:13"
    assert _cuda_selector(target(cuda_major=13, compute_cap="8.9")) == "tier:13"
    assert _cuda_selector(target(cuda_major=13, compute_cap=None)) == "tier:13"
    assert _cuda_selector(target(cuda_major=12, compute_cap=None)) == "tier:12"
    assert _cuda_selector(target(cuda_major=12, compute_cap="5.2", arch="arm64")) == "tier:13"


def _tarball_bytes(content: str) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        data = content.encode("utf-8")
        info = tarfile.TarInfo(f"llama-{PINNED_BUILD}/llama-server")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


async def test_automatic_cuda_proof_failure_falls_back_to_vulkan_then_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "runtime"
    target = Target(
        os="linux", arch="x64", simd="avx2", gpu=True, gpu_backend="cuda", cuda_major=13
    )
    cuda_asset = "llama-b13710-bin-ubuntu-cuda-13.5-x64.tar.gz"
    vulkan_asset = "llama-b13710-bin-ubuntu-vulkan-x64.tar.gz"
    cpu_asset = "llama-b13710-bin-ubuntu-x64.tar.gz"
    assets = [cuda_asset, vulkan_asset, cpu_asset]
    payloads = {
        cuda_asset: _tarball_bytes("cuda"),
        vulkan_asset: _tarball_bytes("vulkan"),
        cpu_asset: _tarball_bytes("cpu"),
    }
    seen: list[str] = []

    async def fake_smoke(binary: str, *, timeout: float = 20.0) -> Smoke:
        return Smoke(ok=True, reason="version: test")

    async def fake_probe(binary: str, accelerator: str, *, timeout: float = 60.0) -> DeviceCheck:
        if accelerator == "cuda":
            return DeviceCheck(ok=False, reason="no CUDA device", devices=(), probed=True)
        device = Device(backend=accelerator, label=f"{accelerator.upper()}0: Test GPU")
        return DeviceCheck(ok=True, reason=device.label, devices=(device,), probed=True)

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [])
    monkeypatch.setattr(lr, "smoke_test", fake_smoke)
    monkeypatch.setattr(lr, "probe_accelerator", fake_probe)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if "api.github.com" in request.url.host:
            return httpx.Response(200, json={"assets": [{"name": n} for n in assets]})
        for name, blob in payloads.items():
            if request.url.path.endswith(name):
                return httpx.Response(200, content=blob)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(
            target, http=http, root=str(root), env={"PATH": ""}, hints=()
        )

    assert result.ok, result.reason
    assert result.accelerator == "vulkan"
    assert result.variant == "vulkan"
    assert result.binary is not None
    assert Path(result.binary).read_text(encoding="utf-8") == "vulkan"
    assert any(cuda_asset in url for url in seen)
    assert any(vulkan_asset in url for url in seen)
    assert not any(cpu_asset in url for url in seen)
    assert any("failed device proof" in line for line in result.tried)
    assert any("falling back to the Vulkan build" in line for line in result.tried)


async def test_automatic_missing_cuda_asset_uses_vulkan_and_explicit_cuda13_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "runtime"
    target = Target(
        os="linux", arch="x64", simd="avx2", gpu=True, gpu_backend="cuda", cuda_major=13
    )
    vulkan_asset = "llama-b13710-bin-ubuntu-vulkan-x64.tar.gz"
    assets = [vulkan_asset]
    seen: list[str] = []

    async def fake_smoke(binary: str, *, timeout: float = 20.0) -> Smoke:
        return Smoke(ok=True, reason="version: test")

    async def fake_probe(binary: str, accelerator: str, *, timeout: float = 60.0) -> DeviceCheck:
        device = Device(backend=accelerator, label=f"{accelerator.upper()}0: Test GPU")
        return DeviceCheck(ok=True, reason=device.label, devices=(device,), probed=True)

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [])
    monkeypatch.setattr(lr, "smoke_test", fake_smoke)
    monkeypatch.setattr(lr, "probe_accelerator", fake_probe)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if "api.github.com" in request.url.host:
            return httpx.Response(200, json={"assets": [{"name": n} for n in assets]})
        if request.url.path.endswith(vulkan_asset):
            return httpx.Response(200, content=_tarball_bytes("vulkan"))
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        auto = await lr.acquire(target, http=http, root=str(root), env={"PATH": ""}, hints=())
    assert auto.ok, auto.reason
    assert auto.accelerator == "vulkan"

    strict_seen: list[str] = []

    def strict_handler(request: httpx.Request) -> httpx.Response:
        strict_seen.append(str(request.url))
        if "api.github.com" in request.url.host:
            return httpx.Response(200, json={"assets": [{"name": n} for n in assets]})
        raise AssertionError(f"explicit request downloaded another tier: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(strict_handler)) as http:
        strict = await lr.acquire(
            target,
            http=http,
            root=str(tmp_path / "strict"),
            env={"PATH": ""},
            hints=(),
            accelerator="cuda-13",
        )
    assert strict.ok is False
    assert strict.reason is not None
    assert "no asset" in strict.reason
    # Only the release listing was fetched — no fallback tier was downloaded.
    assert all("/releases/" in url or "api.github.com" in url for url in strict_seen)


async def test_explicit_cuda13_absent_reports_no_matching_asset(
    tmp_path: Path,
) -> None:
    target = Target(os="linux", arch="x64", simd="avx2", gpu=True, gpu_backend="cuda")
    assets = ["llama-b13710-bin-ubuntu-x64.tar.gz"]

    def handler(request: httpx.Request) -> httpx.Response:
        if "api.github.com" in request.url.host:
            return httpx.Response(200, json={"assets": [{"name": n} for n in assets]})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(
            target,
            http=http,
            root=str(tmp_path / "runtime"),
            env={"PATH": ""},
            hints=(),
            accelerator="cuda-13",
        )
    assert result.ok is False
    assert result.reason is not None
    assert "no asset" in result.reason


def test_variant_is_serialised_on_asset_choice_and_acquisition(tmp_path: Path) -> None:
    choice = choose_asset(B13710_ASSETS, NVIDIA_LINUX)
    assert isinstance(choice, AssetChoice)
    assert choice.variant == "cuda-12.8"
    acq = lr.Acquisition(ok=True, variant=choice.variant)
    assert acq.to_dict()["variant"] == "cuda-12.8"


# ---------------------------------------------------------------------------
# QA follow-ups: allowlist export, backend aliases, CUDA minors, OS hints,
# runtime marker / concrete variant enforcement, install rollback safety
# ---------------------------------------------------------------------------


def test_supported_accelerators_export_aligns_resolver_cli_and_api() -> None:
    from outfall.cli.init import supported_accelerators
    from outfall.gateway import runners_api

    expected = {
        "cuda",
        "cuda-13",
        "cuda-12",
        "cuda-13.5",
        "cuda-12.8",
        "cuda-12.4",
        "rocm",
        "rocm-10.0",
        "hip",
        "sycl",
        "sycl-fp16",
        "sycl-fp32",
        "openvino",
        "opencl",
        "opencl-adreno",
        "adreno",
        "snapdragon",
        "vulkan",
        "metal",
        "cpu",
    }
    exported = tuple(lr.SUPPORTED_ACCELERATORS)
    assert len(exported) == len(set(exported))
    assert set(exported) == expected
    assert set(lr._ACCELERATOR_REQUESTS) == expected
    assert all(lr._parse_explicit(name) is not None for name in exported)
    assert "SUPPORTED_ACCELERATORS" in lr.__all__
    assert tuple(supported_accelerators()) == exported
    assert tuple(runners_api._supported_accelerators()) == exported


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [
        ("hip", "rocm"),
        ("ROCM-10.0", "rocm"),
        ("rocm", "rocm"),
        ("opencl-adreno", "opencl"),
        ("adreno", "opencl"),
        ("sycl-fp16", "sycl"),
        ("sycl-fp32", "sycl"),
        ("cuda-13", "cuda"),
        ("cuda-13.5", "cuda"),
        ("cuda-12.8", "cuda"),
        ("vulkan", "vulkan"),
        ("metal", "metal"),
        ("cpu", "cpu"),
    ],
)
def test_target_normalises_gpu_backend_aliases(alias: str, canonical: str) -> None:
    target = Target(os="linux", arch="x64", simd="avx2", gpu=True, gpu_backend=alias)
    assert target.gpu_backend == canonical
    detected = detect_target(
        system="Linux", machine="x86_64", proc_cpuinfo="", gpu=True, gpu_backend=alias
    )
    assert detected.gpu_backend == canonical


def test_alias_backends_do_not_fall_into_the_cuda_chain() -> None:
    rocm_target = Target(
        os="windows", arch="x64", simd="avx2", gpu=True, gpu_backend="rocm-10.0"
    )
    rocm = choose_asset(B13710_ASSETS, rocm_target)
    assert rocm is not None
    assert rocm.name == "llama-b13710-bin-win-rocm-10.0-x64.zip"
    assert rocm.accelerator == "rocm"

    hip = choose_asset(
        B13710_ASSETS,
        Target(os="windows", arch="x64", simd="avx2", gpu=True, gpu_backend="hip"),
    )
    assert hip is not None and hip.accelerator == "rocm"

    sycl = choose_asset(
        B13710_ASSETS,
        Target(os="linux", arch="x64", simd="avx2", gpu=True, gpu_backend="sycl-fp16"),
    )
    assert sycl is not None
    assert sycl.variant == "sycl-fp16" and sycl.accelerator == "sycl"

    opencl = choose_asset(
        B13710_ASSETS,
        Target(os="windows", arch="arm64", simd=None, gpu=True, gpu_backend="opencl-adreno"),
    )
    assert opencl is not None
    assert opencl.name == "llama-b13710-bin-win-opencl-adreno-arm64.zip"
    assert opencl.accelerator == "opencl"

    unknown = choose_asset(
        B13710_ASSETS,
        Target(os="linux", arch="x64", simd="avx2", gpu=True, gpu_backend="tpu"),
    )
    assert unknown is not None and unknown.accelerator != "cuda"


def test_future_linux_cuda_minors_match_and_parse_variant_labels() -> None:
    assets = [
        "llama-b14000-bin-ubuntu-cuda-13.6-x64.tar.gz",
        "llama-b14000-bin-ubuntu-cuda-12.9-x64.tar.gz",
        "llama-b14000-bin-ubuntu-cuda-13.6-arm64.tar.gz",
        "llama-b14000-bin-ubuntu-vulkan-x64.tar.gz",
        "llama-b14000-bin-ubuntu-x64.tar.gz",
    ]
    x64_13 = Target(
        os="linux", arch="x64", simd="avx2", gpu=True, gpu_backend="cuda", cuda_major=13
    )
    picked_13 = choose_asset(assets, x64_13, build="b14000")
    assert picked_13 is not None
    assert picked_13.name == "llama-b14000-bin-ubuntu-cuda-13.6-x64.tar.gz"
    assert picked_13.variant == "cuda-13.6"
    assert "b14000" in picked_13.url

    x64_12 = Target(
        os="linux", arch="x64", simd="avx2", gpu=True, gpu_backend="cuda", cuda_major=12
    )
    picked_12 = choose_asset(assets, x64_12, build="b14000")
    assert picked_12 is not None
    assert picked_12.name == "llama-b14000-bin-ubuntu-cuda-12.9-x64.tar.gz"
    assert picked_12.variant == "cuda-12.9"

    arm_13 = Target(
        os="linux", arch="arm64", simd=None, gpu=True, gpu_backend="cuda", cuda_major=13
    )
    picked_arm = choose_asset(assets, arm_13, build="b14000")
    assert picked_arm is not None
    assert picked_arm.name == "llama-b14000-bin-ubuntu-cuda-13.6-arm64.tar.gz"
    assert picked_arm.variant == "cuda-13.6"

    both = [
        "llama-b14000-bin-ubuntu-cuda-13.6-x64.tar.gz",
        "llama-b14000-bin-ubuntu-cuda-13.5-x64.tar.gz",
        "llama-b14000-bin-ubuntu-cuda-12.9-x64.tar.gz",
        "llama-b14000-bin-ubuntu-cuda-12.8-x64.tar.gz",
    ]
    preferred_13 = choose_asset(both, x64_13, build="b14000")
    assert preferred_13 is not None and preferred_13.variant == "cuda-13.5"
    preferred_12 = choose_asset(both, x64_12, build="b14000")
    assert preferred_12 is not None and preferred_12.variant == "cuda-12.8"

    tier = choose_asset(assets, x64_13, build="b14000", accelerator="cuda-13")
    assert tier is not None and tier.variant == "cuda-13.6"
    assert (
        choose_asset(assets, x64_13, build="b14000", accelerator="cuda-13.5") is None
    ), "an exact concrete variant must not match a different minor"


def test_windows_system_hints_cover_program_files_chocolatey_and_winget() -> None:
    hints = lr._windows_system_hints({"LOCALAPPDATA": r"C:\Users\qa\AppData\Local"})
    assert len(hints) <= 10
    assert len(hints) == len(set(hints))
    assert all(hint.endswith("llama-server.exe") for hint in hints)
    assert any("Program Files" in hint for hint in hints)
    assert any("Program Files (x86)" in hint for hint in hints)
    assert any(
        hint.endswith(r"llama.cpp\build\bin\Release\llama-server.exe") for hint in hints
    )
    assert any("chocolatey" in hint and "lib" in hint for hint in hints)
    assert any("WinGet" in hint and "Links" in hint for hint in hints)


def test_system_candidates_are_os_aware(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lr, "_SYSTEM_HINTS", lr._DEFAULT_SYSTEM_HINTS)
    monkeypatch.setattr(lr.os.path, "isfile", lambda path: True)

    monkeypatch.setattr(lr.platform, "system", lambda: "Linux")
    linux = lr.system_candidates(env={"PATH": ""})
    assert "/usr/local/bin/llama-server" in linux
    assert all(
        "Program Files" not in path
        and "llama-server.exe" not in path
        and "WinGet" not in path
        and "/opt/homebrew" not in path
        for path in linux
    )

    monkeypatch.setattr(lr.platform, "system", lambda: "Darwin")
    macos = lr.system_candidates(env={"PATH": ""})
    assert "/opt/homebrew/bin/llama-server" in macos
    assert "/opt/local/bin/llama-server" in macos
    assert all("Program Files" not in path and "llama-server.exe" not in path for path in macos)

    monkeypatch.setattr(lr.platform, "system", lambda: "Windows")
    windows = lr.system_candidates(
        env={"PATH": "", "LOCALAPPDATA": r"C:\Users\qa\AppData\Local"}
    )
    assert any(
        "Program Files" in path and path.endswith("llama-server.exe") for path in windows
    )
    assert any("chocolatey" in path and path.endswith("llama-server.exe") for path in windows)
    assert any("WinGet" in path and path.endswith("llama-server.exe") for path in windows)
    assert all("/opt/homebrew" not in path for path in windows)


def test_monkeypatched_system_hints_load_for_the_matching_os(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "llama-server.exe"
    fake.write_text("binary", encoding="utf-8")
    monkeypatch.setattr(lr, "_SYSTEM_HINTS", (str(fake),))
    monkeypatch.setattr(lr.platform, "system", lambda: "Windows")
    assert str(fake) in lr.system_candidates(env={"PATH": ""})


async def test_download_writes_runtime_marker_and_cached_variant_is_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "runtime"
    target = Target(
        os="linux", arch="x64", simd="avx2", gpu=True, gpu_backend="cuda", cuda_major=13
    )
    asset = "llama-b13710-bin-ubuntu-cuda-13.5-x64.tar.gz"

    async def smoke_ok(binary: str, *, timeout: float = 20.0) -> Smoke:
        return Smoke(ok=True, reason="version: b13710")

    async def probe_cuda(binary: str, accelerator: str, *, timeout: float = 60.0) -> DeviceCheck:
        device = Device(backend="cuda", label="CUDA0: Test GPU")
        return DeviceCheck(ok=True, reason=device.label, devices=(device,), probed=True)

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [])
    monkeypatch.setattr(lr, "smoke_test", smoke_ok)
    monkeypatch.setattr(lr, "probe_accelerator", probe_cuda)

    def handler(request: httpx.Request) -> httpx.Response:
        if "api.github.com" in request.url.host:
            return httpx.Response(200, json={"assets": [{"name": asset}]})
        if request.url.path.endswith(asset):
            return httpx.Response(200, content=_tarball_bytes("cuda-13.5"))
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        first = await lr.acquire(
            target,
            http=http,
            root=str(root),
            env={"PATH": ""},
            hints=(),
            accelerator="cuda-13",
        )
    assert first.ok, first.reason
    assert first.source == "downloaded"
    assert first.variant == "cuda-13.5"
    cache = Path(lr.runtime_dir(build=PINNED_BUILD, root=str(root)))
    marker = cache / lr._RUNTIME_MARKER
    assert marker.is_file()
    assert json.loads(marker.read_text(encoding="utf-8")) == {
        "build": PINNED_BUILD,
        "accelerator": "cuda",
        "variant": "cuda-13.5",
    }

    def no_network(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"the network was touched: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(no_network)) as http:
        reused = await lr.acquire(
            target,
            http=http,
            root=str(root),
            env={"PATH": ""},
            hints=(),
            accelerator="cuda-13.5",
        )
    assert reused.ok, reused.reason
    assert reused.source == "cached"
    assert reused.variant == "cuda-13.5"

    wrong = await lr.acquire(
        target,
        root=str(root),
        env={"PATH": ""},
        hints=(),
        accelerator="cuda-12",
        allow_download=False,
    )
    assert wrong.ok is False and wrong.binary is None
    assert any(
        "cuda-13.5" in line and "not the requested cuda-12" in line for line in wrong.tried
    )


async def test_system_binary_with_matching_marker_reports_its_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bindir = tmp_path / "sysbin"
    bindir.mkdir()
    binary = bindir / "llama-server"
    binary.write_text("#!/bin/sh\necho 'version: b13710'\n", encoding="utf-8")
    binary.chmod(0o755)
    (bindir / "libggml-cuda.so").write_text("", encoding="utf-8")
    (bindir / lr._RUNTIME_MARKER).write_text(
        json.dumps(
            {"build": PINNED_BUILD, "accelerator": "cuda", "variant": "cuda-13.5"}
        ),
        encoding="utf-8",
    )

    async def smoke_ok(binary_path: str, *, timeout: float = 20.0) -> Smoke:
        return Smoke(ok=True, reason="version: b13710")

    async def probe_cuda(binary_path: str, accelerator: str, *, timeout: float = 60.0) -> DeviceCheck:
        device = Device(backend="cuda", label="CUDA0: Test GPU")
        return DeviceCheck(ok=True, reason=device.label, devices=(device,), probed=True)

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [str(binary)])
    monkeypatch.setattr(lr, "smoke_test", smoke_ok)
    monkeypatch.setattr(lr, "probe_accelerator", probe_cuda)

    result = await lr.acquire(
        Target(
            os="linux", arch="x64", simd="avx2", gpu=True, gpu_backend="cuda", cuda_major=13
        ),
        root=str(tmp_path / "runtime"),
        env={"PATH": ""},
        hints=(),
        accelerator="cuda-13",
        allow_download=False,
    )
    assert result.ok, result.reason
    assert result.source == "system"
    assert result.binary == str(binary)
    assert result.variant == "cuda-13.5"


def test_install_tree_preserves_backup_when_restore_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "runtime" / PINNED_BUILD
    cache.mkdir(parents=True)
    (cache / "old.txt").write_text("old", encoding="utf-8")
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "new.txt").write_text("new", encoding="utf-8")

    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            real_replace(src, dst)
            return
        raise OSError("simulated replace failure")

    def failing_move(src: str, dst: str) -> None:
        raise OSError("simulated move failure")

    monkeypatch.setattr(lr.os, "replace", flaky_replace)
    monkeypatch.setattr(lr.shutil, "move", failing_move)

    with pytest.raises(lr.AcquireFailed) as exc:
        lr._install_tree(str(staging), str(cache))

    backups = list(cache.parent.glob(f"{cache.name}.old-*"))
    assert len(backups) == 1, f"backup was not preserved: {backups}"
    assert backups[0].name in str(exc.value)
    assert "preserved at" in str(exc.value)
    assert (backups[0] / "old.txt").read_text(encoding="utf-8") == "old"
    assert not cache.exists()


def test_install_tree_keeps_old_cache_when_rename_aside_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "runtime" / PINNED_BUILD
    cache.mkdir(parents=True)
    (cache / "old.txt").write_text("old", encoding="utf-8")
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "new.txt").write_text("new", encoding="utf-8")

    removed: list[str] = []

    def locked_replace(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        raise OSError("file locked by another process")

    def failing_move(src: str, dst: str) -> None:
        raise OSError("simulated move failure")

    monkeypatch.setattr(lr.os, "replace", locked_replace)
    monkeypatch.setattr(lr.shutil, "move", failing_move)
    monkeypatch.setattr(
        lr.shutil, "rmtree", lambda path, ignore_errors=False: removed.append(str(path))
    )

    with pytest.raises(lr.AcquireFailed) as exc:
        lr._install_tree(str(staging), str(cache))

    assert str(cache) in str(exc.value)
    assert "left untouched" in str(exc.value)
    assert (cache / "old.txt").read_text(encoding="utf-8") == "old"
    assert removed == [], f"the old cache tree was deleted: {removed}"
    assert (staging / "new.txt").is_file()


def test_install_tree_normal_replacement_still_works(tmp_path: Path) -> None:
    cache = tmp_path / "runtime" / PINNED_BUILD
    cache.mkdir(parents=True)
    (cache / "old.txt").write_text("old", encoding="utf-8")
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "new.txt").write_text("new", encoding="utf-8")

    lr._install_tree(str(staging), str(cache))

    assert (cache / "new.txt").read_text(encoding="utf-8") == "new"
    assert not (cache / "old.txt").exists()
    assert list(cache.parent.glob(f"{cache.name}.old-*")) == []


async def test_auto_system_binary_proof_failure_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bindir = tmp_path / "sysbin"
    bindir.mkdir()
    binary = bindir / "llama-server"
    binary.write_text("#!/bin/sh\necho 'version: b13710'\n", encoding="utf-8")
    binary.chmod(0o755)
    (bindir / "libggml-cuda.so").write_text("", encoding="utf-8")
    probed: list[str] = []

    async def smoke_ok(binary_path: str, *, timeout: float = 20.0) -> Smoke:
        return Smoke(ok=True, reason="version: b13710")

    async def probe_fail(binary_path: str, accelerator: str, *, timeout: float = 60.0) -> DeviceCheck:
        probed.append(accelerator)
        return DeviceCheck(ok=False, reason="no CUDA device", devices=(), probed=True)

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [str(binary)])
    monkeypatch.setattr(lr, "smoke_test", smoke_ok)
    monkeypatch.setattr(lr, "probe_accelerator", probe_fail)

    result = await lr.acquire(
        NVIDIA_LINUX,
        root=str(tmp_path / "runtime"),
        env={"PATH": ""},
        hints=(),
        allow_download=False,
    )
    assert result.ok is False
    assert result.binary is None
    assert probed == ["cuda"]
    assert any("no CUDA device" in line for line in result.tried)


async def test_auto_system_binary_proof_success_is_adopted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bindir = tmp_path / "sysbin"
    bindir.mkdir()
    binary = bindir / "llama-server"
    binary.write_text("#!/bin/sh\necho 'version: b13710'\n", encoding="utf-8")
    binary.chmod(0o755)
    (bindir / "libggml-cuda.so").write_text("", encoding="utf-8")
    probed: list[str] = []

    async def smoke_ok(binary_path: str, *, timeout: float = 20.0) -> Smoke:
        return Smoke(ok=True, reason="version: b13710")

    async def probe_ok(binary_path: str, accelerator: str, *, timeout: float = 60.0) -> DeviceCheck:
        probed.append(accelerator)
        device = Device(backend="cuda", label="CUDA0: Test GPU")
        return DeviceCheck(ok=True, reason=device.label, devices=(device,), probed=True)

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [str(binary)])
    monkeypatch.setattr(lr, "smoke_test", smoke_ok)
    monkeypatch.setattr(lr, "probe_accelerator", probe_ok)

    result = await lr.acquire(
        NVIDIA_LINUX,
        root=str(tmp_path / "runtime"),
        env={"PATH": ""},
        hints=(),
        allow_download=False,
    )
    assert result.ok, result.reason
    assert result.source == "system"
    assert result.binary == str(binary)
    assert result.accelerator == "cuda"
    assert result.accelerator_verified is True
    assert probed == ["cuda"]


def test_marker_requires_a_non_empty_build_string(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    tree.mkdir()
    marker = tree / lr._RUNTIME_MARKER
    for payload in (
        {"accelerator": "cuda", "variant": "cuda-13.5"},
        {"build": None, "accelerator": "cuda", "variant": "cuda-13.5"},
        {"build": "", "accelerator": "cuda", "variant": "cuda-13.5"},
        {"build": 13710, "accelerator": "cuda", "variant": "cuda-13.5"},
    ):
        marker.write_text(json.dumps(payload), encoding="utf-8")
        assert lr._read_runtime_marker(str(tree)) is None, payload
        assert lr._find_runtime_marker(str(tree)) is None, payload
        assert (
            lr._marker_matches_request(
                payload,
                requested_accelerator="cuda",
                selector="tier:13",
                build=PINNED_BUILD,
            )
            is False
        ), payload

    marker.write_text(
        json.dumps({"build": PINNED_BUILD, "accelerator": "cuda", "variant": "cuda-13.5"}),
        encoding="utf-8",
    )
    assert lr._read_runtime_marker(str(tree), build="b99999") is None
    loaded = lr._read_runtime_marker(str(tree), build=PINNED_BUILD)
    assert loaded is not None
    assert (
        lr._marker_matches_request(
            loaded,
            requested_accelerator="cuda",
            selector="tier:13",
            build=PINNED_BUILD,
        )
        is True
    )
    assert (
        lr._marker_matches_request(
            loaded,
            requested_accelerator="cuda",
            selector="tier:13",
            build="b99999",
        )
        is False
    )


def test_runtime_marker_deep_json_fails_closed(tmp_path: Path) -> None:
    (tmp_path / lr._RUNTIME_MARKER).write_text("[" * 2000 + "]" * 2000, encoding="utf-8")
    assert lr._read_runtime_marker(str(tmp_path)) is None
    assert lr._find_runtime_marker(str(tmp_path)) is None


def test_system_candidates_explicit_env_does_not_leak_host_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, str | None]] = []

    def fake_which(name: str, path: str | None = None) -> str | None:
        seen.append((name, path))
        if path is None:
            return "/host/should/not/leak/llama-server"
        return None

    monkeypatch.setattr(lr.shutil, "which", fake_which)
    assert lr.system_candidates(env={}, hints=()) == []
    assert seen and all(path == "" for _, path in seen)

    seen.clear()
    assert lr.system_candidates(env={"PATH": "/custom/bin"}, hints=()) == []
    assert seen and all(path == "/custom/bin" for _, path in seen)


@pytest.mark.parametrize("bad_build", ["../x", "/abs", "a/b", "..", "", ".hidden", "b1..b"])
async def test_invalid_build_ids_are_rejected(tmp_path: Path, bad_build: str) -> None:
    with pytest.raises(ValueError):
        lr.runtime_dir(build=bad_build, root=str(tmp_path))
    with pytest.raises(ValueError):
        lr.choose_asset(B13710_ASSETS, CPU_LINUX, build=bad_build)
    choice = choose_asset(B13710_ASSETS, NVIDIA_LINUX)
    assert choice is not None
    with pytest.raises(ValueError):
        lr.choose_companion_asset(B13710_ASSETS, choice, build=bad_build)

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"the network was touched: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        with pytest.raises(ValueError):
            await lr.list_release_assets(http, build=bad_build)
        result = await lr.acquire(
            CPU_LINUX,
            http=http,
            root=str(tmp_path / "runtime"),
            env={"PATH": ""},
            hints=(),
            build=bad_build,
        )
    assert result.ok is False
    assert result.binary is None
    assert result.reason is not None
    assert "invalid" in result.reason and "build" in result.reason


def test_windows_system_candidates_find_release_and_chocolatey_lib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lr, "_SYSTEM_HINTS", lr._DEFAULT_SYSTEM_HINTS)
    monkeypatch.setattr(lr.platform, "system", lambda: "Windows")
    env = {
        "PATH": "",
        "ProgramFiles": r"C:\PF",
        "ProgramData": r"C:\PD",
        "LOCALAPPDATA": r"C:\LA",
    }
    wanted = {
        r"C:\PF\llama.cpp\build\bin\Release\llama-server.exe",
        r"C:\PD\chocolatey\lib\llama.cpp\tools\llama-server.exe",
        r"C:\LA\Microsoft\WinGet\Links\llama-server.exe",
    }
    monkeypatch.setattr(lr.os.path, "isfile", lambda path: path in wanted)
    found = lr.system_candidates(env=env)
    assert wanted.issubset(set(found))


async def test_macos_arm64_auto_falls_back_to_cpu_mode_when_metal_proof_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = Target(
        os="macos", arch="arm64", simd=None, gpu=True, gpu_backend="metal", gpu_vendor="apple"
    )
    asset = f"llama-{PINNED_BUILD}-bin-macos-arm64.tar.gz"
    seen: list[str] = []
    probed: list[str] = []

    async def smoke_ok(binary: str, *, timeout: float = 20.0) -> Smoke:
        return Smoke(ok=True, reason="version: b13710")

    async def probe_metal_fail(
        binary: str, accelerator: str, *, timeout: float = 60.0
    ) -> DeviceCheck:
        probed.append(accelerator)
        return DeviceCheck(ok=False, reason="no Metal device", devices=(), probed=True)

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [])
    monkeypatch.setattr(lr, "smoke_test", smoke_ok)
    monkeypatch.setattr(lr, "probe_accelerator", probe_metal_fail)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if "api.github.com" in request.url.host:
            return httpx.Response(200, json={"assets": [{"name": asset}]})
        if request.url.path.endswith(asset):
            return httpx.Response(200, content=_tarball_bytes("mac"))
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(
            target,
            http=http,
            root=str(tmp_path / "runtime"),
            env={"PATH": ""},
            hints=(),
        )

    assert result.ok, result.reason
    assert result.source == "downloaded"
    assert result.accelerator == "metal"
    assert result.requested_accelerator == "cpu"
    assert result.variant == "metal"
    assert result.reason is not None and "CPU mode" in result.reason
    assert probed == ["metal"]
    assert any("failed device proof" in line and "CPU mode" in line for line in result.tried)
    assert any(asset in url for url in seen)


async def test_macos_arm64_explicit_metal_proof_failure_stays_strict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = Target(
        os="macos", arch="arm64", simd=None, gpu=True, gpu_backend="metal", gpu_vendor="apple"
    )
    asset = f"llama-{PINNED_BUILD}-bin-macos-arm64.tar.gz"
    probed: list[str] = []

    async def smoke_ok(binary: str, *, timeout: float = 20.0) -> Smoke:
        return Smoke(ok=True, reason="version: b13710")

    async def probe_metal_fail(
        binary: str, accelerator: str, *, timeout: float = 60.0
    ) -> DeviceCheck:
        probed.append(accelerator)
        return DeviceCheck(ok=False, reason="no Metal device", devices=(), probed=True)

    monkeypatch.setattr(lr, "system_candidates", lambda *a, **k: [])
    monkeypatch.setattr(lr, "smoke_test", smoke_ok)
    monkeypatch.setattr(lr, "probe_accelerator", probe_metal_fail)

    def handler(request: httpx.Request) -> httpx.Response:
        if "api.github.com" in request.url.host:
            return httpx.Response(200, json={"assets": [{"name": asset}]})
        if request.url.path.endswith(asset):
            return httpx.Response(200, content=_tarball_bytes("mac"))
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await lr.acquire(
            target,
            http=http,
            root=str(tmp_path / "runtime"),
            env={"PATH": ""},
            hints=(),
            accelerator="metal",
        )

    assert result.ok is False
    assert result.binary is None
    assert result.requested_accelerator is None
    assert probed == ["metal"]
