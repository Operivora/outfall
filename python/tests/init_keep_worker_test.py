"""F2b regression — successful `outfall init --llama-cpp` keeps the worker alive.

The config `init` writes points at the llama-server it just proved. If the
cleanup block also runs on success (`manager.aclose()` / `router.stop()` ->
`local.unload()`), the port is closed immediately and the next `outfall chat`
fails with "All connection attempts failed". Teardown belongs to failures and
`--runtime-only` only.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from outfall.cli import init as init_cli
from outfall.core import router as router_mod
from outfall.core.runners import hardware, llama_release
from outfall.core.runners import manager as manager_mod


class _FakeTarget:
    def describe(self) -> str:
        return "linux / x64 / cpu"


class _FakeConfig:
    local = SimpleNamespace(
        provider="completions",
        model_path="w.gguf",
        base_url="http://127.0.0.1:51234/v1",
        n_ctx=4096,
    )

    def __init__(self, events: dict[str, int]) -> None:
        self._events = events

    async def save(self) -> None:
        self._events["save"] += 1


def _wire(
    monkeypatch: pytest.MonkeyPatch,
    *,
    acquire_ok: bool,
    gpu: bool = False,
    launch_plan: dict | None = None,
    acquire_extra: dict | None = None,
    probe_extra: dict | None = None,
) -> dict[str, object]:
    events: dict[str, object] = {
        "stop": 0,
        "aclose": 0,
        "save": 0,
        "launch": 0,
        "target_kwargs": [],
    }

    class _FakeRouter:
        config = _FakeConfig(events)  # type: ignore[arg-type]

        async def stop(self) -> None:
            events["stop"] = int(events["stop"]) + 1

    class _FakeOutfall:
        @staticmethod
        async def init(config_path: str | None = None, auto_load_local: bool = False) -> _FakeRouter:
            return _FakeRouter()

    class _FakeLlama:
        models_dir = "/fake/models"

        def list_models(self) -> list[dict]:
            return [{"id": "w.gguf", "path": "/fake/models/w.gguf"}]

    class _FakeManager:
        llamacpp = _FakeLlama()

        def __init__(self, router: object) -> None:
            self.router = router

        async def acquire_runtime(self, params: dict, on_progress=None) -> dict:  # noqa: ANN001
            if acquire_ok:
                if on_progress:
                    on_progress(100, "acquired")
                result = {
                    "ok": True,
                    "binary": "/fake/llama-server",
                    "source": "test",
                    "target": "linux / x64 / cpu",
                }
                if acquire_extra:
                    result.update(acquire_extra)
                return result
            return {"ok": False, "reason": "no usable runtime on this machine", "tried": []}

        async def launch(self, model: str, runner: str, n_ctx: int = 4096) -> dict:
            events["launch"] = int(events["launch"]) + 1
            result = {
                "ok": True,
                "runner": runner,
                "worker": model,
                "endpoint": "http://127.0.0.1:51234/v1",
                "error": None,
            }
            if launch_plan:
                result.update(launch_plan)
            return result

        async def download_model_url(self, url: str) -> dict:
            return {"ok": True, "model": "w.gguf", "path": "/fake/models/w.gguf"}

        async def aclose(self) -> None:
            events["aclose"] = int(events["aclose"]) + 1

    async def _probe() -> SimpleNamespace:
        if gpu:
            base: dict[str, object] = {
                "gpu": True,
                "gpu_name": "Fake GPU",
                "gpu_backend": "vulkan",
                "gpu_vendor": "amd",
                "gpu_driver": "24.1.0",
                "cuda_major": 0,
                "accelerators": ("vulkan", "cpu"),
                "gpu_memory_gb": 8.0,
                "gpu_free_memory_gb": 6.5,
                "cpu_cores": 8,
                "physical_cores": 4,
                "mem_gb": 16.0,
                "simd": "avx2",
            }
        else:
            base = {
                "gpu": False,
                "gpu_name": None,
                "gpu_backend": None,
                "gpu_vendor": None,
                "gpu_driver": None,
                "cuda_major": 0,
                "accelerators": ("cpu",),
                "gpu_memory_gb": 0.0,
                "gpu_free_memory_gb": 0.0,
                "cpu_cores": 4,
                "physical_cores": 2,
                "mem_gb": 16.0,
                "simd": None,
            }
        if probe_extra:
            base.update(probe_extra)
        return SimpleNamespace(**base)

    def _detect_target(**kwargs: object) -> _FakeTarget:
        target_kwargs = events["target_kwargs"]
        assert isinstance(target_kwargs, list)
        target_kwargs.append(kwargs)
        return _FakeTarget()

    monkeypatch.setattr(router_mod, "Outfall", _FakeOutfall)
    monkeypatch.setattr(manager_mod, "RunnerManager", _FakeManager)
    monkeypatch.setattr(hardware, "probe_async", _probe)
    monkeypatch.setattr(llama_release, "detect_target", _detect_target)
    monkeypatch.setattr(llama_release, "unsupported_reason", lambda target: None)
    return events


async def test_successful_init_leaves_the_proved_worker_running(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:  # noqa: ANN001
    events = _wire(monkeypatch, acquire_ok=True)
    await init_cli._init_llamacpp(["--llama-cpp", "--model", "w.gguf"], str(tmp_path / "config.json"))
    assert events["launch"] == 1
    assert events["save"] == 1
    assert events["stop"] == 0
    assert events["aclose"] == 0


async def test_failed_init_still_tears_the_runtime_down(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:  # noqa: ANN001
    events = _wire(monkeypatch, acquire_ok=False)
    with pytest.raises(SystemExit):
        await init_cli._init_llamacpp(["--llama-cpp"], str(tmp_path / "config.json"))
    assert events["save"] == 0
    assert events["aclose"] == 1
    assert events["stop"] == 1


async def test_init_reports_hardware_and_applied_launch_plan(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:  # noqa: ANN001
    events = _wire(
        monkeypatch,
        acquire_ok=True,
        gpu=True,
        launch_plan={
            "nCtx": 8192,
            "nGpuLayers": 0,
            "kvCacheType": "q8_0",
            "flashAttention": True,
            "note": "planned for 8 GB VRAM",
            "deviceWarning": "GPU detected (Fake GPU) but this launch is CPU-only (nGpuLayers=0).",
        },
    )
    await init_cli._init_llamacpp(["--llama-cpp", "--model", "w.gguf"], str(tmp_path / "config.json"))
    out = capsys.readouterr().out
    target_kwargs = events["target_kwargs"]
    assert isinstance(target_kwargs, list) and target_kwargs[-1]["gpu_backend"] == "vulkan"
    assert target_kwargs[-1]["gpu_vendor"] == "amd"
    assert target_kwargs[-1]["cuda_major"] == 0
    assert "Fake GPU (vulkan)" in out
    assert "vendor amd" in out
    assert "driver 24.1.0" in out
    assert "accelerators: vulkan, cpu" in out
    assert "VRAM 8.0 GB total, 6.5 GB free" in out
    assert "4 physical / 8 logical" in out
    assert "ram: 16.0 GB" in out
    assert "simd:      avx2" in out
    assert "nCtx" in out and "8192" in out
    assert "nGpuLayers" in out and "0" in out
    assert "kvCacheType" in out and "q8_0" in out
    assert "flashAttention" in out and "True" in out
    assert "planned for 8 GB VRAM" in out
    assert "GPU detected (Fake GPU) but this launch is CPU-only" in out


async def test_init_warns_when_gpu_host_launch_falls_back_to_cpu(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:  # noqa: ANN001
    _wire(
        monkeypatch,
        acquire_ok=True,
        gpu=True,
        launch_plan={"nCtx": 4096, "nGpuLayers": 0, "kvCacheType": "f16", "flashAttention": False},
    )
    await init_cli._init_llamacpp(["--llama-cpp", "--model", "w.gguf"], str(tmp_path / "config.json"))
    out = capsys.readouterr().out
    assert "fell back to CPU" in out
    assert "Fake GPU" in out


async def test_init_prints_vendor_driver_cuda_major_accelerators_and_variant(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:  # noqa: ANN001
    events = _wire(
        monkeypatch,
        acquire_ok=True,
        gpu=True,
        probe_extra={
            "gpu_name": "NVIDIA RTX 4090",
            "gpu_backend": "cuda",
            "gpu_vendor": "nvidia",
            "gpu_driver": "580.65.06",
            "cuda_major": 13,
            "accelerators": ("cuda", "cuda-13", "cuda-12", "vulkan", "cpu"),
        },
        acquire_extra={
            "accelerator": "cuda",
            "variant": "cuda-13.5",
            "requestedAccelerator": None,
        },
    )
    await init_cli._init_llamacpp(
        ["--llama-cpp", "--model", "w.gguf", "--accelerator", "cuda-13"],
        str(tmp_path / "config.json"),
    )
    out = capsys.readouterr().out
    target_kwargs = events["target_kwargs"]
    assert isinstance(target_kwargs, list)
    assert target_kwargs[-1]["gpu_vendor"] == "nvidia"
    assert target_kwargs[-1]["cuda_major"] == 13
    assert "vendor nvidia" in out
    assert "backend cuda" in out
    assert "driver 580.65.06" in out
    assert "CUDA major 13" in out
    assert "accelerators: cuda, cuda-13, cuda-12, vulkan, cpu" in out
    assert "variant cuda-13.5" in out


async def test_init_passes_and_prints_compute_capability(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:  # noqa: ANN001
    events = _wire(
        monkeypatch,
        acquire_ok=True,
        gpu=True,
        probe_extra={
            "gpu_name": "Quadro M4000",
            "gpu_backend": "cuda",
            "gpu_vendor": "nvidia",
            "gpu_driver": "582.99",
            "cuda_major": 13,
            "compute_cap": "5.2",
            "accelerators": ("cuda", "cuda-13", "cuda-12", "vulkan", "cpu"),
        },
        acquire_extra={
            "accelerator": "cuda",
            "variant": "cuda-12.8",
            "requestedAccelerator": None,
        },
    )
    await init_cli._init_llamacpp(["--llama-cpp", "--model", "w.gguf"], str(tmp_path / "config.json"))
    out = capsys.readouterr().out
    target_kwargs = events["target_kwargs"]
    assert isinstance(target_kwargs, list)
    assert target_kwargs[-1]["compute_cap"] == "5.2"
    assert "compute capability 5.2" in out
    assert "variant cuda-12.8" in out


async def test_init_tolerates_a_target_resolver_without_compute_cap(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:  # noqa: ANN001
    events = _wire(monkeypatch, acquire_ok=True, gpu=True, probe_extra={"compute_cap": "5.2"})
    seen: list[dict] = []

    def _strict_target(
        gpu: bool, gpu_name: object, gpu_backend: object, gpu_vendor: object, cuda_major: int
    ) -> _FakeTarget:
        seen.append(
            {
                "gpu": gpu,
                "gpu_name": gpu_name,
                "gpu_backend": gpu_backend,
                "gpu_vendor": gpu_vendor,
                "cuda_major": cuda_major,
            }
        )
        return _FakeTarget()

    monkeypatch.setattr(llama_release, "detect_target", _strict_target)
    await init_cli._init_llamacpp(["--llama-cpp", "--model", "w.gguf"], str(tmp_path / "config.json"))
    assert seen and "compute_cap" not in seen[-1]
    assert events["launch"] == 1 and events["save"] == 1


def test_parse_accepts_every_advertised_accelerator() -> None:
    choices = (
        "cuda",
        "cuda-13",
        "cuda-13.5",
        "cuda-12",
        "cuda-12.8",
        "cuda-12.4",
        "sycl",
        "sycl-fp16",
        "sycl-fp32",
        "openvino",
        "rocm",
        "hip",
        "rocm-10.0",
        "opencl",
        "adreno",
        "opencl-adreno",
        "snapdragon",
        "vulkan",
        "metal",
        "cpu",
    )
    assert set(init_cli.supported_accelerators()) == set(choices)
    for choice in choices:
        parsed = init_cli._parse(["--llama-cpp", "--accelerator", choice])
        assert parsed["accelerator"] == choice
        assert choice in init_cli.USAGE


def test_cli_allowlist_defers_to_the_llama_release_export(monkeypatch: pytest.MonkeyPatch) -> None:
    """`SUPPORTED_ACCELERATORS` is the source of truth when exported."""
    monkeypatch.setattr(llama_release, "SUPPORTED_ACCELERATORS", ("cuda", "hip"), raising=False)
    assert init_cli.supported_accelerators() == ("cuda", "hip")
    parsed = init_cli._parse(["--llama-cpp", "--accelerator", "hip"])
    assert parsed["accelerator"] == "hip"
    with pytest.raises(SystemExit):
        init_cli._parse(["--llama-cpp", "--accelerator", "vulkan"])


def test_parse_rejects_an_unknown_accelerator() -> None:
    with pytest.raises(SystemExit) as exc:
        init_cli._parse(["--llama-cpp", "--accelerator", "tpu"])
    message = str(exc.value)
    assert "unknown --accelerator" in message
    assert "cuda-13" in message and "opencl-adreno" in message and "cpu" in message
