"""F10 regression — a worker swapped over `/api/runner/launch` survives restart.

A launch picks a free port for this process. That endpoint is runtime-only; the
model selection (provider, modelPath, nCtx, nGpuLayers) belongs in the config
file, or the swap is lost on the next start and the file still points at the old
model. These tests pin both the persisted file and the `serve --launch` read.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from outfall.cli import serve
from outfall.core.config import ConfigManager
from outfall.core.runners import manager as manager_mod
from outfall.core.runners.hardware import HardwareProbe
from outfall.core.runners.manager import RunnerManager

MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8"


class _ConfigRouter:
    """A router whose only state is the real ConfigManager under test."""

    def __init__(self, cfg: ConfigManager) -> None:
        self.config = cfg
        self.local: SimpleNamespace | None = None

    async def apply_config(self, patch: dict) -> None:
        self.config.update(patch)
        self.local = SimpleNamespace(model_id=patch["local"]["modelPath"])


def _fake_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    async def probe() -> HardwareProbe:
        return HardwareProbe(gpu=False, cpu_cores=4, mem_gb=16.0)

    monkeypatch.setattr(manager_mod, "probe_async", probe)


async def _seed(tmp_path) -> tuple[ConfigManager, str]:  # noqa: ANN001
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "local": {
                    "provider": "completions",
                    "modelPath": "old.gguf",
                    "nCtx": 4096,
                    "nGpuLayers": 0,
                    "baseUrl": "http://127.0.0.1:8080/v1",
                }
            }
        ),
        encoding="utf-8",
    )
    return await ConfigManager.load(str(path)), str(path)


async def test_llamacpp_launch_persists_the_model_selection_not_the_dead_port(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:  # noqa: ANN001
    _fake_probe(monkeypatch)
    cfg, path = await _seed(tmp_path)
    router = _ConfigRouter(cfg)
    m = RunnerManager(router)  # type: ignore[arg-type]

    class _FakeLlama:
        binary = "/usr/bin/llama-server"
        models_dir = str(tmp_path / "models")
        last_error = None

        def find_model(self, model_id: str) -> dict | None:
            return {"id": model_id, "path": str(tmp_path / "models" / model_id)}

        @staticmethod
        def free_port() -> int:
            return 51234

        async def start(self, *args: object, **kwargs: object) -> bool:
            return True

    m.llamacpp = _FakeLlama()  # type: ignore[assignment]
    out = await m.launch("new.gguf", "llama.cpp", n_ctx=8192, n_gpu_layers=0)
    assert out["ok"] is True
    assert out["persisted"] is True
    assert out["endpoint"] == "http://127.0.0.1:51234/v1"
    # The live config points at the bound port…
    assert router.config.local.base_url == "http://127.0.0.1:51234/v1"
    # …while the file has the selection and keeps the endpoint it already had.
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    assert saved["local"]["provider"] == "completions"
    assert saved["local"]["modelPath"] == "new.gguf"
    assert saved["local"]["nCtx"] == 8192
    assert saved["local"]["nGpuLayers"] == 0
    assert saved["local"]["baseUrl"] == "http://127.0.0.1:8080/v1"
    assert "51234" not in json.dumps(saved)

    # Restart path: `outfall serve --launch` reads the persisted selection.
    reloaded = await ConfigManager.load(path)
    assert reloaded.local.model_path == "new.gguf"
    assert reloaded.local.n_ctx == 8192
    assert serve.launch_request(reloaded.local) == ("llama.cpp", 8192, 0)


async def test_vllm_launch_persists_the_model_selection_and_clears_the_key(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:  # noqa: ANN001
    _fake_probe(monkeypatch)
    cfg, path = await _seed(tmp_path)
    # A previous endpoint key must not survive a launch of a keyless local host.
    cfg.update({"local": {"apiKey": "sk-old-secret"}})
    await cfg.save()
    router = _ConfigRouter(cfg)
    m = RunnerManager(router)  # type: ignore[arg-type]

    class _NoModels:
        binary = None
        models_dir = str(tmp_path / "models")
        last_error = None

        def find_model(self, model_id: str) -> None:
            return None

    class _FakeVllm:
        binary = "/usr/bin/vllm"
        last_error = None

        @staticmethod
        def free_port() -> int:
            return 51235

        async def start(self, model: str, **kwargs: object) -> bool:
            return True

    m.llamacpp = _NoModels()  # type: ignore[assignment]
    m.vllm = _FakeVllm()  # type: ignore[assignment]
    out = await m.launch(MODEL, "vllm", n_ctx=262144)
    assert out["ok"] is True
    assert out["persisted"] is True

    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    assert saved["local"]["provider"] == "openai"
    assert saved["local"]["modelPath"] == MODEL
    assert saved["local"]["nCtx"] == 262144
    assert saved["local"]["nGpuLayers"] == -1
    assert not saved["local"].get("apiKey")
    assert saved["local"]["baseUrl"] == "http://127.0.0.1:8080/v1"
    assert "51235" not in json.dumps(saved)
    assert "sk-old-secret" not in Path(path).read_text(encoding="utf-8")

    reloaded = await ConfigManager.load(path)
    assert reloaded.local.model_path == MODEL
    assert reloaded.local.n_ctx == 262144
    # An OpenAI-shaped host goes through the runner resolver, not forced llama.cpp.
    assert serve.launch_request(reloaded.local) == (None, 262144, None)
