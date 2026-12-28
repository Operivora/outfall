"""Runner manager — the control plane between the dashboard and the runners.

Owns the runner drivers, the hardware probe, the task ledger (download /
convert), and the smart-launch resolution. Engine order is vLLM first (an
OpenAI-compatible chat worker host) and llama.cpp second (a bare completion
host); a GGUF pick goes to llama.cpp and the hardware probe decides the flags
(GPU → full offload, CPU → conservative ctx).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import sys
from collections.abc import Callable
from typing import Any

import httpx

from outfall.core.router import Outfall
from outfall.core.runners import llama_release
from outfall.core.runners.codespace import DEFAULT_N_CTX, CodespaceRunner, strip_markers
from outfall.core.runners.context_plan import normalize_backend, plan_llama_context
from outfall.core.runners.engines import ENGINE_RANK, ENGINE_TARGET
from outfall.core.runners.hardware import (
    HardwareProbe,
    default_cpu_threads,
    default_n_ctx,
    default_n_gpu_layers,
    probe_async,
)
from outfall.core.runners.llamacpp import (
    LlamaCppRunner,
    device_use_from_props,
    parse_device_use,
)
from outfall.core.runners.unsloth import UnslothRunner
from outfall.core.runners.vllm import DEFAULT_TOOL_PARSER, VllmRunner, launch_arg_error
from outfall.core.secure_io import write_private

DEFAULT_MODELS_DIR = "~/.outfall/models"

#: Recorded in the launch result when a persisted legacy CPU pin is upgraded.
LEGACY_ZERO_NOTE = (
    "nGpuLayers 0 upgraded to auto on a GPU host; "
    "set gpuLayersExplicit: true for CPU-only"
)


def _gpu_layers_explicit(local: Any) -> bool:
    """The persisted `local.gpuLayersExplicit` marker (False when absent)."""
    if local is None:
        return False
    value = getattr(local, "gpu_layers_explicit", None)
    if value is None:
        value = getattr(local, "gpuLayersExplicit", None)
    return bool(value)


def _fmt_gb(size_bytes: int) -> str:
    return f"{size_bytes / (1024**3):.1f} GB" if size_bytes else ""


#: Accelerator backends `llama_release.probe_accelerator` can judge from
#: `--list-devices`. A backend not in this set leaves device use unknown (None).
_PROVABLE_BACKENDS = frozenset(
    {"cuda", "vulkan", "metal", "rocm", "sycl", "openvino", "opencl", "snapdragon"}
)


def _hardware_launch_fields(hw: Any) -> dict[str, Any]:
    """Vendor/driver/CUDA-major/accelerators for launch results and snapshots.

    Read with `getattr` so a probe double (or a pre-ADR-014 `HardwareProbe`)
    still launches and snapshots instead of raising AttributeError.
    """
    if hw is None:
        return {"gpuVendor": None, "gpuDriver": None, "cudaMajor": 0, "accelerators": []}
    vendor = getattr(hw, "gpu_vendor", None)
    driver = getattr(hw, "gpu_driver", None)
    try:
        cuda_major = int(getattr(hw, "cuda_major", 0) or 0)
    except (TypeError, ValueError):
        cuda_major = 0
    if cuda_major < 0:
        cuda_major = 0
    raw_accelerators = getattr(hw, "accelerators", None)
    accelerators = (
        [str(item) for item in raw_accelerators]
        if isinstance(raw_accelerators, (list, tuple))
        else []
    )
    return {
        "gpuVendor": vendor if isinstance(vendor, str) and vendor else None,
        "gpuDriver": driver if isinstance(driver, str) and driver else None,
        "cudaMajor": cuda_major,
        "accelerators": accelerators,
    }


def _detect_target_kwargs(hw: Any) -> dict[str, Any]:
    """Arguments for `llama_release.detect_target`, with the ADR-014 fields.

    `gpu_vendor`/`cuda_major` are forwarded only when `detect_target` accepts
    them (LL-2's signature, or a `**kwargs` double), so this module keeps
    working against the older signature.
    """
    kwargs: dict[str, Any] = {
        "gpu": bool(getattr(hw, "gpu", False)),
        "gpu_name": getattr(hw, "gpu_name", None),
        "gpu_backend": getattr(hw, "gpu_backend", None),
    }
    try:
        params = inspect.signature(llama_release.detect_target).parameters
    except (TypeError, ValueError):
        return kwargs
    has_var_kw = any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values())
    extras = {
        "gpu_vendor": getattr(hw, "gpu_vendor", None),
        "cuda_major": getattr(hw, "cuda_major", 0),
        "compute_cap": getattr(hw, "compute_cap", None),
    }
    for key, value in extras.items():
        if key in params or has_var_kw:
            kwargs[key] = value
    return kwargs


class RunnerManager:
    def __init__(
        self,
        router: Outfall,
        models_dir: str | None = None,
        llamacpp_bin: str | None = None,
        state_path: str | None = None,
    ) -> None:
        self.router = router
        self.vllm = VllmRunner()
        self.llamacpp = LlamaCppRunner(
            models_dir or os.environ.get("OUTFALL_MODELS_DIR") or DEFAULT_MODELS_DIR,
            llamacpp_bin or os.environ.get("OUTFALL_LLAMACPP_BIN"),
        )
        self.unsloth = UnslothRunner(models_dir or os.environ.get("OUTFALL_MODELS_DIR") or DEFAULT_MODELS_DIR)
        # The fourth runner is not local: a GitHub Codespace reached through the
        # `gh` CLI. It is a *host* for the same llama.cpp server, so it plugs in
        # at `config.local` like the others. Environment: OUTFALL_GH_BIN,
        # OUTFALL_CODESPACE_NAME (display name), OUTFALL_CODESPACE_HOME (remote
        # work dir). No env → the real `gh` on PATH and `$HOME` in the codespace.
        self.codespace = CodespaceRunner()
        # Task-ledger persistence is opt-in: the gateway passes the state path
        # in production (a restart must not silently vaporise a multi-GB
        # download), while test constructions stay entirely in-memory.
        self._tasks_path = os.path.expanduser(state_path) if state_path else None
        self.tasks: dict[str, dict] = {}
        self._load_tasks()
        self._probe_client: httpx.AsyncClient | None = None
        #: The applied launch plan from the last successful launch (or launch
        #: result) so the snapshot can surface nCtx/layers/KV/FA/note/warning.
        self._last_launch: dict[str, Any] = {}

    def _load_tasks(self) -> None:
        """Restore the ledger; mark anything still open as interrupted.

        Only in-flight tasks are ever persisted — those are the ones a restart
        can strand. Anything open at boot becomes `interrupted` instead of
        silently vanishing, so the dashboard can say what happened.
        """
        if not self._tasks_path:
            return
        try:
            with open(self._tasks_path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        for key, task in data.items():
            if isinstance(task, dict):
                self.tasks[str(key)] = {**task, "key": str(key)}
        changed = False
        for task in self.tasks.values():
            if not task.get("done"):
                task["status"] = "interrupted"
                task["done"] = True
                note = "gateway restarted mid-task"
                detail = str(task.get("detail") or "")
                task["detail"] = f"{detail} — {note}" if detail else note
                changed = True
        if changed:
            self._save_tasks()

    def _save_tasks(self) -> None:
        if not self._tasks_path:
            return
        try:
            active = {k: t for k, t in self.tasks.items() if not t.get("done")}
            write_private(self._tasks_path, json.dumps(active))
        except OSError:
            pass  # ledger persistence must never break the operation itself

    def _probe(self) -> httpx.AsyncClient:
        if self._probe_client is None:
            self._probe_client = httpx.AsyncClient(timeout=2.5, follow_redirects=True)
        return self._probe_client

    # ------------------------------------------------------------------
    # task ledger
    # ------------------------------------------------------------------

    def _task(
        self,
        key: str,
        pct: int,
        status: str,
        detail: str = "",
        done: bool = False,
    ) -> None:
        self.tasks[key] = {"key": key, "pct": pct, "status": status, "detail": detail, "done": done}
        self._save_tasks()

    def _prune_tasks(self) -> None:
        done_keys = [k for k, t in self.tasks.items() if t.get("done")]
        for k in done_keys[:-10]:
            del self.tasks[k]
        self._save_tasks()

    # ------------------------------------------------------------------
    # live worker status
    # ------------------------------------------------------------------

    async def _worker_alive(self) -> bool:
        """Live liveness probe for the current worker — config presence is
        not reality: a managed llama-server can die and an endpoint can
        vanish. The snapshot's `worker.status` mirrors what this probe reports
        on every poll."""
        if self.router.local is None:
            return False
        cfg = self.router.config.local
        if cfg is None or cfg.provider == "node-llama-cpp":
            return True  # in-process engine — cannot die independently
        base = (cfg.base_url or "").rstrip("/")
        if not base:
            return False
        api_key = getattr(cfg, "api_key", None)
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        try:
            r = await self._probe().get(f"{base}/models", headers=headers)
            return r.status_code < 500
        except Exception:
            return False

    # ------------------------------------------------------------------
    # snapshot
    # ------------------------------------------------------------------

    async def snapshot_async(self) -> dict:
        """Full control-plane snapshot. Async → runner health checks are live
        (the hardware probe is computed lazily below)."""
        hw = await probe_async()
        gguf_models = self.llamacpp.list_models()
        unsloth_ok = await self.unsloth.available_async()

        vllm_bin = self.vllm.binary
        vllm_entry: dict[str, Any] = {
            "id": "vllm",
            "name": "vLLM",
            "rank": ENGINE_RANK["vllm"],
            "target": ENGINE_TARGET["vllm"],
            "available": vllm_bin is not None,
            "running": self.vllm.running(),
            "binary": vllm_bin,
            "endpoint": self.vllm.server_url() or "127.0.0.1 (not running)",
            "detected": vllm_bin is not None,
            "modelCount": 0,
            "installHint": (
                []
                if vllm_bin is not None
                else ["pip install vllm (or set OUTFALL_VLLM_BIN=/path/to/vllm) — primary worker engine"]
            ),
        }
        runners = [
            vllm_entry,
            {
                "id": "llama.cpp",
                "name": "llama.cpp",
                "rank": ENGINE_RANK["llama.cpp"],
                "target": ENGINE_TARGET["llama.cpp"],
                "available": self.llamacpp.binary is not None,
                "running": self.llamacpp.running(),
                "binary": self.llamacpp.binary,
                "endpoint": self.llamacpp.server_url() or "127.0.0.1 (not running)",
                "detected": self.llamacpp.binary is not None,
                "modelCount": len(gguf_models),
            },
            {
                "id": "unsloth",
                "name": "unsloth",
                "available": unsloth_ok,
                "running": False,
                "binary": self.unsloth.python,
                "endpoint": None,
                "detected": unsloth_ok,
                "modelCount": 0,
                "installHint": self.unsloth.install_hint() if not unsloth_ok else [],
            },
        ]

        models = list(gguf_models)
        for m in models:
            m["size"] = _fmt_gb(int(m.get("sizeBytes") or 0))

        local = self.router.config.local
        phase = "not-loaded"
        if self.router.local is not None:
            phase = self.router.local.stats().status  # ready | loading | error
        alive = await self._worker_alive()
        if self.router.local is None:
            status = "not-loaded"
        elif not alive:
            status = "down"
        elif phase == "loading":
            status = "loading"
        elif phase == "error":
            status = "error"
        else:
            status = "loaded"
        last = self._last_launch or {}
        hw_fields = _hardware_launch_fields(hw)
        worker = {
            "provider": local.provider,
            "modelPath": local.model_path,
            "nCtx": local.n_ctx,
            "nGpuLayers": local.n_gpu_layers,
            "kvCacheType": last.get("kvCacheType"),
            "flashAttention": last.get("flashAttention"),
            "backend": last.get("backend")
            or ("cpu" if not getattr(hw, "gpu", False) else getattr(hw, "gpu_backend", None)),
            "gpuBackend": last.get("gpuBackend", getattr(hw, "gpu_backend", None)),
            **hw_fields,
            "note": last.get("note"),
            "deviceWarning": last.get("deviceWarning"),
            "baseUrl": local.base_url,
            "activeModel": self.router.local.model_id if self.router.local else None,
            "status": status,
            "alive": alive,
            "phase": phase,
        }
        self._prune_tasks()
        return {
            "hardware": hw.to_dict(),
            "runners": runners,
            "models": models,
            "tasks": self.tasks,
            "worker": worker,
            "codespace": self.codespace.presence(),
            "modelsDir": os.path.expanduser(self.llamacpp.models_dir),
        }

    # ------------------------------------------------------------------
    # smart launch
    # ------------------------------------------------------------------

    def _resolve_runner(self, model_id: str, runner_hint: str | None) -> str:
        """Pick the engine for a launch: vLLM (1) or llama.cpp (2).

        A retired hint is returned verbatim rather than coerced, so `launch`
        can say which host was asked for and why it is gone. Silently
        redirecting it would start a llama-server for a request that meant
        something else.

        Auto picks llama.cpp for a GGUF file (or an Ollama-looking tag, which
        launch refuses), and vLLM for any other model id when a `vllm` binary
        is available. Without vLLM the fallback stays llama.cpp, preserving
        the old error path.
        """
        hint = (runner_hint or "auto").strip().lower()
        if hint in ("ollama", "node-llama-cpp"):
            return hint
        if hint == "vllm":
            return "vllm"
        if hint in ("llama.cpp", "llamacpp", "llama_cpp"):
            return "llama.cpp"
        if hint in ("", "auto"):
            if model_id.lower().endswith(".gguf") or self.llamacpp.find_model(model_id) is not None:
                return "llama.cpp"
            if ":" in model_id:
                return "llama.cpp"
            if self.vllm.binary is not None:
                return "vllm"
        return "llama.cpp"

    async def _persist_selection(self, local_patch: dict[str, Any]) -> bool:
        """Save a launch's model selection, never its ephemeral base URL.

        `patch["local"]` drives the live router (including the port this launch
        bound, which is gone after a restart). Only the fields that choose which
        worker runs are written to the config file, so `serve --launch` on the
        next start raises the same model. Best-effort like the task ledger: the
        live swap already succeeded and a write failure must not hide it.
        """
        config = getattr(self.router, "config", None)
        persist = getattr(config, "persist_local_selection", None)
        if persist is None:
            return False
        selection = {
            key: local_patch[key]
            for key in (
                "provider",
                "modelPath",
                "nCtx",
                "nGpuLayers",
                "apiKey",
                "gpuLayersExplicit",
            )
            if key in local_patch
        }
        try:
            await persist(selection)
            return True
        except Exception as err:  # noqa: BLE001 — reported, never breaks the swap
            print(f"[outfall] could not save the worker selection: {err}", file=sys.stderr)
            return False

    async def _launch_llamacpp(
        self,
        model: str,
        n_ctx: int,
        n_gpu_layers: int,
        *,
        hw: HardwareProbe | None = None,
        kv_dtype: str | None = None,
        extra_notes: list[str] | None = None,
        explicit_cpu: bool = False,
    ) -> dict:
        m = self.llamacpp.find_model(model)
        if m is None:
            return {"ok": False, "error": f"model '{model}' not found in {self.llamacpp.models_dir}"}
        if self.llamacpp.binary is None:
            return {
                "ok": False,
                "error": (
                    "no llama-server binary — install llama.cpp (brew/winget), set "
                    "OUTFALL_LLAMACPP_BIN, or run `outfall init` to fetch the pinned build"
                ),
            }
        # Plan the launch against measured GPU memory before spawning: a
        # 24576-ctx default with f16 KV can OOM on an 8 GB card (handoff
        # 2026-12-22: Granite-4.2-8B fits at 24576 only with q8_0 KV + FA;
        # 32768 exceeds free VRAM). Free VRAM is used when known; CPU-only /
        # unknown memory keep the request. The backend decides the KV/FA
        # default: a CPU-only host is planned as "cpu" (no GPU KV/FA flags),
        # a GPU host passes its detected backend through `normalize_backend`.
        gpu = bool(hw.gpu) if hw is not None else False
        raw_backend = hw.gpu_backend if hw is not None else None
        if not gpu:
            plan_backend: str | None = "cpu"
        else:
            plan_backend = normalize_backend(raw_backend) or raw_backend
        try:
            # Reading GGUF metadata and planning is synchronous file/CPU work;
            # run it off the event loop so /api/runner/launch and live chat
            # streams are not blocked while a multi-GB header is read.
            plan = await asyncio.to_thread(
                plan_llama_context,
                str(m.get("path", "")),
                n_ctx,
                n_gpu_layers,
                gpu=gpu,
                gpu_memory_gb=float(hw.gpu_memory_gb) if hw is not None else 0.0,
                gpu_free_memory_gb=float(hw.gpu_free_memory_gb) if hw is not None else 0.0,
                backend=plan_backend,
                kv_cache_type=kv_dtype,
                model_size_bytes=int(m.get("sizeBytes") or 0) or None,
            )
        except (ValueError, OverflowError) as err:
            return {"ok": False, "error": str(err)}
        port = self.llamacpp.free_port()
        threads = default_cpu_threads(hw) if hw is not None else None
        started = await self.llamacpp.start(
            str(m.get("path", "")),
            port=port,
            n_ctx=plan.n_ctx,
            n_gpu_layers=plan.n_gpu_layers,
            kv_cache_type=plan.kv_cache_type,
            flash_attn=plan.flash_attn,
            parallel=1,
            cpu_threads=threads,
        )
        if not started:
            # The runner knows why; "failed to start" is not something a user
            # can act on, and this path now includes a server that answered
            # /health but could not produce a token.
            return {
                "ok": False,
                "error": self.llamacpp.last_error or "llama-server failed to start",
            }
        base_url = f"http://127.0.0.1:{port}/v1"
        # "completions", not "openai": llama-server's chat endpoint applies its
        # own template to the tools block and the worker answers with prose
        # (docs/WORKER-CONTRACT.md §3). Outfall renders and parses instead.
        patch = {
            "local": {
                "provider": "completions",
                "modelPath": str(m["id"]),
                "nCtx": plan.n_ctx,
                "nGpuLayers": plan.n_gpu_layers,
                "gpuLayersExplicit": bool(explicit_cpu),
                "baseUrl": base_url,
                "apiKey": None,
            }
        }
        await self.router.apply_config(patch)
        # Persist whether CPU was an explicit choice so `serve --launch` (the
        # persisted path) does not upgrade a deliberate CPU pin to auto. The
        # live patch carries the same resolved marker.
        persisted = await self._persist_selection(patch["local"])
        notes = [*(extra_notes or [])]
        if plan.note:
            notes.append(plan.note)
        device_warning = await self._device_warning(hw, plan, port)
        result = {
            "ok": True,
            "runner": "llama.cpp",
            "worker": self.router.local.model_id if self.router.local else None,
            "endpoint": base_url,
            "nCtx": plan.n_ctx,
            "nGpuLayers": plan.n_gpu_layers,
            "kvCacheType": plan.kv_cache_type,
            "flashAttention": plan.flash_attn,
            "backend": plan_backend,
            "gpuBackend": raw_backend,
            **_hardware_launch_fields(hw),
            "gpuLayersExplicit": bool(explicit_cpu),
            "note": "; ".join(notes) if notes else None,
            "deviceWarning": device_warning,
            "persisted": persisted,
            "error": None if self.router.local else "worker failed to load — see server logs",
        }
        self._last_launch = dict(result)
        return result

    async def _gpu_in_use(self, port: int, hw: HardwareProbe) -> bool | None:
        """Did the launched server actually use the GPU? True/False/None (unknown).

        Evidence order: llama-server's own load log (the most direct proof),
        then `/props`, then a bounded `--list-devices` check of a real binary.
        """
        tail_log = getattr(self.llamacpp, "tail_log", None)
        if callable(tail_log):
            try:
                lines = tail_log(200)
            except Exception:  # noqa: BLE001 - a failed probe is not a failed launch
                lines = []
            if isinstance(lines, list):
                evidence = parse_device_use("\n".join(str(line) for line in lines))
                if evidence is not None:
                    return evidence
        try:
            async with httpx.AsyncClient(timeout=1.5) as client:
                response = await client.get(f"http://127.0.0.1:{port}/props")
            if response.status_code == 200:
                evidence = device_use_from_props(response.json())
                if evidence is not None:
                    return evidence
        except Exception:  # noqa: BLE001 - /props is optional evidence
            pass
        binary = getattr(self.llamacpp, "binary", None)
        backend = normalize_backend(hw.gpu_backend or ("cuda" if hw.cuda_available else None))
        if (
            isinstance(binary, str)
            and os.path.isfile(binary)
            and backend in _PROVABLE_BACKENDS
        ):
            check = await llama_release.probe_accelerator(binary, backend, timeout=10.0)
            if check.probed:
                return check.ok
        return None

    async def _device_warning(
        self, hw: HardwareProbe | None, plan: Any, port: int
    ) -> str | None:
        """Never a silent CPU launch on a GPU host without a warning and remedy."""
        if hw is None or not hw.gpu:
            return None
        label = hw.gpu_name or hw.gpu_backend or "unknown GPU"
        remedy = "run `outfall init` or POST /api/runtime/acquire to fetch the accelerated build"
        if plan.n_gpu_layers == 0:
            return (
                f"GPU detected ({label}) but this launch is CPU-only (nGpuLayers=0). "
                "Launch with nGpuLayers -1 (auto) for GPU offload, or if CPU-only is intended "
                "set gpuLayersExplicit: true; to fetch an accelerated llama-server "
                f"{remedy}."
            )
        evidence = await self._gpu_in_use(port, hw)
        if evidence is False:
            return (
                f"GPU detected ({label}) but llama-server reports it is running on CPU — "
                f"the runtime is likely a CPU-only build. {remedy}."
            )
        return None

    async def _launch_vllm(
        self,
        model: str,
        n_ctx: int,
        *,
        tool_parser: str | None = None,
        kv_dtype: str | None = None,
        tensor_parallel: int | None = None,
    ) -> dict:
        parser = DEFAULT_TOOL_PARSER if tool_parser is None else (tool_parser.strip() or None)
        kv = kv_dtype.strip() if isinstance(kv_dtype, str) else kv_dtype
        if kv == "":
            kv = None
        err = launch_arg_error(model, parser, kv, tensor_parallel)
        if err:
            return {"ok": False, "error": err}
        if model.lower().endswith(".gguf") or self.llamacpp.find_model(model) is not None:
            return {
                "ok": False,
                "error": (
                    f"{model!r} is a GGUF model. vLLM serves Hugging Face model ids or directories; "
                    "use the llama.cpp runner for a GGUF file."
                ),
            }
        if self.vllm.binary is None:
            return {
                "ok": False,
                "error": (
                    "no vllm binary — install vLLM (`pip install vllm`), set "
                    "OUTFALL_VLLM_BIN=/path/to/vllm, or connect an existing vLLM server "
                    "as an OpenAI-compatible host"
                ),
            }
        port = self.vllm.free_port()
        started = await self.vllm.start(
            model,
            port=port,
            n_ctx=n_ctx,
            tool_parser=parser,
            kv_dtype=kv,
            tensor_parallel=tensor_parallel,
        )
        if not started:
            return {"ok": False, "error": self.vllm.last_error or "vllm failed to start"}
        base_url = f"http://127.0.0.1:{port}/v1"
        # "openai" (not "completions"): vLLM's chat endpoint is OpenAI-compatible
        # and returns native tool calls; one host, so a transient 5xx is retried
        # there rather than failed over.
        patch = {
            "local": {
                "provider": "openai",
                "modelPath": model,
                "nCtx": n_ctx,
                "nGpuLayers": -1,
                "baseUrl": base_url,
                "apiKey": None,
            }
        }
        await self.router.apply_config(patch)
        persisted = await self._persist_selection(patch["local"])
        result = {
            "ok": True,
            "runner": "vllm",
            "worker": self.router.local.model_id if self.router.local else None,
            "endpoint": base_url,
            "persisted": persisted,
            "error": None if self.router.local else "worker failed to load — see server logs",
        }
        self._last_launch = dict(result)
        return result

    def _legacy_cpu_pin(
        self,
        hw: HardwareProbe,
        model_id: str,
        layers: int,
        n_gpu_layers: int | None,
        gpu_layers_explicit: bool | None,
        *,
        from_persisted: bool = False,
    ) -> bool:
        """Should a persisted legacy `nGpuLayers: 0` be upgraded to auto (-1)?

        Rule (ADR-012 E):
        - Only on a GPU host, only when the effective value is 0.
        - `gpu_layers_explicit=True` always keeps 0 (explicit CPU choice);
          `gpu_layers_explicit=False` explicitly declares the value legacy.
        - With no explicit flag, a direct `launch(..., n_gpu_layers=0)` stays
          explicit CPU. Only the persisted-selection path (`serve --launch`,
          marked with `from_persisted=True`) upgrades a legacy 0 that matches a
          config written without `gpuLayersExplicit: true`.
        """
        if not hw.gpu or layers != 0 or n_gpu_layers is None:
            return False
        if gpu_layers_explicit is True:
            return False
        if gpu_layers_explicit is False:
            return True
        if not from_persisted:
            return False
        local = getattr(getattr(self.router, "config", None), "local", None)
        if local is None or _gpu_layers_explicit(local):
            return False
        try:
            persisted_layers = int(getattr(local, "n_gpu_layers", -1))
        except (TypeError, ValueError):
            return False
        if persisted_layers != 0:
            return False
        persisted_model = getattr(local, "model_path", None)
        if not isinstance(persisted_model, str) or not persisted_model:
            return False
        return model_id == persisted_model or os.path.basename(model_id) == os.path.basename(
            persisted_model
        )

    async def launch(
        self,
        model_id: str,
        runner_hint: str | None = None,
        n_ctx: int | None = None,
        n_gpu_layers: int | None = None,
        *,
        tool_parser: str | None = None,
        kv_dtype: str | None = None,
        tensor_parallel: int | None = None,
        gpu_layers_explicit: bool | None = None,
        from_persisted: bool = False,
    ) -> dict:
        hw = await probe_async()
        runner = self._resolve_runner(model_id, runner_hint)
        ctx = n_ctx or default_n_ctx(hw)
        layers = n_gpu_layers if n_gpu_layers is not None else default_n_gpu_layers(hw)
        if runner not in ("llama.cpp", "vllm"):
            return {
                "ok": False,
                "error": (
                    f"runner {runner!r} is no longer a worker host: it applies its own chat "
                    "template, which stops the worker emitting tool calls "
                    "(docs/WORKER-CONTRACT.md \u00a73). Launch a GGUF on llama.cpp instead."
                ),
            }
        if runner == "vllm":
            return await self._launch_vllm(
                model_id,
                ctx,
                tool_parser=tool_parser,
                kv_dtype=kv_dtype,
                tensor_parallel=tensor_parallel,
            )
        if ":" in model_id and not model_id.lower().endswith(".gguf"):
            return {
                "ok": False,
                "error": (
                    f"{model_id!r} looks like an Ollama tag, not a GGUF file. The worker runs "
                    "on llama.cpp: download the GGUF (POST /api/models/download) and launch "
                    "that file."
                ),
            }
        extra_notes: list[str] = []
        if self._legacy_cpu_pin(
            hw,
            model_id,
            layers,
            n_gpu_layers,
            gpu_layers_explicit,
            from_persisted=from_persisted,
        ):
            layers = -1
            extra_notes.append(LEGACY_ZERO_NOTE)
        return await self._launch_llamacpp(
            model_id,
            ctx,
            layers,
            hw=hw,
            kv_dtype=kv_dtype,
            extra_notes=extra_notes,
            explicit_cpu=bool(hw.gpu) and layers == 0,
        )

    async def acquire_runtime(
        self,
        params: dict | None = None,
        on_progress: Callable[[int, str], None] | None = None,
    ) -> dict:
        """Get a `llama-server` this machine can run, and adopt it.

        Owned by the manager rather than the runner because it is a control
        plane action with a task ledger entry: the download is ~100 MB and the
        dashboard renders its progress like any other long operation.
        """
        opts = params or {}
        accelerator = opts.get("accelerator")
        build = str(opts.get("build") or llama_release.PINNED_BUILD)
        allow_download = opts.get("download", True) is not False

        key = f"runtime::{build}"
        self._task(key, 0, "queued", f"llama.cpp {build}")

        def step(pct: int, detail: str) -> None:
            self._task(key, pct, "downloading", detail)
            if on_progress is not None:
                on_progress(pct, detail)

        hw = await probe_async(force=True)
        target = llama_release.detect_target(**_detect_target_kwargs(hw))
        result = await llama_release.acquire(
            target,
            build=build,
            accelerator=accelerator if isinstance(accelerator, str) else None,
            allow_download=allow_download,
            on_progress=step,
        )
        if result.ok and result.binary:
            self.llamacpp.use_binary(result.binary)
            self._task(key, 100, "done", f"{result.source}: {result.binary}")
        else:
            self._task(key, 100, "error", result.reason or "acquisition failed")

        out = result.to_dict()
        out["target"] = target.describe()
        for field, value in _hardware_launch_fields(hw).items():
            out.setdefault(field, value)
        return out

    async def stop(self) -> dict:
        was_vllm = self.vllm.running()
        was = self.llamacpp.running()
        await self.vllm.stop()
        await self.llamacpp.stop()
        # A codespace worker is stopped by the same button: its tunnel is the
        # only local state, and leaving an ssh forward to a server nobody is
        # using is how "it says loaded but every turn times out" starts.
        tunnel = self.codespace.forward_running()
        if tunnel:
            await self.codespace.stop_forward()
        return {
            "ok": True,
            "runnerStopped": was or was_vllm or tunnel,
            "codespaceTunnelStopped": tunnel,
            "worker": self.router.local.model_id if self.router.local else None,
            "note": "the worker stays pointed at the stopped endpoint until the next launch",
        }

    # ------------------------------------------------------------------
    # codespace worker host (gh-authenticated, anywhere)
    # ------------------------------------------------------------------

    async def codespace_status(self, *, fresh: bool = False) -> dict:
        return await self.codespace.status(fresh=fresh)

    async def codespace_up(self, params: dict | None = None) -> dict:
        """Bring a codespace worker host up, then point the worker at it.

        Minutes, not seconds (a cold codespace is provisioned, then measured in
        GB of model), so the caller runs this as a task and watches the ledger.
        The config patch is deliberately last: a half-built host must never
        become the live worker.
        """
        p = params or {}

        def text(key: str, default: str | None = None) -> str | None:
            value = p.get(key)
            return value.strip() if isinstance(value, str) and value.strip() else default

        def number(key: str) -> int | None:
            value = p.get(key)
            return value if isinstance(value, int) and value > 0 else None

        self._task("codespace", 1, "starting", "checking gh")

        def on_step(pct: int, detail: str) -> None:
            self._task("codespace", pct, "starting", detail)

        n_ctx = number("nCtx")
        request: dict[str, Any] = {"create": bool(p.get("create", True)), "on_step": on_step}
        for key, value in (
            ("codespace", text("codespace")),
            ("repo", text("repo")),
            ("machine", text("machine")),
            ("idle_timeout", text("idleTimeout")),
            ("model_url", text("modelUrl")),
            ("model_id", text("modelId")),
            ("llama_build", text("llamaBuild")),
            ("llama_tarball", text("llamaTarball")),
            ("remote_port", number("remotePort")),
            ("local_port", number("localPort")),
        ):
            if value is not None:
                request[key] = value
        if n_ctx is not None:
            request["n_ctx"] = n_ctx

        try:
            out = await self.codespace.up(**request)
        except Exception as err:  # noqa: BLE001 — this runs as a task; a crash must land in the ledger
            detail = f"{type(err).__name__}: {err}"
            self._task("codespace", 0, "error", detail, done=True)
            return {"ok": False, "error": detail}
        if not out.get("ok"):
            detail = str(out.get("error") or "the codespace worker host did not come up")
            tail = [row for row in strip_markers(str(out.get("output") or "")).splitlines() if row.strip()][-12:]
            if tail:
                detail = f"{detail} — " + "\n".join(tail)
            self._task("codespace", 0, "error", detail, done=True)
            return {"ok": False, "error": detail}

        ctx = out.get("nCtx")
        if not isinstance(ctx, int) or ctx <= 0:  # `up` always reports one; this keeps the patch valid anyway
            ctx = DEFAULT_N_CTX
        patch = {
            "local": {
                "provider": "completions",
                "modelPath": out.get("model"),
                "nCtx": ctx,
                "nGpuLayers": 0,
                "baseUrl": out.get("endpoint"),
                "apiKey": None,
            }
        }
        await self.router.apply_config(patch)
        detail = str(out.get("endpoint") or "")
        warning = out.get("warning")
        if isinstance(warning, str) and warning:
            detail = f"{detail} — {warning}"
        self._task("codespace", 100, "up", detail, done=True)
        return {
            "ok": True,
            "runner": "codespace",
            "endpoint": out.get("endpoint"),
            "codespace": out.get("codespace"),
            "worker": self.router.local.model_id if self.router.local else None,
            "error": None if self.router.local else "worker failed to load — see server logs",
        }

    async def codespace_down(self, params: dict | None = None) -> dict:
        """Drop the tunnel and, by default, stop the codespace (that is what
        costs money). Deleting is the only irreversible option and is confirmed
        by the caller before it gets here."""
        p = params or {}
        out = await self.codespace.down(
            stop_codespace=bool(p.get("stop", True)),
            delete=bool(p.get("delete", False)),
        )
        return {
            **out,
            "worker": self.router.local.model_id if self.router.local else None,
            "note": "the worker config still points at the codespace endpoint — `up` again, or launch another runner",
        }

    async def codespace_logs(self, lines: int = 120) -> dict:
        """The remote llama-server log, plus the runner's own local trace.

        The runner trace is where `gh` failures land: it is the only place that
        shows *which* command was run when the remote side went quiet.
        """
        remote = await self.codespace.logs(lines)
        return {"lines": remote, "runnerLog": self.codespace.log_lines[-lines:]}

    async def boot(self, runner: str) -> dict:
        if runner == "llama.cpp":
            if self.llamacpp.binary is None:
                return {"ok": False, "error": "llama-server binary not found"}
            return {"ok": True, "runner": "llama.cpp", "binary": self.llamacpp.binary}
        if runner == "vllm":
            if self.vllm.binary is None:
                return {"ok": False, "error": "vllm binary not found"}
            return {"ok": True, "runner": "vllm", "binary": self.vllm.binary}
        return {"ok": False, "error": f"unknown runner '{runner}'"}

    async def delete_model(self, model: str, runner: str) -> dict:
        """Remove a downloaded model.

        Disk is the scarce resource locally, and a 4.4 GB model the user has
        finished with should not require finding a terminal.
        """
        if runner == "llama.cpp":
            m = self.llamacpp.find_model(model)
            if m is None:
                return {"ok": False, "error": f"model '{model}' not found in {self.llamacpp.models_dir}"}
            path = os.path.abspath(str(m.get("path", "")))
            models_dir = os.path.abspath(os.path.expanduser(self.llamacpp.models_dir))
            # Only ever remove the entry inside the managed models dir. A
            # registered model is a symlink *into* that dir, so this removes the
            # link, never the file it points at — a web UI must not delete the
            # user's weights elsewhere on disk as a side effect.
            if os.path.dirname(path) != models_dir:
                return {
                    "ok": False,
                    "error": "refusing to delete a file outside the managed models directory",
                }
            freed = 0 if os.path.islink(path) else (os.path.getsize(path) if os.path.exists(path) else 0)
            try:
                os.remove(path)
            except OSError as err:
                return {"ok": False, "error": f"could not delete: {err}"}
            return {"ok": True, "model": model, "runner": "llama.cpp", "freedBytes": freed}
        return {"ok": False, "error": f"unknown runner '{runner}'"}

    # ------------------------------------------------------------------
    # long-running tasks
    # ------------------------------------------------------------------

    async def download_model(self, repo: str, file: str) -> dict:
        self._task("download", 1, "downloading", f"{repo}/{file}")

        def on_progress(pct: int, mb: str) -> None:
            self._task("download", pct, "downloading", f"{repo}/{file} · {mb}")

        path = await self.llamacpp.download(repo, file, on_progress)
        if path is None:
            self._task("download", 0, "error", f"{repo}/{file}", done=True)
            return {"ok": False, "error": "download failed (repo/file not found or network error)"}
        name = os.path.basename(path)
        self._task("download", 100, "done", name, done=True)
        return {"ok": True, "model": name, "path": path}

    async def download_model_url(self, url: str) -> dict:
        self._task("download", 1, "downloading", url)

        def on_progress(pct: int, mb: str) -> None:
            self._task("download", pct, "downloading", f"{url} · {mb}")

        path = await self.llamacpp.download_url(url, on_progress)
        if path is None:
            self._task("download", 0, "error", url, done=True)
            return {
                "ok": False,
                "error": "download failed (invalid url, http error, or not a .gguf stream)",
            }
        name = os.path.basename(path)
        self._task("download", 100, "done", name, done=True)
        return {"ok": True, "model": name, "path": path}

    def register_model_file(self, path: str) -> dict:
        """Register a .gguf that already exists on the host by symlinking it
        into the models dir (copy fallback when symlinks are not allowed)."""
        src = os.path.abspath(os.path.expanduser(path))
        if not src.lower().endswith(".gguf"):
            return {"ok": False, "error": "file must end with .gguf"}
        if not os.path.isfile(src):
            return {"ok": False, "error": f"file not found: {src}"}
        dest = os.path.join(os.path.expanduser(self.llamacpp.models_dir), os.path.basename(src))
        if os.path.abspath(dest) == src:
            return {"ok": True, "model": os.path.basename(src), "path": src, "linked": True}
        try:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            if os.path.lexists(dest):
                os.remove(dest)
            try:
                os.symlink(src, dest)
                linked = True
            except OSError:
                import shutil

                shutil.copyfile(src, dest)
                linked = False
        except OSError as err:
            return {"ok": False, "error": f"registration failed: {err}"}
        return {"ok": True, "model": os.path.basename(dest), "path": dest, "linked": linked}

    async def connect_endpoint(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        n_ctx: int | None = None,
    ) -> dict:
        """Point the worker at any OpenAI-compatible endpoint (hosted or LAN)."""
        if not isinstance(base_url, str) or not base_url.strip():
            return {"ok": False, "error": "base URL is required"}
        if not (base_url.startswith("http://") or base_url.startswith("https://")):
            return {"ok": False, "error": "base URL must start with http:// or https://"}
        if not isinstance(model, str) or not model.strip():
            return {"ok": False, "error": "model is required"}
        hw = await probe_async()
        # Which host is this? Ollama and vLLM speak the OpenAI chat shape and
        # return *native* tool calls, which is the arrangement that works. Any
        # other OpenAI-compatible box (llama.cpp, TGI) is driven as a bare
        # completion engine, because we cannot know its tool-call shape. Wiring
        # every endpoint as "completions" is what made pointing the dashboard at
        # Ollama produce prose instead of calls.
        provider = "completions"
        root = base_url.strip().rstrip("/")
        if root.endswith("/v1"):
            root = root[: -len("/v1")]
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        try:
            async with httpx.AsyncClient(timeout=3, headers=headers) as client:
                if (await client.get(f"{root}/api/tags")).status_code == 200:
                    provider = "openai"
                else:
                    # vLLM answers /version with {"version": "..."} and its
                    # OpenAI-compatible chat endpoint returns native tool calls
                    # (ADR-001), so it is an `openai` host, not a completion host.
                    probe = await client.get(f"{root}/version")
                    if probe.status_code == 200:
                        try:
                            meta = probe.json()
                        except ValueError:
                            meta = None
                        if isinstance(meta, dict) and isinstance(meta.get("version"), str):
                            provider = "openai"
        except Exception:
            pass

        patch = {
            "local": {
                "provider": provider,
                "modelPath": model.strip(),
                "nCtx": n_ctx or default_n_ctx(hw),
                "nGpuLayers": default_n_gpu_layers(hw),
                "baseUrl": base_url.strip().rstrip("/"),
                "apiKey": api_key if isinstance(api_key, str) and api_key else None,
            }
        }
        await self.router.apply_config(patch)
        return {
            "ok": True,
            "runner": "openai-endpoint",
            "worker": self.router.local.model_id if self.router.local else None,
            "endpoint": base_url.strip().rstrip("/"),
            "error": None if self.router.local else "worker failed to load — check the endpoint",
        }

    async def convert_model(self, repo: str, quant: str) -> dict:
        self._task("convert", 1, "converting", repo)

        def on_progress(pct: int, status: str) -> None:
            self._task("convert", pct, status, repo)

        path = await self.unsloth.convert_async(repo, quant, on_progress)
        if path is None:
            self._task("convert", 0, "error", repo, done=True)
            return {"ok": False, "error": "conversion failed — is unsloth installed?"}
        self._task("convert", 100, "done", os.path.basename(path), done=True)
        return {"ok": True, "model": os.path.basename(path), "path": path}

    def save_upload(self, filename: str, stream: Any) -> dict | None:
        """Persist a browser-uploaded GGUF. Returns model info or None."""
        import shutil

        name = os.path.basename(filename.replace("\\", "/"))
        if not name.lower().endswith(".gguf"):
            name += ".gguf"
        dest = os.path.join(os.path.expanduser(self.llamacpp.models_dir), name)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        try:
            with open(dest, "wb") as out:
                shutil.copyfileobj(stream, out, length=1024 * 256)
        except OSError:
            return None
        return {"id": name, "runner": "llama.cpp", "sizeBytes": os.path.getsize(dest)}

    async def aclose(self) -> None:
        if self._probe_client is not None:
            await self._probe_client.aclose()
            self._probe_client = None
        await self.vllm.aclose()
        await self.llamacpp.aclose()
        await self.codespace.aclose()


__all__ = ["DEFAULT_MODELS_DIR", "RunnerManager"]
