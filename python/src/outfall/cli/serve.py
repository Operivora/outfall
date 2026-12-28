"""Port of `src/cli/serve.ts` — run the OpenAI/Anthropic gateway + dashboard."""

from __future__ import annotations

import asyncio
import contextlib
import secrets
import signal
import sys
from collections.abc import Callable
from typing import Any

from outfall.contracts.types import LocalModelConfig
from outfall.core.router import Outfall
from outfall.gateway.gateway import SCOPE_LLM, ApiKey, LlmGateway
from outfall.gateway.onboarding import startup_lines
from outfall.gateway.util import remember_worker_plan

from .util import opt_num, opt_str


def launch_request(local: LocalModelConfig) -> tuple[str | None, int, int | None]:
    """Runner hint, nCtx and nGpuLayers for `--launch`, from the persisted config.

    The config holds the model selection the last launch (or init) persisted;
    the endpoint is runtime-only. A `completions` worker is always the llama.cpp
    runner. An OpenAI-shaped host (vLLM, written by `_launch_vllm`) goes through
    the manager's own resolver instead of being forced onto llama.cpp, so a
    persisted vLLM model id is launched on the vLLM runner when it is available.
    """
    runner = "llama.cpp" if local.provider == "completions" else None
    layers = None if local.n_gpu_layers < 0 else local.n_gpu_layers
    return runner, local.n_ctx, layers


def persisted_gpu_layers_explicit(local: LocalModelConfig) -> bool:
    """Whether the persisted launch selection is an explicit layer choice.

    This is the `serve --launch` path rebuilding the last persisted selection,
    so a persisted CPU-only `nGpuLayers: 0` without `gpuLayersExplicit: true`
    is a legacy zero and may be upgraded to auto on a GPU host. A persisted
    `gpuLayersExplicit: true` stays explicit CPU. Any other layer count is not
    a zero choice at all and is passed through as explicit.
    """
    if local.n_gpu_layers != 0:
        return True
    return bool(local.gpu_layers_explicit)


async def launch_worker(gateway: Any, router: Any, local: LocalModelConfig) -> dict[str, Any]:
    """Launch the persisted worker selection and report its applied plan.

    Returns the launch result; on failure the caller closes the gateway. A
    successful launch remembers the plan on `router` for `/api/status` and
    prints the plan, note and any `deviceWarning` clearly on stderr.
    """
    runner, n_ctx, n_gpu_layers = launch_request(local)
    print(
        f"[outfall] launching {local.model_path} ({local.provider}, ctx {n_ctx})…",
        file=sys.stderr,
    )
    explicit_flag = persisted_gpu_layers_explicit(local)
    launched: dict[str, Any] = await gateway.runners.launch(
        local.model_path,
        runner,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        # Only an explicit persisted CPU pin is declared explicit; a legacy
        # zero is left undeclared so the persisted path (`from_persisted=True`)
        # can upgrade it on a GPU host. `from_persisted=True` is what makes a
        # direct `launch(..., n_gpu_layers=0)` stay explicit CPU.
        gpu_layers_explicit=True if explicit_flag else None,
        from_persisted=True,
    )
    if not launched.get("ok"):
        print(f"[outfall] worker launch failed: {launched.get('error')}", file=sys.stderr)
        return launched
    remember_worker_plan(router, launched)
    print(f"[outfall] worker launched: {launched.get('endpoint')}", file=sys.stderr)
    plan_bits = [
        f"{label} {value}"
        for label, value in (
            ("nCtx", launched.get("nCtx")),
            ("nGpuLayers", launched.get("nGpuLayers")),
            ("kvCacheType", launched.get("kvCacheType")),
            ("flashAttention", launched.get("flashAttention")),
        )
        if value is not None
    ]
    if plan_bits:
        print(f"[outfall] launch plan: {' · '.join(plan_bits)}", file=sys.stderr)
    if launched.get("note"):
        print(f"[outfall] launch note: {launched['note']}", file=sys.stderr)
    warning = launched.get("deviceWarning")
    if warning:
        print(f"[outfall] WARNING: {warning}", file=sys.stderr)
    return launched


def _is_address_in_use(message: str) -> bool:
    low = message.lower()
    return any(
        hint in low
        for hint in (
            "address already in use",
            "eaddrinuse",
            "address in use",
            "only one usage of each socket address",  # WinError 10048 text
            "winerror 10048",
            "errno 98",
            "errno 48",
        )
    )


def install_stop_signals(
    loop: asyncio.AbstractEventLoop, on_signal: Callable[[str], None]
) -> None:
    """Register SIGINT/SIGTERM on the event loop without crashing on Windows.

    `loop.add_signal_handler` is not implemented on Windows' default Proactor
    loop and raises `NotImplementedError` — which killed `outfall serve` after
    the banner printed, before anything was served. `signal.signal` still works
    in the main thread there, so the handler hops back to the loop with
    `call_soon_threadsafe`. If neither path is available (not the main thread,
    or a platform that refuses the signal) the process keeps running: Ctrl+C
    still raises KeyboardInterrupt and asyncio.run cancels cleanly.
    """

    def _make(name: str) -> Callable[[], None]:
        return lambda: on_signal(name)

    for attr in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, attr, None)
        if sig is None:
            continue
        handler = _make(attr)
        try:
            loop.add_signal_handler(sig, handler)
            continue
        except (NotImplementedError, RuntimeError):
            pass
        def _fallback(
            _signum: int, _frame: object, h: Callable[[], None] = handler
        ) -> None:
            loop.call_soon_threadsafe(h)

        with contextlib.suppress(ValueError, OSError):
            signal.signal(sig, _fallback)


async def main(args: list[str], config_path: str | None = None) -> None:
    port = 8787
    host = "127.0.0.1"
    auth_token: str | None = None
    read_only = False
    connect_pi = False
    launch = False
    llm_keys: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--port" and i + 1 < len(args):
            port = opt_num(args[i + 1], 8787)
            i += 2
        elif a.startswith("--port="):
            port = opt_num(a[len("--port=") :], 8787)
            i += 1
        elif a == "--host" and i + 1 < len(args):
            host = args[i + 1]
            i += 2
        elif a.startswith("--host="):
            host = a[len("--host=") :]
            i += 1
        elif a == "--api-key" and i + 1 < len(args):
            auth_token = opt_str(args[i + 1])
            i += 2
        elif a.startswith("--api-key="):
            auth_token = opt_str(a[len("--api-key=") :])
            i += 1
        elif a == "--llm-key" and i + 1 < len(args):
            key = opt_str(args[i + 1])
            if key:
                llm_keys.append(key)
            i += 2
        elif a.startswith("--llm-key="):
            key = opt_str(a[len("--llm-key=") :])
            if key:
                llm_keys.append(key)
            i += 1
        elif a == "--read-only":
            read_only = True
            i += 1
        elif a == "--connect-pi":
            connect_pi = True
            i += 1
        elif a == "--launch":
            launch = True
            i += 1
        elif a == "--config" and i + 1 < len(args):
            config_path = args[i + 1]
            i += 2
        elif a.startswith("--config="):
            config_path = a[len("--config=") :]
            i += 1
        else:
            i += 1

    generated_key = False
    if not auth_token:
        auth_token = secrets.token_urlsafe(24)
        generated_key = True

    # `--llm-key` is the one to hand a third-party client: it can chat and list
    # models, and cannot touch config, provider keys, runners, or quit.
    api_keys = [ApiKey(token=k, scopes=frozenset({SCOPE_LLM})) for k in llm_keys]

    # `--launch` starts the worker after the gateway is listening, so a dead
    # `local.baseUrl` is not a startup warning: the manager picks a free port and
    # rewrites it in memory (never on disk — an ephemeral port must not persist).
    router = await Outfall.init(config_path, auto_load_local=not launch)
    gateway = LlmGateway(
        router,
        port=port,
        host=host,
        auth_token=auth_token,
        read_only=read_only,
        api_keys=api_keys,
    )

    try:
        actual = await gateway.start()
    except Exception as err:
        msg = str(err)
        if _is_address_in_use(msg):
            print(f"[outfall] port {port} is already in use — is another instance running?", file=sys.stderr)
            print(f"[outfall]   check: ss -ltnp | grep :{port}", file=sys.stderr)
            print(f"[outfall]   stop it, or serve on another port: --port {port + 1}", file=sys.stderr)
        else:
            print(f"[outfall] failed to start the gateway: {msg}", file=sys.stderr)
        await router.stop()
        return

    if launch:
        local = router.config.local
        launched = await launch_worker(gateway, router, local)
        if not launched.get("ok"):
            await gateway.close()
            await router.stop()
            return

    print(f"[outfall] gateway listening on {gateway.url}")
    models = [str(entry.get("id")) for entry in gateway.model_catalog() if entry.get("id")]
    for line in startup_lines(gateway.url, models):
        print(f"[outfall] {line}")
    print(f"[outfall] dashboard: {gateway.url}/dashboard?token={auth_token}")
    if generated_key:
        print(f"[outfall] api key:   {auth_token}  (generated — pass --api-key to set your own)", file=sys.stderr)
    else:
        print("[outfall] api key:   (from --api-key) — paste it in the dashboard, do not put it in the URL")
    if api_keys:
        print("[outfall] llm key:   (from --llm-key) — scoped to /v1/* (chat + models) only")
    if connect_pi:
        from .connect import (
            PiConfigError,
            merge_models,
            pi_default_max_tokens,
            pi_models_path,
            provider_block,
            read_models,
            write_models,
        )

        # A wildcard bind is reachable at 127.0.0.1 from this machine, which is
        # where pi runs; advertising 0.0.0.0 would be a URL no client can dial.
        bind = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
        n_ctx = router.config.local.n_ctx
        try:
            block = provider_block(
                base_url=f"http://{bind}:{actual}/v1",
                api_key=auth_token,
                models=("router", "local"),
                context_window=n_ctx,
                max_tokens=pi_default_max_tokens(n_ctx),
            )
            path = pi_models_path()
            write_models(path, merge_models(read_models(path), block))
            print(f"[outfall] pi:        {path} (provider outfall → {block['baseUrl']})")
        except PiConfigError as err:
            print(f"[outfall] pi config not written: {err}", file=sys.stderr)
    worker = router.local.model_id if router.local else "none — configure at /dashboard → CONFIG → LOCAL WORKER"
    remotes = ", ".join(router.remotes.list()) or "none"
    print(f"[outfall] workers:   {worker} | remotes: {remotes}")
    print(f"[outfall] config:    {'read-only' if read_only else 'editable (danger changes need confirmation)'}")
    print("[outfall] ctrl+c to stop · or stop it from anywhere with: outfall kill")
    print("[outfall] optional:  outfall connect pi   # Pi reference only; any base-URL harness works")
    print("[outfall] stop it:   ctrl+c, or `outfall kill` from anywhere")
    print(f"started on port {actual}")

    stopping = False
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    async def _stop(sig: str) -> None:
        nonlocal stopping
        if stopping:
            return
        stopping = True
        print(f"[outfall] {sig} received — closing gateway…")
        try:
            await gateway.close()
        except Exception as err:  # noqa: BLE001
            print(f"[outfall] shutdown error: {err}", file=sys.stderr)
        finally:
            await router.stop()
        print("[outfall] bye")
        stop_event.set()

    def _on_signal(name: str) -> None:
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(lambda: loop.create_task(_stop(name)))

    install_stop_signals(loop, _on_signal)

    gateway.on_quit = lambda: loop.create_task(_stop("dashboard quit"))

    await stop_event.wait()


__all__ = ["main"]
