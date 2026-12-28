"""QA attack — ADR-010 hybrid proving round (0.5.0 working tree).

Fresh-context adversarial checks for F2b, F7, F8, F9, F10, F11, F12, F13 and
the round's invariants. Assertions are written against the behaviour the plan
and ADR require; tests marked ``xfail`` document open P2/P3 findings, and the
unmarked failing tests are open P1 blockers (F7 process detection, F7 Windows
secret output, F10 stale local apiKey).
"""

from __future__ import annotations

import asyncio
import json
import pathlib
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import respx

from outfall.cli import init as init_cli
from outfall.cli import kill, serve
from outfall.contracts.tool_grammar import tool_call_grammar
from outfall.contracts.tool_surface import tools_for_choice
from outfall.contracts.worker_protocol import (
    bare_definitions,
    call_syntax_hint,
    parse_worker_reply,
    render_worker_prompt,
)
from outfall.core.config import ConfigManager
from outfall.core.router import (
    DEFAULT_WORKER_MAX_TOKENS,
    MAX_WORKER_TOKENS,
    ChatMessagesOptions,
    Outfall,
    RouterDeps,
)
from outfall.core.runners import hardware, llama_release
from outfall.core.runners import manager as manager_mod
from outfall.core.runners.hardware import HardwareProbe
from outfall.core.runners.llamacpp import LlamaCppRunner
from outfall.core.runners.manager import RunnerManager
from outfall.gateway.gateway import LlmGateway
from outfall.providers.local.base import GenerateOptions, GenerateResult
from outfall.providers.local.completion_host import DEFAULT_MAX_TOKENS, CompletionHostProvider
from outfall.providers.local.remote_worker import RemoteWorkerProvider

from .gbnf import parse_grammar
from .helpers import FakeLocal, FakeRemote

AUTH = {"Authorization": "Bearer test-token", "Content-Type": "application/json"}
ANTHROPIC_AUTH = {
    "x-api-key": "test-token",
    "Content-Type": "application/json",
    "anthropic-version": "2023-06-01",
}

WRITE_TOOL = {
    "type": "function",
    "function": {
        "name": "write",
        "description": "Write a file",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
}
BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a shell command",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
    },
}
TOOLS = [WRITE_TOOL, BASH_TOOL]


# ---------------------------------------------------------------------------
# P1 blockers (fail until product fixed)
# ---------------------------------------------------------------------------


def test_kill_finds_the_gateway_when_its_path_contains_outfall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F7: the interpreter path itself contains "outfall" in the real layouts.

    The tester unpacked to ``.../outfall-0.5.0-2026-12-21/`` and this checkout is
    ``.../outfall/python/.venv/bin/python``. ``_is_bin`` matches that python
    argv[0], and ``_looks_like_serve`` only inspects the first matching token so
    it never reaches the real ``outfall.exe serve`` argv pair. Live repro on this
    box: direct ``.venv/bin/outfall serve`` -> health 200, ``find_serve_pids()``
    returned ``[]``.
    """
    posix = [
        "/home/user/outfall/python/.venv/bin/python",
        "/home/user/outfall/python/.venv/bin/outfall",
        "serve",
        "--port",
        "8787",
    ]
    assert kill._looks_like_serve(posix) is True

    # Windows uses WindowsPath, so simulate with PureWindowsPath.
    win = [
        r"C:\bundle\outfall-0.5.0-2026-12-21\python\.venv\Scripts\python.exe",
        r"C:\bundle\outfall-0.5.0-2026-12-21\python\.venv\Scripts\outfall.exe",
        "serve",
        "--port",
        "8787",
    ]
    monkeypatch.setattr(kill, "Path", pathlib.PureWindowsPath)
    assert kill._looks_like_serve(win) is True


async def test_kill_output_does_not_expose_the_windows_api_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """F7: Windows CIM caches the full raw CommandLine, and main() prints it.

    On Linux /proc cmdline is NUL-separated so argv[0] is only the binary path.
    On Windows `_WIN_CMDLINES[pid]` is the whole command line, so
    `_cmdline(pid).split("\\0")[0]` is the full line including `--api-key`.
    """
    pid = 2_000_000_001
    secret = "super-secret-token"
    kill._WIN_CMDLINES.clear()
    kill._WIN_CMDLINES[pid] = (
        r'"C:\bundle\outfall-0.5.0\python\.venv\Scripts\outfall.exe" '
        f"serve --port 8787 --api-key {secret}"
    )
    monkeypatch.setattr(kill, "find_serve_pids", lambda: [pid])
    monkeypatch.setattr(kill, "_signal", lambda _pid, _sig: True)
    monkeypatch.setattr(kill, "_is_alive", lambda _pid: False)
    try:
        await kill.main([])
    finally:
        kill._WIN_CMDLINES.pop(pid, None)

    out = capsys.readouterr().out
    assert str(pid) in out
    assert secret not in out


async def test_llamacpp_launch_clears_a_previous_local_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F10: a swap to a keyless local llama.cpp host must not keep/send the old key.

    `_launch_vllm` includes ``"apiKey": None`` in its patch; `_launch_llamacpp`
    does not, so the old key stays in the live config (sent as Authorization to
    the new completion host) and in the persisted file.
    """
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
                    "apiKey": "sk-old-secret",
                }
            }
        ),
        encoding="utf-8",
    )

    async def fake_probe() -> HardwareProbe:
        return HardwareProbe(gpu=False, cpu_cores=4, mem_gb=16.0)

    monkeypatch.setattr(manager_mod, "probe_async", fake_probe)
    cfg = await ConfigManager.load(str(path))

    class _Router:
        config = cfg
        local: SimpleNamespace | None = None

        async def apply_config(self, patch: dict) -> None:
            self.config.update(patch)
            self.local = SimpleNamespace(model_id=patch["local"]["modelPath"])

    router = _Router()
    m = RunnerManager(router)  # type: ignore[arg-type]

    class _FakeLlama:
        binary = "/usr/bin/llama-server"
        models_dir = str(tmp_path / "models")
        last_error = None

        def find_model(self, model_id: str) -> dict:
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
    assert not cfg.local.api_key, "live config kept the old local apiKey"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert not saved["local"].get("apiKey")
    assert "sk-old-secret" not in path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# F2b — init keeps the proved worker, but still tears down on failure
# ---------------------------------------------------------------------------


async def test_init_keep_worker_leaves_a_real_child_process_and_writes_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F2b, stronger than the mocked control-flow test: real child survives.

    Runs the real ``_init_llamacpp`` + real ``RunnerManager`` (fake runner that
    spawns a real detached child like llama-server does) and checks the config
    written points at the worker while the child is still alive.
    """
    model = tmp_path / "w.gguf"
    model.write_bytes(b"GGUF")
    procs: list[asyncio.subprocess.Process] = []
    ports: list[int] = []

    async def fake_probe() -> HardwareProbe:
        return HardwareProbe(gpu=False, cpu_cores=4, mem_gb=16.0)

    monkeypatch.setattr(manager_mod, "probe_async", fake_probe)
    monkeypatch.setattr(hardware, "probe_async", fake_probe)

    class _FakeTarget:
        def describe(self) -> str:
            return "test / x64 / cpu"

    monkeypatch.setattr(llama_release, "detect_target", lambda **kw: _FakeTarget())
    monkeypatch.setattr(llama_release, "unsupported_reason", lambda _target: None)

    monkeypatch.setattr(LlamaCppRunner, "binary", property(lambda self: "/bin/true"))
    monkeypatch.setattr(
        LlamaCppRunner,
        "list_models",
        lambda self: [{"id": "w.gguf", "path": str(model)}],
    )

    async def fake_start(
        self: LlamaCppRunner,
        model_path: str,
        port: int | None = None,
        n_ctx: int = 8192,
        n_gpu_layers: int = -1,
        **kwargs: object,
    ) -> bool:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import time; time.sleep(30)",
            start_new_session=True,
        )
        self._proc = proc
        self._port = port
        procs.append(proc)
        if port is not None:
            ports.append(port)
        return True

    monkeypatch.setattr(LlamaCppRunner, "start", fake_start)

    async def fake_acquire(
        self: RunnerManager, params: dict, on_progress=None  # noqa: ANN001
    ) -> dict:
        self.llamacpp.use_binary("/bin/true")
        if on_progress:
            on_progress(100, "ready")
        return {"ok": True, "binary": "/bin/true", "source": "test", "target": "test"}

    monkeypatch.setattr(RunnerManager, "acquire_runtime", fake_acquire)

    cfg_path = tmp_path / "config.json"
    try:
        await init_cli._init_llamacpp(
            ["--llama-cpp", "--model", "w.gguf", "--no-download"], str(cfg_path)
        )
        assert cfg_path.exists()
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert saved["local"]["provider"] == "completions"
        assert saved["local"]["modelPath"] == "w.gguf"
        assert saved["local"]["baseUrl"].endswith(f":{ports[-1]}/v1")
        assert procs and procs[-1].returncode is None
        # The proved worker process is still alive after init returned.
        import os

        os.kill(procs[-1].pid, 0)
    finally:
        for proc in procs:
            if proc.returncode is None:
                proc.terminate()
                await proc.wait()


# ---------------------------------------------------------------------------
# F8 — busy port reports a clear error (live bind), Windows text recognised
# ---------------------------------------------------------------------------


async def test_second_gateway_on_a_busy_port_raises_address_in_use(tmp_path: Path) -> None:
    router = await Outfall.init(
        str(tmp_path / "config.json"), RouterDeps(local=FakeLocal(["hi"]))
    )
    first = LlmGateway(router, port=0, auth_token="t")
    port = await first.start()
    second = LlmGateway(router, port=port, auth_token="t")
    try:
        with pytest.raises(RuntimeError) as err:
            await second.start()
        assert serve._is_address_in_use(str(err.value))
    finally:
        await first.close()
        await router.stop()


def test_address_in_use_does_not_match_the_port_number_10048() -> None:
    assert (
        serve._is_address_in_use(
            "gateway could not bind 0.0.0.0:10048: [Errno 13] Permission denied"
        )
        is False
    )


# ---------------------------------------------------------------------------
# F9 — fresh default config records usage on /api/usage
# ---------------------------------------------------------------------------


async def test_fresh_default_config_usage_endpoint_counts(tmp_path: Path) -> None:
    local = FakeLocal(["Answer: hi"])
    router = await Outfall.init(
        str(tmp_path / "config.json"), RouterDeps(local=local)
    )
    gw = LlmGateway(router, port=0, auth_token="test-token")
    await gw.start()
    try:
        assert router.config.request_log is not None
        assert router.config.request_log.enabled is True
        async with httpx.AsyncClient(timeout=30) as client:
            res = await client.post(
                f"{gw.url}/v1/chat/completions",
                headers=AUTH,
                json={"model": "router", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert res.status_code == 200
            usage = await client.get(f"{gw.url}/api/usage", headers=AUTH)
            assert usage.status_code == 200
            totals = usage.json()["totals"]
            assert totals["requests"] == 1
            assert totals["workerCalls"] == 1
    finally:
        await gw.close()
        await router.stop()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no POSIX 0600 mode bits; chmod only toggles read-only")
async def test_default_request_log_is_owner_only(tmp_path: Path) -> None:
    """docs/SECURITY-AND-TRUST.md:29: the request log is owner-only (0600).

    With F9 making the log default-on, a fresh install creates this file with
    plain `open(..., "a")`, which inherits umask 022 and yields 0644 — readable
    by every local account. It carries provider/model/timing/error metadata
    (model may be a local filesystem path).
    """
    import stat

    cfg_path = tmp_path / ".outfall" / "config.json"
    router = await Outfall.init(str(cfg_path), RouterDeps(local=FakeLocal(["Answer: hi"])))
    try:
        await router.chat_messages([{"role": "user", "content": "hello"}])
        await router.request_log.flush()
        log = Path(f"{cfg_path}.requests.jsonl")
        assert log.exists()
        mode = stat.S_IMODE(log.stat().st_mode)
        assert mode == 0o600, f"request log mode {oct(mode)} is not owner-only"
    finally:
        await router.stop()


async def test_default_request_log_writes_when_config_path_is_a_bare_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F9: the real default config path is relative; the log must still write.

    `outfall init` with no ``--config`` writes ``outfall.config.json`` in the
    cwd and `Outfall.init(None)` loads it as a bare filename. `RequestLog._drain`
    does ``os.makedirs(os.path.dirname(path))`` and
    ``os.path.dirname("outfall.config.json.requests.jsonl") == ""``, so the write
    fails, the batch is dropped, and `/api/usage` stays zero.
    """
    monkeypatch.chdir(tmp_path)
    Path("outfall.config.json").write_text("{}", encoding="utf-8")
    router = await Outfall.init(None, RouterDeps(local=FakeLocal(["Answer: hi"])))
    try:
        assert router.config.request_log is not None
        assert router.config.request_log.enabled is True
        assert router.config.source_path == "outfall.config.json"
        await router.chat_messages([{"role": "user", "content": "hello"}])
        await router.request_log.flush()
        log_path = Path("outfall.config.json.requests.jsonl")
        assert log_path.exists(), "default config wrote no request log"
        rows = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        assert any(row["kind"] == "request" for row in rows)
    finally:
        await router.stop()


# ---------------------------------------------------------------------------
# F10 — persistence survives restart; persist failure never hides the swap
# ---------------------------------------------------------------------------


async def test_persist_failure_does_not_hide_a_live_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "local": {
                    "provider": "completions",
                    "modelPath": "old.gguf",
                    "nCtx": 4096,
                    "baseUrl": "http://127.0.0.1:8080/v1",
                }
            }
        ),
        encoding="utf-8",
    )

    async def fake_probe() -> HardwareProbe:
        return HardwareProbe(gpu=False, cpu_cores=4, mem_gb=16.0)

    monkeypatch.setattr(manager_mod, "probe_async", fake_probe)
    cfg = await ConfigManager.load(str(path))

    async def boom(_selection: dict[str, object]) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(cfg, "persist_local_selection", boom)

    class _Router:
        config = cfg
        local: SimpleNamespace | None = None

        async def apply_config(self, patch: dict) -> None:
            self.config.update(patch)
            self.local = SimpleNamespace(model_id=patch["local"]["modelPath"])

    router = _Router()
    m = RunnerManager(router)  # type: ignore[arg-type]

    class _FakeLlama:
        binary = "/usr/bin/llama-server"
        models_dir = str(tmp_path / "models")
        last_error = None

        def find_model(self, model_id: str) -> dict:
            return {"id": model_id, "path": str(tmp_path / "models" / model_id)}

        @staticmethod
        def free_port() -> int:
            return 51234

        async def start(self, *args: object, **kwargs: object) -> bool:
            return True

    m.llamacpp = _FakeLlama()  # type: ignore[assignment]
    out = await m.launch("new.gguf", "llama.cpp", n_ctx=8192, n_gpu_layers=0)
    assert out["ok"] is True
    assert out["persisted"] is False
    assert out["endpoint"] == "http://127.0.0.1:51234/v1"
    assert router.local is not None and router.local.model_id == "new.gguf"
    assert "could not save the worker selection" in capsys.readouterr().err


async def test_persisted_vllm_selection_relaunches_vllm_not_llamacpp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F10: a vLLM launch persists the model id/provider and no secret/port."""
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
                    "apiKey": "sk-old-secret",
                }
            }
        ),
        encoding="utf-8",
    )

    async def fake_probe() -> HardwareProbe:
        return HardwareProbe(gpu=False, cpu_cores=4, mem_gb=16.0)

    monkeypatch.setattr(manager_mod, "probe_async", fake_probe)
    cfg = await ConfigManager.load(str(path))
    model = "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8"
    await cfg.persist_local_selection(
        {
            "provider": "openai",
            "modelPath": model,
            "nCtx": 262144,
            "nGpuLayers": -1,
            "apiKey": None,
        }
    )
    assert "sk-old-secret" not in path.read_text(encoding="utf-8")
    reloaded = await ConfigManager.load(str(path))
    assert reloaded.local.provider == "openai"
    assert reloaded.local.model_path == model
    assert reloaded.local.n_ctx == 262144
    assert reloaded.local.api_key in (None, "")
    assert serve.launch_request(reloaded.local) == (None, 262144, None)

    class _Router:
        config = reloaded
        local: SimpleNamespace | None = None

        async def apply_config(self, patch: dict) -> None:
            self.config.update(patch)
            self.local = SimpleNamespace(model_id=patch["local"]["modelPath"])

    router = _Router()
    m = RunnerManager(router)  # type: ignore[arg-type]

    class _NoLlama:
        binary = None
        models_dir = str(tmp_path / "models")
        last_error = None

        def find_model(self, model_id: str) -> None:
            return None

        async def aclose(self) -> None:
            pass

    class _FakeVllm:
        binary = "/usr/bin/vllm"
        last_error = None

        @staticmethod
        def free_port() -> int:
            return 51235

        async def start(self, model_id: str, **kwargs: object) -> bool:
            return True

        async def aclose(self) -> None:
            pass

    m.llamacpp = _NoLlama()  # type: ignore[assignment]
    m.vllm = _FakeVllm()  # type: ignore[assignment]
    hint, nctx, layers = serve.launch_request(reloaded.local)
    out = await m.launch(reloaded.local.model_path, hint, n_ctx=nctx, n_gpu_layers=layers)
    assert out["ok"] is True
    assert out["runner"] == "vllm"
    assert out["persisted"] is True
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["local"]["provider"] == "openai"
    assert saved["local"]["modelPath"] == model
    assert "51235" not in path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# F11 / F13 — call hint, narrowing, grammar, parser, no placeholders
# ---------------------------------------------------------------------------


@respx.mock
async def test_completion_host_call_hint_named_required_none() -> None:
    base = "http://worker.test/v1"
    route = respx.post(f"{base}/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [{"text": "ok", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )
    )
    provider = CompletionHostProvider(base, "m")
    await provider.load("m")
    msgs = [{"role": "user", "content": "write hi"}]
    try:
        await provider.generate(msgs, GenerateOptions(tools=TOOLS, tool_choice="auto"))
        await provider.generate(
            msgs,
            GenerateOptions(
                tools=TOOLS,
                tool_choice={"type": "function", "function": {"name": "write"}},
            ),
        )
        await provider.generate(msgs, GenerateOptions(tools=TOOLS, tool_choice="required"))
        await provider.generate(msgs, GenerateOptions(tools=TOOLS, tool_choice="none"))
        await provider.generate(
            msgs,
            GenerateOptions(tools=TOOLS, tool_choice="auto", parallel_tool_calls=False),
        )
    finally:
        await provider.unload()

    auto, named, required, none, one_call = [
        json.loads(call.request.content) for call in route.calls
    ]

    # auto: hint lists both offered names, no literal placeholder value.
    assert "To call a tool" in auto["prompt"]
    assert "(one of: write, bash)" in auto["prompt"]
    assert '"path":"x"' not in auto["prompt"] and '"path": "x"' not in auto["prompt"]
    auto_g = parse_grammar(auto["grammar"])
    call_text = '[{"name": "write", "arguments": {"path": "a", "content": "b"}}]'
    assert auto_g.accepts(call_text)
    assert auto_g.accepts("\n" + call_text)
    assert auto_g.accepts("Here is prose.")
    assert parse_worker_reply(call_text, TOOLS).kind == "tool_calls"
    assert parse_worker_reply('\nwrite({"path":"x"})', TOOLS).kind == "text"

    # named tool narrows the hint AND grammar to that one tool.
    assert "(one of: write)" in named["prompt"]
    assert "bash" not in named["prompt"]
    named_g = parse_grammar(named["grammar"])
    assert named_g.accepts(call_text)
    assert not named_g.accepts('[{"name": "bash", "arguments": {"command": "ls"}}]')
    assert not named_g.accepts("Here is prose.")

    # required forces a call; prose branch gone.
    required_g = parse_grammar(required["grammar"])
    assert required_g.accepts(call_text)
    assert not required_g.accepts("Here is prose.")

    # none removes tools block, hint, and grammar completely.
    assert "<|tool|>" not in none["prompt"]
    assert "To call a tool" not in none["prompt"]
    assert "grammar" not in none

    # parallel_tool_calls:false admits exactly one call.
    one_g = parse_grammar(one_call["grammar"])
    two = (
        '[{"name": "write", "arguments": {"path": "a", "content": "b"}}, '
        '{"name": "bash", "arguments": {"command": "ls"}}]'
    )
    assert one_g.accepts(call_text)
    assert not one_g.accepts(two)

    # spot-check the named-choice reduction happened in tools_for_choice too.
    assert len(tools_for_choice(TOOLS, "none")) == 0
    narrowed = tools_for_choice(
        TOOLS, {"type": "function", "function": {"name": "write"}}
    )
    assert [t["function"]["name"] for t in narrowed] == ["write"]


def test_hint_is_absent_without_tools_and_has_no_copyable_values() -> None:
    plain = render_worker_prompt(
        [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}]
    )
    assert "To call a tool" not in plain and "<|tool|>" not in plain
    hint = call_syntax_hint(bare_definitions(TOOLS))
    assert '"path"' not in hint and '"content"' not in hint and '"x"' not in hint
    assert "write" in hint and "bash" in hint
    # A call starting with leading whitespace is grammatical and parsed.
    grammar = tool_call_grammar(TOOLS)
    assert grammar is not None
    call = '[{"name": "write", "arguments": {"path": "a", "content": "b"}}]'
    for prefix in ("\n", " \n\t "):
        assert parse_grammar(grammar).accepts(prefix + call)
        assert parse_worker_reply(prefix + call, TOOLS).kind == "tool_calls"


async def test_native_openai_worker_path_gets_no_completion_hint() -> None:
    remote = FakeRemote("local")
    worker = RemoteWorkerProvider(remote, "m", context_max=4096)
    await worker.load("m")
    msgs = [{"role": "user", "content": "write hi"}]
    await worker.generate(msgs, GenerateOptions(tools=TOOLS, tool_choice="auto", max_tokens=321))
    assert remote.calls[0]["messages"] == msgs
    assert "To call a tool" not in json.dumps(remote.calls[0]["messages"])
    opts = remote.options[0]
    assert opts is not None and opts.tools == TOOLS and opts.max_tokens == 321


# ---------------------------------------------------------------------------
# F12 — default cap on all surfaces/streams/tool relay; remote cap unchanged
# ---------------------------------------------------------------------------


async def test_worker_output_cap_all_surfaces_stream_and_tool_relay(tmp_path: Path) -> None:
    local = FakeLocal(context_max=32768)
    router = await Outfall.init(str(tmp_path / "config.json"), RouterDeps(local=local))
    gw = LlmGateway(router, port=0, auth_token="test-token")
    await gw.start()
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            # OpenAI chat: non-stream + stream, absent cap.
            r = await client.post(
                f"{gw.url}/v1/chat/completions",
                headers=AUTH,
                json={"model": "router", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r.status_code == 200
            assert local.last_options and local.last_options.max_tokens == DEFAULT_WORKER_MAX_TOKENS

            r = await client.post(
                f"{gw.url}/v1/chat/completions",
                headers=AUTH,
                json={
                    "model": "router",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r.status_code == 200
            assert local.last_options and local.last_options.max_tokens == DEFAULT_WORKER_MAX_TOKENS

            # Responses: non-stream + stream.
            for stream in (False, True):
                r = await client.post(
                    f"{gw.url}/v1/responses",
                    headers=AUTH,
                    json={"model": "router", "stream": stream, "input": "hi"},
                )
                assert r.status_code == 200, r.text
                assert local.last_options and local.last_options.max_tokens == DEFAULT_WORKER_MAX_TOKENS

            # Anthropic: non-stream + stream (absent max_tokens -> None -> cap).
            for stream in (False, True):
                r = await client.post(
                    f"{gw.url}/v1/messages",
                    headers=ANTHROPIC_AUTH,
                    json={
                        "model": "router",
                        "stream": stream,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                assert r.status_code == 200, r.text
                assert local.last_options and local.last_options.max_tokens == DEFAULT_WORKER_MAX_TOKENS

            # Tool relay: non-stream + stream, absent cap.
            for stream in (False, True):
                r = await client.post(
                    f"{gw.url}/v1/chat/completions",
                    headers=AUTH,
                    json={
                        "model": "router",
                        "stream": stream,
                        "tools": [WRITE_TOOL],
                        "messages": [{"role": "user", "content": "write hi"}],
                    },
                )
                assert r.status_code == 200
                assert local.last_options and local.last_options.max_tokens == DEFAULT_WORKER_MAX_TOKENS

            # Explicit lower honoured on each wire spelling.
            r = await client.post(
                f"{gw.url}/v1/chat/completions",
                headers=AUTH,
                json={
                    "model": "router",
                    "max_tokens": 128,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r.status_code == 200 and local.last_options.max_tokens == 128  # type: ignore[union-attr]

            r = await client.post(
                f"{gw.url}/v1/chat/completions",
                headers=AUTH,
                json={
                    "model": "router",
                    "max_completion_tokens": 180,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r.status_code == 200 and local.last_options.max_tokens == 180  # type: ignore[union-attr]

            r = await client.post(
                f"{gw.url}/v1/responses",
                headers=AUTH,
                json={"model": "router", "max_output_tokens": 150, "input": "hi"},
            )
            assert r.status_code == 200 and local.last_options.max_tokens == 150  # type: ignore[union-attr]

            r = await client.post(
                f"{gw.url}/v1/messages",
                headers=ANTHROPIC_AUTH,
                json={
                    "model": "router",
                    "max_tokens": 250,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r.status_code == 200 and local.last_options.max_tokens == 250  # type: ignore[union-attr]

            # Explicit higher allowed up to MAX_WORKER_TOKENS (not unlimited).
            r = await client.post(
                f"{gw.url}/v1/messages",
                headers=ANTHROPIC_AUTH,
                json={
                    "model": "router",
                    "max_tokens": 32768,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r.status_code == 200 and local.last_options.max_tokens == MAX_WORKER_TOKENS  # type: ignore[union-attr]
    finally:
        await gw.close()
        await router.stop()


async def test_anthropic_absent_max_tokens_leaves_remote_uncapped(tmp_path: Path) -> None:
    """Worker gets its local guard cap; a remote delegation stays uncapped when omitted."""
    local = FakeLocal(
        [
            "DELEGATE write a haiku about testing",
            "DELEGATE write a haiku about testing",
        ]
    )
    remote = FakeRemote("claude", result="remote answer")
    router = await Outfall.init(
        str(tmp_path / "config.json"), RouterDeps(local=local, remotes=[remote])
    )
    gw = LlmGateway(router, port=0, auth_token="test-token")
    await gw.start()
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(
                f"{gw.url}/v1/messages",
                headers=ANTHROPIC_AUTH,
                json={"model": "router", "messages": [{"role": "user", "content": "poem please"}]},
            )
            assert r.status_code == 200, r.text
            assert remote.options[-1] is not None
            assert remote.options[-1].max_tokens is None

            r = await client.post(
                f"{gw.url}/v1/messages",
                headers=ANTHROPIC_AUTH,
                json={
                    "model": "router",
                    "max_tokens": 500,
                    "messages": [{"role": "user", "content": "poem please"}],
                },
            )
            assert r.status_code == 200, r.text
            assert remote.options[-1] is not None
            assert remote.options[-1].max_tokens == 500
    finally:
        await gw.close()
        await router.stop()


async def test_completion_host_default_cap_and_positive_override() -> None:
    base = "http://worker.test/v1"
    with respx.mock(assert_all_called=False) as mock:
        route = mock.post(f"{base}/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [{"text": "ok", "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                },
            )
        )
        provider = CompletionHostProvider(base, "m")
        await provider.load("m")
        try:
            await provider.generate([{"role": "user", "content": "hi"}], GenerateOptions())
            await provider.generate(
                [{"role": "user", "content": "hi"}], GenerateOptions(max_tokens=777)
            )
            await provider.generate(
                [{"role": "user", "content": "hi"}], GenerateOptions(max_tokens=0)
            )
        finally:
            await provider.unload()
        bodies = [json.loads(call.request.content) for call in route.calls]
    assert DEFAULT_MAX_TOKENS == 1024
    assert bodies[0]["max_tokens"] == DEFAULT_MAX_TOKENS
    assert bodies[1]["max_tokens"] == 777
    assert bodies[2]["max_tokens"] == DEFAULT_MAX_TOKENS


# ---------------------------------------------------------------------------
# Invariants — local tool turns stay local; no execution; no schema/hint leak
# ---------------------------------------------------------------------------


async def test_tool_turn_never_executes_and_writes_no_crossing_or_audit(
    tmp_path: Path,
) -> None:
    target = tmp_path / "should-not-exist.txt"
    call = {
        "id": "call_1",
        "type": "function",
        "function": {
            "name": "write",
            "arguments": json.dumps({"path": str(target), "content": "hello"}),
        },
    }
    local = FakeLocal([GenerateResult(text="", tool_calls=[call])])
    cfg = tmp_path / "config.json"
    cfg.write_text(
        json.dumps(
            {
                "privacy": {
                    "enabled": True,
                    "mode": "redact",
                    "auditLogPath": str(tmp_path / "audit.jsonl"),
                }
            }
        ),
        encoding="utf-8",
    )
    router = await Outfall.init(str(cfg), RouterDeps(local=local))
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "write the file"}],
            ChatMessagesOptions(tools=[WRITE_TOOL]),
        )
        assert result.tool_calls and result.tool_calls[0]["function"]["name"] == "write"
        assert result.crossed is False
        assert not target.exists()
        assert not (tmp_path / "audit.jsonl").exists() or (
            tmp_path / "audit.jsonl"
        ).read_text(encoding="utf-8").strip() == ""
        crossings = tmp_path / "config.json.crossings.jsonl"
        assert not crossings.exists() or crossings.read_text(encoding="utf-8").strip() == ""
    finally:
        await router.stop()


async def test_tool_schema_and_hint_stay_local_on_a_borrowed_plan(tmp_path: Path) -> None:
    marker = "QA-SECRET-TOOL-SCHEMA-MARKER"
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": marker,
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
            },
        }
    ]
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "bash", "arguments": '{"command": "ls"}'},
    }
    local = FakeLocal(
        [
            "DELEGATE decide the next shell command to inspect the files",
            GenerateResult(text="", tool_calls=[call]),
        ]
    )
    remote = FakeRemote("openai", result="Use bash with command ls.")
    cfg = tmp_path / "config.json"
    cfg.write_text(
        json.dumps(
            {
                "delegation": {
                    "targets": [],
                    "fallback": [],
                    "defaults": {"maxCost": 1.0, "maxIterations": 2, "timeoutSec": 30},
                },
                "privacy": {"enabled": True},
            }
        ),
        encoding="utf-8",
    )
    router = await Outfall.init(str(cfg), RouterDeps(local=local, remotes=[remote]))
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "list the files"}],
            ChatMessagesOptions(tools=tools),
        )
        assert result.tool_calls and result.tool_calls[0]["function"]["name"] == "bash"
        assert result.crossed is True
        assert len(remote.calls) == 1
        sent = json.dumps(remote.calls[0]["messages"])
        assert marker not in sent
        assert "To call a tool" not in sent and "one of:" not in sent
        crossing_text = (tmp_path / "config.json.crossings.jsonl").read_text(encoding="utf-8")
        assert marker not in crossing_text
        assert "To call a tool" not in crossing_text
    finally:
        await router.stop()


# ---------------------------------------------------------------------------
# F7 Windows CIM parser robustness (P2 — xfail documents the crash)
# ---------------------------------------------------------------------------


def test_windows_process_scan_survives_an_unbalanced_quote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil
    import subprocess

    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "powershell" if name == "powershell" else None,
    )

    class _Result:
        stdout = json.dumps(
            [
                {"ProcessId": 10, "CommandLine": r"C:\bin\outfall.exe serve --port 8787"},
                {"ProcessId": 11, "CommandLine": r'C:\weird\tool.exe "unterminated'},
            ]
        )
        returncode = 0

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Result())
    kill._WIN_CMDLINES.clear()
    try:
        rows = kill._windows_processes()
    finally:
        for pid in (10, 11):
            kill._WIN_CMDLINES.pop(pid, None)
    assert any(pid == 10 for pid, _argv in rows)


def test_kill_detection_positive_cases() -> None:
    """Sanity: the layouts that already work keep working."""
    assert kill._looks_like_serve(["uv", "run", "outfall", "serve", "--port", "8787"])
    assert kill._looks_like_serve(
        [r"C:\Python\python.exe", "-m", "outfall.cli", "serve", "--port", "8787"]
    )
    assert not kill._looks_like_serve(["outfall.exe", "chat", "hello"])
